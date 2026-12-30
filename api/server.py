"""
AI Scout web server
===================
    python -m api.server              # http://127.0.0.1:8000
    python -m api.server --port 8080

Serves the website in web/ and a small JSON API:

    GET  /api/health          which keys, sources and the forecast model are available
    POST /api/scout           {"query": "..."} -> server-sent events, one per step of the run:
                              node_start / node_end / agent_tool / agent_submit / verify, then result
    GET  /api/demos           the saved example runs (web/demo/*.json), for browsing without a key

The run itself is agents.scout_workflow.astream_scout: the same graph the CLI runs.
Only one run at a time: the free Gemini tier allows ~15 requests a minute, and two
runs side by side would push each other into rate limits.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import AsyncIterator, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from config import settings  # noqa: E402

logger = logging.getLogger(__name__)

WEB = ROOT / "web"
DEMO = WEB / "demo"
MAX_QUERY = 600
KEEPALIVE = 15.0      # seconds between keep-alive comments on a quiet stream

app = FastAPI(title="AI Scout", docs_url="/api/docs", redoc_url=None)
_run_lock = asyncio.Lock()


class RunQuota:
    """Caps on searches when the server is public (through the Cloudflare tunnel): a few per
    visitor per hour and a total per day, so nobody can keep it busy or drain the Gemini quota.
    Env overrides: SCOUT_RUNS_PER_IP_HOUR, SCOUT_RUNS_PER_DAY (0 = no cap)."""

    def __init__(self, per_ip_hour: int, per_day: int):
        self.per_ip_hour, self.per_day = per_ip_hour, per_day
        self.by_ip: Dict[str, list] = {}
        self.day, self.today = "", 0

    def refuse(self, ip: str, now: float) -> str:
        """The reason to refuse a new run, or '' to allow it (and count it)."""
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        if day != self.day:
            self.day, self.today = day, 0
        if self.per_day and self.today >= self.per_day:
            return "Today's free searches are used up. Try again tomorrow, or explore the recorded runs."
        recent = [t for t in self.by_ip.get(ip, []) if now - t < 3600]
        if self.per_ip_hour and len(recent) >= self.per_ip_hour:
            wait = int(3600 - (now - recent[0])) // 60 + 1
            return f"That's {len(recent)} searches this hour from your connection. Try again in about {wait} minutes."
        self.by_ip[ip] = recent + [now]
        self.today += 1
        return ""

    def give_back(self, ip: str) -> None:
        """A message that needed no search ("hello") doesn't use up the visitor's hour. It still counts towards
        the day's total, because it cost a Gemini call."""
        self.by_ip[ip] = self.by_ip.get(ip, [])[:-1]


quota = RunQuota(int(os.environ.get("SCOUT_RUNS_PER_IP_HOUR", "3")), int(os.environ.get("SCOUT_RUNS_PER_DAY", "40")))


def client_ip(request: Request) -> str:
    # The Cloudflare Worker passes the visitor's address on; Cloudflare itself sets CF-Connecting-IP.
    h = request.headers
    return h.get("x-scout-client") or h.get("cf-connecting-ip") or (request.client.host if request.client else "?")


class PreviousPlayer(BaseModel):
    name: str = Field(max_length=80)
    team: str = Field(default="", max_length=80)


class PreviousBrief(BaseModel):
    """A follow-up in the same chat: the brief it refines and that brief's shortlist."""
    query: str = Field(max_length=MAX_QUERY * 4)
    players: List[PreviousPlayer] = Field(default_factory=list, max_length=15)


class ScoutRequest(BaseModel):
    query: str = Field(min_length=3, max_length=MAX_QUERY)
    previous: Optional[PreviousBrief] = None


def sse(event: Dict) -> str:
    kind = event.get("type", "message")
    return f"event: {kind}\ndata: {json.dumps(event, default=str)}\n\n"


@app.get("/api/health")
async def health() -> Dict:
    from forecast.service import artifact_path
    return {
        "gemini": settings.has_gemini(),
        "news": settings.has_serper(),
        "forecast_model": artifact_path().exists(),
        "model": settings.GEMINI_MODEL,
        "busy": _run_lock.locked(),
    }


@app.get("/api/demos")
async def demos():
    out = []
    for f in sorted(DEMO.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        out.append({"id": f.stem, "query": data.get("query", f.stem), "reports": len(data.get("result", {}).get("reports", []))})
    return out


# A run outlives its HTTP stream: the quick tunnel sometimes resets a connection mid-run, and the
# page then fetches the result from /api/scout/<run_id> instead of losing the search.
RESULT_TTL = 900.0
_results: Dict[str, tuple] = {}          # run_id -> (finished_at, final event), or (None, None) while running
_tasks: set = set()


def _prune(now: float) -> None:
    for k in [k for k, (t, _) in _results.items() if t is not None and now - t > RESULT_TTL]:
        del _results[k]


async def _run(query: str, run_id: str, queue: asyncio.Queue, previous: Optional[Dict] = None, ip: str = "") -> None:
    from agents.scout_workflow import astream_scout
    final = None
    try:
        async for event in astream_scout(query, previous):
            if event.get("type") == "result":
                final = event
                if event["result"].get("reply"):
                    quota.give_back(ip)
            queue.put_nowait(event)
    except Exception as e:  # noqa: BLE001 - tell the page instead of dropping the connection
        logger.exception("scout run failed")
        final = {"type": "error", "message": f"The run failed: {type(e).__name__}: {e}"}
        queue.put_nowait(final)
    finally:
        _results[run_id] = (time.time(), final or {"type": "error", "message": "The run ended without a result."})
        queue.put_nowait(None)
        _run_lock.release()


@app.post("/api/scout")
async def scout(req: ScoutRequest, request: Request):
    if _run_lock.locked():
        raise HTTPException(status_code=429, detail="A scouting run is already in progress. Try again in a minute.")
    reason = quota.refuse(client_ip(request), time.time())
    if reason:
        raise HTTPException(status_code=429, detail=reason)
    await _run_lock.acquire()               # free (checked above), so this takes it without waiting
    _prune(time.time())
    run_id = uuid.uuid4().hex
    _results[run_id] = (None, None)
    queue: asyncio.Queue = asyncio.Queue()
    task = asyncio.create_task(_run(req.query, run_id, queue, req.previous.model_dump() if req.previous else None,
                                    client_ip(request)))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)

    async def stream() -> AsyncIterator[str]:
        yield sse({"type": "start", "query": req.query, "run_id": run_id})
        while True:
            # Cloudflare drops a stream that sends nothing for ~100 s (the verifier can be quiet that
            # long), so send an SSE comment every KEEPALIVE seconds; the page ignores it.
            try:
                event = await asyncio.wait_for(queue.get(), timeout=KEEPALIVE)
            except asyncio.TimeoutError:
                yield ": keep-alive\n\n"
                continue
            if event is None:
                break
            yield sse(event)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/scout/{run_id}")
async def scout_result(run_id: str):
    """The final event of a run whose stream dropped: {"status": "running"} until it finishes."""
    if run_id not in _results:
        raise HTTPException(status_code=404, detail="Unknown or expired run.")
    finished, final = _results[run_id]
    return {"status": "running"} if finished is None else {"status": "done", "event": final}


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


@app.exception_handler(404)
async def not_found(request, exc):
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": "Not found"}, status_code=404)
    return FileResponse(WEB / "404.html", status_code=404)


@app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
async def api_not_found(rest: str):
    # Without this the static mount below answers unknown /api paths with the HTML 404 page.
    return JSONResponse({"detail": "Not found"}, status_code=404)


class FreshStatic(StaticFiles):
    """Pages and scripts are revalidated on every load (a 304 when unchanged). Without this a browser kept
    an old scout.js after an update and showed new results with the old page."""
    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/", FreshStatic(directory=WEB, html=True), name="web")


def main(argv=None) -> None:
    import uvicorn
    from config import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(prog="python -m api.server", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s | %(name)-25s | %(levelname)-7s | %(message)s")
    print(f"AI Scout: http://{args.host}:{args.port}")
    threading.Thread(target=warm_up, daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def warm_up() -> None:
    """Load the model and its tables, and find out which data sources are up, before the first
    visitor: otherwise the first search waits ~30 s for work that is the same for every search."""
    t = time.perf_counter()
    try:
        from core.context import start_context
        from forecast.service import ForecastService
        service = ForecastService.load()
        if service is not None:
            service.warm()
        from data_sources.availability import get_availability
        get_availability()

        async def sources():
            start_context()
            from core.context import get_context
            await get_context().find_player("warm up")
        asyncio.run(sources())
        print(f"Warmed up in {time.perf_counter() - t:.0f} s: searches start at full speed.")
    except Exception as e:  # noqa: BLE001 - warming is an optimisation; searches still work without it
        logger.warning("warm-up failed (searches will just start slower): %s", e)


if __name__ == "__main__":
    main()
