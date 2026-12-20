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
import sys
from pathlib import Path
from typing import AsyncIterator, Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from config import settings  # noqa: E402

logger = logging.getLogger(__name__)

WEB = ROOT / "web"
DEMO = WEB / "demo"
MAX_QUERY = 600

app = FastAPI(title="AI Scout", docs_url="/api/docs", redoc_url=None)
_run_lock = asyncio.Lock()


class ScoutRequest(BaseModel):
    query: str = Field(min_length=3, max_length=MAX_QUERY)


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


@app.post("/api/scout")
async def scout(req: ScoutRequest):
    if _run_lock.locked():
        raise HTTPException(status_code=429, detail="A scouting run is already in progress. Try again in a minute.")

    async def stream() -> AsyncIterator[str]:
        from agents.scout_workflow import astream_scout
        async with _run_lock:
            yield sse({"type": "start", "query": req.query})
            try:
                async for event in astream_scout(req.query):
                    yield sse(event)
            except Exception as e:  # noqa: BLE001 - tell the page instead of dropping the connection
                logger.exception("scout run failed")
                yield sse({"type": "error", "message": f"The run failed: {type(e).__name__}: {e}"})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


@app.exception_handler(404)
async def not_found(request, exc):
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": "Not found"}, status_code=404)
    return FileResponse(WEB / "404.html", status_code=404)


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")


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
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
