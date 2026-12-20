"""
Record a real run for the website's demo mode
=============================================
    python -m api.demo winger "Find an inverted winger for Slot's Liverpool 4-3-3, under 25, budget 60M"

Runs the real pipeline (astream_scout) and saves every streamed event with its time
offset to web/demo/<id>.json. The site replays these when no server or API key is
available, at the pace they really happened (sped up by the page).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.scout_workflow import astream_scout  # noqa: E402
from config import utf8_console  # noqa: E402

DEMO = ROOT / "web" / "demo"


async def record(query: str):
    t0 = time.perf_counter()
    events, result = [], {}
    async for e in astream_scout(query):
        e = json.loads(json.dumps(e, default=str))
        e["t"] = round(time.perf_counter() - t0, 2)
        if e["type"] == "result":
            result = e["result"]
        else:
            events.append(e)
        print(f"{e['t']:7.1f}s  {e['type']:<12} {e.get('node') or e.get('tool') or e.get('name') or ''}", flush=True)
    return events, result


def main(argv=None) -> None:
    utf8_console()
    ap = argparse.ArgumentParser(prog="python -m api.demo")
    ap.add_argument("id")
    ap.add_argument("query")
    args = ap.parse_args(argv)
    events, result = asyncio.run(record(args.query))
    DEMO.mkdir(parents=True, exist_ok=True)
    out = DEMO / f"{args.id}.json"
    out.write_text(json.dumps({"id": args.id, "query": args.query, "recorded": date.today().isoformat(),
                               "events": events, "result": result}, indent=1, default=str), encoding="utf-8")
    print(f"saved {out} ({len(result.get('reports', []))} reports)")


if __name__ == "__main__":
    main()
