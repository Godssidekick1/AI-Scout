"""
Vocabulary eval: does the brief reader understand how managers actually write?
==============================================================================
evals/vocabulary.json holds natural briefs (typos, slang, implication) and the fields each must
produce. This runs the real request parser (Gemini plus the code's post-processing) on each and
reports every field it got wrong.

    python -m evals.vocabulary_eval            # all briefs
    python -m evals.vocabulary_eval --only 3   # one brief, by index

Check keys: a field name compares exactly (a list of allowed values for str fields, a [lo, hi] range
for numbers); target_leagues compares as a set; position_family, nationalities_include and
tactical_system_has (a regex) are derived checks; budget_currency and budget_max_m are read before
the conversion to euros.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent


def budget_as_written(c: dict):
    stated = c.get("budget_stated")
    if stated:
        cur = {"£": "GBP", "$": "USD"}.get(stated[0], "EUR")
        return float(re.sub(r"[^\d.]", "", stated)), cur
    return c.get("budget_max_m"), "EUR"


def check(c: dict, expect: dict) -> list:
    from data_sources.understat_source import position_family
    wrong = []
    amount, currency = budget_as_written(c)
    for key, want in expect.items():
        if key == "position_family":
            got = position_family(c.get("position", ""))
        elif key == "nationalities_include":
            got = c.get("nationalities") or []
            if want not in got:
                wrong.append(f"nationalities {got} lacks {want}")
            continue
        elif key == "tactical_system_has":
            got = c.get("tactical_system") or ""
            if not re.search(want, got, re.I):
                wrong.append(f"tactical_system {got!r} lacks {want}")
            continue
        elif key == "budget_currency":
            got = currency
        elif key == "budget_max_m":
            got = amount
        elif key == "target_team":
            got = c.get("target_team") or ""
            if not got or want.lower().split()[0] not in got.lower():
                wrong.append(f"target_team {got!r} != {want}")
            continue
        elif key == "benchmark_player":
            got = c.get("benchmark_player") or ""
            if want.lower() not in got.lower():
                wrong.append(f"benchmark_player {got!r} != {want}")
            continue
        else:
            got = c.get(key)
        if key == "target_leagues":
            ok = set(got or []) == set(want)
        elif isinstance(want, list) and len(want) == 2 and all(isinstance(x, (int, float)) for x in want):
            ok = got is not None and want[0] <= got <= want[1]
        elif isinstance(want, list):
            ok = got in want
        elif isinstance(want, (int, float)) and got is not None:
            ok = abs(float(got) - want) < 0.01
        else:
            ok = got == want
        if not ok:
            wrong.append(f"{key} {got!r} != {want!r}")
    return wrong


async def run(only=None) -> int:
    from agents.request_parser import parse_request
    from core.context import start_context
    briefs = json.loads((HERE / "vocabulary.json").read_text(encoding="utf-8"))
    fails = fields = bad = 0
    for i, b in enumerate(briefs):
        if only is not None and i != only:
            continue
        start_context()
        out = await parse_request({"user_request": b["q"]})
        if out.get("errors"):
            print(f"[{i}] parser errors: {out['errors']}")
        wrong = check(out["constraints"], b["expect"])
        fields += len(b["expect"])
        bad += len(wrong)
        if wrong:
            fails += 1
            print(f"[{i}] {b['q'][:90]}\n      " + "\n      ".join(wrong))
    n = 1 if only is not None else len(briefs)
    print(f"\n{n - fails}/{n} briefs fully right; {fields - bad}/{fields} fields right")
    return fails


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int)
    args = ap.parse_args(argv)
    sys.exit(1 if asyncio.run(run(args.only)) else 0)


if __name__ == "__main__":
    main()
