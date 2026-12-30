"""
Vocabulary eval: does the brief reader understand how managers actually write?
==============================================================================
evals/vocabulary.json holds natural briefs (typos, slang, implication) and the fields each must
produce. This runs the real request parser (Gemini plus the code's post-processing) on each and
reports every field it got wrong.

    python -m evals.vocabulary_eval            # all briefs
    python -m evals.vocabulary_eval --only 3   # one brief, by index
    python -m evals.vocabulary_eval --set natural          # 45 messier ones: exclusions, follow-ups, questions, "hello"
    python -m evals.vocabulary_eval --rules                # the keyword reader, no Gemini (seconds, free)
    python -m evals.vocabulary_eval --set natural_holdout  # 25 written before their answers were seen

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
        elif key == "side":
            from analysis.brief_limits import side_of
            got = side_of(c.get("position", ""))
        elif key == "second_position_set":
            got = bool(c.get("second_position"))
        elif key.endswith("_include"):
            got = c.get(key.removesuffix("_include")) or []
            if not any(want.lower() in x.lower() for x in got):
                wrong.append(f"{key.removesuffix('_include')} {got} lacks {want}")
            continue
        elif key == "cant_check_has":
            got = ", ".join(c.get("cant_check") or [])
            if not re.search(want, got, re.I):
                wrong.append(f"cant_check {got!r} lacks {want}")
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
        elif want == []:
            ok = not got
        elif isinstance(want, list):
            ok = got in want
        elif isinstance(want, (int, float)) and got is not None:
            ok = abs(float(got) - want) < 0.01
        else:
            ok = got == want
        if not ok:
            wrong.append(f"{key} {got!r} != {want!r}")
    return wrong


async def run(only=None, name="vocabulary.json") -> int:
    from agents.request_parser import parse_request
    from core.context import start_context
    briefs = json.loads((HERE / name).read_text(encoding="utf-8"))
    chosen = [(i, b) for i, b in enumerate(briefs) if only is None or i == only]
    sem = asyncio.Semaphore(6)                      # calls are paced to the free tier in core.llm

    async def one(i, b):
        async with sem:
            start_context()
            out = await parse_request({"user_request": b["q"], "previous_request": b.get("prev", "")})
        lines = [f"parser errors: {out['errors']}"] if out.get("errors") else []
        expect, reply = dict(b["expect"]), out.get("reply", "")
        want_reply = expect.pop("reply", "")        # briefs that need an answer, not a search
        wrong = [] if bool(reply) == bool(want_reply) and want_reply in reply else [f"reply {reply[:60]!r} != {want_reply!r}"]
        return i, b, lines, wrong + ([] if reply else check(out["constraints"], expect))

    fails = fields = bad = 0
    for i, b, lines, wrong in await asyncio.gather(*(one(i, b) for i, b in chosen)):
        fields += len(b["expect"])
        bad += len(wrong)
        if wrong or lines:
            fails += bool(wrong)
            print(f"[{i}] {b['q'][:90]}\n      " + "\n      ".join(lines + wrong))
    print(f"\n{name}: {len(chosen) - fails}/{len(chosen)} briefs fully right; {fields - bad}/{fields} fields right")
    return fails


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int)
    ap.add_argument("--set", default="vocabulary", choices=["vocabulary", "natural", "natural_holdout"])
    ap.add_argument("--rules", action="store_true", help="score the keyword reader used when Gemini is out of quota")
    args = ap.parse_args(argv)
    if args.rules:
        from config import settings
        settings.GOOGLE_API_KEY = ""
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(1 if asyncio.run(run(args.only, f"{args.set}.json")) else 0)


if __name__ == "__main__":
    main()
