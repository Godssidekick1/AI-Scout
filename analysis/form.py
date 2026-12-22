"""Form: is his output rising or falling, and is his scoring ahead of his chances?

From the player-season table (Understat): xG + xA per 90 over his last three seasons. Last season is
compared with the two before it (minutes-weighted), and the change becomes a 0-100 form score that
carries a share of the overall score. Goals against xG are shown but not scored: finishing runs hot
and cold, and a season far above his chances (Foden's 2023-24) usually comes back down.

The scale comes from 2,957 past player-seasons (2019-2025 targets): the season after, a fall keeps 65% of
its size and a rise only 44%, so a rise moves the score about two thirds as far as an equal fall. A rise is
measured from the better of the two seasons before: getting back to his old level after a bad year (Rashford,
0.33 at United) is a recovery, not growth, and recoveries last less (47% against 56% for a steady rise).
The projection already contains nearly all of this (about 5% of a change is left unexplained), so form is a
small weight for how sure we are of his direction, not a second forecast.
"""
from typing import Dict, List, Optional

import numpy as np

from analysis.standing import played
from forecast.table import pace

LAST_MIN = 600          # minutes last season for a trend to mean anything
PRIOR_MIN = 900         # minutes over the two seasons before
FALL_SLOPE = 125        # form = 50 + 125 x fall: -40% -> 0
RISE_SLOPE = 85         # 125 x 0.44 / 0.65: rises last less than falls
BIG_DROP = -0.25
HOT, COLD = 4, -4       # non-penalty goals minus npxG worth a note


def season_label(season: int) -> str:
    return f"{season}-{str(season + 1)[-2:]}"


def seasons_of(service, us_id, n: int = 3) -> List[Dict]:
    """His last n seasons, newest first, summed over clubs (the club shown is the one he played most for)."""
    rows = service.ps[service.ps["us_id"] == us_id]
    if rows.empty:
        return []
    out = []
    for season, g in sorted(rows.groupby("season"), key=lambda kv: kv[0], reverse=True)[:n]:
        mins = float(g["minutes"].sum())
        if mins <= 0:
            continue
        sums = {k: float(g[k].fillna(0).sum()) for k in ("npxG", "xA", "npg", "assists")}
        out.append({"season": int(season), "team": g.sort_values("minutes").iloc[-1]["team"],
                    "minutes": int(mins), "pace": int(pace(g).sum()),
                    "share": float(g["season_share"].min()) if "season_share" in g else 1.0, "gi_p90": (sums["npxG"] + sums["xA"]) * 90 / mins,
                    "npg": int(sums["npg"]), "npxG": sums["npxG"], "assists": int(sums["assists"]), "xA": sums["xA"]})
    return out


def trend(seasons: List[Dict]) -> Optional[Dict]:
    """Last season against the minutes-weighted two before. None when there isn't enough to compare."""
    if len(seasons) < 2 or seasons[0]["minutes"] < LAST_MIN:
        return None
    prior = seasons[1:3]
    mins = sum(s["minutes"] for s in prior)
    if mins < PRIOR_MIN:
        return None
    before = sum(s["gi_p90"] * s["minutes"] for s in prior) / mins
    if before <= 0:
        return None
    change = seasons[0]["gi_p90"] / before - 1
    if change < 0:
        score = 50 + FALL_SLOPE * change
    else:
        best = max([before] + [s["gi_p90"] for s in prior if s["minutes"] >= LAST_MIN])
        score = 50 + RISE_SLOPE * max(seasons[0]["gi_p90"] / best - 1, 0.0)
    return {"before": before, "now": seasons[0]["gi_p90"], "change": change,
            "score": round(float(np.clip(score, 0, 100)), 1)}


def partial_label(s: Dict) -> str:
    """' (first 61% of the season)' when our copy of that season was saved before it ended."""
    share = s.get("share", 1.0)
    return f" (first {share:.0%} of the season)" if share < 0.995 else ""


def lines(seasons: List[Dict]) -> List[str]:
    return [f"{season_label(s['season'])}{partial_label(s)}: {s['team']}, {s['minutes']:,} min, {s['gi_p90']:.2f} xG + xA per 90, "
            f"{s['npg']} non-penalty goals from {s['npxG']:.1f} xG, {s['assists']} assists from {s['xA']:.1f} xA"
            for s in seasons]


def notes(seasons: List[Dict], t: Optional[Dict]) -> List[str]:
    """Risk-style notes: a big drop in output, lost minutes, finishing far from his chances."""
    out = []
    if t and t["change"] <= BIG_DROP:
        out.append(f"Output down {abs(t['change']):.0%} on the two seasons before "
                   f"({t['before']:.2f} -> {t['now']:.2f} xG + xA per 90)")
    if len(seasons) >= 2:
        before, now = max(played(s) for s in seasons[1:]), played(seasons[0])   # full-season rates
        if before >= 2000 and now < 0.65 * before:
            out.append(f"Minutes fell from {before:,} to {now:,} last season"
                       + (" (at his rate so far)" if partial_label(seasons[0]) else ""))
    if seasons:
        s = seasons[0]
        gap = s["npg"] - s["npxG"]
        if gap >= HOT:
            out.append(f"Scored {s['npg']} non-penalty goals from {s['npxG']:.1f} xG last season: "
                       "finishing well above his chances rarely lasts")
        elif gap <= COLD:
            out.append(f"Scored {s['npg']} non-penalty goals from {s['npxG']:.1f} xG last season: "
                       "finishing below his chances, likely to recover")
    return out


def form_of(service, name: str, team: str) -> Dict:
    """{"score": 0-100 or None, "change", "lines", "notes"} for a report."""
    row = service.find(name, team) if service is not None else None
    if row is None:
        return {"score": None, "change": None, "lines": [], "notes": []}
    seasons = seasons_of(service, row["us_id"])
    t = trend(seasons)
    return {"score": t and t["score"], "change": t and round(t["change"], 3),
            "lines": lines(seasons), "notes": notes(seasons, t)}
