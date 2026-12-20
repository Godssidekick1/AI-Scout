"""
Club style from data: how the buying club actually plays, when the brief names no coach
=======================================================================================
"A winger for Villa" used to score tactical fit with a generic profile, because only a named coach or
system ("Slot", "3-5-2") picked one. This reads the club's style from its own last season, from team
totals the forecast table already has, each as a z-score within its league:

  possession  0.6 x build-up share (xGBuildup / xGChain: how much of the attack comes from patient
              build-up) + 0.4 x dominance (xGChain: how much of the play they have). Build-up share
              alone flatters a side with little of the ball (Burnley), hence the blend.
  quality     xG per shot: works the ball into the box (high) or shoots from range (low).
  creation    xA / xG: chances mostly made by a pass (high) or from carries, rebounds, set pieces (low).

Checked on clubs with a known style: Man City, Barcelona, Bayern, PSG and Chelsea come out patient and
dominant; Getafe, Union Berlin, Leeds and Brentford direct.

The style tilts the generic tactical profile (more weight on build-up involvement for a possession side,
on shooting and pace for a direct one) and sets how much a centre-back's ball-playing matters.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

BASE = {"xGChain_p90": 2, "xG_p90": 2, "xA_p90": 2, "key_passes_p90": 1, "xGBuildup_p90": 1,
        "ea_pace": 1, "ea_dribbling": 1}

_TABLES: Dict[int, pd.DataFrame] = {}


def style_table(service) -> pd.DataFrame:
    """team, league, season, possession, quality, creation (league z-scores) for the latest season."""
    key = id(service)
    if key not in _TABLES:
        from forecast.table import team_totals
        tt = service.in_latest_season(team_totals(service.ps).reset_index()).copy()
        tt["build_up"] = tt["team_xGBuildup"] / tt["team_xGChain"]
        tt["xg_per_shot"] = tt["team_npxG"] / tt["team_shots"]
        tt["assisted"] = tt["team_xA"] / tt["team_npxG"]
        z = lambda c: (tt[c] - tt.groupby("league")[c].transform("mean")) / tt.groupby("league")[c].transform("std")
        tt["possession"] = 0.6 * z("build_up") + 0.4 * z("team_xGChain")
        tt["quality"] = z("xg_per_shot")
        tt["creation"] = z("assisted")
        _TABLES.clear()
        _TABLES[key] = tt[["team", "league", "season", "possession", "quality", "creation"]].fillna(0.0)
    return _TABLES[key]


def describe(p: float, q: float, c: float) -> str:
    parts = ["possession-heavy, patient build-up" if p >= 0.8 else "direct, quick to attack" if p <= -0.8
             else "a balanced mix of build-up and direct play"]
    if q >= 0.8:
        parts.append("works the ball into high-quality chances")
    elif q <= -0.8:
        parts.append("takes a lot of shots from range")
    if c >= 0.8:
        parts.append("most chances come from a pass (crosses, cut-backs, through balls)")
    elif c <= -0.8:
        parts.append("chances come more from carries, rebounds and set pieces")
    return "; ".join(parts)


def weights_for(p: float, q: float, c: float) -> Dict[str, float]:
    """The generic profile tilted by the club's style (tactical_fit feature weights)."""
    p, q, c = (float(np.clip(v, -2, 2)) for v in (p, q, c))
    w = dict(BASE)
    w["xGBuildup_p90"] += 1.0 * p
    w["xGChain_p90"] += 0.5 * p
    w["ea_passing"] = 0.5 * max(p, 0)
    w["ea_pace"] += 0.5 * max(-p, 0)
    w["shots_p90"] = 0.5 * max(-p, 0) + 0.5 * max(-q, 0)
    w["xG_p90"] += 0.5 * q
    w["xA_p90"] += 0.5 * c
    w["key_passes_p90"] += 0.5 * c
    return {k: round(max(v, 0.2), 2) for k, v in w.items()}


def club_style(service, team: Optional[str]) -> Optional[Dict]:
    """{"team", "possession", "quality", "creation", "label", "weights", "build_up_share"} or None."""
    if service is None or not team:
        return None
    row = service._team_row(team)
    if row is None:
        return None
    t = style_table(service)
    hit = t[(t["team"] == row["team"]) & (t["league"] == row["league"])]
    if hit.empty:
        return None
    r = hit.iloc[0]
    p, q, c = float(r["possession"]), float(r["quality"]), float(r["creation"])
    return {"team": r["team"], "season": int(r["season"]), "possession": round(p, 2), "quality": round(q, 2),
            "creation": round(c, 2), "label": describe(p, q, c), "weights": weights_for(p, q, c),
            # a centre-back's ball-playing share of tactical fit (report_writer.BUILD_UP_SHARE): 0.35-0.65
            "build_up_share": round(float(np.clip(0.5 + 0.075 * p, 0.35, 0.65)), 2)}
