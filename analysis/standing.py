"""
Standing at his club: is he the main man, and has he been a regular?
====================================================================
Two things a manager reads into a brief that the season's per-90 numbers don't show:

  team role    "the 10 of the club", "the best goal threat of the team", "talisman", "the main man",
               "the focal point": his rank at his own club for goal involvement (non-penalty xG + xA,
               season totals). talisman: top 2 at his club. key_player: top 4. Phil Foden was 4th at
               City in both of the last two seasons; Saka, Salah, Yamal, Vinicius, Mbeumo, Semenyo and
               Morgan Rogers were 1st or 2nd.
  established  judged over two seasons, not one: Raphinha's injury-hit 1,424 minutes last season
               followed 2,862 the season before. A regular season (1,500+ minutes) or 2,400 over the
               two counts. A short last season after a regular one passes with a note, not a rejection.

A short last season (under REGULAR minutes) lets the season before count for the team role too, so
a talisman who was injured is still a talisman.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from forecast.table import pace

REGULAR = 1500              # minutes: a regular season
TWO_SEASONS = 2400          # minutes over the last two seasons that also make him established
ROLE_RANK = {"talisman": 2, "key_player": 4}
ROLE_LABEL = {"talisman": "the main goal threat at his club (top 2 for xG + xA)",
              "key_player": "a key attacker at his club (top 4 for xG + xA)"}

_TABLES: Dict[int, pd.DataFrame] = {}


def table(service) -> pd.DataFrame:
    """us_id, season, team, minutes, gi_rank: every player-season, ranked within his club."""
    key = id(service)
    if key not in _TABLES:
        ps = service.ps[["us_id", "season", "team", "minutes", "npxG_p90", "xA_p90"]].copy()
        ps["pace"] = pace(service.ps)
        ps["gi"] = (ps["npxG_p90"].fillna(0) + ps["xA_p90"].fillna(0)) * ps["minutes"] / 90
        ps["gi_rank"] = ps.groupby(["team", "season"])["gi"].rank(ascending=False, method="min").astype(int)
        _TABLES.clear()
        _TABLES[key] = ps[["us_id", "season", "team", "minutes", "pace", "gi_rank"]]
    return _TABLES[key]


def recent(service, us_id, n: int = 2) -> List[Dict]:
    """His last n seasons in the data, newest first (several clubs in one season: the one he played most for)."""
    t = table(service)
    rows = t[t["us_id"] == us_id].sort_values(["season", "minutes"], ascending=[False, False])
    rows = rows.drop_duplicates("season").head(n)
    return [{"season": int(r.season), "team": r.team, "minutes": int(r.minutes), "pace": int(r.pace),
             "gi_rank": int(r.gi_rank)}
            for r in rows.itertuples()]


def played(s: Dict) -> int:
    """Minutes over a full season at his rate: the season's minutes, unless our copy of it is partial."""
    return s.get("pace", s["minutes"])


def counting_seasons(seasons: List[Dict]) -> List[Dict]:
    """The seasons that judge his role: last season, plus the one before if last season was short."""
    if not seasons:
        return []
    if played(seasons[0]) >= REGULAR or len(seasons) == 1:
        return seasons[:1]
    return seasons[:2]


def meets_team_role(seasons: List[Dict], role: str) -> Optional[bool]:
    """None when unknown (no data) or no role asked."""
    if role not in ROLE_RANK or not seasons:
        return None
    return any(s["gi_rank"] <= ROLE_RANK[role] for s in counting_seasons(seasons))


def team_role_reason(seasons: List[Dict], role: str) -> str:
    s = seasons[0]
    return (f"not {ROLE_LABEL[role]}: {ordinal(s['gi_rank'])} at {s['team']} for xG + xA "
            f"in {s['season']}-{str(s['season'] + 1)[-2:]}")


def established(seasons: List[Dict]) -> bool:
    if not seasons:
        return False
    return played(seasons[0]) >= REGULAR or sum(played(s) for s in seasons[:2]) >= TWO_SEASONS


def short_season_note(seasons: List[Dict]) -> Optional[str]:
    """'Only 1424 minutes last season (2862 the season before)' when last season was short after a regular one."""
    if len(seasons) >= 2 and played(seasons[0]) < REGULAR <= played(seasons[1]):
        return (f"Only {seasons[0]['minutes']} league minutes last season "
                f"({seasons[1]['minutes']} the season before): check why")
    return None


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def add_team_rank(df: pd.DataFrame, service) -> pd.DataFrame:
    """A best_gi_rank column for a frame of candidates (best rank over the seasons that count)."""
    if df is None or df.empty:
        return df
    df = df.copy()
    df["best_gi_rank"] = [min((s["gi_rank"] for s in counting_seasons(recent(service, u))), default=99)
                          for u in df["us_id"]]
    return df


# ── at the buying club: would he be one of their main threats? ──
TARGET_MIN_MINUTES = 900


def target_board(service, team: str) -> Optional[pd.DataFrame]:
    """The buying club's players last season (900+ minutes), by xG + xA per 90, best first."""
    row = service._team_row(team)
    if row is None:
        return None
    ps = service.in_latest_season(service.ps)
    sq = ps[(ps["team"] == row["team"]) & (ps["league"] == row["league"]) & (pace(ps) >= TARGET_MIN_MINUTES)]
    sq = sq.assign(gi=sq["npxG_p90"].fillna(0) + sq["xA_p90"].fillna(0))
    return sq.sort_values("gi", ascending=False)[["us_id", "name", "team", "gi"]].reset_index(drop=True)


def target_rank(board: pd.DataFrame, gi_p90: float, us_id=None) -> int:
    """Where his projected xG + xA per 90 at the buying club would rank among its players (1 = best)."""
    others = board[board["us_id"] != us_id] if us_id is not None else board
    return 1 + int((others["gi"] > gi_p90).sum())


def target_bar(board: pd.DataFrame, role: str) -> Optional[float]:
    """The projected xG + xA per 90 he must beat: the club's Nth-best player (N = 2 talisman, 4 key player)."""
    n = ROLE_RANK.get(role)
    if n is None or board is None or len(board) < n:
        return None
    return float(board["gi"].iloc[n - 1])


def target_reason(board: pd.DataFrame, role: str, gi_p90: float, team: str) -> str:
    n = ROLE_RANK[role]
    ahead = ", ".join(f"{r.name} {r.gi:.2f}" for r in board.head(n).itertuples())
    return (f"projected {gi_p90:.2f} xG + xA per 90 at {team}: would not be in their top {n} "
            f"({ahead})")
