"""
Availability: how often a player was there, from free data
==========================================================
Injury histories come from transfermarkt.com, which answers 403. Two free stand-ins:

  history  The Transfermarkt open dataset's game_lineups, already on disk for the forecast model:
           for every league game his club played in the last two seasons, was he in the matchday
           squad (starting or on the bench)? A player left out is almost always injured or
           suspended, and a long run of missed games is an injury. It matches what happened:
           Saka 2024-25 was in 25 of 39 squads with a 13-game absence (hamstring), ter Stegen 12
           of 45 (knee), while Kane, van Dijk and Gyokeres missed almost nothing.
  now      Fantasy Premier League's public API (fpl.py): current status for every Premier League
           player, e.g. "Thigh injury - Expected back 27 Dec".

    risk (0-10) = 1 + 10 x share of domestic games missed (last season 0.6, the one before 0.4)
                    + 0.15 per game of his longest absence beyond 2
                    + 2.5 if injured now, + 1 if doubtful         (capped at 10)

Only games between two clubs of the same domestic league count (clubs.csv): league games, plus
domestic cup ties between league rivals. Cup games against lower-league sides, where big clubs rotate,
don't count as absence. Caveats, said in the report: a suspension, a national-team tournament
(AFCON) or being dropped also counts as missed, and the dataset ends in July 2026.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SEASON_WEIGHTS = (0.6, 0.4)          # last season, the one before
_CACHE_VERSION = 1


def season_of(dates: pd.Series) -> np.ndarray:
    return np.where(dates.dt.month >= 7, dates.dt.year, dates.dt.year - 1)


def longest_run(missed: np.ndarray) -> int:
    best = run = 0
    for m in missed:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


def risk_from(seasons: List[Dict], status: Optional[str] = None) -> float:
    """seasons: newest first, each {"in_squad", "games", "longest_absence"}; status: FPL status code."""
    shares, weights = [], []
    for s, w in zip(seasons, SEASON_WEIGHTS):
        if s["games"] >= 5:
            shares.append(1 - s["in_squad"] / s["games"])
            weights.append(w)
    missed = float(np.average(shares, weights=weights)) if shares else 0.0
    longest = max((s["longest_absence"] for s in seasons[:2]), default=0)
    risk = 1 + 10 * missed + 0.15 * max(longest - 2, 0)
    risk += {"i": 2.5, "d": 1.0, "s": 0.0, "u": 0.0, "n": 0.0}.get(status or "", 0.0)
    return round(min(max(risk, 0.0), 10.0), 1)


class Availability:
    """Squad presence per player over the last two seasons in the dataset, by Transfermarkt player id."""

    def __init__(self, apps: pd.DataFrame, club_games: Dict, seasons: List[int], as_of: str):
        self.apps = apps                       # player_id, club_id, season, game_id, date (league games only)
        self.by_player = {pid: g for pid, g in apps.groupby("player_id")}
        self.club_games = club_games           # (club_id, season) -> DataFrame game_id, date (sorted)
        self.seasons = seasons                 # newest first
        self.as_of = as_of

    @classmethod
    def load(cls, tm_dir: Path) -> Optional["Availability"]:
        """Built once from game_lineups.csv.gz (~15 s), then read from a small cache file."""
        lineups, clubs = tm_dir / "game_lineups.csv.gz", tm_dir / "clubs.csv.gz"
        if not lineups.exists() or not clubs.exists():
            return None
        cache = tm_dir / "availability.pkl"
        key = (_CACHE_VERSION, lineups.stat().st_mtime, clubs.stat().st_mtime)
        if cache.exists():
            try:
                with open(cache, "rb") as f:
                    saved = pickle.load(f)
                if saved.get("key") == key:
                    return cls(saved["apps"], saved["club_games"], saved["seasons"], saved["as_of"])
            except Exception as e:  # noqa: BLE001 - a bad cache is rebuilt
                logger.warning("availability cache unreadable, rebuilding: %s", e)
        built = cls.build(lineups, clubs)
        with open(cache, "wb") as f:
            pickle.dump({"key": key, "apps": built.apps, "club_games": built.club_games,
                         "seasons": built.seasons, "as_of": built.as_of}, f)
        return built

    @classmethod
    def build(cls, lineups: Path, clubs: Path) -> "Availability":
        gl = pd.read_csv(lineups, usecols=["date", "game_id", "player_id", "club_id"], parse_dates=["date"])
        latest = gl["date"].max()
        # the data ends in early July: that is the end of a season, not the start of the next
        last = int(season_of(pd.Series([latest - pd.Timedelta(days=60)]))[0])
        seasons = [last, last - 1]
        gl = gl[gl["date"] >= pd.Timestamp(f"{seasons[-1]}-07-01")].copy()
        comp = dict(pd.read_csv(clubs, usecols=["club_id", "domestic_competition_id"]).itertuples(index=False))
        games = gl.drop_duplicates(["game_id", "club_id"])[["game_id", "club_id", "date"]]
        sides = games.groupby("game_id")["club_id"].agg(list)
        league = {gid for gid, cs in sides.items()
                  if len(cs) == 2 and comp.get(cs[0]) and comp.get(cs[0]) == comp.get(cs[1])}
        games = games[games["game_id"].isin(league)].copy()
        games["season"] = season_of(games["date"])
        apps = gl[gl["game_id"].isin(league)].copy()
        apps["season"] = season_of(apps["date"])
        club_games = {k: g[["game_id", "date"]].sort_values("date").reset_index(drop=True)
                      for k, g in games.groupby(["club_id", "season"])}
        return cls(apps.reset_index(drop=True), club_games, seasons, latest.date().isoformat())

    def lookup(self, tm_id) -> Optional[Dict]:
        """{"seasons": [newest first: season, in_squad, games, longest_absence], "risk", "as_of"} or None."""
        try:
            rows = self.by_player.get(int(tm_id))
        except (TypeError, ValueError):
            return None
        if rows is None:
            return None
        seasons = []
        for season in self.seasons:
            srows = rows[rows["season"] == season]
            if srows.empty:
                continue
            clubs = srows["club_id"].unique()
            in_squad = games = longest = 0
            for club in clubs:
                cg = self.club_games.get((club, season))
                if cg is None:
                    continue
                mine = srows[srows["club_id"] == club]
                if len(clubs) > 1:        # moved mid-season: only the games while he was there
                    cg = cg[(cg["date"] >= mine["date"].min()) & (cg["date"] <= mine["date"].max())]
                present = cg["game_id"].isin(set(mine["game_id"])).to_numpy()
                in_squad += int(present.sum())
                games += len(present)
                longest = max(longest, longest_run(~present))
            if games:
                seasons.append({"season": f"{season}-{str(season + 1)[-2:]}", "in_squad": in_squad,
                                "games": games, "longest_absence": longest})
        if not seasons:
            return None
        return {"seasons": seasons, "risk": risk_from(seasons), "as_of": self.as_of}


def describe(av: Dict) -> List[str]:
    """Report lines: '2024-25: in the squad for 25 of 39 domestic games (longest absence 13 games)'."""
    return [f"{s['season']}: in the squad for {s['in_squad']} of {s['games']} domestic games"
            + (f" (longest absence {s['longest_absence']} games)" if s["longest_absence"] >= 3 else "")
            for s in av["seasons"]]


_LOADED: Dict[str, object] = {}


def get_availability() -> Optional[Availability]:
    """The process's Availability table (built on first use; None without the dataset)."""
    if "table" not in _LOADED:
        from config import settings
        _LOADED["table"] = Availability.load(settings.cache_path / "transfermarkt")
    return _LOADED["table"]
