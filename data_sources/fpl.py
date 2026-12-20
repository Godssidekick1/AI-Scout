"""
Fantasy Premier League: who is injured right now (Premier League only)
=====================================================================
The official FPL game's public API (no key) lists every Premier League player with a status and
the club's latest news: "a" available, "d" doubtful, "i" injured, "s" suspended, "u" unavailable,
"n" not eligible, plus text such as "Thigh injury - Expected back 27 Dec". One request covers the
whole league; it is cached for six hours.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from data_sources.base_source import http_request
from data_sources.data_cache import DataCache

logger = logging.getLogger(__name__)

URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
STATUS_TEXT = {"i": "injured", "d": "doubtful", "s": "suspended", "u": "unavailable", "n": "not eligible"}


def players_from(data: Dict) -> List[Dict]:
    """Compact rows from the API's payload, one per player, with a name the matcher can use."""
    teams = {t["id"]: t["name"] for t in data.get("teams", [])}
    rows = []
    for e in data.get("elements", []):
        full = f"{e.get('first_name', '')} {e.get('second_name', '')}".strip()
        rows.append({"name": full, "web_name": e.get("web_name", ""), "team": teams.get(e.get("team"), ""),
                     "status": e.get("status", "a"), "news": e.get("news", ""),
                     "news_added": (e.get("news_added") or "")[:10],
                     "chance": e.get("chance_of_playing_next_round")})
    return rows


class FPLSource:
    def __init__(self, cache: DataCache):
        self.cache = cache

    async def players(self) -> List[Dict]:
        cached = self.cache.get("fpl:players")
        if cached:
            return cached["rows"]
        resp = await http_request("GET", URL, headers={"User-Agent": "Mozilla/5.0"})
        if resp is None:
            stale = self.cache.get("fpl:players", stale_ok=True)
            return stale["rows"] if stale else []
        rows = players_from(resp.json())
        self.cache.set("fpl:players", {"rows": rows})
        return rows

    async def status(self, name: str, team: Optional[str] = None) -> Optional[Dict]:
        """The player's FPL row (status, news) if he is in the Premier League, else None."""
        from data_sources.understat_source import best_match
        rows = await self.players()
        if not rows:
            return None
        hit = best_match(name, rows, team)
        if hit is None:          # "Gabriel" is "Gabriel dos Santos Magalhaes" in FPL, "Gabriel" as web name
            alias = [{**r, "name": r["web_name"]} for r in rows if r["web_name"]]
            hit = best_match(name, alias, team, min_score=95)
            if hit and team and not any(w in hit["team"].lower() for w in team.lower().split()):
                hit = None       # a one-word web name must also be at his club
        return hit


def describe(row: Dict) -> Optional[str]:
    """'Now: injured. Thigh injury - Expected back 27 Dec (Fantasy Premier League, 21 Oct)', or None."""
    if not row or row.get("status", "a") == "a":
        return None
    news = row.get("news") or ""
    when = f", {row['news_added']}" if row.get("news_added") else ""
    return f"Now: {STATUS_TEXT.get(row['status'], row['status'])}. {news} (Fantasy Premier League{when})".replace(". (", " (")
