"""
Transfermarkt open dataset as a live-lookup fallback
====================================================
transfermarkt.com answers the live scraper with HTTP 403 (checked 20 Dec 2026). The CC0
dataset the forecast model is built from (dcaribou/transfermarkt-datasets, already on disk
under .cache/transfermarkt/) has the same profile fields: birth date, current club, market
value, contract end and agent. It has no injury history.

`DatasetProfiles.lookup(name)` returns the same shape as TransfermarktSource.get_player_stats,
without `injury_history`, plus `source="transfermarkt_dataset"` and `as_of` (the file date).
Only players whose current club is in one of the big five leagues are searched.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional

from thefuzz import fuzz

from config import settings

logger = logging.getLogger(__name__)

BIG_FIVE = {"GB1", "ES1", "L1", "IT1", "FR1"}
COLUMNS = ["name", "date_of_birth", "current_club_name", "current_club_domestic_competition_id",
           "market_value_in_eur", "contract_expiration_date", "agent_name", "sub_position", "last_season",
           "foot", "height_in_cm", "country_of_citizenship", "international_caps"]


def _plain(s: str) -> str:
    import unicodedata
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()


def known(v):
    """The value, or None for a missing one (NaN, empty, 0 height)."""
    if v is None or v != v or v == "" or v == 0:
        return None
    return v


def dataset_path() -> Path:
    return settings.cache_path / "transfermarkt" / "players.csv.gz"


def age_on(dob: str, today: Optional[date] = None) -> Optional[int]:
    """Whole years old on `today`."""
    try:
        born = datetime.strptime(str(dob)[:10], "%Y-%m-%d").date()
    except ValueError:
        return None
    today = today or date.today()
    return today.year - born.year - ((today.month, today.day) < (born.month, born.day))


class DatasetProfiles:
    def __init__(self, rows: List[Dict], as_of: str = "", others: Optional[List[Dict]] = None):
        self.rows = rows                  # registered at a big-five club: searched first
        self.others = others or []        # active elsewhere (loanees such as Cancelo, owned by Al-Hilal)
        self.as_of = as_of

    @classmethod
    def load(cls, path: Optional[Path] = None) -> Optional["DatasetProfiles"]:
        """None when the dataset isn't on disk (run `python -m forecast.build` once to fetch it)."""
        path = path or dataset_path()
        if not path.exists():
            return None
        import pandas as pd
        df = pd.read_csv(path, usecols=lambda col: col in COLUMNS, low_memory=False)   # older files lack some
        big = df["current_club_domestic_competition_id"].isin(BIG_FIVE)
        newest = pd.to_numeric(df.loc[big, "last_season"], errors="coerce").max()
        df = df[pd.to_numeric(df["last_season"], errors="coerce") >= newest - 1]     # still active
        big = df["current_club_domestic_competition_id"].isin(BIG_FIVE)
        as_of = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")
        return cls(df[big].to_dict("records"), as_of, others=df[~big].to_dict("records"))

    def lookup(self, name: str, team: Optional[str] = None, min_score: int = 85,
               today: Optional[date] = None) -> Optional[Dict]:
        best, best_score = None, 0
        short, short_score = None, 0       # a shorter form of the name at the same club
        surname_hits = []                  # same surname at the same club ("Mathis Cherki" is "Rayan Cherki")
        teams = [t.strip().lower() for t in (team or "").split(",") if t.strip()]
        last = _plain(name).split()[-1] if _plain(name).split() else ""
        for r in self.rows:
            n = str(r["name"]).lower()
            score = fuzz.token_sort_ratio(name.lower(), n)
            at_club = any(fuzz.partial_ratio(t, str(r["current_club_name"]).lower()) >= 80 for t in teams)
            if at_club:
                score += 5
                subset = fuzz.token_set_ratio(name.lower(), n)
                if subset >= 95 and subset > short_score:
                    short, short_score = r, subset
                if len(last) >= 4 and _plain(n).split()[-1:] == [last]:
                    surname_hits.append(r)
            if score > best_score:
                best, best_score = r, score
        if best is None or best_score < min_score:
            # "Pape Sarr" is "Pape Matar Sarr", "Beraldo" is "Lucas Beraldo": accept a name that is
            # contained in the other only when the club matches too.
            best = short
        if best is None and len(surname_hits) == 1:
            best = surname_hits[0]         # unique surname at his club: a different first name in each source
        if best is None and self.others:
            # A player on loan in the big five can be registered elsewhere (Cancelo: Al-Hilal, playing
            # for Barcelona). Accept those only on a near-exact name, to avoid namesakes.
            for r in self.others:
                score = fuzz.token_sort_ratio(name.lower(), str(r["name"]).lower())
                if score >= 95 and score > best_score:
                    best, best_score = r, score
                    if score == 100:
                        break
            if best is not None and best_score < 95:
                best = None
        if best is None:
            return None
        value = best.get("market_value_in_eur")
        contract = best.get("contract_expiration_date")
        agent = best.get("agent_name")
        return {
            "name": best["name"],
            "age": age_on(best.get("date_of_birth"), today),
            "current_club": best.get("current_club_name") or "",
            "position": best.get("sub_position") or "",
            "market_value_eur": round(float(value) / 1e6, 1) if value == value and value else 0.0,
            "contract_end_date": str(contract)[:10] if contract == contract and contract else "",
            "agent": agent if agent == agent and agent else "",
            "foot": known(best.get("foot")),
            "height_cm": int(best["height_in_cm"]) if known(best.get("height_in_cm")) else None,
            "nationality": known(best.get("country_of_citizenship")),
            "international_caps": int(caps) if (caps := best.get("international_caps")) == caps and caps is not None else None,
            "source": "transfermarkt_dataset",
            "as_of": self.as_of,
        }
