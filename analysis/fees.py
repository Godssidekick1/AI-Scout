"""Likely transfer fee: market value isn't the asking price.

Fitted on real deals in the free Transfermarkt dataset (transfers.csv.gz): fees paid by big-five clubs since
2017 for players worth EUR 15M+. log(fee / market value) depends on three things that showed up clearly:
an English buyer (+26%), age (about -4% a year) and value (a little less per euro at the top). Being a top-2
attacker at the selling club did not (+4%, within noise), so there is no "star tax" here.

It only knows clubs that agreed to sell. A club that refuses never enters the data, so the chance below is
"if his club sells", and a GO asks for two in three rather than an even chance.
"""
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BIG_FIVE = {"GB1", "ES1", "L1", "IT1", "FR1"}
SINCE = "2017-06-01"
MIN_VALUE = 15e6
LOAN_FEE = 0.2             # under a fifth of his value: a loan fee, not a sale
MIN_DEALS = 200
GO_CHANCE = 2 / 3
Z80 = 1.2816
_LOADED: Dict = {}


@dataclass
class FeeModel:
    coef: np.ndarray       # const, English buyer, age - 25, log(value / 30M)
    sd: float
    n: int
    english_share: float   # used when the buying club isn't named

    def estimate(self, value_m: float, age: Optional[float], english_buyer: Optional[bool],
                 budget_m: Optional[float] = None) -> Optional[Dict]:
        """{"fee", "low", "high", "chance"} in EUR millions; chance = the fee lands within budget, if he is sold."""
        if not value_m or value_m <= 0:
            return None
        eng = self.english_share if english_buyer is None else float(english_buyer)
        mu = float(self.coef @ _features(eng, 25 if age is None else age, value_m * 1e6))
        out = {"fee": round(value_m * math.exp(mu), 1), "low": round(value_m * math.exp(mu - Z80 * self.sd), 1),
               "high": round(value_m * math.exp(mu + Z80 * self.sd), 1), "chance": None}
        if budget_m:
            z = (math.log(budget_m / value_m) - mu) / self.sd
            out["chance"] = round(0.5 * (1 + math.erf(z / math.sqrt(2))), 2)
        return out


def _features(english, age, value):
    return np.array([1.0, english, min(max(float(age), 18), 34) - 25, math.log(max(value, MIN_VALUE) / 30e6)])


def deals(folder: Path) -> pd.DataFrame:
    """Sales the model learns from: ratio (fee / value), english, age, value, date."""
    t = pd.read_csv(folder / "transfers.csv.gz", usecols=["player_id", "transfer_date", "to_club_id", "transfer_fee",
                                                         "market_value_in_eur"])
    t = t[(t["transfer_fee"] > 1e6) & (t["market_value_in_eur"] >= MIN_VALUE)]
    born = pd.read_csv(folder / "players.csv.gz", usecols=["player_id", "date_of_birth"]).set_index("player_id")["date_of_birth"]
    league = pd.read_csv(folder / "clubs.csv.gz", usecols=["club_id", "domestic_competition_id"]).set_index("club_id").iloc[:, 0]
    d = pd.DataFrame({"date": pd.to_datetime(t["transfer_date"], errors="coerce"), "value": t["market_value_in_eur"],
                      "ratio": t["transfer_fee"] / t["market_value_in_eur"], "to": t["to_club_id"].map(league)})
    d["age"] = (d["date"] - pd.to_datetime(t["player_id"].map(born), errors="coerce")).dt.days / 365.25
    d["english"] = (d["to"] == "GB1").astype(float)
    today = pd.Timestamp.today()                      # agreed future moves are listed with placeholder dates
    return d[(d["date"] >= SINCE) & (d["date"] <= today) & (d["ratio"] >= LOAN_FEE) & d["to"].isin(BIG_FIVE)].dropna()


def fit(d: pd.DataFrame) -> Optional[FeeModel]:
    if len(d) < MIN_DEALS:
        return None
    X = np.array([_features(e, a, v) for e, a, v in zip(d["english"], d["age"], d["value"])])
    y = np.log(d["ratio"].to_numpy(float))
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return FeeModel(coef=coef, sd=float((y - X @ coef).std(ddof=X.shape[1])), n=len(d), english_share=float(d["english"].mean()))


def get_fee_model(folder: Optional[Path] = None) -> Optional[FeeModel]:
    """The fitted model, once per process; None when the dataset isn't on disk (reports then use market value)."""
    from config import settings
    folder = Path(folder or settings.cache_path / "transfermarkt")
    if str(folder) not in _LOADED:
        try:
            _LOADED[str(folder)] = fit(deals(folder))
        except (OSError, ValueError, KeyError) as e:
            logger.info("No fee model (%s)", e)
            _LOADED[str(folder)] = None
    return _LOADED[str(folder)]
