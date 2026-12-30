"""
Calibre: how good a player is in the market's and the game's eyes, 0-100, from free data.

A scouting brief says "world class", "established", "a squad player". None of the per-90 stats
measure that: a 35-year-old regular at a relegation side and Ruben Dias can post similar
clearances. Three things a scout would look at do:

    club     the strength of the club he holds a place at (ClubElo of his latest club)
    market   his market value, lifted for age (values fall steeply after 27, so a 34-year-old
             van Dijk at EUR 15M is not a EUR 15M player)
    regular  how much he played (minutes in his latest season)

    calibre = 100 * (0.50 club + 0.35 market + 0.15 regular)

Checked against the 2025-26 data: Dias 94, van Dijk 95, Tah 96, Gabriel 96, Marquinhos 92,
Kim Min-jae 81, Ruediger 81, Bremer 78; Tarkowski 46, Mavropanos 42, Maguire 34, Kempf 32,
Bell 24. The level a brief asks for becomes a floor on this score (LEVEL_FLOOR).
"""

import math
from typing import Optional

# ClubElo as stored by the forecast model: the 5th-percentile top-5-league club is ~1320, the
# 99th ~1770. 1450 (relegation fight) scores 0, 1740 (Champions League contender) scores 1.
ELO_LOW, ELO_HIGH = 1450.0, 1740.0
VALUE_TOP_M = 80.0             # an age-adjusted EUR 80M+ scores 1 on market
FULL_SEASON_MINUTES = 2700.0

# Minimum calibre for each level a brief can ask for (SearchConstraints.level).
LEVEL_FLOOR = {"any": 0.0, "squad": 0.0, "starter": 35.0, "top_club": 58.0, "world_class": 77.0}

# "A striker for Barcelona" already says how good he must be. From 689 paid moves since 2017 where he became a
# regular at the new club: the calibre that four in five of them had on arrival rises almost straight with the
# buying club's Elo (24 at 1450 and below, 34 at 1575, 38 at 1625, 45 at 1725, 51 at 1780).
CLUB_BAR_LOW, CLUB_BAR_HIGH = (1450.0, 24.0), (1780.0, 51.0)


def club_bar(elo: Optional[float]) -> float:
    """The calibre a signing needs to be a likely regular at a club of this strength."""
    if elo is None or elo != elo:
        return 0.0
    (e0, c0), (e1, c1) = CLUB_BAR_LOW, CLUB_BAR_HIGH
    return round(c0 + (c1 - c0) * min(max((float(elo) - e0) / (e1 - e0), 0.0), 1.0), 1)


def brief_bar(service, c) -> float:
    """The buying club's bar for this brief, or 0 when it doesn't apply: no club named, a level above it asked,
    or a backup, a prospect or a bargain wanted."""
    if (service is None or not c.target_team or c.request_kind != "search" or c.level not in ("any", "starter")
            or c.experience == "prospect" or c.price_attitude == "value"):
        return 0.0
    row = service._team_row(c.target_team)
    return club_bar(row["elo"]) if row is not None else 0.0


LEVEL_LABEL = {"squad": "squad player", "starter": "regular starter", "top_club": "top-club level",
               "world_class": "world class"}


def age_adjusted_value_m(value_m: Optional[float], age: Optional[float]) -> Optional[float]:
    """Market value in EUR millions, lifted for players past 27 (35% of the value per year)."""
    if value_m is None or value_m != value_m or value_m <= 0:
        return None
    if age is None or age != age:
        return value_m
    return value_m * (1 + 0.35 * max(0.0, float(age) - 27))


def calibre(elo: Optional[float], minutes: Optional[float], value_m: Optional[float],
            age: Optional[float]) -> Optional[float]:
    """0-100, or None when neither club strength nor market value is known."""
    parts, weights = [], []
    if elo is not None and elo == elo:
        parts.append(min(max((float(elo) - ELO_LOW) / (ELO_HIGH - ELO_LOW), 0.0), 1.0))
        weights.append(0.50)
    adj = age_adjusted_value_m(value_m, age)
    if adj is not None:
        parts.append(min(max(math.log10(1 + adj) / math.log10(1 + VALUE_TOP_M), 0.0), 1.0))
        weights.append(0.35)
    if not parts:
        return None
    if minutes is not None and minutes == minutes:
        parts.append(min(max(float(minutes) / FULL_SEASON_MINUTES, 0.0), 1.0))
        weights.append(0.15)
    return round(100 * sum(p * w for p, w in zip(parts, weights)) / sum(weights), 1)


def meets_level(score: Optional[float], level: Optional[str]) -> bool:
    """Unknown calibre fails a level above 'starter': it can't be shown to be good enough."""
    floor = LEVEL_FLOOR.get(level or "any", 0.0)
    if floor == 0:
        return True
    return score is not None and score >= floor
