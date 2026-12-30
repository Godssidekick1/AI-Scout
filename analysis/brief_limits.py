"""
Hard limits a brief can state beyond age and budget
===================================================
"Anyone but Rashford", "no Brazilians", "not from the big six", "15+ league goals", "a left winger or a 10".
A dry run of 45 natural briefs showed these were read by nobody: the search ran as if they hadn't been
written. The same rules are used twice, so they can't disagree: when the finder's role search builds its
list, and when the verifier checks each name.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

_CLUB_NOISE = re.compile(r"\b(football club|fc|afc|cf|ac|sc|ssc|as|the|club|de|calcio)\b")


def plain(s: str) -> str:
    return unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower().strip()


def club_key(name: str) -> str:
    return " ".join(_CLUB_NOISE.sub(" ", re.sub(r"[^a-z0-9 ]", " ", plain(name))).split())


def same_club(a: str, b: str) -> bool:
    """'Arsenal Football Club' and 'Arsenal' are the same club; 'Manchester City' and 'Manchester United' are not."""
    ka, kb = club_key(a), club_key(b)
    return bool(ka and kb) and (ka == kb or ka.startswith(kb + " ") or kb.startswith(ka + " "))


def country(s: str) -> str:
    s = plain(s)
    return {"korea, south": "south korea", "turkiye": "turkey", "cote d'ivoire": "ivory coast",
            "usa": "united states", "united states of america": "united states"}.get(s, s)


def same_player(asked: str, name: str) -> bool:
    """'Rashford' is Marcus Rashford: every word asked appears in his name."""
    words = set(re.findall(r"[a-z0-9']+", plain(asked))) - {"prime", "young", "peak", "the"}
    return bool(words) and words <= set(re.findall(r"[a-z0-9']+", plain(name)))


# ── positions ───────────────────────────────────────────────────
# Brief position words -> Transfermarkt positions a player must start at (forecast.config.POSITIONS),
# checked against where he lined up over the last two seasons. Understat's "M" or "F M" can't tell a
# winger from a central midfielder: a "winger" brief returned Stoeger, Lo Celso and Pablo Torre.
_FINE_POSITIONS = [
    (r"wing[- ]?back", ("Left-Back", "Right-Back", "Left Midfield", "Right Midfield", "Left Winger", "Right Winger")),
    (r"full[- ]?back|left[- ]?back|right[- ]?back|\blb\b|\brb\b", ("Left-Back", "Right-Back")),
    (r"cent(?:re|er)[- ]?(?:back|half)|\bcb\b|central defender", ("Centre-Back",)),
    (r"defensive mid|holding|anchor|\bdm\b|\bcdm\b|number 6", ("Defensive Midfield", "Central Midfield")),
    (r"attacking mid|number 10|\bcam\b|\bam\b|playmaker", ("Attacking Midfield", "Second Striker",
                                                         "Left Winger", "Right Winger")),
    (r"wing|wide (?:forward|player)|\blw\b|\brw\b", ("Left Winger", "Right Winger", "Left Midfield", "Right Midfield")),
    (r"central mid|box[- ]to[- ]box|\bcm\b|number 8", ("Central Midfield", "Defensive Midfield", "Attacking Midfield")),
    (r"striker|cent(?:re|er)[- ]forward|number 9|\bst\b|\bcf\b", ("Centre-Forward", "Second Striker")),
]


TEN = ("Attacking Midfield", "Second Striker")


def side_of(position: str) -> Optional[str]:
    """'left' or 'right' when the position names a side: 'left-back', 'right winger', 'LW'. A foot is not a side."""
    p = re.sub(r"\b(left|right)[- ]?(footed|foot|footer)\b", " ", (position or "").lower())
    left = bool(re.search(r"\bleft\b|\bl(?:b|w|wb)\b", p))
    right = bool(re.search(r"\bright\b|\br(?:b|w|wb)\b", p))
    return None if left == right else "left" if left else "right"


def fine_positions(position: str) -> Optional[Tuple[str, ...]]:
    """The positions that count. 'left-back' is Left-Back only; 'full-back' is either side."""
    p = (position or "").lower()
    subs = next((subs for pat, subs in _FINE_POSITIONS if re.search(pat, p)), None)
    side = side_of(p)
    if subs and side:
        other = "Right" if side == "left" else "Left"
        subs = tuple(s for s in subs if not s.startswith(other))
    return subs


def wanted_positions(c) -> Tuple[Optional[Tuple[str, ...]], Optional[Tuple[str, ...]]]:
    """(positions that count, positions he must ALSO play). 'A left winger or a 10' widens the first;
    'who can play both' fills the second."""
    main, second = fine_positions(c.position), fine_positions(c.second_position or "")
    if not main or not second:
        return main, None
    # Alone, "attacking midfielder" lets wide creators in. Next to a named second position it means the 10:
    # "a left winger who can play as a 10" isn't met by starts on the right wing.
    main, second = (TEN if "Attacking Midfield" in p and "Second Striker" in p else p for p in (main, second))
    if c.must_play_both:
        return main, tuple(s for s in second if s not in main) or None      # checked by can_play_both
    return tuple(dict.fromkeys(main + second)), None


MIN_EACH, MIN_TOGETHER = 0.1, 0.5


def can_play_both(shares: Dict[str, float], main, also) -> bool:
    """A tenth of his recent starts at each and half across the two. Neither is the 'main' one: 'both full-back
    spots' lost Livramento (60% right, 28% left) only because the brief was read left first."""
    a, b = (sum(v for k, v in shares.items() if k in want) for want in (main, also))
    return a >= MIN_EACH and b >= MIN_EACH and a + b >= MIN_TOGETHER


# ── who is ruled out ────────────────────────────────────────────
def excluded(c, name: str, clubs: List[str], nationality: Optional[str] = None) -> str:
    """Why the brief rules him out, or ''."""
    if any(same_player(x, name) for x in c.exclude_players):
        return "ruled out by the brief"
    if c.benchmark_player and same_player(c.benchmark_player, name):
        return "the player to replace or resemble, not a candidate"
    for club in clubs:
        if any(same_club(club, x) for x in c.exclude_clubs):
            return f"plays for {club}, a club the brief rules out"
    if nationality and country(nationality) in {country(n) for n in c.exclude_nationalities}:
        return f"{nationality}: ruled out by the brief"
    return ""


def output_short(c, goals: float, assists: float, season_share: float = 1.0) -> str:
    """Why his last league season misses the goals or assists asked for, or ''. A part-season copy is
    read at its full-season rate."""
    share = season_share if season_share and season_share > 0 else 1.0
    for got, need, what in ((goals, c.min_goals, "goals"), (assists, c.min_assists, "assists")):
        if need and (got or 0) / share < need - 0.5:
            rate = f" (on course for {(got or 0) / share:.0f})" if share < 0.995 else ""
            return f"{int(got or 0)} league {what} last season{rate}, under {need}"
    return ""


def below_bracket(c, value_m: Optional[float]) -> bool:
    """'40 to 60 million' names a class of player, not only a ceiling: a EUR 12M squad player topped that brief.
    A fee is typically within a third of market value either way (analysis.fees), so that much slack is left."""
    return bool(c.budget_min_m and value_m and value_m < c.budget_min_m * 2 / 3)


def has_limits(c) -> bool:
    return bool(c.exclude_players or c.exclude_clubs or c.exclude_nationalities or c.min_goals or c.min_assists
                or c.nationalities or c.min_height_cm or c.max_height_cm or c.foot != "any"
                or c.budget_min_m or c.beat_benchmark or c.contract == "expiring" or c.international == "capped" or c.benchmark_player)


def brief_notes(c: Dict) -> List[str]:
    """What the reader should know about how the brief was handled: said plainly, not left out."""
    notes = []
    if c.get("read_by_rules"):
        notes.append("The AI that reads briefs is out of free quota or busy right now, so this one was read with simple "
                     "keyword rules, which miss things. Check the brief line in the log above, or try again later.")
    if c.get("cant_check"):
        notes.append("No data to check this part of your brief: " + ", ".join(c["cant_check"]) + ".")
    if c.get("position_assumed"):
        notes.append("You didn't name a position, so I looked at attackers. Name one to change that.")
    return notes
