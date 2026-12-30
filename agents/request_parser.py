"""
Step 1: Request Parser
======================
Natural-language query -> validated SearchConstraints (Gemini structured output).
Falls back to keyword rules when there is no API key or the call fails.
"""

import logging
import re
from typing import Dict

from langchain_core.messages import HumanMessage, SystemMessage

from agents.brief_rules import CLUB_ALIASES, fallback_parse
from agents.brief_rules import GREETING as SMALL_TALK
from config import settings
from core import llm
from core.context import get_context
from core.tracing import traced_node
from data_sources.understat_source import position_family
from forecast.roles import ROLES, role_from_text
from models.llm_schemas import SearchConstraints

logger = logging.getLogger(__name__)

PARSER_SYSTEM_PROMPT = """You are the lead scout at a Premier League club.
Turn the user's scouting request into search constraints.
Read it the way a scout would: the wording and tone carry the brief. "World class", "a proper
leader", "someone who's been there and done it", "a bargain", "squad depth" all change who belongs on
the list, so set level, experience and price_attitude from synonyms, slang and implication, not only
from exact words. Never invent an age limit from words like "experienced" or "young": set ages only when
the request gives a number. A big budget with "the best" or "world class" means price should not matter.
Only fill a field when the request states or clearly implies it; otherwise leave it null or empty.
"under 25" means max_age 24; "over 28" means min_age 29.
Give the budget as the user wrote it, in millions, with its currency (do not convert pounds or dollars).
Supported leagues: premier_league, la_liga, bundesliga, serie_a, ligue_1.
Pick the role profile closest to what the request describes; set target_team only if a buying club is named,
using the club's full name ("Man City" -> Manchester City, "Spurs" -> Tottenham Hotspur, "Villa" -> Aston Villa).
"The club" or "the team" in a brief that names a buying club is the buying club ("the 10 of the club" for a
Villa brief means Villa's 10); "his club" is the club he plays for now.
Never drop part of a request without a trace: what no field holds goes in cant_check, in the user's words.
The request may be in any language, or a mix (Hinglish, Spanish); fill the fields in English.
A coach named anywhere ("for Arteta", "under Xabi", "Slot's side") is the tactical_system, even without a formation."""


FOLLOW_UP = """

This request is a follow-up in the same conversation. The earlier brief is in <earlier_brief>. Unless the
request clearly starts a different search (another position, or "forget that"), keep everything the
earlier brief asked for and apply the request on top: "only left-footed ones" adds foot left, "cheaper"
or "less money" lowers the budget by about a third, "younger" lowers max_age by about three years, "more
experienced" sets experience proven, "no one from Barcelona" fills exclude_clubs, "age doesn't matter" clears
the ages. If the new request changes the position, set role again for the new position. A question about
named players ("what about Saka?") is named_players. Return the full combined brief."""


@traced_node("request_parser")
async def parse_request(state: Dict) -> Dict:
    request = state["user_request"]
    previous = state.get("previous_request") or ""
    errors = []

    if not previous and SMALL_TALK.fullmatch(request.strip()):
        constraints = SearchConstraints(position="any", request_kind="not_scouting")    # no need to ask a model
    elif settings.has_gemini():
        try:
            constraints = await llm.structured(
                SearchConstraints,
                [SystemMessage(content=PARSER_SYSTEM_PROMPT + (FOLLOW_UP if previous else "")),
                 HumanMessage(content=(f"<earlier_brief>{previous}</earlier_brief>\n" if previous else "")
                              + f"<request>{request}</request>")],
                name="request_parser",
                temperature=0.0,
            )
            constraints.read_by_rules = constraints.position_assumed = False
        except llm.LLMError as e:
            errors.append(f"request_parser: LLM failed, used keyword fallback ({e})")
            constraints = fallback_parse(request, previous)
            constraints.read_by_rules = True
            await from_the_benchmark(constraints, request)
    else:
        constraints = fallback_parse(request, previous)
        await from_the_benchmark(constraints, request)

    c = to_euros(as_written(constraints, request, previous))
    reply = no_search_reply(c)
    if reply:
        return {"constraints": c.model_dump(), "reply": reply, "messages": ["No search needed."], "errors": errors}
    if c.target_team:
        c.target_team = CLUB_ALIASES.get(c.target_team.lower().strip(), c.target_team)
    c.exclude_clubs = [CLUB_ALIASES.get(x.lower().strip(), x) for x in c.exclude_clubs]
    if c.position.strip().lower() in ("", "any", "player", "footballer", "unknown", "none"):
        c.position, c.position_assumed = "forward", c.request_kind == "search"
    if c.team_role == "any" or not c.target_team:
        c.team_role_club = "his_club"               # "the star of the buying club" needs a buying club
    if c.min_age and c.max_age and c.min_age > c.max_age:
        c.min_age, c.max_age = c.max_age, c.min_age
    if c.level in ("world_class", "top_club") and c.price_attitude == "balanced":
        c.price_attitude = "quality_first"          # "world class" with a budget: price is a cap, not a goal
    if c.experience == "prospect" and not c.max_age:
        c.max_age = 23                              # "young" in football: 23 and under
    if c.min_minutes < settings.MIN_MINUTES_FLOOR:
        # Gemini fills an unstated minimum with 0, which let 97-minute cameos top the shortlist
        c.min_minutes = settings.MIN_MINUTES_FLOOR
    if c.role is None:
        c.role = role_from_text(f"{c.position} {request}")
    if c.role and not role_fits(c.role, c.position):
        # A follow-up "a striker instead" kept the winger brief's role, so the search returned wingers
        c.role = role_from_text(c.position)
    summary = f"Parsed request: {c.position}"
    if c.tactical_system:
        summary += f" for {c.tactical_system}"
    if c.level != "any":
        summary += f", level {c.level}"
    if c.experience != "any":
        summary += f", {c.experience}"
    if c.team_role != "any":
        where = c.target_team if c.team_role_club == "buying_club" else "his club"
        summary += f", {c.team_role.replace('_', ' ')} at {where}"
    extras = [f"{c.foot}-footed" if c.foot != "any" else "", f"{c.min_height_cm} cm+" if c.min_height_cm else "",
              "/".join(c.nationalities), {"expiring": "contract running down", "gettable": "gettable"}.get(c.contract, ""),
              "durable" if c.durability == "durable" else "", "international" if c.international == "capped" else ""]
    if c.request_kind == "named_players":
        summary = "Checking " + ", ".join(c.named_players)
    extras += [f"or {c.second_position}" if c.second_position and not c.must_play_both else "",
               f"also plays {c.second_position}" if c.second_position and c.must_play_both else "",
               f"{c.min_goals}+ goals" if c.min_goals else "", f"{c.min_assists}+ assists" if c.min_assists else "",
               f"under {c.max_height_cm} cm" if c.max_height_cm else ""]
    ruled_out = c.exclude_players + c.exclude_clubs + c.exclude_nationalities
    if ruled_out:
        extras.append("ruling out " + ", ".join(ruled_out))
    if any(extras):
        summary += ", " + ", ".join(e for e in extras if e)
    if c.min_age:
        summary += f", age >= {c.min_age}"
    if c.max_age:
        summary += f", age <= {c.max_age}"
    if c.budget_max_m:
        summary += f", budget EUR {c.budget_max_m:g}M" + (f" ({c.budget_stated})" if c.budget_stated else "")

    return {"constraints": c.model_dump(), "messages": [summary], "errors": errors}


_HIS_CLUB = re.compile(r"\b(?:replace|replacing|replacement|partner|pairing|next to|alongside|lost|losing|left|leaving|injured)\b", re.I)


async def from_the_benchmark(c: SearchConstraints, request: str) -> None:
    """The keyword rules can't know who Saliba is, but the data does: "someone to partner Saliba" is a
    centre-back for Arsenal."""
    if not c.benchmark_player:
        return
    service = await get_context().forecast()
    him = service.find(c.benchmark_player) if service is not None else None
    if him is None:
        return
    c.benchmark_player = him["name"]                # "Trent" -> Trent Alexander-Arnold
    if c.position == "any" and isinstance(him.get("tm_sub_position"), str):
        c.position = him["tm_sub_position"].lower()
    if not c.target_team and _HIS_CLUB.search(request):
        c.target_team = him["team"]


GREETING = ("Tell me who you're looking for and I'll search five leagues for him: a position, and anything else that "
            "matters, like age, budget, the club he'd join or how you play. For example: \"a left-footed centre-back "
            "for Arsenal, good on the ball, under 26, up to €50M\". You can also ask about players you have in mind: "
            "\"is Cole Palmer worth €120M?\"")
NO_KEEPERS = ("I can't judge goalkeepers. The free data I use covers shots, passing and defending, but has no saves or "
              "goals prevented, so any ranking would be a guess. Ask me for any outfield position.")


def no_search_reply(c: SearchConstraints) -> str:
    """The answer when there is nothing to search for. "hello" and "whats the weather" used to run a full
    three-minute search for a player at position 'any'."""
    if c.request_kind == "not_scouting" or (c.request_kind == "named_players" and not c.named_players):
        return GREETING
    if position_family(c.position) == "goalkeeper":
        return NO_KEEPERS
    return ""


_POUND = re.compile(r"£|\b(?:pounds?|quid|gbp|sterling)\b", re.I)
_DOLLAR = re.compile(r"\$|\b(?:dollars?|usd|bucks)\b", re.I)
_AGE = re.compile(r"\bu-?\d{2}\b|\bteen|\b(?:1[5-9]|[23]\d)\b(?!\s*(?:\+|-\s*\d+)?\s*(?:m\b|mil|mn|k\b|goals?|assists?|%|cm|caps|euro|"
                  r"quid|pound))|(?:under|over|below|above|than|aged?|between|max)\s+(?:twent|thirt|eighteen|nineteen)", re.I)
_THOUSANDS = re.compile(r"(\d+(?:[.,]\d+)?)\s*k\b(?!\s*(?:a|per|p|/)?\s*(?:week|wk|pw|w\b))", re.I)


_UNDER = re.compile(r"\b(?:under|below|younger than)\s+(1[6-9]|[23]\d)\b(?!\s*(?:m\b|mil|mn|k\b|goals?|%|cm|euro|quid|pound))", re.I)
_MAX_HEIGHT = re.compile(r"(?:under|below|shorter than|smaller than|less than)\s+(\d)\s*(?:ft|foot|feet|')\s*(\d{1,2})?", re.I)
_MILLIONS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:m|mil|mill|million|mn)\b", re.I)
_TALLY = re.compile(r"\d+\s*\+?\s*(?:\w+\s+){0,2}(?:goals?|assists?|a season|per season|a year|in the league)|double figures|"
                    r"(?:goals?|assists?|scor\w+|got|bags?|nets?)\s+(?:\w+\s+){0,2}\d+|"
                    r"(?:ten|twelve|fifteen|twenty|thirty)\s*(?:\w+\s+){0,2}(?:goals?|assists?|a season)", re.I)
_CENTRE_BACK = re.compile(r"cent(?:re|er)[- ]?(?:back|half)|\bcbs?\b", re.I)
_FULL_BACK = re.compile(r"(?:left|right|full|wing)[- ]?backs?\b|\b[lr]w?bs?\b", re.I)
# A style given as a position would skip the check on where he actually lines up.
_STYLE_POSITIONS = [(r"^(?:.*\b)?(?:poacher|fox in the box|target (?:man|forward)|(?:pressing|complete)[ _]forward|goalscorer)$", "striker"),
                    (r"^(?:inside|wide)[ _]forward$", "winger"), (r"^(?:ball[- _]winner|destroyer)$", "defensive midfielder"),
                    (r"^(?:regista|deep[- _](?:lying )?playmaker)$", "defensive midfielder")]
_CHECKED = re.compile(r"\bdiva|attitude|\bego\b|character|injur|\bpace\b|\bquick|rapid|\bfast\b", re.I)   # these are checked


def as_written(c: SearchConstraints, request: str, previous: str = "") -> SearchConstraints:
    """Undo what the model reads into a brief that isn't there: pounds because the club is English, millions
    for '60k', and an age limit of its own for 'young' (it said 21 one time and 23 the next)."""
    text = f"{previous} {request}"
    if c.budget_currency == "GBP" and not _POUND.search(text) or c.budget_currency == "USD" and not _DOLLAR.search(text):
        c.budget_currency = "EUR"
    if c.budget_min_m and (not c.budget_max_m or c.budget_min_m >= c.budget_max_m):
        c.budget_min_m = None
    if c.budget_max_m:
        for m in _THOUSANDS.finditer(text):
            if abs(float(m.group(1).replace(",", ".")) - c.budget_max_m) < 0.01:
                c.budget_max_m = c.budget_max_m / 1000
                break
    if c.request_kind == "named_players" and not c.budget_max_m:
        m = _MILLIONS.search(text)              # "is Palmer worth 120m?": the price is the question
        if m:
            c.budget_max_m = float(m.group(1))
            c.budget_currency = "GBP" if _POUND.search(text) else "USD" if _DOLLAR.search(text) else "EUR"
    m = None if c.max_age is None else _UNDER.search(request)
    if m and int(m.group(1)) == c.max_age:
        c.max_age -= 1                          # "under 24" is 23 at most
    m = _MAX_HEIGHT.search(text)
    if m and not c.max_height_cm:
        c.max_height_cm = round((int(m.group(1)) * 12 + int(m.group(2) or 0)) * 2.54)
        c.min_height_cm = None if c.min_height_cm and c.min_height_cm >= c.max_height_cm else c.min_height_cm
    if (c.min_goals or c.min_assists) and not _TALLY.search(text):
        c.min_goals = c.min_assists = None      # "more goals please" is not "15 goals"
    c.position = next((pos for pat, pos in _STYLE_POSITIONS if re.search(pat, c.position, re.I)), c.position)
    if _CENTRE_BACK.search(text) and not _FULL_BACK.search(text) and re.search(r"(?:left|right|full)[- ]?back", c.position, re.I):
        c.position = "centre-back"              # "right sided centre back" came back as a right-back
    c.cant_check = [x for x in c.cant_check if not _CHECKED.search(x)]
    if c.experience == "prospect" and c.max_age and not _AGE.search(text):
        c.max_age = 23
    return c


def role_fits(role: str, position: str) -> bool:
    """Does the role profile belong to the position? A creative_winger is no use to a striker brief."""
    p = position.lower()
    if re.search(r"back|defender|half\b|\bcb\b", p):
        groups = {"CB"} if re.search(r"cent|\bcb\b|half", p) else {"FB"} if re.search(r"back\b", p) else {"CB", "FB"}
    elif re.search(r"striker|cent(?:re|er)[- ]forward|number 9|no\.? ?9", p):
        groups = {"ST"}
    elif re.search(r"wing|wide", p):
        groups = {"AM"}
    elif "mid" in p or "playmaker" in p or "number 10" in p:
        groups = {"CM", "AM"}
    else:
        return True
    return bool(groups & set(ROLES[role].groups))


_SYMBOL = {"GBP": "£", "USD": "$", "EUR": "€"}

# Nicknames -> the names the data uses, so "Man City" finds the club's style and strength.


def to_euros(c: SearchConstraints) -> SearchConstraints:
    """Convert a budget written in pounds or dollars to euros in code, at the fixed rates in config,
    so the result doesn't depend on how the model reads '£150M'. Keeps what the user wrote for display."""
    c.budget_stated = None
    if c.budget_max_m and c.budget_currency != "EUR":
        rate = settings.GBP_TO_EUR if c.budget_currency == "GBP" else settings.USD_TO_EUR
        c.budget_stated = f"{_SYMBOL[c.budget_currency]}{c.budget_max_m:g}M"
        c.budget_max_m = round(c.budget_max_m * rate, 1)
        c.budget_min_m = round(c.budget_min_m * rate, 1) if c.budget_min_m else None
        c.budget_currency = "EUR"
    return c
