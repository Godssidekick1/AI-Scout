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

from config import settings
from core import llm
from core.tracing import traced_node
from forecast.roles import role_from_text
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
Pick the role profile closest to what the request describes; set target_team only if a buying club is named."""


@traced_node("request_parser")
async def parse_request(state: Dict) -> Dict:
    request = state["user_request"]
    errors = []

    if settings.has_gemini():
        try:
            constraints = await llm.structured(
                SearchConstraints,
                [SystemMessage(content=PARSER_SYSTEM_PROMPT),
                 HumanMessage(content=f"<request>{request}</request>")],
                name="request_parser",
                temperature=0.0,
            )
        except llm.LLMError as e:
            errors.append(f"request_parser: LLM failed, used keyword fallback ({e})")
            constraints = fallback_parse(request)
    else:
        constraints = fallback_parse(request)

    c = to_euros(constraints)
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
    summary = f"Parsed request: {c.position}"
    if c.tactical_system:
        summary += f" for {c.tactical_system}"
    if c.level != "any":
        summary += f", level {c.level}"
    if c.experience != "any":
        summary += f", {c.experience}"
    if c.min_age:
        summary += f", age >= {c.min_age}"
    if c.max_age:
        summary += f", age <= {c.max_age}"
    if c.budget_max_m:
        summary += f", budget EUR {c.budget_max_m:g}M" + (f" ({c.budget_stated})" if c.budget_stated else "")

    return {"constraints": c.model_dump(), "messages": [summary], "errors": errors}


_SYMBOL = {"GBP": "£", "USD": "$", "EUR": "€"}


def to_euros(c: SearchConstraints) -> SearchConstraints:
    """Convert a budget written in pounds or dollars to euros in code, at the fixed rates in config,
    so the result doesn't depend on how the model reads '£150M'. Keeps what the user wrote for display."""
    c.budget_stated = None
    if c.budget_max_m and c.budget_currency != "EUR":
        rate = settings.GBP_TO_EUR if c.budget_currency == "GBP" else settings.USD_TO_EUR
        c.budget_stated = f"{_SYMBOL[c.budget_currency]}{c.budget_max_m:g}M"
        c.budget_max_m = round(c.budget_max_m * rate, 1)
        c.budget_currency = "EUR"
    return c


_POSITIONS = [  # longest phrases first so "inverted winger" beats "winger"
    ("inverted winger", "inverted winger"), ("box-to-box", "box-to-box midfielder"),
    ("attacking mid", "attacking midfielder"), ("defensive mid", "defensive midfielder"),
    ("centre-back", "centre-back"), ("center-back", "centre-back"), ("right-back", "right-back"),
    ("left-back", "left-back"), ("full-back", "full-back"), ("wing-back", "wing-back"),
    ("goalkeeper", "goalkeeper"), ("keeper", "goalkeeper"), ("striker", "striker"),
    ("number 9", "striker"), ("no.9", "striker"), ("no.10", "attacking midfielder"),
    ("winger", "winger"), ("forward", "striker"), ("midfielder", "midfielder"),
    ("cdm", "defensive midfielder"), ("defender", "centre-back"),
]

_LEAGUES = {
    "premier league": "premier_league", "epl": "premier_league", "la liga": "la_liga",
    "bundesliga": "bundesliga", "serie a": "serie_a", "ligue 1": "ligue_1",
}


def fallback_parse(request: str) -> SearchConstraints:
    """Keyword rules used when Gemini is unavailable."""
    req = request.lower()

    position = next((pos for kw, pos in _POSITIONS if re.search(rf"(?<![a-z]){re.escape(kw)}", req)), "winger")

    budget = None
    m = re.search(r"(?:budget|max|up to|under|€|£|\$|eur)\s*[€£$]?\s*(\d+(?:\.\d+)?)\s*(m|million|mn)\b", req) \
        or re.search(r"\b(\d+(?:\.\d+)?)\s*(m|million|mn)\b", req)
    currency = "EUR"
    if m:
        budget = float(m.group(1))
        if "£" in req or "pound" in req or "gbp" in req:
            currency = "GBP"
        elif "$" in req or "dollar" in req or "usd" in req:
            currency = "USD"

    max_age = None
    m = re.search(r"under\s+(\d{2})", req)
    if m:
        max_age = int(m.group(1)) - 1
    else:
        m = re.search(r"(?:max(?:imum)? age|aged? up to|at most)\s+(\d{2})", req)
        if m:
            max_age = int(m.group(1))

    min_age = None
    m = re.search(r"(?:over|older than|above)\s+(\d{2})(?!\s*(?:m|million|mn)\b)", req)
    if m:
        min_age = int(m.group(1)) + 1
    else:
        m = re.search(r"(?:at least|aged? at least|minimum age)\s+(\d{2})|(\d{2})\s*(?:\+|or older|and over)", req)
        if m:
            min_age = int(m.group(1) or m.group(2))

    level = "any"
    if re.search(r"world[- ]class|elite|best in the world|marquee|superstar|galactico|statement signing", req):
        level = "world_class"
    elif re.search(r"established|top[- ]level|champions league|top[- ]four|big[- ]club|ready[- ]made|proven", req):
        level = "top_club"
    elif re.search(r"\bregular\b|first[- ]team|starter|reliable|dependable", req):
        level = "starter"
    elif re.search(r"backup|back-up|rotation|depth|squad (?:player|filler)|cover\b|stopgap", req):
        level = "squad"
    experience = "any"
    if re.search(r"experienc|seasoned|veteran|battle[- ]tested|proven|been there|established", req):
        experience = "proven"
    elif re.search(r"wonderkid|prospect|high ceiling|one for the future|youngster", req):
        experience = "prospect"
    price = "balanced"
    if re.search(r"bargain|cheap|undervalued|hidden gem|moneyball|shoestring|value for money", req):
        price = "value"
    elif re.search(r"money no object|whatever it takes|best available", req) or level in ("world_class", "top_club"):
        price = "quality_first"

    system = None
    if "slot" in req or "4-3-3" in req:
        system = "Arne Slot 4-3-3"
    elif "guardiola" in req or "possession" in req:
        system = "Guardiola possession"
    elif "arteta" in req:
        system = "Arteta positional play"
    elif "conte" in req or "3-5-2" in req:
        system = "Conte 3-5-2"

    leagues = [key for name, key in _LEAGUES.items() if name in req]

    return SearchConstraints(position=position, tactical_system=system, budget_max_m=budget, budget_currency=currency,
                             min_age=min_age, max_age=max_age, target_leagues=sorted(set(leagues)),
                             level=level, experience=experience, price_attitude=price)
