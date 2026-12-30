"""
Step 5: Report Writer
=====================
Joins candidates with their character and financial results by player_id,
scores them deterministically, and asks Gemini for all executive summaries in
ONE batched structured call (instead of one call per player).
"""

import json
import math
import logging
from typing import Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from analysis.player_comparison import PlayerComparisonEngine, cosine_similarity
from analysis.club_style import club_style
from analysis.fees import GO_CHANCE
from analysis.form import form_of
from analysis.tactical_fit import statistical_rating, system_key, tactical_fit, weighted_score
from config import settings
from core import llm
from core.context import get_context
from core.tracing import traced_node
from agents.player_finder import tool_json
from data_sources.understat_source import position_family
from models.llm_schemas import ExecutiveSummaries, SearchConstraints
from models.scouting_report import CharacterReport, FinancialAssessment, ScoutingReport

logger = logging.getLogger(__name__)

# How much each part counts, by how much price matters to the brief (price_attitude). The budget is
# always a hard cap (the verifier); "financial" is how cheap he is inside it, so a brief for a world-class
# player with GBP 150M must not rank a EUR 0.6M 35-year-old first because he is cheap. "level" is the
# calibre score (club strength, age-adjusted value, minutes).
WEIGHT_SETS = {
    "value":         {"tactical": 0.25, "statistical": 0.17, "form": 0.08, "level": 0.05, "character": 0.15, "financial": 0.20, "fitness": 0.10},
    "balanced":      {"tactical": 0.25, "statistical": 0.17, "form": 0.08, "level": 0.15, "character": 0.15, "financial": 0.10, "fitness": 0.10},
    "quality_first": {"tactical": 0.25, "statistical": 0.17, "form": 0.08, "level": 0.30, "character": 0.10, "financial": 0.00, "fitness": 0.10},
}
WEIGHTS = WEIGHT_SETS["balanced"]
NO_FORM = {"defender", "goalkeeper"}
EMPTY_FORM = {"score": None, "change": None, "lines": [], "notes": []}

# Defenders' tactical fit comes from their role scores, blended by what the system asks of them:
# possession and back-three build-up sides want ball-players, direct sides want stoppers.
DEFENDER_ROLES = {"CB": ("ball_playing_cb", "stopper_cb"), "FB": ("attacking_fullback", "defensive_fullback")}
BUILD_UP_SHARE = {"guardiola": 0.65, "arteta": 0.65, "slot": 0.6, "alonso": 0.65, "conte": 0.45, "general": 0.5}


def percentile(z: float) -> float:
    """A role score (standard deviations from an average player in the role) as 0-100: the share of
    players in the role he beats. 0 -> 50, +0.5 -> 69, +1 -> 84, +1.5 -> 93. The old 50 + 15z put a
    +1 SD striker at 65 and kept every star in the 50s, so almost nobody reached a GO."""
    return round(50 * (1 + math.erf(z / math.sqrt(2))), 1)


def defender_fit(cand: Dict, tactical_system, share: Optional[float] = None) -> "tuple | None":
    """(fit 0-100, coverage) for a centre-back or full-back from his role scores, or None.
    share: the ball-playing share from the buying club's own style, when no system is named."""
    from analysis.tactical_fit import system_key
    fit = cand.get("role_fit") or {}
    for on_ball, off_ball in DEFENDER_ROLES.values():
        if on_ball in fit and off_ball in fit:
            if share is None:
                share = BUILD_UP_SHARE.get(system_key(tactical_system), 0.5)
            blend = share * fit[on_ball] + (1 - share) * fit[off_ball]
            return percentile(blend), 1.0
    return None

SUMMARY_SYSTEM_PROMPT = """You are a Premier League chief scout.
For each player in the JSON, write a 3-4 sentence executive summary: tactical fit for the
stated system, the #1 strength, the #1 risk, and a clear recommendation consistent with
the verdict. Use only the facts provided; do not add stats, injuries or history.
When projection_next_season is present, it is the forecast model's per-90 output next season at the
target club (pred_ with an 80% range lo_ to hi_). Mention the most relevant projection and its range.
form_last_three_seasons is his output by season; when output_change_vs_two_seasons_before is below -0.2
or above 0.2, say so in plain words (falling or rising output), and mention a finishing streak far from
his xG when a risk names one.
Return one summary per player_id."""

KEY_STATS = ["minutes_played", "goals", "assists", "npxG_p90", "xA_p90", "key_passes_p90",
             "xGChain_p90", "xGBuildup_p90"]


@traced_node("report_writer")
async def write_reports(state: Dict) -> Dict:
    c = SearchConstraints.model_validate(state["constraints"])
    candidates = state.get("candidates", [])
    chars = state.get("character_reports", {})
    fins = state.get("financial_assessments", {})
    family = position_family(c.position)
    errors: List[str] = []
    style = await target_style(c)

    engine = PlayerComparisonEngine()
    for cand in candidates:
        engine.add_player(cand["player_id"], cand["name"], cand)

    benchmark = await get_context().find_player(c.benchmark_player) if c.benchmark_player else None

    gaps = value_gaps(candidates, fins)
    service = await get_context().forecast()

    reports: List[ScoutingReport] = []
    for cand in candidates:
        pid = cand["player_id"]
        char = CharacterReport.model_validate(chars.get(pid) or {"player_id": pid, "player_name": cand["name"]})
        fin = FinancialAssessment.model_validate(fins.get(pid) or {"player_id": pid, "player_name": cand["name"]})

        fit, coverage = (defender_fit(cand, c.tactical_system, style and style["build_up_share"])
                         or (weighted_score(cand, style["weights"]) if style else tactical_fit(cand, c.tactical_system)))
        stat = statistical_rating(cand, family)
        role_score = cand.get("role_score")
        if role_score is None and cand.get("role_fit"):
            role_score = max(cand["role_fit"].values())
        if role_score is not None:
            # The forecast model's role score replaces the raw-stat rating, read as a percentile.
            stat = percentile(role_score)
        level = cand.get("calibre")
        form = form_of(service, cand["name"], cand.get("team", "")) if service is not None else EMPTY_FORM
        w = dict(WEIGHT_SETS.get(c.price_attitude, WEIGHTS))
        if level is None:                       # no level known: its weight goes to output
            w["statistical"] += w.pop("level")
        if form["score"] is None or family in NO_FORM:
            # A trend in xG + xA says little about a defender, and nothing without two seasons to compare.
            w["statistical"] += w.pop("form")
        overall = round(
            fit * w["tactical"]
            + stat * w["statistical"]
            + (level or 0) * w.get("level", 0)
            + (form["score"] or 0) * w.get("form", 0)
            + char.attitude_score * 10 * w["character"]
            + fin.value_for_money_score * w["financial"]
            + fitness(char.injury_risk_score, cand.get("age"), 27 if c.price_attitude == "value" else 32)
            * w["fitness"], 1)

        reports.append(ScoutingReport(
            player_id=pid,
            player_name=cand["name"],
            position=c.position,
            understat_position=cand.get("understat_position", ""),
            age=cand.get("age"),
            team=cand.get("team", ""),
            league=cand.get("league", ""),
            season=cand.get("season", ""),
            tactical_fit_score=fit,
            tactical_fit_coverage=coverage,
            statistical_rating=stat,
            character_score=round(char.attitude_score, 1),
            financial_viability=fin.value_for_money_score,
            injury_risk=char.injury_risk_score,
            overall_score=overall,
            verdict=verdict(overall, char.injury_risk_score, fin.transfer_feasibility, fin.fee_chance,
                            cand.get("regular", True) or c.level == "squad" or c.experience == "prospect"),
            strengths=strengths(cand),
            weaknesses=weaknesses(cand, family),
            risk_factors=not_regular(cand) + list(cand.get("notes") or []) + form["notes"] + risks(char, fin, cand.get("age")),
            similar_players=[p["name"] for p in engine.find_similar(cand, n=3, exclude_id=pid)],
            benchmark_comparison={benchmark["name"]: cosine_similarity(cand, benchmark)} if benchmark else {},
            key_stats={k: cand.get(k, 0) for k in KEY_STATS},
            projection=cand.get("projection") or {},
            role_score=cand.get("role_score"),
            value_gap=gaps.get(pid),
            character_report=char,
            financial_assessment=fin,
            why_recommended=cand.get("why_recommended", ""),
            positions=cand.get("positions") or {},
            calibre=level,
            form_score=form["score"] if "form" in w else None,
            form_change=form["change"],
            season_share=cand.get("season_share") or 1.0,
            form_trend=form["lines"],
            role_fit=cand.get("role_fit") or {},
            score_weights={**w, "decline_from": 27 if c.price_attitude == "value" else 32},
            data_sources=sorted(set(cand.get("sources", []) + char.sources)),
        ))

    reports.sort(key=lambda r: r.overall_score, reverse=True)
    if c.max_results and c.request_kind == "search":        # "give me 5": the five best
        reports = reports[:max(1, c.max_results)]

    summaries: Dict[str, str] = {}
    if reports and settings.has_gemini():
        try:
            summaries = await summarise(reports, c, style)
        except llm.LLMError as e:
            errors.append(f"report_writer: summaries failed, used templates ({e})")
    for r in reports:
        r.executive_summary = summaries.get(r.player_id) or template_summary(r)

    top = reports[0] if reports else None
    msg = (f"Wrote {len(reports)} reports. Top: {top.player_name} ({top.overall_score}/100, {top.verdict})"
           if top else "No verified candidates to report on.")
    out = {"scouting_reports": [r.model_dump() for r in reports], "messages": [msg], "errors": errors}
    if style:
        out["club_style"] = style
    return out


async def target_style(c: SearchConstraints) -> Optional[Dict]:
    """The buying club's style from its own data (analysis.club_style), used for tactical fit when the brief
    names a club but no coach or system. A named system wins: the brief says how they will play."""
    if not c.target_team or system_key(c.tactical_system) != "general":
        return None
    service = await get_context().forecast()
    return club_style(service, c.target_team) if service is not None else None


def value_gaps(candidates: List[Dict], fins: Dict) -> Dict[str, float]:
    """For candidates with a model role score and a market value: how cheap each looks for
    his projected output, relative to the others (see forecast.roles.value_gap)."""
    import numpy as np
    from forecast.roles import value_gap
    ids, scores, values = [], [], []
    for cand in candidates:
        fin = fins.get(cand["player_id"]) or {}
        value = fin.get("current_market_value_eur") or cand.get("market_value_eur_m")
        if cand.get("role_score") is not None and value:
            ids.append(cand["player_id"]); scores.append(cand["role_score"]); values.append(float(value))
    if len(ids) < 3:
        return {}
    gaps = value_gap(np.array(scores, float), np.array(values, float))
    return {i: round(float(g), 2) for i, g in zip(ids, gaps) if g == g}


def fitness(injury_risk: float, age, decline_from: int = 32) -> float:
    """0-100: injury record, less 8 a year past `decline_from`: 32 for decline and a short career at the
    club, 27 for a value brief, where a player past 27 has little resale value left."""
    base = (10 - injury_risk) * 10
    if age:
        base -= 8 * max(0, int(age) - decline_from)
    return max(base, 0.0)


def not_regular(cand: Dict) -> List[str]:
    return [] if cand.get("regular", True) else ["Not a regular in either of the last two seasons: his per-90 numbers come "
                                                 "from part-time minutes"]


def verdict(overall: float, injury_risk: float, feasibility: str, fee_chance: Optional[float] = None,
            regular: bool = True) -> str:
    """GO needs all of: 70+, a sound injury record, a fee likely to fit, and minutes behind the numbers (David Brooks
    was a GO on 1,191 minutes and 937 the year before). Backups and prospects are let off the last one."""
    if feasibility == "Over budget":
        return "NO-GO"
    affordable = fee_chance is None or fee_chance >= GO_CHANCE      # his likely fee, not his market value
    if overall >= 70 and injury_risk < 5 and affordable and regular:
        return "GO"
    if overall >= 50:
        return "CAUTION"
    return "NO-GO"


def strengths(s: Dict) -> List[str]:
    out = []
    if s.get("npxG_p90", 0) >= 0.4:
        out.append(f"High-quality chances: {s['npxG_p90']:.2f} npxG/90")
    if s.get("goals_p90", 0) > s.get("xG_p90", 0) * 1.15 and s.get("goals", 0) >= 5:
        out.append("Finishing above expectation (goals > xG)")
    if s.get("xA_p90", 0) >= 0.25:
        out.append(f"Chance creator: {s['xA_p90']:.2f} xA/90")
    if s.get("key_passes_p90", 0) >= 2.0:
        out.append(f"{s['key_passes_p90']:.1f} key passes/90")
    if s.get("xGChain_p90", 0) >= 0.6:
        out.append("Heavily involved in attacking moves (xGChain)")
    if s.get("xGBuildup_p90", 0) >= 0.35:
        out.append("Strong contributor to build-up play")
    if (s.get("ea_pace") or 0) >= 88:
        out.append(f"Elite pace (EA FC {s['ea_pace']})")
    return out[:5] or ["Balanced statistical profile"]


def weaknesses(s: Dict, family: str) -> List[str]:
    out = []
    if s.get("xG_p90", 0) >= 0.2 and s.get("goals_p90", 0) < s.get("xG_p90", 0) * 0.75:
        out.append("Finishing below expectation (goals < xG)")
    if family == "forward" and s.get("npxG_p90", 0) < 0.15 and s.get("xA_p90", 0) < 0.15:
        out.append("Low end product for a forward")
    if s.get("minutes_played", 0) < 900:
        out.append(f"Small sample: {s.get('minutes_played', 0)} minutes")
    if s.get("league_coefficient", 1.0) < 0.85:
        out.append("League adjustment applied: output discounted for PL equivalence")
    return out[:4] or ["No major statistical weaknesses"]


def risks(char: CharacterReport, fin: FinancialAssessment, age=None) -> List[str]:
    out = [line.removeprefix("Now: ") for line in char.injury_history if line.startswith("Now: ")]
    if age and age >= 33:
        out.append(f"Age {int(age)}: a one- or two-season signing with little resale value")
    elif age and age >= 31:
        out.append(f"Age {int(age)}: resale value falls fast from here")
    if char.attitude_score < 6:
        out.append("Character concerns in news coverage")
    if char.discipline_issues:
        out.append(f"Discipline: {len(char.discipline_issues)} issue(s)")
    if char.injury_risk_score > 6:
        out.append("High injury risk from recent history")
    elif char.injury_risk_score > 4:
        out.append("Moderate injury concerns")
    if fin.years_remaining is not None and fin.years_remaining < 1.5:
        out.append("Contract near expiry")
    if fin.current_market_value_eur > 70:
        out.append("Premium fee (EUR 70M+)")
    if fin.market_value_is_estimate:
        out.append("Market value is a model estimate, not Transfermarkt")
    if fin.transfer_feasibility == "Over budget":
        out.append("Exceeds budget")
    elif fin.fee_chance is not None and fin.fee_chance < GO_CHANCE:
        out.insert(0, f"The fee may not fit: similar deals suggest about EUR {fin.likely_fee_m:.0f}M (80% range "
                      f"{fin.fee_low_m:.0f}-{fin.fee_high_m:.0f}M), a {fin.fee_chance:.0%} chance of landing within "
                      "budget, and only if his club sells")
    return out or ["No major risk factors identified"]


async def summarise(reports: List[ScoutingReport], c: SearchConstraints, style: Optional[Dict] = None) -> Dict[str, str]:
    facts = [{
        "player_id": r.player_id, "name": r.player_name, "age": r.age, "team": r.team, "league": r.league,
        "verdict": r.verdict, "overall": r.overall_score, "tactical_fit": r.tactical_fit_score,
        "key_stats": r.key_stats, "strengths": r.strengths, "weaknesses": r.weaknesses, "risks": r.risk_factors,
        "market_value_m": r.financial_assessment.current_market_value_eur if r.financial_assessment else None,
        "projection_next_season": r.projection or None, "role_score": r.role_score,
        "likely_fee_m": r.financial_assessment.likely_fee_m if r.financial_assessment else None,
        "chance_fee_within_budget_if_sold": r.financial_assessment.fee_chance if r.financial_assessment else None,
        "form_last_three_seasons": r.form_trend or None,
        "output_change_vs_two_seasons_before": r.form_change,
    } for r in reports]
    out = await llm.structured(
        ExecutiveSummaries,
        [SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
         HumanMessage(content=tool_json({"system": c.tactical_system or (f"{style['team']}'s style, from its data: {style['label']}"
                                                    if style else "general"), "position": c.position,
                                         "players": facts}))],
        name="report_writer.summaries",
        temperature=0.3,
    )
    return {s.player_id: s.summary for s in out.summaries}


def template_summary(r: ScoutingReport) -> str:
    return (f"{r.player_name} ({r.team}) scores {r.overall_score}/100 with a tactical fit of "
            f"{r.tactical_fit_score}/100. Main strength: {r.strengths[0]}. "
            f"Main risk: {r.risk_factors[0]}. Verdict: {r.verdict}.")
