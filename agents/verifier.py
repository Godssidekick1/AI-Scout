"""
Step 3: Verifier (the critic)
=============================
Deterministic checks on every name the finder proposed. A player only becomes a
candidate if they resolve to a real Understat record and pass the constraints:

    exists in top-5 league data -> enough minutes -> right role -> right league
    -> age within min/max (Transfermarkt age, else the agent's claim; unknown fails an age limit)
    -> not already at the target club -> value <= budget
    -> level (calibre) at or above the brief's floor -> starts at the asked position in 30%+ of recent starts
    -> "proven" briefs: 1500+ minutes last season

Everything rejected is recorded with a reason. If fewer than MIN_VERIFIED_CANDIDATES
survive, the graph routes back to the finder (with the rejections as feedback), up
to FINDER_MAX_ATTEMPTS times. This is the self-correcting loop of the pipeline.
"""

import asyncio
import logging
import math
from typing import Dict, List, Optional, Tuple

from analysis.standing import (REGULAR, ROLE_RANK, counting_seasons, established, meets_team_role, played, recent,
                               short_season_note, target_board, target_rank, target_reason, team_role_reason)
from analysis.brief_limits import (below_bracket, can_play_both, country, excluded, fine_positions, output_short, same_club,  # noqa: F401
                                   wanted_positions)
from data_sources.availability import risk_from
from analysis.calibre import LEVEL_FLOOR, LEVEL_LABEL, brief_bar, calibre, meets_level
from analysis.league_normalizer import apply_league_tax
from analysis.tactical_fit import statistical_rating
from config import settings
from core.context import get_context
from core.tracing import emit, traced_node
from data_sources.understat_source import position_family, position_matches
from models.llm_schemas import SearchConstraints
from models.player_data import Candidate, ProposedCandidate

logger = logging.getLogger(__name__)


@traced_node("verifier")
async def verify_candidates(state: Dict) -> Dict:
    c = SearchConstraints.model_validate(state["constraints"])
    existing = [Candidate.model_validate(x) for x in state.get("candidates", [])]
    seen_ids = {x.player_id for x in existing}

    proposals, names = [], set()
    for raw in state.get("proposals", []):
        p = ProposedCandidate.model_validate(raw)
        if p.name.lower() not in names:
            names.add(p.name.lower())
            proposals.append(p)

    limits = c if c.request_kind == "search" else named_only(c)
    results = await asyncio.gather(*(check(p, limits) for p in proposals))

    accepted: List[Candidate] = []
    rejected: List[Dict] = []
    for p, (cand, reason) in zip(proposals, results):
        emit({"type": "verify", "name": p.name, "ok": cand is not None, "reason": reason})
        if cand is None:
            rejected.append({"name": p.name, "reason": reason})
        elif cand.player_id in seen_ids:
            continue
        else:
            seen_ids.add(cand.player_id)
            accepted.append(cand)

    family = position_family(c.position)
    pool = existing + accepted
    pool.sort(key=lambda x: first_rank(x, c, family), reverse=True)
    pool = pool[: settings.MAX_CANDIDATES]

    return {
        "candidates": [x.model_dump() for x in pool],
        "rejected": rejected,
        "messages": [f"Verifier: {len(accepted)} of {len(proposals)} proposals verified; "
                     f"{len(pool)} candidates in pool."],
    }


MIN_POSITION_SHARE = 0.3


def position_share(positions: Dict[str, float], wanted: Tuple[str, ...]) -> Optional[float]:
    """Share of his recent starts at the wanted positions, or None without lineup data."""
    if not positions:
        return None
    return round(sum(v for k, v in positions.items() if k in wanted), 2)


def stale_season(season: str) -> bool:
    """True for stats older than last season ('2024-25' when the season now is 2026-27)."""
    try:
        return int(str(season)[:4]) < settings.UNDERSTAT_SEASON - 1
    except ValueError:
        return False


def first_rank(x: Candidate, c: SearchConstraints, family: str) -> float:
    """Order for the cut to MAX_CANDIDATES: role fit, and level as far as the brief cares about it (the same
    split as the report's score). The raw-stat rating alone cut good players from weaker attacks."""
    if x.role_score is None:
        return statistical_rating(x.model_dump(), family)
    level = {"value": 0.15, "quality_first": 0.6}.get(c.price_attitude, 0.4)
    fit = 50 * (1 + math.erf(x.role_score / math.sqrt(2)))
    return (1 - level) * fit + level * (x.calibre if x.calibre is not None else 30.0)


def named_only(c: SearchConstraints) -> SearchConstraints:
    """'Is Palmer worth 120m?' asks about him: every limit that would drop him from a search is lifted. The
    budget stays on the brief, so the fee is still judged against it (financial_analyst)."""
    return SearchConstraints(request_kind=c.request_kind, position=c.position, tactical_system=c.tactical_system,
                             target_team=c.target_team, role=c.role, min_minutes=1)


async def check(p: ProposedCandidate, c: SearchConstraints) -> Tuple[Optional[Candidate], str]:
    ctx = get_context()
    stats = await ctx.find_player(p.name, p.team)
    if stats is None:
        return None, "not found in the latest available top-5 league data"
    seasons = await standing_of(stats["name"], stats["team"])
    enough = stats.get("minutes_pace", stats["minutes_played"])     # full-season rate when our copy is partial
    if enough < c.min_minutes and not (len(seasons) > 1 and played(seasons[1]) >= REGULAR):
        # A short last season after a regular one (an injury) passes with a note in the report.
        return None, f"only {enough} minutes last season (< {c.min_minutes})"
    named = c.request_kind == "named_players"
    if not named and not any(position_matches(stats["understat_position"], x)
                             for x in (c.position, c.second_position) if x):
        return None, f"plays {stats['understat_position']!r}, not a {c.position}"
    if c.target_leagues and stats["league"] not in c.target_leagues:
        return None, f"plays in {stats['league']}, outside target leagues"

    refused = output_short(c, stats.get("goals", 0), stats.get("assists", 0), stats.get("season_share", 1.0))
    if refused:
        return None, refused

    market, ea = await asyncio.gather(ctx.market_profile(stats["name"], stats["team"]), ctx.ea_ratings(stats["name"]))
    market = market or {}

    age, age_source = market.get("age"), "transfermarkt"
    if age is None and p.claimed_age:
        age, age_source = p.claimed_age, "llm_claim"
    if age is None:
        age_source = "unknown"
    if (c.max_age or c.min_age) and age is None:
        return None, "age unknown, so the age limit can't be checked"
    if c.max_age and age is not None and age > c.max_age:
        return None, f"age {age} > {c.max_age}"
    if c.min_age and age is not None and age < c.min_age:
        return None, f"age {age} < {c.min_age}"

    club = market.get("current_club") or (stats["team"] if "," not in stats["team"] else "")
    refused = excluded(c, stats["name"], [x for x in {club, *stats["team"].split(",")} if x], market.get("nationality"))
    if refused:
        return None, refused
    if c.target_team and club and same_club(club, c.target_team):
        return None, f"already plays for {c.target_team}"

    refused, profile_notes = profile_checks(c, market)
    if refused:
        return None, refused

    value = market.get("market_value_eur") or None
    if c.budget_max_m and value and value > c.budget_max_m:
        return None, f"market value EUR {value}M > budget {c.budget_max_m}M"

    if below_bracket(c, value):
        return None, f"worth EUR {value}M, well below the {c.budget_min_m:g}-{c.budget_max_m:g}M asked"

    sources = ["understat"] + (["transfermarkt"] if market else []) + (["ea_fc"] if ea else [])
    taxed = apply_league_tax({k: v for k, v in stats.items()}, stats["league"])
    cand = Candidate(
        **{k: v for k, v in taxed.items() if k in Candidate.model_fields},
        position=c.position,
        age=age,
        age_source=age_source,
        market_value_eur_m=value,
        contract_end_date=market.get("contract_end_date", "") or "",
        agent=market.get("agent", "") or "",
        why_recommended=p.reason,
        sources=sources,
        **_ea_fields(ea),
    )
    share = stats.get("season_share", 1.0)
    if share < 0.995:
        cand.notes.append(f"His {cand.season} stats cover only the first {share:.0%} of the season "
                          "(Understat is down; this is the latest archived copy)")
    await attach_projection(cand, c)
    if cand.calibre is None:
        cand.calibre = calibre(None, None, value, age)
    if not meets_level(cand.calibre, c.level):
        shown = "unknown" if cand.calibre is None else f"{cand.calibre:.0f}"
        return None, (f"level {shown} below {LEVEL_LABEL.get(c.level, c.level)} "
                      f"(needs {LEVEL_FLOOR[c.level]:.0f}: club strength, value, minutes)")
    service = await ctx.forecast()
    bar = brief_bar(service, c)
    if bar and (cand.calibre is None or cand.calibre < bar):
        shown = "unknown" if cand.calibre is None else f"{cand.calibre:.0f}"
        return None, f"level {shown}: below what {c.target_team}'s regular signings have had ({bar:.0f}+)"
    if c.beat_benchmark and c.benchmark_player and cand.role_score is not None:
        theirs = await benchmark_score(c)
        if theirs is not None and cand.role_score <= theirs:
            return None, f"not better than {c.benchmark_player} (role score {cand.role_score:+.2f} against {theirs:+.2f})"
    wanted, also = (None, None) if named else wanted_positions(c)
    share = position_share(cand.positions, wanted) if wanted else None
    if also and cand.positions:
        if not can_play_both(cand.positions, wanted, also):
            where = ", ".join(f"{k} {v:.0%}" for k, v in list(cand.positions.items())[:2])
            return None, f"doesn't play both {c.position} and {c.second_position} ({where})"
    elif share is not None and share < MIN_POSITION_SHARE:
        where = ", ".join(f"{k} {v:.0%}" for k, v in list(cand.positions.items())[:2])
        return None, f"plays {c.position} in only {share:.0%} of his starts ({where})"
    if club and not same_club(club, cand.team) and stale_season(cand.season):
        # The stats are from an older season (Understat down, an older cache): show his club now.
        # Not for current-season stats, where Transfermarkt's club can be a loanee's parent club.
        cand.team = club
    if c.experience == "proven" and seasons and not established(seasons):
        mins = " and ".join(f"{played(s)}" for s in seasons)
        return None, f"not established: {mins} league minutes over his last {len(seasons)} season(s)"
    if c.experience == "proven" and not seasons and enough < REGULAR:
        return None, f"not established: {stats['minutes_played']} league minutes last season"
    if c.team_role in ROLE_RANK and c.team_role_club == "buying_club" and c.target_team:
        refused = await buying_club_role(cand, c)
        if refused:
            return None, refused
    else:
        fit_role = meets_team_role(seasons, c.team_role)
        if fit_role is False:
            return None, team_role_reason(seasons, c.team_role)
    note = short_season_note(seasons)
    if note:
        cand.notes.append(note)
    cand.notes.extend(profile_notes)
    if c.durability == "durable":
        av = await ctx.availability(cand.tm_id)
        if av and risk_from(av["seasons"]) > DURABLE_MAX_RISK:
            s0 = av["seasons"][0]
            return None, (f"not durable: in the squad for {s0['in_squad']} of {s0['games']} domestic games "
                          f"in {s0['season']} (longest absence {s0['longest_absence']})")
    cand.regular = established(seasons) if seasons else enough >= REGULAR
    if seasons:
        cand.team_rank = min(s["gi_rank"] for s in counting_seasons(seasons))
    return cand, ""


async def benchmark_score(c: SearchConstraints) -> Optional[float]:
    """The role score of the player to beat, projected at the same club, or None when he isn't in the data."""
    service = await get_context().forecast()
    row = service.find(c.benchmark_player) if service is not None and c.role else None
    if row is None:
        return None

    async def score():
        ref = Candidate(player_id="benchmark", name=row["name"], team=row["team"], position=c.position)
        await attach_projection(ref, c)
        return ref.role_score
    return await get_context().once(f"benchmark:{row['us_id']}:{c.role}", "forecast", score)


DURABLE_MAX_RISK = 4.0          # availability risk (data_sources.availability): about 80%+ of squads
CAPPED = 5                     # international caps for "a full international"


def expiring_by(today) -> str:
    """'Contract running down': ends by the summer after next at the latest (Dec 2026 -> 2028-06-30)."""
    return f"{today.year + (2 if today.month >= 7 else 1)}-06-30"


def profile_checks(c: SearchConstraints, market: Dict) -> Tuple[str, List[str]]:
    """Foot, height, nationality, contract and caps from the Transfermarkt profile.
    A known mismatch rejects; an unknown value passes with a note saying it wasn't checked."""
    from datetime import date
    notes: List[str] = []
    foot = market.get("foot")
    if c.foot != "any":
        if foot is None:
            notes.append(f"Preferred foot unknown (asked: {c.foot})")
        elif foot != c.foot and foot != "both":
            return f"{foot}-footed, not {c.foot}-footed", notes
    height = market.get("height_cm")
    if c.min_height_cm:
        if height is None:
            notes.append(f"Height unknown (asked: {c.min_height_cm} cm+)")
        elif height < c.min_height_cm:
            return f"{height} cm, under {c.min_height_cm} cm", notes
    if c.max_height_cm:
        if height is None:
            notes.append(f"Height unknown (asked: {c.max_height_cm} cm or less)")
        elif height > c.max_height_cm:
            return f"{height} cm, over {c.max_height_cm} cm", notes
    if c.nationalities:
        nat = market.get("nationality")
        wanted = {country(n) for n in c.nationalities}
        if nat is None:
            notes.append("Nationality unknown")
        elif country(nat) not in wanted and c.nationality_optional:
            notes.append(f"{nat}: you'd have preferred {', '.join(c.nationalities)}")
        elif country(nat) not in wanted:
            return f"{nat}, not {', '.join(c.nationalities)}", notes
    end = (market.get("contract_end_date") or "")[:10]
    if c.contract == "expiring":
        if not end:
            notes.append("Contract end unknown")
        elif end > expiring_by(date.today()):
            return f"contract runs to {end}, not running down", notes
    elif c.contract == "gettable":
        # Whether he would leave isn't in any data: show the contract, which sets how hard a deal is.
        notes.append(f"Willingness to leave can't be checked from data; contract runs to {end}" if end
                     else "Willingness to leave and contract end unknown")
    if c.international == "capped":
        caps = market.get("international_caps")
        if caps is None:
            notes.append("International caps unknown")
        elif caps < CAPPED:
            return f"{caps} international caps, not an established international", notes
    return "", notes


async def buying_club_role(cand: Candidate, c: SearchConstraints) -> str:
    """'The star of Villa': his projected xG + xA per 90 at the buying club must rank in its top 2 (top 4 for
    a key player) against its players last season. Empty string when he would, or when it can't be told."""
    service = await get_context().forecast()
    proj = cand.projection or {}
    if service is None or "pred_npxG" not in proj:
        return ""
    board = target_board(service, c.target_team)
    if board is None or board.empty:
        return ""
    gi = proj["pred_npxG"] + proj.get("pred_xA", 0)
    row = service.find(cand.name, cand.team)
    rank = target_rank(board, gi, row["us_id"] if row is not None else None)
    if rank > ROLE_RANK[c.team_role]:
        return target_reason(board, c.team_role, gi, board["team"].iloc[0])
    cand.team_rank = rank
    return ""


async def standing_of(name: str, team: str) -> list:
    """His last two seasons from the forecast model's table (minutes, goal-involvement rank at his club)."""
    service = await get_context().forecast()
    if service is None:
        return []
    row = service.find(name, team)
    return recent(service, row["us_id"]) if row is not None else []


async def attach_projection(cand: Candidate, c: SearchConstraints) -> None:
    """Add the forecast model's projection at the target club, when the model is built."""
    service = await get_context().forecast()
    if service is None:
        return
    row = service.find(cand.name, cand.team)
    if row is None:
        return
    import pandas as pd
    from agents.player_finder import projection_dict
    from forecast.roles import ROLES, role_scores
    shares = service._profile_col(row.to_frame().T["us_id"], "position_shares").iloc[0]
    if isinstance(shares, dict):
        cand.positions = {k: round(float(v), 3) for k, v in sorted(shares.items(), key=lambda kv: -kv[1])}
    elif isinstance(row.get("tm_sub_position"), str):
        cand.positions = {row["tm_sub_position"]: 1.0}       # no lineup data: his listed position
    cand.calibre = calibre(row.get("elo"), row.get("minutes_pace", row.get("minutes")), cand.market_value_eur_m, cand.age)
    tm = row.get("tm_id")
    cand.tm_id = int(tm) if tm is not None and tm == tm else None

    def project_and_score():
        # Defensive rates (tackles, aerials, clearances...) must be joined to both the projection and
        # the reference, as the model's own search does: without them every stopper scored exactly 0.
        proj = service.with_defensive(service.project(row.to_frame().T, c.target_team))
        ref = service.with_defensive(service.in_latest_season(service.ps))
        group = row.get("group")
        fit = {k: round(float(role_scores(proj, prof, ref)[0]), 2)
               for k, prof in ROLES.items() if group in prof.groups}
        if c.role and c.role not in fit:
            fit[c.role] = round(float(role_scores(proj, ROLES[c.role], ref)[0]), 2)
        return proj, fit

    proj, fit = await asyncio.to_thread(project_and_score)
    r = proj.iloc[0]
    cand.projection = projection_dict(r)
    cand.role_fit = fit
    if c.role:
        cand.role_score = fit.get(c.role)
    if "forecast" not in cand.sources:
        cand.sources.append("forecast")


def _ea_fields(ea: Optional[Dict]) -> Dict:
    if not ea:
        return {}
    out = {"ea_overall": ea.get("overall_rating") or None}
    for attr in ("pace", "dribbling", "passing", "defending", "physical"):
        out[f"ea_{attr}"] = ea.get(attr) or None
    return out


def route_after_verify(state: Dict):
    """Loop back to the finder while too few candidates survived, else fan out to the checks."""
    enough = len(state.get("candidates", [])) >= settings.MIN_VERIFIED_CANDIDATES
    out_of_attempts = state.get("finder_attempts", 0) >= settings.FINDER_MAX_ATTEMPTS
    nothing_new = not state.get("proposals")
    if enough or out_of_attempts or nothing_new or state["constraints"].get("request_kind") == "named_players":
        return ["background_checker", "financial_analyst"]
    return "player_finder"
