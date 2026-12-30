"""Fixes from the 20 Dec 2026 live run: Understat season fallback, Gemini pacing and retry waits,
the Transfermarkt dataset fallback."""

import asyncio
import gzip
import json
import time
from datetime import date

import pytest

from config import settings
from core import llm
from core.context import RunContext
from data_sources.data_cache import DataCache
from data_sources.transfermarkt_dataset import DatasetProfiles, age_on
from data_sources.transfermarkt_source import TransfermarktSource
from data_sources.understat_source import UnderstatSource
from tests.conftest import UNDERSTAT_FIXTURE, run


# ── Understat: latest cached season when this one is missing ───
@pytest.fixture
def understat_down(monkeypatch):
    async def down(self, league):
        return []
    monkeypatch.setattr(UnderstatSource, "_fetch_league_raw", down)


def test_falls_back_to_latest_cached_season(understat_down):
    cache = DataCache(cache_dir=settings.CACHE_DIR)
    cache.set("understat:league:EPL:2025", {"players": UNDERSTAT_FIXTURE["premier_league"]})
    src = UnderstatSource(cache=cache, season=2026)
    rows = run(src.league_players("premier_league"))
    assert len(rows) == len(UNDERSTAT_FIXTURE["premier_league"])
    assert {r["season"] for r in rows} == {"2025-26"}          # rows say which season they are
    assert src.fallback_seasons == {"premier_league": 2025}


def test_no_fallback_beyond_the_limit(understat_down, monkeypatch):
    monkeypatch.setattr(settings, "UNDERSTAT_FALLBACK_SEASONS", 2)
    cache = DataCache(cache_dir=settings.CACHE_DIR)
    cache.set("understat:league:EPL:2023", {"players": UNDERSTAT_FIXTURE["premier_league"]})
    src = UnderstatSource(cache=cache, season=2026)
    assert run(src.league_players("premier_league")) == []
    assert src.fallback_seasons == {}


def test_run_context_reports_the_fallback(understat_down, monkeypatch):
    monkeypatch.setattr(settings, "UNDERSTAT_SEASON", 2026)
    DataCache(cache_dir=settings.CACHE_DIR).set("understat:league:EPL:2025",
                                                {"players": UNDERSTAT_FIXTURE["premier_league"]})
    ctx = RunContext()
    rows = run(ctx.league("premier_league"))
    assert rows
    assert any("using the cached 2025-26 season" in e for e in ctx.errors)


def test_history_loader_still_gets_exact_seasons(understat_down):
    """forecast history calls _fetch_league_raw per season: no silent substitution there."""
    cache = DataCache(cache_dir=settings.CACHE_DIR)
    cache.set("understat:league:EPL:2025", {"players": UNDERSTAT_FIXTURE["premier_league"]})
    assert run(UnderstatSource(cache=cache, season=2026)._fetch_league_raw("premier_league")) == []


# ── Gemini: wait as long as a 429 asks, pace under the limit ──
GEMINI_429 = ("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Quota exceeded for metric: "
              "generate_content_free_tier_requests, limit: 15 ... Please retry in 33.25s.', 'details': "
              "[{'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '33s'}]}}")


def test_suggested_retry_delay():
    assert llm.suggested_retry_delay(GEMINI_429) == 33.25
    assert llm.suggested_retry_delay("{'retryDelay': '12s'}") == 12.0
    assert llm.suggested_retry_delay("500 internal error") is None


def test_rate_limited_call_waits_as_asked(monkeypatch):
    waits, calls = [], {"n": 0}
    real_sleep = asyncio.sleep

    async def fake_sleep(s):
        waits.append(s)
        await real_sleep(0)
    monkeypatch.setattr(llm.asyncio, "sleep", fake_sleep)

    async def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError(GEMINI_429)
        return "ok"

    result, used = run(llm.with_retries(flaky, "x", attempts=3))
    assert (result, used) == ("ok", 2)
    assert 33.25 <= waits[0] <= 34.5                  # not the 0.5 s backoff


def test_rate_wait_is_capped(monkeypatch):
    monkeypatch.setattr(settings, "LLM_MAX_RATE_WAIT_S", 5.0)
    waits = []

    async def fake_sleep(s):
        waits.append(s)
    monkeypatch.setattr(llm.asyncio, "sleep", fake_sleep)

    async def always():
        raise RuntimeError(GEMINI_429)
    with pytest.raises(llm.LLMError):
        run(llm.with_retries(always, "x", attempts=2))
    assert waits and waits[0] <= 6.0


def test_daily_quota_still_fails_fast():
    async def daily():
        raise RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    with pytest.raises(llm.LLMError, match="daily quota"):
        run(llm.with_retries(daily, "x", attempts=3))


def test_rate_limiter_paces_calls():
    async def go():
        lim = llm.RateLimiter(per_minute=2, window_s=0.2)
        t0 = time.monotonic()
        for _ in range(3):
            await lim.acquire()
        return time.monotonic() - t0
    assert run(go()) >= 0.18                          # the third call waited for the window


def test_rate_limiter_off():
    assert run(llm.RateLimiter(per_minute=0).acquire()) == 0.0


# ── Transfermarkt: open dataset when the site refuses ─────────
CSV = ("name,date_of_birth,current_club_name,current_club_domestic_competition_id,market_value_in_eur,"
       "contract_expiration_date,agent_name,sub_position,last_season\n"
       "Aaron Swift,2003-03-01 00:00:00,North City FC,GB1,55000000,2028-06-30 00:00:00,Agency X,Right Winger,2026\n"
       "Old Retired,1980-01-01 00:00:00,Somewhere,GB1,100000,,,Centre-Forward,2015\n"
       "Far Away,2001-01-01 00:00:00,Porto,PO1,9000000,,,Right Winger,2026\n"
       "Pape Matar Sarr,2002-09-14 00:00:00,Tottenham Hotspur,GB1,30000000,2030-06-30 00:00:00,,Central Midfield,2026\n"
       "Rayan Cherki,2003-08-17 00:00:00,Manchester City,GB1,90000000,2030-06-30 00:00:00,,Attacking Midfield,2026\n")


@pytest.fixture
def tm_dataset(monkeypatch):
    path = settings.cache_path / "transfermarkt" / "players.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(CSV)
    return path


def test_age_in_whole_years():
    assert age_on("2003-03-01 00:00:00", date(2026, 2, 28)) == 22
    assert age_on("2003-03-01 00:00:00", date(2026, 3, 1)) == 23
    assert age_on("not a date") is None


def test_dataset_lookup(tm_dataset):
    profiles = DatasetProfiles.load(tm_dataset)
    hit = profiles.lookup("aaron swift", today=date(2026, 12, 20))
    assert hit["age"] == 23 and hit["market_value_eur"] == 55.0
    assert hit["contract_end_date"] == "2028-06-30" and hit["agent"] == "Agency X"
    assert hit["source"] == "transfermarkt_dataset" and "injury_history" not in hit
    assert profiles.lookup("Old Retired") is None     # no longer active
    # Registered outside the big five (a loanee, like Cancelo owned by Al-Hilal): found on an exact
    # name only, never on a near miss, and big-five players still come first.
    assert profiles.lookup("Far Away")["name"] == "Far Away"
    assert profiles.lookup("Far Awayo") is None


def test_dataset_lookup_accepts_a_shorter_name_at_the_same_club(tm_dataset):
    profiles = DatasetProfiles.load(tm_dataset)
    assert profiles.lookup("Pape Sarr", "Tottenham")["market_value_eur"] == 30.0
    assert profiles.lookup("Pape Sarr") is None                   # no club, no guess
    assert profiles.lookup("Pape Sarr", "North City") is None     # wrong club, no guess


def test_dataset_lookup_accepts_another_first_name_at_the_same_club(tm_dataset):
    # Understat lists "Mathis Cherki", Transfermarkt "Rayan Cherki": his value went missing, a fee was
    # estimated over the budget, and a 79.8 player got a NO-GO.
    profiles = DatasetProfiles.load(tm_dataset)
    assert profiles.lookup("Mathis Cherki", "Manchester City")["market_value_eur"] == 90.0
    assert profiles.lookup("Mathis Cherki") is None


def test_market_profile_falls_back_to_dataset(tm_dataset, monkeypatch):
    async def refused(self, name, season="2025-26"):
        return None                                   # what the scraper gives on HTTP 403
    monkeypatch.setattr(TransfermarktSource, "get_player_stats", refused)
    ctx = RunContext()
    hit = run(ctx.market_profile("Aaron Swift"))
    assert hit["source"] == "transfermarkt_dataset" and hit["market_value_eur"] == 55.0
    assert any("open dataset" in e for e in ctx.errors)


# ── second live run: agent that never submits, 0-minute floor, refusing sites, retired model ──
def test_agent_is_made_to_submit_on_its_last_turn(fake_gemini, monkeypatch):
    from agents.scout_workflow import arun_scout
    from tests.conftest import REAL_WINGERS, WINGER_QUERY, last_human, submit, tool_call
    monkeypatch.setattr(settings, "FINDER_MAX_TOOL_STEPS", 4)

    def keeps_searching(messages, turn):            # like the real run: searches until told it's the end
        if last_human(messages).startswith("Last turn"):
            return submit(REAL_WINGERS)
        return tool_call("search_league_players", {"league": "premier_league", "position": "winger"}, turn)

    fake = fake_gemini(keeps_searching)
    result = run(arun_scout(WINGER_QUERY))
    assert not any("agent failed" in e for e in result["errors"])
    assert any("(agent)" in m for m in result["messages"])
    assert fake.turn == 4
    assert result["reports"]


def test_unstated_minutes_get_the_floor(monkeypatch):
    from agents.request_parser import parse_request
    from models.llm_schemas import SearchConstraints
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", "test-key")

    async def zero_minutes(schema, messages, **k):
        return SearchConstraints(position="inverted winger", min_minutes=0)
    monkeypatch.setattr(llm, "structured", zero_minutes)
    out = run(parse_request({"user_request": "inverted winger under 25"}))
    assert out["constraints"]["min_minutes"] == settings.MIN_MINUTES_FLOOR


def test_refusing_host_is_skipped_after_first_403(monkeypatch):
    import httpx
    from data_sources import base_source
    hits = {"n": 0}

    def handler(request):
        hits["n"] += 1
        return httpx.Response(403)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(base_source.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))

    async def go():
        for name in ("a", "b", "c"):
            assert await base_source.http_request("GET", f"https://blocked.example/search?q={name}") is None
    run(go())
    assert hits["n"] == 1


def test_retired_cheap_model_falls_back_to_main(monkeypatch):
    from pydantic import BaseModel
    monkeypatch.setattr(settings, "GEMINI_MODEL", "main-model")
    used = []

    class Out(BaseModel):
        x: int = 1

    class Chat:
        def __init__(self, model):
            self.model = model

        def with_structured_output(self, schema, include_raw=True):
            return self
    monkeypatch.setattr(llm, "get_chat_model", lambda model=None, temperature=0.2: Chat(model))

    async def fake_retries(fn, what, attempts=None, model=None, hand_over=False):
        used.append(model)
        if model != "main-model":
            raise llm.LLMError(f"{what}: model not available to this key (404 NOT_FOUND)")
        return {"parsed": Out(), "raw": None}, 1
    monkeypatch.setattr(llm, "with_retries", fake_retries)
    assert run(llm.structured(Out, [], name="news", model="retired-lite")) == Out()
    assert used == ["retired-lite", "main-model"]


def test_same_club_matching():
    from agents.verifier import same_club
    assert same_club("Arsenal Football Club", "Arsenal")
    assert same_club("FC Bayern München", "Bayern Munchen")
    assert not same_club("Manchester City", "Manchester United")
    assert not same_club("Arsenal", "")


def test_verifier_rejects_the_target_clubs_own_player(offline, monkeypatch):
    from agents import verifier
    from core.context import start_context
    from models.player_data import ProposedCandidate
    from models.llm_schemas import SearchConstraints

    ctx = start_context()

    async def find_player(name, team=None):
        return {"player_id": "us:1", "name": name, "team": "Arsenal", "league": "premier_league", "season": "2025-26",
                "understat_position": "M S", "minutes_played": 2000, "games": 25}

    async def market_profile(name, team=None):
        return {"age": 27, "current_club": "Arsenal Football Club", "market_value_eur": 25.0}

    async def ea(name):
        return None

    monkeypatch.setattr(ctx, "find_player", find_player)
    monkeypatch.setattr(ctx, "market_profile", market_profile)
    monkeypatch.setattr(ctx, "ea_ratings", ea)
    c = SearchConstraints(position="central midfielder", target_team="Arsenal", budget_max_m=50)
    cand, reason = asyncio.run(verifier.check(ProposedCandidate(name="Mikel Merino", team="Arsenal"), c))
    assert cand is None and reason == "already plays for Arsenal"


def test_verifier_rejects_an_unknown_age_when_the_brief_has_an_age_limit(offline, monkeypatch):
    # Live run: João Cancelo (32) passed "under 23" because no Transfermarkt profile was found.
    from agents import verifier
    from core.context import start_context
    from models.player_data import ProposedCandidate
    from models.llm_schemas import SearchConstraints

    ctx = start_context()

    async def find_player(name, team=None):
        return {"player_id": "us:2", "name": name, "team": "Barcelona", "league": "la_liga", "season": "2025-26",
                "understat_position": "D", "minutes_played": 1500, "games": 20}

    async def no_profile(name, team=None):
        return None

    async def ea(name):
        return None

    monkeypatch.setattr(ctx, "find_player", find_player)
    monkeypatch.setattr(ctx, "market_profile", no_profile)
    monkeypatch.setattr(ctx, "ea_ratings", ea)
    limited = SearchConstraints(position="fullback", max_age=22)
    cand, reason = asyncio.run(verifier.check(ProposedCandidate(name="João Cancelo", team="Barcelona"), limited))
    assert cand is None and reason.startswith("age unknown")
    claimed = ProposedCandidate(name="João Cancelo", team="Barcelona", claimed_age=32)
    cand, reason = asyncio.run(verifier.check(claimed, limited))
    assert cand is None and reason == "age 32 > 22"


def test_tool_results_are_strict_json_without_nan():
    # A NaN value_gap reached Gemini as `NaN` (not JSON) and the agent loop failed with 400.
    import json
    import numpy as np
    from agents.player_finder import tool_json
    out = tool_json([{"value_gap": float("nan"), "role_score": np.float64("inf"), "age": np.float64(21.0),
                      "nested": {"x": np.nan}, "name": "NaN Ok"}])
    assert "NaN" not in out.replace("NaN Ok", "") and "Infinity" not in out
    row = json.loads(out)[0]
    assert row["value_gap"] is None and row["role_score"] is None and row["nested"]["x"] is None
    assert row["age"] == 21.0 and row["name"] == "NaN Ok"


def test_budget_in_pounds_is_converted_in_code_and_min_age_is_read(monkeypatch):
    # Live brief: "under 150M pounds, over 28 years of age" showed as ≤ €180M and lost the minimum age.
    from agents.request_parser import fallback_parse, to_euros
    from models.llm_schemas import SearchConstraints
    monkeypatch.setattr(settings, "GBP_TO_EUR", 1.17)
    c = to_euros(SearchConstraints(position="centre-back", budget_max_m=150, budget_currency="GBP", min_age=29))
    assert c.budget_max_m == 175.5 and c.budget_stated == "£150M" and c.budget_currency == "EUR"
    assert to_euros(SearchConstraints(position="winger", budget_max_m=60)).budget_stated is None
    f = to_euros(fallback_parse("an established centre-back for Chelsea, under £150M, over 28 years of age"))
    assert f.min_age == 29 and f.max_age is None and f.budget_stated == "£150M"
    assert fallback_parse("striker, 30 or older, budget 20m").min_age == 30


# ── "World class, experienced, £150M" must mean the best, not the cheapest ───
def test_calibre_separates_world_class_from_mid_table_veterans():
    # 2025-26 numbers: club Elo, minutes, market value (EUR M), age
    from analysis.calibre import calibre, meets_level
    dias = calibre(1726, 2142, 55, 29)
    van_dijk = calibre(1733, 3420, 15, 35)          # cheap only because he is 35
    bell = calibre(1490, 1460, 0.6, 35)             # Mainz, topped the old list on price
    kempf = calibre(1456, 2317, 3.5, 31)
    assert dias > 90 and van_dijk > 90 and bell < 30 and kempf < 35
    assert meets_level(dias, "world_class") and not meets_level(bell, "world_class")
    assert not meets_level(None, "top_club") and meets_level(None, "any")


def test_fallback_reads_the_briefs_vocabulary():
    from agents.request_parser import fallback_parse
    c = fallback_parse("a world class, experienced centre-back for Chelsea, under £150M, over 28")
    assert (c.level, c.experience, c.price_attitude) == ("world_class", "proven", "quality_first")
    c = fallback_parse("a seasoned, battle-tested striker who has been there and done it")
    assert c.experience == "proven"
    c = fallback_parse("a cheap hidden gem winger, Moneyball style")
    assert c.price_attitude == "value" and c.level == "any"
    c = fallback_parse("squad depth at left back, a backup")
    assert c.level == "squad"


def test_quality_first_brief_ranks_the_better_player_above_the_cheaper_one():
    from agents.report_writer import write_reports
    from models.llm_schemas import SearchConstraints

    def cand(pid, name, cal, value, age):
        return {"player_id": pid, "name": name, "team": "X", "league": "premier_league", "season": "2025",
                "age": age, "minutes_played": 2500, "calibre": cal, "market_value_eur_m": value,
                "role_fit": {"ball_playing_cb": 0.3, "stopper_cb": 0.3}}
    fins = {"a": {"player_id": "a", "player_name": "Elite", "value_for_money_score": 40},
            "b": {"player_id": "b", "player_name": "Cheap", "value_for_money_score": 95}}
    for attitude, top in (("quality_first", "Elite"), ("value", "Cheap")):
        c = SearchConstraints(position="center back", price_attitude=attitude)
        state = {"constraints": c.model_dump(), "candidates": [cand("a", "Elite", 95, 60, 29), cand("b", "Cheap", 30, 2, 29)],
                 "character_reports": {}, "financial_assessments": fins}
        out = run(write_reports(state))
        assert out["scouting_reports"][0]["player_name"] == top, attitude
        assert out["scouting_reports"][0]["score_weights"]["financial"] == (0.0 if attitude == "quality_first" else 0.20)


def test_defender_fit_comes_from_defensive_roles_not_attacking_stats():
    from agents.report_writer import defender_fit
    fit, cov = defender_fit({"role_fit": {"ball_playing_cb": 1.0, "stopper_cb": 0.0}}, "Guardiola possession")
    assert cov == 1.0 and fit == 74.2           # blend 0.65 SD -> beats 74% of players in the role
    assert defender_fit({"xGChain_p90": 0.5}, None) is None


def test_winger_brief_rejects_central_midfielders_by_where_they_start():
    # Live run: a "winger" brief returned Stoeger, Lo Celso and Pablo Torre (Understat "M" fits any midfielder).
    from agents.verifier import fine_positions, position_share
    wing = fine_positions("winger")
    assert position_share({"Central Midfield": 0.8, "Left Winger": 0.2}, wing) == 0.2      # < 0.3: rejected
    assert position_share({"Right Winger": 0.6, "Attacking Midfield": 0.4}, wing) == 0.6
    assert position_share({}, wing) is None                                                  # no lineups: no check
    assert fine_positions("centre-back") == ("Centre-Back",) and fine_positions("forward") is None


def test_a_name_without_its_middle_name_still_matches():
    from data_sources.understat_source import best_match
    rows = [{"name": "Jonathan Christian David", "team": "Juventus"},
            {"name": "Gabriel Jesus", "team": "Arsenal"}, {"name": "Gabriel Martinelli", "team": "Arsenal"}]
    assert best_match("Jonathan David", rows)["team"] == "Juventus"
    assert best_match("Gabriel", rows) is None                       # one word: never a guess


def test_value_briefs_mark_down_players_past_27():
    from agents.report_writer import fitness
    assert fitness(2, 31) == 80 and fitness(2, 31, 27) == 80 - 8 * 4
    assert fitness(2, 35) == 80 - 24


def test_history_features_for_a_few_players_match_the_full_computation():
    # Speed fix: projecting one player grouped the whole history (~21 s a player on the real data).
    from forecast.build import load_synthetic
    from forecast.model import history_features
    ps, _, _ = load_synthetic()
    rows = ps.groupby("us_id").tail(1)
    few = rows.head(3)
    full = history_features(ps, rows).loc[few.index]
    part = history_features(ps, few)
    assert full.round(9).equals(part.round(9))


def test_the_saved_model_is_loaded_once_per_process(tmp_path, monkeypatch):
    import pickle
    from forecast import service as svc
    path = tmp_path / "service.pkl"
    path.write_bytes(pickle.dumps({"v": 1}))
    monkeypatch.setattr(svc, "_LOADED", {})
    first = svc.ForecastService.load(path)
    assert svc.ForecastService.load(path) is first             # same object: no second unpickle
    import os, time
    path.write_bytes(pickle.dumps({"v": 2}))
    os.utime(path, (time.time() + 5, time.time() + 5))
    assert svc.ForecastService.load(path) == {"v": 2}         # a rebuilt model is picked up


# ── Availability from free data (transfermarkt.com's injury pages answer 403) ───
def test_availability_risk_tracks_missed_games_and_current_injuries():
    from data_sources.availability import describe, longest_run, risk_from
    import numpy as np
    assert longest_run(np.array([False, True, True, False, True])) == 2
    durable = [{"season": "2025-26", "in_squad": 37, "games": 39, "longest_absence": 1},
               {"season": "2024-25", "in_squad": 34, "games": 38, "longest_absence": 3}]           # Kane
    saka = [{"season": "2025-26", "in_squad": 37, "games": 45, "longest_absence": 3},
            {"season": "2024-25", "in_squad": 25, "games": 39, "longest_absence": 13}]
    assert risk_from(durable) < 2.5 < 4 < risk_from(saka) < 6 < 7 < risk_from(saka, "i")
    assert describe({"seasons": saka})[1] == "2024-25: in the squad for 25 of 39 domestic games (longest absence 13 games)"


def test_availability_counts_only_games_between_league_rivals(tmp_path):
    import gzip
    from data_sources.availability import Availability
    lines = ["game_lineups_id,date,game_id,player_id,club_id,player_name,type,position,number,team_captain"]
    # clubs 1 and 2 share a league; club 9 is a lower-league cup opponent
    games = [(1, "2025-08-10", 1, 2), (2, "2025-08-17", 1, 2), (3, "2025-08-24", 1, 9), (4, "2025-08-31", 1, 2)]
    for gid, date, a, b in games:
        lines.append(f"x,{date},{gid},500,{a},Teammate,starting_lineup,Centre-Back,4,0")
        lines.append(f"x,{date},{gid},501,{b},Opponent,starting_lineup,Centre-Back,4,0")
        if gid not in (2, 3):                  # our player (100, club 1) misses game 2 and the cup game
            lines.append(f"x,{date},{gid},100,{a},Him,starting_lineup,Centre-Back,5,0")
    (tmp_path / "game_lineups.csv.gz").write_bytes(gzip.compress("\n".join(lines).encode()))
    (tmp_path / "clubs.csv.gz").write_bytes(gzip.compress(
        b"club_id,domestic_competition_id\n1,GB1\n2,GB1\n9,GB2\n"))
    av = Availability.load(tmp_path).lookup(100)
    assert av["seasons"][0] == {"season": "2025-26", "in_squad": 2, "games": 3, "longest_absence": 1}
    assert Availability.load(tmp_path).lookup(100) == av          # second load comes from the cache file


def test_fpl_status_reads_current_injuries():
    from data_sources.fpl import describe, players_from
    data = {"teams": [{"id": 1, "name": "Arsenal"}],
            "elements": [{"first_name": "Bukayo", "second_name": "Saka", "web_name": "Saka", "team": 1,
                          "status": "i", "news": "Thigh injury - Expected back 27 Dec",
                          "news_added": "2026-10-21T20:30:09Z", "chance_of_playing_next_round": 0}]}
    row = players_from(data)[0]
    assert row["name"] == "Bukayo Saka" and row["team"] == "Arsenal"
    assert describe(row) == "Now: injured. Thigh injury - Expected back 27 Dec (Fantasy Premier League, 2026-10-21)"
    assert describe({**row, "status": "a"}) is None


def test_role_scores_read_as_percentiles_so_stars_can_reach_a_go():
    from agents.report_writer import percentile
    assert percentile(0) == 50 and percentile(1) == 84.1 and percentile(-1) == 15.9


# ── Villa brief: "established", "the best goal threat of the team", profile words ───
def test_established_is_judged_over_two_seasons_and_talisman_by_rank_at_his_club():
    from analysis.standing import established, meets_team_role, short_season_note, team_role_reason
    raphinha = [{"season": 2025, "team": "Barcelona", "minutes": 1424, "gi_rank": 6},
                {"season": 2024, "team": "Barcelona", "minutes": 2862, "gi_rank": 1}]
    foden = [{"season": 2025, "team": "Manchester City", "minutes": 2083, "gi_rank": 4},
             {"season": 2024, "team": "Manchester City", "minutes": 1770, "gi_rank": 4}]
    brahim = [{"season": 2025, "team": "Real Madrid", "minutes": 1243, "gi_rank": 10},
              {"season": 2024, "team": "Real Madrid", "minutes": 1368, "gi_rank": 5}]
    assert established(raphinha) and established(foden) and established(brahim)
    assert meets_team_role(raphinha, "talisman")            # injured last season: the season before counts
    assert meets_team_role(foden, "talisman") is False and meets_team_role(foden, "key_player")
    assert meets_team_role(foden, "any") is None
    assert "4th at Manchester City" in team_role_reason(foden, "talisman")
    assert short_season_note(raphinha).startswith("Only 1424 league minutes last season (2862")


def test_profile_words_are_checked_against_the_transfermarkt_profile():
    from agents.verifier import profile_checks
    from models.llm_schemas import SearchConstraints
    c = SearchConstraints(position="centre-back", foot="left", min_height_cm=186, nationalities=["England"],
                          contract="expiring", international="capped")
    ok = {"foot": "left", "height_cm": 191, "nationality": "England", "contract_end_date": "2027-06-30",
          "international_caps": 12}
    assert profile_checks(c, ok) == ("", [])
    assert profile_checks(c, {**ok, "foot": "right"})[0] == "right-footed, not left-footed"
    assert profile_checks(c, {**ok, "foot": "both"})[0] == ""
    assert profile_checks(c, {**ok, "height_cm": 180})[0] == "180 cm, under 186 cm"
    assert profile_checks(c, {**ok, "nationality": "France"})[0].startswith("France, not England")
    assert profile_checks(c, {**ok, "contract_end_date": "2031-06-30"})[0].startswith("contract runs to 2031")
    loose = SearchConstraints(position="winger", contract="gettable")
    assert profile_checks(loose, {"contract_end_date": "2031-06-30"}) == \
        ("", ["Willingness to leave can't be checked from data; contract runs to 2031-06-30"])
    assert profile_checks(c, {**ok, "international_caps": 0})[0].startswith("0 international caps")
    reason, notes = profile_checks(c, {})                    # unknown: passes, says what wasn't checked
    assert reason == "" and len(notes) == 5


def test_fallback_reads_the_new_vocabulary():
    from agents.request_parser import fallback_parse
    c = fallback_parse("a tall left-footed English centre-back, 6ft 3, not injury prone, contract running down")
    assert (c.foot, c.min_height_cm, c.nationalities, c.contract, c.durability) == \
        ("left", 190, ["England"], "expiring", "durable")
    v = fallback_parse("a winger, the best goal threat of the team, willing to leave, a full international")
    assert (v.team_role, v.contract, v.international) == ("talisman", "gettable", "capped")


# ── Follow-ups in the same chat ───────────────────────────────
def test_follow_up_rechecks_the_last_shortlist_or_excludes_it():
    from agents.scout_workflow import initial_state
    prev = {"query": "a winger at villa, 70m", "players": [{"name": "Raphinha", "team": "Barcelona"}]}
    s = initial_state("only left-footed ones", prev)
    assert s["previous_request"] == "a winger at villa, 70m" and s["seed_players"][0]["name"] == "Raphinha"
    o = initial_state("show me other options", prev)
    assert "seed_players" not in o and o["rejected"][0]["name"] == "Raphinha"
    assert initial_state("a striker") == {"user_request": "a striker"}


def test_finder_proposes_the_seeds_first_without_using_an_attempt():
    import asyncio
    from agents.player_finder import find_players
    from core.context import start_context
    start_context()
    out = asyncio.run(find_players({"constraints": {"position": "winger"},
                                    "seed_players": [{"name": "Raphinha", "team": "Barcelona"}]}))
    assert out["seeded"] and out["finder_attempts"] == 0
    assert out["proposals"][0]["name"] == "Raphinha"


def test_follow_up_merges_into_the_earlier_brief_without_gemini():
    import asyncio
    from agents.request_parser import parse_request
    from core.context import start_context
    start_context()
    out = asyncio.run(parse_request({"user_request": "only left-footed ones",
                                     "previous_request": "a centre-back for arsenal, up to 50m"}))
    c = out["constraints"]
    assert c["foot"] == "left" and c["budget_max_m"] == 50 and "centre" in c["position"]


# ── Club style from data when no coach is named ───────────────
def test_club_style_tilts_tactical_weights():
    from analysis.club_style import describe, weights_for
    possession, direct = weights_for(2, 1, 0), weights_for(-2, -1, -1)
    assert possession["xGBuildup_p90"] > direct["xGBuildup_p90"]
    assert direct["shots_p90"] > possession["shots_p90"] and direct["ea_pace"] > possession["ea_pace"]
    assert min(direct.values()) >= 0.2
    assert describe(1.9, 1.0, 0).startswith("possession-heavy, patient build-up; works the ball")
    assert describe(-2, -1, -1).startswith("direct, quick to attack; takes a lot of shots from range")


def test_named_system_wins_over_club_style():
    import asyncio
    from agents.report_writer import target_style
    from core.context import start_context
    from models.llm_schemas import SearchConstraints
    start_context()
    named = SearchConstraints(position="winger", target_team="Liverpool", tactical_system="Arne Slot 4-3-3")
    assert asyncio.run(target_style(named)) is None
    assert asyncio.run(target_style(SearchConstraints(position="winger"))) is None


def test_star_of_the_buying_club_is_judged_by_projection_there():
    import pandas as pd
    from analysis.standing import target_bar, target_rank, target_reason
    villa = pd.DataFrame({"us_id": [1, 2, 3, 4], "name": ["Watkins", "Rogers", "Buendia", "McGinn"],
                          "team": ["Aston Villa"] * 4, "gi": [0.67, 0.40, 0.38, 0.32]})
    assert target_bar(villa, "talisman") == 0.40 and target_bar(villa, "key_player") == 0.32
    assert target_rank(villa, 0.65) == 2                    # Raphinha at Villa: behind Watkins only
    assert target_rank(villa, 0.35) == 4
    assert target_rank(villa, 0.45, us_id=2) == 2           # a Villa player isn't compared with himself
    assert "would not be in their top 2 (Watkins 0.67, Rogers 0.40)" in target_reason(villa, "talisman", 0.35, "Aston Villa")


def test_star_wording_names_the_club():
    from agents.request_parser import fallback_parse
    assert fallback_parse("a winger for villa, the best goal threat of the team").team_role_club == "buying_club"
    assert fallback_parse("a winger, the star of his team").team_role_club == "his_club"


def test_form_compares_last_season_with_the_two_before():
    from analysis.form import notes, trend
    salah = [{"season": 2025, "team": "Liverpool", "minutes": 2163, "gi_p90": 0.60, "npg": 6, "npxG": 8.1},
             {"season": 2024, "team": "Liverpool", "minutes": 3392, "gi_p90": 0.97, "npg": 20, "npxG": 20.9},
             {"season": 2023, "team": "Liverpool", "minutes": 2556, "gi_p90": 1.02, "npg": 13, "npxG": 16.6}]
    t = trend(salah)
    assert round(t["change"], 2) == -0.39 and t["score"] < 5
    said = " | ".join(notes(salah, t))
    assert "Output down 39%" in said and "Minutes fell from 3,392 to 2,163" in said
    foden = [{"season": 2025, "team": "City", "minutes": 2083, "gi_p90": 0.55, "npg": 7, "npxG": 6.7},
             {"season": 2024, "team": "City", "minutes": 1770, "gi_p90": 0.59, "npg": 7, "npxG": 6.2},
             {"season": 2023, "team": "City", "minutes": 2895, "gi_p90": 0.62, "npg": 19, "npxG": 11.3}]
    assert 35 < trend(foden)["score"] < 45 and notes(foden, trend(foden)) == []   # a gentle dip, no flag
    hot = [{"season": 2025, "team": "X", "minutes": 2500, "gi_p90": 0.6, "npg": 19, "npxG": 11.3},
           {"season": 2024, "team": "X", "minutes": 2500, "gi_p90": 0.6, "npg": 9, "npxG": 9.0}]
    assert "rarely lasts" in notes(hot, trend(hot))[0]
    assert trend(salah[:1]) is None                                  # one season: nothing to compare
    assert trend([dict(salah[0], minutes=300)] + salah[1:]) is None  # too few minutes last season


def test_form_carries_a_share_of_the_score():
    from agents.report_writer import WEIGHT_SETS
    for w in WEIGHT_SETS.values():
        assert w["form"] == 0.08 and round(sum(w.values()), 6) == 1.0


def test_a_recovery_is_not_a_rise_and_rises_count_less_than_falls():
    from analysis.form import lines, trend
    s = lambda season, gi, mins=2000, **k: {"season": season, "team": "X", "minutes": mins, "gi_p90": gi, "npg": 5,
                                            "npxG": 5.0, "assists": 3, "xA": 3.0, **k}
    rashford = trend([s(2025, 0.71, 1739), s(2024, 0.56, 1435), s(2023, 0.33, 2292)])
    assert rashford["change"] > 0.6 and 65 < rashford["score"] < 80       # measured from 0.56, not the bad year
    assert trend([s(2025, 0.55), s(2024, 0.30), s(2023, 0.60)])["score"] == 50.0     # back near his old level
    up, down = trend([s(2025, 0.6), s(2024, 0.5)])["score"], trend([s(2025, 0.4), s(2024, 0.5)])["score"]
    assert up - 50 < 50 - down                                            # +20% moves less than -20%
    assert "2025-26 (first 61% of the season): X" in lines([s(2025, 0.6, share=0.614)])[0]


def _understat_page(players, played, total, season=2023, cut=None):
    esc = lambda x: json.dumps(x).replace("{", "\\x7B").replace("}", "\\x7D").replace('"', "\\x22")
    dates = [{"datetime": f"{season}-08-{10 + i:02d} 20:00:00", "isResult": i < played} for i in range(total)]
    page = f"var datesData = JSON.parse('{esc(dates)}');var playersData = JSON.parse('{esc(players)}');"
    return page[:cut] if cut else page


def test_a_cut_final_page_is_completed_from_an_earlier_whole_one():
    from forecast.data.understat_archive import _parse, merge_partial
    row = lambda i, t: {"id": str(i), "player_name": f"P{i}", "time": str(t)}
    final = _understat_page([row(1, 3000), row(2, 2500), row(3, 2000)], 10, 10)
    final = final[:final.rfind("\\x7B") + 20]                             # the Archive stops inside player 3
    april = _understat_page([row(1, 2400), row(2, 2000), row(3, 1500)], 8, 10)
    assert _parse(final)[0] is None
    rows, played = merge_partial([final, april], 2023)
    assert [(r["id"], r["time"], r["_played"]) for r in rows] == [("1", "3000", 1.0), ("2", "2500", 1.0), ("3", "1500", 0.8)]
    assert played == 0.8
    assert merge_partial([final], 2023) == (None, 0.0)                    # the lost players stay unknown: not used
    assert merge_partial([april], 2024)[0] is None                        # another season's page


def test_a_partial_season_is_judged_at_full_season_pace():
    from analysis.standing import established
    from data_sources.understat_source import UnderstatSource, filter_players
    from forecast.data.understat_history import rows_from_raw
    from forecast.table import player_seasons
    raw = [{"id": str(i), "player_name": f"P{i}", "team_title": "A", "position": "F", "time": "990", "games": "11",
            "npxG": "5", "_played": 0.5} for i in range(1, 12)]
    import pandas as pd
    ps = player_seasons(pd.DataFrame(rows_from_raw(raw, "bundesliga", 2025)))
    r = ps.iloc[0]
    assert r.minutes == 990 and r.minutes_pace == 1980                    # the real minutes are kept
    assert round(r.npxG_p90, 3) == round(5 * 90 / 990, 3)                 # rates are not scaled
    assert r.team_npxG == 110 and round(r.share_npxG, 4) == round(1 / 11, 4)
    assert established([{"minutes": 990, "pace": 1980}]) and not established([{"minutes": 990}])
    live = UnderstatSource()._normalise(raw[0], "bundesliga", 2025)
    assert live["minutes_played"] == 990 and filter_players([live], None, 1500)


REAL_FETCH = UnderstatSource._fetch_league_raw        # the offline fixture replaces it


def test_a_partial_season_is_refetched_once_understat_is_back(monkeypatch):
    from data_sources.data_cache import DataCache
    cache = DataCache(cache_dir=str(settings.cache_path))
    cache.set("understat:league:Bundesliga:2025", {"players": [{"id": "1"}], "partial": True})
    src = UnderstatSource(cache=cache, season=2025)

    async def whole(self, slug):
        return [{"id": "1"}, {"id": "2"}]
    monkeypatch.setattr(UnderstatSource, "_fetch_json_api", whole)
    monkeypatch.setattr(UnderstatSource, "site_down", "maintenance page")
    assert len(run(REAL_FETCH(src, "bundesliga"))) == 1
    monkeypatch.setattr(UnderstatSource, "site_down", None)
    assert len(run(REAL_FETCH(src, "bundesliga"))) == 2
    assert "partial" not in cache.get("understat:league:Bundesliga:2025")


def test_a_go_depends_on_the_likely_fee_not_the_market_value():
    import numpy as np
    import pandas as pd
    from agents.financial_analyst import feasibility
    from agents.report_writer import risks, verdict
    from analysis.fees import fit
    from models.scouting_report import CharacterReport, FinancialAssessment
    rng = np.random.default_rng(1)
    eng, age = rng.integers(0, 2, 600).astype(float), rng.uniform(19, 33, 600)
    d = pd.DataFrame({"english": eng, "age": age, "value": rng.uniform(15e6, 90e6, 600),
                      "ratio": np.exp(0.25 * eng - 0.04 * (age - 25) + rng.normal(0, 0.4, 600))})
    m = fit(d)
    assert 0.15 < m.coef[1] < 0.35 and m.coef[2] < 0                      # English buyers pay more, age pays less
    young, old = m.estimate(70, 22, True, 70), m.estimate(70, 31, False, 70)
    assert young["fee"] > 70 and young["chance"] < 0.5 < old["chance"] and young["low"] < young["fee"] < young["high"]
    assert m.estimate(30, 25, True, 70)["chance"] > 0.9 and m.estimate(70, 25, True)["chance"] is None
    assert fit(d.head(50)) is None                                        # too few deals: no estimate
    assert verdict(86, 2, "Tight", 0.6) == "CAUTION" and verdict(86, 2, "Moderate", 0.7) == "GO"
    assert verdict(86, 2, "Tight") == "GO"                                # no fee data: as before
    assert feasibility(70, None, 70, 0.45) == "Likely over budget" and feasibility(40, None, 70, 0.94) == "Easy"
    assert feasibility(75, None, 70, 0.9) == "Over budget"
    fin = FinancialAssessment(player_id="1", likely_fee_m=73.5, fee_low_m=43.3, fee_high_m=124.7, fee_chance=0.45)
    said = risks(CharacterReport(player_id="1", player_name="X"), fin)
    assert "about EUR 74M" in said[0] or "about EUR 73M" in said[0]


# ── natural-language dry run (Dec 2026): what a brief rules out, asks about, or can't have checked ──
from models.llm_schemas import SearchConstraints  # noqa: E402


def _parse_with(monkeypatch, request, previous="", **fields):
    from agents.request_parser import parse_request
    from core import llm

    async def fake(schema, messages, **kw):
        return SearchConstraints(**{"position": "winger", **fields})
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", "x")
    monkeypatch.setattr(llm, "structured", fake)
    return asyncio.run(parse_request({"user_request": request, "previous_request": previous}))


def test_reader_undoes_what_the_model_invents(monkeypatch):
    def c(request, previous="", **f):
        return _parse_with(monkeypatch, request, previous, **f)["constraints"]
    assert c("winger for everton, 35m", budget_max_m=35, budget_currency="GBP")["budget_max_m"] == 35      # no pound sign
    assert c("winger, 45 mill quid", budget_max_m=45, budget_currency="GBP")["budget_stated"] == "£45M"
    assert c("striker 60k budget", budget_max_m=60)["budget_max_m"] == pytest.approx(0.06)
    assert c("striker, wages under 60k a week, 60m", budget_max_m=60)["budget_max_m"] == 60
    assert c("a young cb", position="centre-back", experience="prospect", max_age=21)["max_age"] == 23
    assert c("a young cb, under 21", position="centre-back", experience="prospect", max_age=20)["max_age"] == 20
    assert c("winger under 24", max_age=24)["max_age"] == 23 and c("winger under 24", max_age=23)["max_age"] == 23
    assert c("winger under 30m, 30 or younger", max_age=30)["max_age"] == 30
    assert c("ones with more goals", min_goals=15)["min_goals"] is None
    assert c("striker with 15+ league goals", position="striker", min_goals=15)["min_goals"] == 15
    assert c("a right sided centre back", position="right-back")["position"] == "centre-back"
    follow = c("a striker instead", "a left winger for Villa", position="poacher", role="creative_winger")
    assert follow["position"] == "striker" and follow["role"] == "complete_forward"
    assert c("isnt a diva, loan", cant_check=["isnt a diva", "a loan"])["cant_check"] == ["a loan"]


def test_messages_that_need_no_search_get_an_answer(monkeypatch):
    from agents import scout_workflow
    hello = _parse_with(monkeypatch, "hello", position="any", request_kind="not_scouting")
    assert "Tell me who" in hello["reply"]
    assert "goalkeepers" in _parse_with(monkeypatch, "a keeper", position="goalkeeper")["reply"]
    assert "reply" not in _parse_with(monkeypatch, "a winger")

    async def finder(state):
        raise AssertionError("no search should start")
    monkeypatch.setattr(scout_workflow, "find_players", finder)
    _parse_with(monkeypatch, "hello", position="any", request_kind="not_scouting")
    from core import llm

    async def fake(schema, messages, **kw):
        return SearchConstraints(position="any", request_kind="not_scouting")
    monkeypatch.setattr(llm, "structured", fake)
    out = asyncio.run(scout_workflow.arun_scout("hello"))
    assert "Tell me who" in out["reply"] and out["reports"] == [] and out["notes"] == []


def test_a_greeting_does_not_use_up_the_visitors_hour():
    from api.server import RunQuota
    q = RunQuota(1, 10)
    assert q.refuse("a", 0.0) == ""
    q.give_back("a")
    assert q.refuse("a", 1.0) == "" and q.refuse("a", 2.0) and q.today == 2


def test_sides_and_second_positions():
    from analysis.brief_limits import side_of, wanted_positions
    from agents.verifier import fine_positions
    assert fine_positions("left-back") == ("Left-Back",) and fine_positions("full-back") == ("Left-Back", "Right-Back")
    assert fine_positions("right winger") == ("Right Winger", "Right Midfield")
    assert side_of("left-footed right winger") == "right" and side_of("left-footed winger") is None
    either = SearchConstraints(position="left winger", second_position="attacking midfielder")
    main, also = wanted_positions(either)
    assert "Left Winger" in main and "Attacking Midfield" in main and also is None
    both = SearchConstraints(position="left-back", second_position="right-back", must_play_both=True)
    assert wanted_positions(both) == (("Left-Back",), ("Right-Back",))


def test_what_a_brief_rules_out():
    from analysis.brief_limits import brief_notes, excluded, output_short
    c = SearchConstraints(position="winger", exclude_players=["Rashford"], exclude_clubs=["Manchester United", "Tottenham Hotspur"],
                          exclude_nationalities=["Brazil"], benchmark_player="Bukayo Saka", min_goals=10)
    assert excluded(c, "Marcus Rashford", ["Barcelona"]) and excluded(c, "Bukayo Saka", ["Arsenal"])
    assert "Manchester United" in excluded(c, "A B", ["Manchester United"]) and not excluded(c, "A B", ["Manchester City"])
    assert excluded(c, "Raphinha", ["Barcelona"], "Brazil") and not excluded(c, "Raphinha", ["Barcelona"], "Portugal")
    assert output_short(c, 6, 0) and not output_short(c, 6, 0, 0.5) and not output_short(c, 10, 0)     # half a season: 12
    assert "a loan" in brief_notes({"cant_check": ["a loan"]})[0] and brief_notes({}) == []


def _scripted(monkeypatch, constraints, finder):
    """A whole offline run with this brief and a scripted finder."""
    from agents.scout_workflow import arun_scout
    real = llm.structured

    async def structured(schema, messages, **kw):
        return constraints.model_copy(deep=True) if schema is SearchConstraints else await real(schema, messages, **kw)
    monkeypatch.setattr(llm, "structured", structured)
    return run(arun_scout("is he worth 20m, or a winger")) if finder is None else run(arun_scout("a winger, 100m"))


def test_named_players_are_judged_not_searched_for(monkeypatch, fake_gemini):
    """'Are they worth 20m?' reports on them, even one a search would drop (over budget, or 400 minutes)."""
    def never(messages, turn):
        raise AssertionError("the agent should not search")
    fake_gemini(never)
    c = SearchConstraints(position="winger", request_kind="named_players", budget_max_m=20,
                          named_players=["Dan Mercer", "Finn Hale", "Nobody Atall"])
    out = _scripted(monkeypatch, c, None)
    by = {r["player_name"]: r for r in out["reports"]}
    assert set(by) == {"Dan Mercer", "Finn Hale"} and out["finder_attempts"] == 1
    assert by["Dan Mercer"]["verdict"] == "NO-GO"                 # worth 90, asked at 20
    assert [r["name"] for r in out["rejected"]] == ["Nobody Atall"]


def test_ruled_out_players_and_clubs_never_reach_the_shortlist(monkeypatch, fake_gemini):
    from tests.conftest import submit
    names = ["Aaron Swift", "Ben Carver", "Gabriel Ortega", "Hugo Prado", "Jonas Keller", "Cole Vance"]
    fake_gemini(lambda messages, turn: submit(names))
    c = SearchConstraints(position="winger", budget_max_m=100, exclude_players=["Carver"], exclude_clubs=["Northside"],
                          max_results=2, cant_check=["a loan"])
    out = _scripted(monkeypatch, c, "agent")
    assert len(out["reports"]) == 2 and "a loan" in out["notes"][0]
    assert not {"Aaron Swift", "Ben Carver"} & {r["player_name"] for r in out["reports"]}
    assert {"Aaron Swift", "Ben Carver"} <= {r["name"] for r in out["rejected"]}


REAL_STRUCTURED = llm.structured


def test_a_busy_model_hands_over_to_the_second_one(monkeypatch):
    assert not llm.busy(llm.LLMError("request_parser cannot run (TypeError)"))
    asked = []

    class Model:
        def __init__(self, name):
            self.name = name

        def with_structured_output(self, *a, **k):
            return self

        async def ainvoke(self, messages):
            asked.append(self.name)
            if self.name == "main":
                raise RuntimeError("503 UNAVAILABLE: high demand")
            return {"parsed": SearchConstraints(position="striker"), "raw": None, "parsing_error": None}
    for k, v in {"GEMINI_MODEL": "main", "GEMINI_FAST_MODEL": "second", "LLM_MAX_RETRIES": 1, "LLM_CACHE": False,
                 "GOOGLE_API_KEY": "x"}.items():
        monkeypatch.setattr(settings, k, v)
    monkeypatch.setattr(llm, "get_chat_model", lambda model=None, temperature=0.2: Model(model))
    out = run(REAL_STRUCTURED(SearchConstraints, [], name="request_parser", temperature=0.0))
    assert out.position == "striker" and asked == ["main", "second"]


def test_a_move_between_leagues_keeps_each_spells_own_share():
    """63 minutes in a copy of 41% of Ligue 1, then a complete La Liga season: about 2,400 minutes, not 5,667."""
    import pandas as pd
    from forecast.table import METRICS, player_seasons
    base = {"us_id": "7", "name": "Mover", "season": 2025, "understat_position": "F", "games": 20, "assists": 0,
            **{m: 1.0 for m in METRICS}}
    ps = player_seasons(pd.DataFrame([
        {**base, "team": "Lyon", "league": "ligue_1", "minutes": 63, "goals": 0, "season_share": 0.41},
        {**base, "team": "Villarreal", "league": "la_liga", "minutes": 2272, "goals": 14, "season_share": 1.0}]))
    row = ps.iloc[0]
    assert row["team"] == "Villarreal" and 2400 < row["minutes_pace"] < 2450 and row["season_share"] > 0.95


def test_a_winger_who_can_play_ten_is_not_a_right_winger():
    from analysis.brief_limits import wanted_positions
    c = SearchConstraints(position="left winger", second_position="attacking midfielder", must_play_both=True)
    assert wanted_positions(c) == (("Left Winger", "Left Midfield"), ("Attacking Midfield", "Second Striker"))


def test_price_brackets_and_the_buying_clubs_bar():
    from analysis.brief_limits import below_bracket, can_play_both
    from analysis.calibre import brief_bar, club_bar
    c = SearchConstraints(position="winger", budget_min_m=40, budget_max_m=60)
    assert below_bracket(c, 12) and not below_bracket(c, 30) and not below_bracket(c, None)
    assert not below_bracket(SearchConstraints(position="winger", budget_max_m=60), 1)
    assert club_bar(1400) == 24 and club_bar(1900) == 51 and 36 < club_bar(1625) < 40 and club_bar(None) == 0

    class Service:
        def _team_row(self, team):
            return {"elo": 1781.0}
    barca = SearchConstraints(position="striker", target_team="Barcelona")
    assert brief_bar(Service(), barca) == 51
    for loose in ({"level": "squad"}, {"experience": "prospect"}, {"price_attitude": "value"}, {"target_team": None}):
        assert brief_bar(Service(), barca.model_copy(update=loose)) == 0
    assert can_play_both({"Right-Back": 0.6, "Left-Back": 0.28}, ("Left-Back",), ("Right-Back",))
    assert not can_play_both({"Left Winger": 0.57, "Right Winger": 0.43}, ("Left Winger",), ("Attacking Midfield",))


def test_no_clean_go_on_part_time_minutes():
    from agents.report_writer import not_regular, verdict
    assert verdict(75, 2, "Easy", 0.9) == "GO" and verdict(75, 2, "Easy", 0.9, regular=False) == "CAUTION"
    assert not_regular({"regular": False}) and not not_regular({"regular": True})


def test_better_than_a_named_player(monkeypatch):
    """'Better than Jackson' keeps only players who project above him in the role."""
    import pandas as pd
    from agents import player_finder, verifier
    from core.context import start_context

    async def theirs(c):
        return 0.4
    monkeypatch.setattr(verifier, "benchmark_score", theirs)

    class Service:
        def current(self):
            return pd.DataFrame({"us_id": ["1", "2"], "goals": [9, 9], "assists": [1, 1], "season_share": [1.0, 1.0]})
    df = pd.DataFrame({"us_id": ["1", "2"], "name": ["A Better", "B Worse"], "team": ["X", "Y"], "role_score": [0.9, 0.1]})
    start_context()
    c = SearchConstraints(position="striker", benchmark_player="Jackson", beat_benchmark=True)
    assert list(run(player_finder.keep_limits(df, Service(), c, 5))["name"]) == ["A Better"]


def test_every_free_model_is_tried_before_the_keyword_rules(monkeypatch):
    """The daily quota is per model: out on the first two, the third still answers, and the used-up ones are skipped."""
    asked = []

    async def once(schema, messages, *, name, model=None, temperature=0.2, hand_over=False):
        asked.append(model)
        if model != "c":
            raise llm.LLMError(f"{name}: Gemini daily quota used up")
        return SearchConstraints(position="striker")
    for k, v in {"GEMINI_MODEL": "a", "GEMINI_FAST_MODEL": "b", "GEMINI_BRIEF_FALLBACKS": "b,c"}.items():
        monkeypatch.setattr(settings, k, v)
    monkeypatch.setattr(llm, "_structured_once", once)
    monkeypatch.setattr(llm, "_out_until", {})
    assert run(REAL_STRUCTURED(SearchConstraints, [], name="x")).position == "striker" and asked == ["a", "b", "c"]
    run(REAL_STRUCTURED(SearchConstraints, [], name="x"))
    assert asked[3:] == ["c"]


def test_keyword_rules_keep_what_a_brief_rules_out(monkeypatch):
    """Out of quota, 'cheaper, and no one from barcelona' came back with two Barcelona players and no warning."""
    from agents.request_parser import fallback_parse, parse_request
    c = fallback_parse("cheaper, and no one from barcelona", "a left winger for Aston Villa, 70m")
    assert (c.position, c.target_team, c.budget_max_m, c.exclude_clubs) == ("left winger", "Aston Villa", 46.7, ["Barcelona"])
    assert len(fallback_parse("winger, not from the big six").exclude_clubs) == 6
    assert "premier_league" not in fallback_parse("striker, not from the premier league").target_leagues
    assert fallback_parse("anyone but Rashford, a winger").exclude_players == ["Rashford"]
    assert fallback_parse("compare saka and raphinha").named_players == ["Saka", "Raphinha"]
    assert fallback_parse("no brazilians, a midfielder").exclude_nationalities == ["Brazil"]

    async def down(*a, **k):
        raise llm.LLMError("daily quota")
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", "x")
    monkeypatch.setattr(llm, "structured", down)
    from analysis.brief_limits import brief_notes
    out = run(parse_request({"user_request": "a striker, 50m"}))
    assert "keyword rules" in brief_notes(out["constraints"])[0]


def test_a_preferred_nationality_is_not_a_condition():
    from agents.verifier import profile_checks
    c = SearchConstraints(position="centre-back", nationalities=["France"])
    assert profile_checks(c, {"nationality": "Spain"})[0]
    refused, notes = profile_checks(c.model_copy(update={"nationality_optional": True}), {"nationality": "Spain"})
    assert not refused and "preferred France" in notes[0]


def test_models_own_top_names_are_checked_with_the_agents(monkeypatch, fake_gemini):
    """The agent never proposed Harry Kane to Barcelona; the model's ranking had him first."""
    from agents import player_finder
    from models.player_data import ProposedCandidate
    from tests.conftest import submit

    async def picks(c, n, exclude):
        assert "aaron swift" in exclude
        return [ProposedCandidate(name="Gabriel Ortega", reason="model")]
    monkeypatch.setattr(player_finder, "model_picks", picks)
    fake_gemini(lambda messages, turn: submit(["Aaron Swift"]))
    state = {"constraints": SearchConstraints(position="winger").model_dump()}
    out = run(player_finder.find_players(state))
    assert [p["name"] for p in out["proposals"]] == ["Aaron Swift", "Gabriel Ortega"] and "plus 1" in out["messages"][0]
    state = {"constraints": SearchConstraints(position="winger", price_attitude="value").model_dump()}
    assert len(run(player_finder.find_players(state))["proposals"]) == 1       # a bargain hunt keeps the agent's list


def test_styles_named_without_a_coach():
    from analysis.tactical_fit import system_key
    assert system_key("deep block and counter-attack") == "conte" and system_key("Klopp gegenpressing") == "slot"
    assert system_key("Guardiola possession") == "guardiola" and system_key(None) == "general"


def test_an_overloaded_model_gets_one_try_when_another_waits():
    tries = []

    async def slow():
        tries.append(1)
        raise asyncio.TimeoutError()
    with pytest.raises(llm.LLMError) as e:
        run(llm.with_retries(slow, "x", attempts=3, hand_over=True))
    assert len(tries) == 1 and llm.busy(e.value)


def test_no_waiting_for_models_known_to_be_out(monkeypatch):
    for k, v in {"GEMINI_MODEL": "a", "GEMINI_FAST_MODEL": "b", "GEMINI_BRIEF_FALLBACKS": ""}.items():
        monkeypatch.setattr(settings, k, v)
    now = time.monotonic()
    monkeypatch.setattr(llm, "_out_until", {"a": now + 3000, "b": now + 60})
    assert llm.model_chain() == ["b"]                       # b is only busy
    monkeypatch.setattr(llm, "_out_until", {"a": now + 3000, "b": now + 3000})
    assert llm.model_chain() == []
    with pytest.raises(llm.LLMError, match="quota"):
        run(REAL_STRUCTURED(SearchConstraints, [], name="x"))


def test_keyword_rules_read_a_price_range():
    from agents.request_parser import fallback_parse
    c = fallback_parse("premier league winger, 40 to 60 million")
    assert (c.budget_min_m, c.budget_max_m) == (40, 60)
    assert fallback_parse("a striker aged 24 to 29, 30m").budget_min_m is None


@pytest.mark.parametrize("brief, want", [
    ("young cb, french preferably, budget thirty five million",
     {"position": "centre-back", "budget_max_m": 35, "experience": "prospect", "nationalities": ["France"], "nationality_optional": True, "max_age": None}),
    ("give me 5 strikers under 40 million who are better than Jackson",
     {"max_results": 5, "max_age": None, "budget_max_m": 40, "benchmark_player": "Jackson", "beat_benchmark": True}),
    ("striker, any league apart from ligue 1, not more than 45 mil", {"target_leagues": ["bundesliga", "la_liga", "premier_league", "serie_a"], "budget_max_m": 45}),
    ("we have enough wingers, need a holding midfielder, 23 to 27", {"position": "defensive midfielder", "min_age": 23, "max_age": 27, "budget_max_m": None}),
    ("a striker, budget 60m, must be 1.85m or taller", {"min_height_cm": 185, "budget_max_m": 60}),
    ("a real focal point up front, 60k", {"target_team": None, "position": "striker", "budget_max_m": 0.06}),
    ("u21 cm on loan", {"max_age": 20, "position": "midfielder", "cant_check": ["on loan"]}),
    ("whats the weather in goa", {"request_kind": "not_scouting"}),
    ("find me a player", {"request_kind": "search", "position": "any"}),
])
def test_keyword_reader(brief, want):
    from agents.brief_rules import fallback_parse
    got = fallback_parse(brief).model_dump()
    assert {k: got[k] for k in want} == want


def test_keyword_reader_lays_a_follow_up_over_the_brief():
    from agents.brief_rules import fallback_parse
    before = "a left winger for Aston Villa, under 25, 70m"
    c = fallback_parse("raise it to 100m, and age doesnt matter", before)
    assert (c.position, c.target_team, c.budget_max_m, c.max_age) == ("left winger", "Aston Villa", 100, None)
    assert fallback_parse("a striker instead", before).position == "striker"


def test_small_talk_asks_no_model(monkeypatch):
    from agents.request_parser import parse_request

    async def never(*a, **k):
        raise AssertionError("asked Gemini about 'hello'")
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", "x")
    monkeypatch.setattr(llm, "structured", never)
    assert "Tell me who" in run(parse_request({"user_request": "hello!"}))["reply"]
