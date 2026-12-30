# AI Scout: Technical Documentation

> A scouting system for big-five-league football. You type a brief in plain English. It returns a ranked shortlist of real players, checked against real data, with a GO / CAUTION / NO-GO verdict for each. Nothing in it costs money: free data sources, free-tier Gemini, open-source libraries.

*Last checked against the code and a live run: 20 December 2026 (branch `pr1`, commit `17607f0`).*

---

## Contents

1. [Status today](#1-status-today)
2. [What it does](#2-what-it-does)
3. [Two ways in](#3-two-ways-in)
4. [Architecture](#4-architecture)
5. [The steps, one by one](#5-the-steps-one-by-one)
6. [The forecast model](#6-the-forecast-model)
7. [Data sources](#7-data-sources)
8. [Reliability, cost and tracing](#8-reliability-cost-and-tracing)
9. [Tests and evals](#9-tests-and-evals)
10. [Running it](#10-running-it)
11. [Project structure](#11-project-structure)
12. [Proposed changes](#12-proposed-changes)

---

## 1. Status today

### After the fixes (20 December 2026)

Same brief, *"inverted winger for Slot's Liverpool 4-3-3, under 25, budget 60M"*, before and after:

| | First run | After fixes |
|---|---|---|
| Reports | **0** | **10** |
| Who chose the players | Agent, then rate-limited into the fixed baseline search | **The agent** (7 tool calls, submitted on its own) |
| Agent picks the verifier confirmed | 0 of 20 | **10 of 10** |
| Smallest sample in the shortlist | — | 606 minutes (floor: 600) |
| News checks | — | Working (`gemini-3.5-flash-lite`) |
| Tests | 129 passed | **154 passed** |

What changed, all without paid services:

| Problem | Fix |
|---|---|
| No Understat data for 2026-27 → every player "not found" | Falls back to the newest saved season per league (up to 2 back), labels every row with its season, and lists the fallback under "Degraded steps" ([understat_source.py](data_sources/understat_source.py)) |
| Agent ran out of turns without submitting | Reminder three turns before the end; on the last turn only `submit_candidates` is offered and a tool call is required ([player_finder.py](agents/player_finder.py)) |
| Gemini 429s after ~8 s of retrying | Calls paced to 12/min per model; a 429 that says "retry in 33 s" is waited out, up to 65 s ([llm.py](core/llm.py)) |
| `gemini-2.5-flash-lite` closed to new keys (404) | Fast model is now `gemini-3.5-flash-lite`; a model closed to the key falls back to the main model |
| Gemini set `min_minutes` to 0 → 97-minute cameos topped the list | Floor of 600 minutes (`MIN_MINUTES_FLOOR`) |
| Model filtered on age at season start, verifier on age today → half the picks rejected | The agent's role search filters on age today (`age_on`) |
| "too old (22)" when the max age is 22 | Ages compared and printed in whole years everywhere |
| Transfermarkt 403 | Age, value, contract and agent come from the CC0 dataset; injuries are reported as unknown, not silently "low risk" |
| A refusing site (Transfermarkt, FUTWIZ) cost a round trip per player | After a 401/403 the host is skipped for 10 minutes |
| Model needs `pyarrow`; `--check` crashed when piped | `pyarrow` added to `requirements.txt`; UTF-8 console output |
| Arsenal brief recommended Mikel Merino, already an Arsenal player | Verifier rejects anyone already at the buying club ("already plays for Arsenal") |
| "Pape Sarr" not found as "Pape Matar Sarr" → value guessed at €56.5M, wrongly over budget | A name contained in the dataset's name is accepted when the club matches too (real value €30M) |

Still open: the verifier takes up to two minutes (forecast projections per candidate), `forecast.predict find` takes over three, there is no injury data, and the Bundesliga and Ligue 1 shortlists use 2024-25 numbers. See [section 12](#12-proposed-changes).

### First check (before the fixes)

| Check | Result |
|---|---|
| Offline tests (`pytest -q`) | **129 passed** (2 min 37 s) |
| Live pipeline, sample brief *"inverted winger for Slot's Liverpool 4-3-3, under 25, budget 60M"* | **Ran, but returned 0 reports.** All 20 proposed players were rejected as "not found in top-5 league data for 2026" |
| Offline search, *"replace Saka, under 23, outside the Premier League, hidden gems"* | **Works** (2025-26 data). Parsed correctly; 7 players, led by Jesús Rodriguez (Como), Bouanani (Stuttgart) and Ben Seghir (Leverkusen); the scout's own picks were checked against the data. Slow: 3 min 23 s. One bug: two scout picks were flagged "too old (22)" under a max age of 22 (fractional age compared, whole age printed) |
| understat.com | **Down.** Every URL returns HTTP 200 with a "We will come back soon" page |
| Transfermarkt live search | **Blocked.** HTTP 403 on every player lookup |
| FBref | **Blocked.** HTTP 403 to scripts. It also lost its Opta data in January 2026 |
| api.clubelo.com | **Not responding** (timed out). The build already falls back to Elo computed from results |
| premierleague.com stats API | **Working.** The 2026-27 season is there, with 125 Opta counters per player |
| legaseriea.it stats API | **Working** |
| Transfermarkt open dataset (CC0) | **Working.** Last updated 5 September 2026 |
| football-data.co.uk results | **Working** |
| Gemini free tier | **Rate-limited mid-run.** 15 requests a minute per model. The finder hit the limit on its third attempt and fell back to the baseline search |
| Saved forecast model | **Loads under system Python, fails in `venv`.** It needs `pyarrow`, which `requirements.txt` doesn't list. The `venv` is also missing `pyreadr` |
| `python main.py --check` | **Crashes when its output is piped** on Windows (emoji vs. the cp1252 console encoding) |

### Why the live run returned nothing

1. The season is picked from today's date, so it is 2026 (2026-27). Understat has been down since before that season's data was cached, so the cache has nothing for 2026, and the verifier can't find anyone.
2. The stale-cache fallback only returns an older copy of *the same season*. It never falls back to the last season it does have (2025 for EPL, La Liga and Serie A; 2024 for the Bundesliga and Ligue 1).
3. On a 429, the retry waits at most 8 seconds. Google's error says how long to wait (33–35 s here), and the code doesn't read it.

All three are fixed (see above).

---

## 2. What it does

Given a brief such as:

```
Find an inverted winger for Slot's Liverpool 4-3-3, under 25, budget 60M
```

the pipeline:

1. reads the brief into typed constraints (role, system, budget, max age, leagues, benchmark player, target club)
2. lets one Gemini agent search real league data with tools and propose players
3. checks every proposed name against real data and the constraints, and sends the agent back with the reasons when too few pass
4. runs background checks (injuries, news, discipline) and financial checks (value, contract, wages, feasibility) in parallel
5. scores each player with fixed formulas, projects next season with a fitted model, and writes a short summary per player

**The rule the whole design follows: the LLM proposes, the data decides.** The LLM never supplies a statistic. Any name it suggests that can't be matched to a real player record is rejected, with the reason recorded.

---

## 3. Ways in

The project has two engines and a website. The engines share the data and the model, but not the brief parser.
The website ([section 10.1](#101-the-website)) runs the pipeline, the same graph as `main.py`.

| | `python main.py "…"` | `python -m forecast.predict find "…"` |
|---|---|---|
| What it is | The full LangGraph pipeline | A direct search over the saved forecast model |
| Brief schema | `SearchConstraints` (9 fields) | `BriefSpec` (about 35 fields: player to replace, style reference, side, squad role, partner, penalty taker, "hidden gem", and more) |
| Parser | Gemini, with a keyword fallback | Gemini, with a 1,174-line rule-based fallback ([forecast/brief.py](forecast/brief.py)) |
| Needs live data | Yes: current-season Understat, Transfermarkt, news | No: runs from the saved model |
| Output | Scored reports with verdicts and summaries | A ranked shortlist with projections, role scores and value gaps |

`forecast.predict` has more commands: `player` (one player's projection, with what-ifs for age, minutes and club), `role`, `roles` and `clubs`.

---

## 4. Architecture

```mermaid
flowchart TD
    U["Brief in plain English"] --> P["request_parser<br/>one Gemini call → SearchConstraints<br/>(keyword fallback)"]
    P --> F["player_finder<br/><b>the one agent</b><br/>Gemini + data tools, ≤ 8 turns"]
    F --> V{"verifier<br/>deterministic checks"}
    V -- "fewer than 5 verified<br/>and attempts left (max 3)<br/>rejections fed back" --> F
    V --> B["background_checker<br/>injuries, news, cards"]
    V --> FA["financial_analyst<br/>value, contract, wages"]
    B --> R["report_writer<br/>scores, similarity,<br/>one batched summary call"]
    FA --> R
    R --> O["Ranked reports<br/>GO / CAUTION / NO-GO"]

    FS[("Forecast service<br/>saved model + ChromaDB style index")] -.-> F
    FS -.-> V
    DS[("Data sources<br/>Understat · Transfermarkt · FUTWIZ · Serper")] -.-> F
    DS -.-> V
    DS -.-> B
    DS -.-> FA
```

### Which steps are agents

An *agent* is an LLM running in a loop that chooses its own next action. Only one step works that way.

| Step | Kind | Who decides what happens next |
|---|---|---|
| `request_parser` | One structured LLM call | The code |
| `player_finder` | **Agent** (tool-calling loop) | **The model**: which tools to call, in what order, when to stop |
| `verifier` | Deterministic function | The code (it can send work back to the finder, but under a fixed rule) |
| `background_checker` | Function + one LLM call per player | The code |
| `financial_analyst` | Pure Python, no LLM | The code |
| `report_writer` | Formulas + one batched LLM call | The code |

This is deliberate. Parsing, checks and scoring have a known shape, so fixed code is cheaper, faster, testable and repeatable. Open-ended search is the one place where model judgement pays off, so that is the only agent, and the verifier and a step cap keep it in check.

### Graph state

[models/workflow_state.py](models/workflow_state.py). Each node returns only the keys it changed.

| Key | Written by | How updates combine |
|---|---|---|
| `constraints` | parser | overwrite |
| `proposals`, `finder_attempts` | finder | overwrite |
| `candidates` | verifier | overwrite |
| `rejected` | verifier | append (fed back to the finder) |
| `character_reports`, `financial_assessments` | the parallel checks | dicts merged by `player_id`, so the two branches never collide and results are never joined by list position |
| `scouting_reports` | report writer | overwrite |
| `messages`, `errors` | any node | append |

Live objects (data-source clients, the per-run fetch memo, the trace) are kept in a `ContextVar` ([core/context.py](core/context.py)), not in graph state. The memo means a player's Transfermarkt profile is fetched once per run, even though three steps ask for it.

---

## 5. The steps, one by one

### 5.1 `request_parser`: brief → `SearchConstraints`

[agents/request_parser.py](agents/request_parser.py). One Gemini call bound to a pydantic schema: `position`, `tactical_system`, `budget_max_m`, `max_age` ("under 25" means 24), `benchmark_player`, `key_attributes`, `target_leagues`, `min_minutes` (default 600), `role` (one of the model's role profiles) and `target_team`. The schema also holds what a brief rules out (players, clubs, countries), a second position, goal counts, height, a price range and how many names to return. Parts the data can't answer (wages, loans, other leagues) go into `cant_check` and are shown to the user.

`request_kind` decides what happens next: `search`; `named_players` ("is Palmer worth 120m?") reports on those players only; `not_scouting` ("hello") gets a reply and no search.

If the main model is overloaded or out of quota, the other free models are tried in turn. If none answers, or there is no key, the keyword reader ([agents/brief_rules.py](agents/brief_rules.py)) runs, and the page says so.

### 5.2 `player_finder`: the agent

[agents/player_finder.py](agents/player_finder.py). Gemini gets these tools:

| Tool | Backed by | Returns |
|---|---|---|
| `find_role_candidates` | forecast service | Players whose style fits a role, projected to the target club, ranked by role score, with value gap |
| `project_player` | forecast service | One player's next-season projection at a club, with an 80% range |
| `search_league_players` | Understat (current season) | Top players in a league and role, sorted by a chosen metric |
| `get_player_stats` | Understat | One player's season stats |
| `get_market_profile` | Transfermarkt | Age, value, contract |
| `submit_candidates` | — | The final list; ends the loop |

The prompt tells it to chase value, not famous names: if the candidates are all expensive, search again cheaper or younger. Independent tool calls in one turn run concurrently. The loop is capped at 8 turns. On attempts 2 and 3 it is told which earlier names were rejected and why.

The model's own top-ranked names are checked alongside the agent's, except on bargain briefs.

**Fallback:** with no key, or if the agent fails or never submits, a baseline search runs instead: the model's top role scores, or the top xGChain/90 when no model is built.

### 5.3 `verifier`: the critic

[agents/verifier.py](agents/verifier.py). Each proposed name must pass, in order:

```
found in current-season Understat → enough minutes → plays the role → in a target league
→ age ≤ max (Transfermarkt age, else the agent's claim, flagged) → not already at the buying club
→ value ≤ budget, and inside a stated price range → nothing the brief rules out (analysis/brief_limits.py)
→ good enough for the buying club (calibre bar from 689 past signings)
```

Survivors become `Candidate` records with league-adjusted per-90 stats and, when the model is built, a projection and role score. If fewer than 5 survive and attempts remain, the graph goes back to the finder. The pool is capped at 10.

### 5.4 `background_checker` (runs in parallel with 5.5)

[agents/background_checker.py](agents/background_checker.py).

- **Injury risk (0–10)** from Transfermarkt injury history: more than 180 days missed → 9, more than 90 → 7, more than 45 → 5, more than 14 → 3, otherwise 1. Add 2 for 3 or more soft-tissue injuries.
- **News:** Serper searches for character, injury and transfer stories. Gemini Flash-Lite reads up to 8 snippets, passed in as delimited data, and returns an attitude score, discipline issues, maturity, dressing-room presence and concerns.
- **Cards:** −1.5 attitude per red card, −1 for more than 8 yellows.

### 5.5 `financial_analyst`

[agents/financial_analyst.py](agents/financial_analyst.py). Pure Python: market value (Transfermarkt, or a stats-based estimate **flagged as an estimate**), years left on the contract, a wage estimate, value for money (0–100) and feasibility against the budget.

### 5.6 `report_writer`

[agents/report_writer.py](agents/report_writer.py), with scoring in [analysis/tactical_fit.py](analysis/tactical_fit.py).

| Component | Weight | Source |
|---|---|---|
| Tactical fit | 30% | System weight vector (Slot, Guardiola, Arteta, Conte, general) over the features that have data. Missing features are dropped and the weights renormalised, and the report shows **coverage** |
| Statistical rating | 25% | Position-specific weights; replaced by the model's role score when the model is built |
| Character | 20% | Attitude score × 10 |
| Value for money | 15% | From the financial analyst |
| Fitness | 10% | (10 − injury risk) × 10 |

**Verdict:** GO at 70+ with injury risk under 5; CAUTION at 50+; NO-GO below 50 or over budget.

Each report also lists strengths, weaknesses, risks, similar players in the pool (ChromaDB cosine similarity), similarity to the benchmark player, and a 3–4 sentence summary. All summaries come from **one** batched Gemini call that only receives the computed facts.

---

## 6. The forecast model

The model behind `find_role_candidates`, `project_player` and `forecast.predict`. Built by `python -m forecast.build` and saved to `.cache/forecast/service.pkl`.

### 6.1 Projection

For player *i*, metric *m* (per 90), next season at club *t*:

```
ŷ = θ · (1 + λ[league change, m, position group]   league effect
         + β_m · ΔElo / 100                       team strength
         + γ_m · Δusage                           change in his share of the team's output
         + a_m · age_step(position group, age)    age curve
         + d_m · trend / θ)                       his own trajectory
```

- **θ (ability):** his recent per-90 history, weighted toward recent seasons and pulled toward his position group's average (empirical Bayes, with the pull strength fitted per metric).
- **League effects:** one per metric, plus a more heavily penalised adjustment per position group (weighted ridge).
- **Ranges:** an 80% interval whose width depends on minutes. Expected minutes come from a separate model.
- **Metrics:** npxG, xA, shots, key passes, xGChain, xGBuildup. Covers the big five, 2014-15 onward.

### 6.2 Does it work? The backtest

[forecast/backtest.py](forecast/backtest.py). The model is refitted on past seasons only and predicts each later season (test seasons 2022–2025). Each term is added one at a time and kept only if it lowers out-of-sample error. Latest report: [evals/results/backtest_2026-11-23.md](evals/results/backtest_2026-11-23.md).

| Error vs. "same as last season" (lower error = positive %) | All players | Changed club | Changed league |
|---|---|---|---|
| Hand-set league coefficients (the old v2 approach) | −2.2% | −6.3% | −12.2% |
| Ability only (shrunk history) | +13.9% | +16.1% | +16.3% |
| Full model | **+15.8%** | **+20.9%** | **+21.1%** |

80% intervals cover 80–84% of outcomes, so they are well calibrated. The minutes model beats "same minutes as last season" by roughly 15–18%.

Two honest readings of this table:

- The old hand-set league coefficients were **worse than doing nothing**. Fitting the model was worth it.
- Most of the gain comes from shrinking each player's history toward his position's average. League, team, style, usage, age and trend together add about 2 more points overall, and about 5 for players who move club. Those movers are exactly the ones a scout cares about.

### 6.3 Roles, style and value gap

[forecast/roles.py](forecast/roles.py) defines 14 role profiles: poacher, complete forward, target forward, pressing forward, inside forward, creative winger, no.10, box-to-box, deep-lying playmaker, ball-winner, attacking and defensive full-back, ball-playing and stopper centre-back.

A player's *style vector* is the shape of his output with the level removed, centred on his position's average. Role search finds the closest styles through a ChromaDB index (with a numpy fallback), projects them to the target club, and ranks them by role score. The **value gap** shows how cheap a player looks for his projected output; that is how "hidden gem" searches work.

Defensive, duel and progression rates (tackles, interceptions, aerials, progressive passes and carries, take-ons…) come from free Opta-based sources (see [section 7](#7-data-sources)). They are observed rates, not projected ones, because free coverage is too short for the season-pair model.

### 6.4 Hidden-gem backtest

[evals/hidden_gem_backtest.py](evals/hidden_gem_backtest.py). For each cutoff season from 2019-20 to 2022-23, the model is refitted on what was known then. It then picks 10 players aged 23 or under, worth €15M or less, from outside each league's top four, and is compared against "best last season", "most expensive" and random picks. Outcomes are checked over the next two seasons: top-quarter performer, big move, value doubled. An LLM-only shortlist is left out on purpose: a model trained on later seasons already knows who broke out.

---

## 7. Data sources

| Source | Used for | Key? | Status 20 Dec 2026 | If it fails |
|---|---|---|---|---|
| **Understat** (live) | Current-season xG family: minutes, goals, assists, npxG, xA, shots, key passes, xGChain, xGBuildup, cards | No | ❌ Maintenance page | Newest cached season per league: 2025-26 (PL, La Liga, Serie A), 2024-25 (Bundesliga, Ligue 1) |
| Understat history (cache + Internet Archive) | Seasons 2014-15 to 2025-26 for the model | No | ✅ Cached (gaps: Serie A 2014/16, Ligue 1 2014–16; part-season copies: La Liga 2023, Serie A 2022, Bundesliga 2025, Ligue 1 2025) | Past seasons are kept forever |
| **Transfermarkt** live scraper | Age, value, contract, agent, injuries at run time | No | ❌ HTTP 403 | The CC0 dataset for age, value, contract, agent; injuries reported as unknown |
| Transfermarkt open dataset (dcaribou, CC0) | Birth dates, positions, values, transfers, lineups for the model | No | ✅ Updated 5 Sep 2026 | Cached on disk |
| **premierleague.com** API (Opta) | PL defensive, duel and passing counters, 2008-09 onward | No | ✅ 2026-27 live | GitHub CSV mirror |
| **legaseriea.it** API (Opta) | Serie A counters, recent seasons | No | ✅ | FBref copy |
| FBref tables via worldfootballR_data (Opta) | Big-five defensive and progression data, 2017-18 to 2023-24 | No | ✅ Frozen (FBref lost Opta in Jan 2026) | — |
| ClubElo | Team strength | No | ❌ Timed out | Elo computed from football-data.co.uk results (used for the current build) |
| football-data.co.uk | Match results back to the 1990s | No | ✅ | — |
| FUTWIZ (EA FC) | Pace, dribbling, passing, defending, physical | No | ❌ HTTP 403 | Ignored; host skipped for 10 min after the first refusal |
| Serper.dev | News for background checks | Free tier | ✅ Key set | Card counts only |
| Google Gemini | Parsing, the agent, news reading, summaries | Free tier | ✅ Paced to 12 requests/min per model (limit 15) | Keyword parser, baseline search, template summaries |

All HTTP responses go through a SQLite TTL cache ([data_sources/data_cache.py](data_sources/data_cache.py), `.cache/scout_cache.db`). Licences: premierleague.com and legaseriea.it restrict automated collection and republishing. Personal research is fine; don't publish their raw data.

Gaps that matter: La Liga, the Bundesliga and Ligue 1 have **no free current-season player data** in the project at all, and no defensive data after 2023-24.

---

## 8. Reliability, cost and tracing

- **Structured output everywhere** ([core/llm.py](core/llm.py)): every LLM call is bound to a pydantic schema. Invalid output counts as a failure and is retried.
- **Retries:** exponential backoff with jitter, up to 3 attempts, 60 s timeout. A daily quota or a missing model fails fast. A broken install fails once with a hint instead of retrying.
- **Graceful degradation:** every failed step records an error and falls back. Errors are printed under "Degraded steps" rather than looking like an empty result.
- **Concurrency:** per-player work uses `asyncio.gather` under a shared limit of 5. The two checks run as parallel graph branches.
- **Cost controls:** one batched summary call, Flash-Lite for news, an LLM response cache keyed by (model, schema, messages), one shared client per model.
- **Tracing:** every run prints total time, time per step, LLM calls, cache hits, retries, tokens, estimated cost, tool calls and source requests. The sample run: 40 s, 17 LLM calls, ~29k input / 3.5k output tokens, about $0.017 at paid rates (free on the free tier), 63 tool calls.

---

## 9. Tests and evals

**Tests** (`pytest -q`, 223 offline tests, all passing): fictional fixture data, a fake Gemini, and synthetic league history with known true parameters. They cover the web API's event stream, id-based joins and no duplicate reports, each node running once, hallucinated names being rejected, the retry loop and its cap, constraint checks, one Transfermarkt fetch per player, LLM outages, the LLM layer (retries, validation, cache, cost), the parsers and scoring maths, and that the forecast fit recovers known effects without training on its test season. CI runs them on every push ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

**Evals** ([evals/run_evals.py](evals/run_evals.py)):

| Suite | Measures |
|---|---|
| `parse` | Field accuracy on golden queries: role family, age, budget, system, leagues, benchmark |
| `pipeline` | Schema validity, unique rate, constraint pass rate, **acceptance rate** (how many agent proposals survive the verifier; low means it is inventing or misfitting players), attempts, latency, calls, tokens, cost |
| `--judge` | LLM-as-judge faithfulness (1–5) of each summary against the facts it was given |
| [brief_eval.py](evals/brief_eval.py) | The brief parser on [briefs.json](evals/briefs.json) and a held-out set |
| [vocabulary_eval.py](evals/vocabulary_eval.py) | Reading of plain-language briefs, three sets: 65/66, 45/45 and 24/25 (held out) fully right with Gemini. `--rules` scores the keyword reader: 13/25 on the held-out set when first run |
| [hidden_gem_backtest.py](evals/hidden_gem_backtest.py) | See [6.4](#64-hidden-gem-backtest) |

The golden set includes a prompt-injection query. A manual GitHub Action ([evals.yml](.github/workflows/evals.yml)) runs the evals with a repository secret.

---

## 10. Running it

```powershell
pip install -r requirements.txt
copy .env.example .env         # add GOOGLE_API_KEY, optionally SERPER_API_KEY
```

```powershell
python main.py --check
python main.py "Box-to-box midfielder for Arteta's Arsenal, max 50M"
python main.py --format json "Striker under 23 from La Liga or Bundesliga"
python main.py --graph         # print the graph as Mermaid
```

```powershell
python -m forecast.build                       # fetch, backtest, fit, save
python -m forecast.build --elo results         # Elo from results instead of ClubElo
python -m forecast.data.understat_archive      # rebuild Understat history from the Internet Archive
python -m forecast.data.understat_archive --partial   # fill what is still missing from in-season copies
python -m forecast.predict find "replace Saka, under 23, outside the Premier League, hidden gems"
python -m forecast.predict player "Bukayo Saka" --to "Real Madrid"
```

Key settings ([config.py](config.py), env or `.env`): `GEMINI_MODEL` (default `gemini-2.5-flash`), `GEMINI_FAST_MODEL` (`gemini-3.5-flash-lite`), `FINDER_MAX_TOOL_STEPS` (8), `FINDER_MAX_ATTEMPTS` (3), `MIN_VERIFIED_CANDIDATES` (5), `MAX_CANDIDATES` (10), `MAX_CONCURRENCY` (5), `LLM_MAX_RETRIES` (3), `LLM_TIMEOUT_S` (60), `LLM_REQUESTS_PER_MINUTE` (12), `MIN_MINUTES_FLOOR` (600), `UNDERSTAT_FALLBACK_SEASONS` (2), `HTTP_REFUSED_PAUSE_S` (600), `LLM_CACHE`, `ENABLE_FORECAST`, `UNDERSTAT_SEASON` (defaults to the season that started most recently in August).

### 10.1 The website

```powershell
python -m api.server           # http://127.0.0.1:8000
```

Four pages, plain HTML, CSS and JavaScript modules in [web/](web), with no build step:

| Page | What it does |
|---|---|
| Scout ([index.html](web/index.html)) | Opens as a plain chat box. On send, the box glides to the bottom and a run panel appears: the graph lights up step by step while a log lists each tool call the agent makes and each name the verifier accepts or rejects. When the run ends, the panel folds away, a written answer types out, and player cards rise in. Clicking a card shows the score breakdown and a pitch with every position he has started in, sized by share of starts. CSV and JSON downloads. |
| Report ([report.html](web/report.html)) | One player in full: score ring, why the agent picked him, score breakdown, pitch, next-season forecast with 80% ranges against last season, stats, strengths and weaknesses, money, character, sources. "Save as PDF" uses a print stylesheet. |
| Shortlist ([shortlist.html](web/shortlist.html)) | Every starred player across runs, in a sortable table with the pitch, CSV and JSON export. Kept in the browser. |
| How it works ([how.html](web/how.html)) | The pipeline as an animated graph, which steps are agents, the backtest, data sources and known limits. |

The background is a faint pitch with players' runs drifting across it. It speeds up while a run works and sweeps once when results arrive. It respects the OS reduced-motion setting; set `localStorage["scout.motion"] = "on"` to force animation anyway. Light and dark themes follow the OS until toggled.

**Live or demo.** With `GOOGLE_API_KEY` set, a search runs the real pipeline and streams it from `POST /api/scout` as server-sent events (`node_start`, `node_end`, `agent_tool`, `agent_submit`, `verify`, then `result`), produced by `astream_scout` in [scout_workflow.py](agents/scout_workflow.py). Without a key, or opened with no server at all, the page replays a recorded real run from [web/demo/](web/demo), at a quicker pace, and says so. Record new ones with `python -m api.demo <id> "<brief>"`. One run at a time: a second request gets HTTP 429, because two runs would share the free tier's rate limit.

---

## 11. Project structure

```
main.py                     CLI for the pipeline
config.py                   settings (env / .env)
api/
  server.py                 FastAPI: the website, /api/health, /api/scout (SSE)
  demo.py                   record a real run for the site's demo mode
web/                        the website: index, report, shortlist, how; assets/; demo/ (recorded runs)
agents/
  scout_workflow.py         the LangGraph graph and run entry points
  request_parser.py         brief → SearchConstraints
  brief_rules.py            keyword reader for when no Gemini model can answer
  player_finder.py          the tool-calling agent + baseline search
  verifier.py               deterministic critic + loop routing
  background_checker.py     injuries, news, character
  financial_analyst.py      value, contract, wages, feasibility
  report_writer.py          scoring, similarity, batched summaries
core/
  llm.py                    shared client, structured output, retries, cache, accounting
  context.py                per-run data sources, concurrency limit, fetch memo
  tracing.py                per-run spans, tokens, cost
data_sources/               understat, transfermarkt, ea_fc_ratings, news_search, data_cache
analysis/                   tactical_fit, league_normalizer, player_comparison,
                            metrics_calculator (xT helpers: tested, unused, needs event data)
models/                     pydantic schemas: LLM I/O, candidates, reports, graph state
forecast/
  data/                     Understat history + archive, Transfermarkt dataset, ClubElo,
                            results Elo, premierleague.com, legaseriea.it, FBref, Bzzoiro probe
  table.py  model.py        player-season table; projection + minutes models
  backtest.py               rolling backtest and ladder report
  roles.py  index.py        role profiles, style vectors, value gap; ChromaDB index
  service.py                what the agent calls: candidates() and project()
  brief.py                  rule-based brief reader → BriefSpec
  build.py  predict.py      CLIs: build the model; query it
  synthetic.py              generated history with known answers
evals/                      golden queries, brief sets, eval runner, hidden-gem backtest
tests/                      offline tests with fixtures and a fake Gemini
```

---

## 12. Proposed changes

Ordered by how much they help, for the least work. Constraint throughout: **no paid data, no paid APIs.**

### 12.1 Fix the live run (small, do first)

**Done on 20 December 2026**, except batching the news calls; see [section 1](#1-status-today).

| Problem | Change |
|---|---|
| 0 reports when the current season isn't cached | **Ground on the latest season available per league,** not the calendar season. If 2026 is missing, use 2025, say so in each report ("data: 2025-26, Understat"), and lower confidence. |
| 429 retries give up after ~8 s | Read Google's `retryDelay` and wait that long. Better: a **run-wide request budget**, a token bucket at about 12 requests a minute, so the run paces itself instead of crashing into the limit. |
| News analysis makes one call per player | Read all players' news in **one batched call**, like the summaries already are. That cuts up to 10 calls per run. |
| Saved model needs `pyarrow` | Add `pyarrow` to `requirements.txt`, and save tables in a format that doesn't depend on pandas' string backend. |
| `--check` crashes when piped | `sys.stdout.reconfigure(encoding="utf-8")` at startup. |
| "too old (22)" when the max age is 22 | Compare ages the same way in the scout-picks check as in the model's list (whole years), or print the fractional age. |
| `forecast.predict find` takes over 3 minutes | Profile it first (it used about 2.5 CPU-minutes and 590 MB). Anything rebuilt per query, such as the style index or derived tables, should be built once by `forecast.build` and loaded. A frontend needs answers in seconds. |
| Live Transfermarkt scraper is 403'd | Use the **CC0 Transfermarkt dataset** (already downloaded for the model) as the primary source for age, position, value and contract. Treat the live scraper as an optional refresh. |

### 12.2 A data layer that no single site can break

Understat has been down for months, and the project shouldn't depend on it. [forecast/data/defensive.py](forecast/data/defensive.py) already has the right pattern: one schema, several providers, the best available provider wins per league-season, and providers are never mixed within a season. Make that the pattern for **all** player data:

```mermaid
flowchart LR
    subgraph Providers["Free providers (adapters)"]
        PL["premierleague.com API<br/>PL, 2008– , live"]
        SA["legaseriea.it API<br/>Serie A, live"]
        US["Understat cache + Archive<br/>big five, 2014–2025"]
        FB["FBref release<br/>big five, 2017–2024"]
        AF["API-Football free tier<br/>100 req/day"]
        BZ["Bzzoiro free token<br/>7,500 req/day (to verify)"]
        SB["StatsBomb open data<br/>event data, selected seasons"]
    end
    Providers --> N["Normaliser<br/>one PlayerSeason schema<br/>+ provenance + freshness"]
    N --> ST[("Local store<br/>SQLite / Parquet")]
    ST --> M["Forecast model"]
    ST --> V["Verifier"]
    ST --> AG["Agent tools"]
```

- **One `PlayerSeason` table** with provenance on every row (provider, fetched date, season). The verifier, the agent's tools and the model all read from it. None of them call a website directly.
- **Coverage plan by league, all free:**

| League | Current season | History |
|---|---|---|
| Premier League | premierleague.com API (checked live today: 125 Opta counters, no xG) | Understat cache, premierleague.com back to 2008-09 |
| Serie A | legaseriea.it API (live) | Understat cache, FBref release |
| La Liga, Bundesliga, Ligue 1 | **Gap.** Candidates to check: API-Football free tier (a key slot already exists in `.env`), the Bzzoiro probe ([forecast/data/bzzoiro_probe.py](forecast/data/bzzoiro_probe.py)), and the leagues' own public stats endpoints | Understat cache, FBref release |

- **Make the model work without xG.** No free source found today has current-season xG for all five leagues. The Opta counters that *are* free (shots, shots on target, touches in the box, key passes, successful dribbles, progressive passes) can be used as model metrics alongside xG. Fit them with the same backtest, and keep xG wherever history has it.
- **StatsBomb open data** is free event data for selected competitions and seasons. It can't fill the current season, but it is enough to fit our own xG and expected-threat (xT) models. That would finally put [analysis/metrics_calculator.py](analysis/metrics_calculator.py) to use.
- **Show freshness in every report:** which season, which provider, fetched when. A scout should never wonder whether a number is from this season.

### 12.3 One brief, one schema

Today there are two parsers and two schemas (`SearchConstraints` in the pipeline, `BriefSpec` in `forecast.predict`), and the richer one isn't used by the pipeline. Make **`BriefSpec` the only brief schema**, have the pipeline's parser produce it, and give the agent a `search_brief` tool that calls the same search `forecast.predict find` uses. One parser to test, one set of evals, and the pipeline gains "replace X", "like Y", side, partner fit and hidden-gem sorting for free.

### 12.4 Small amounts of extra agency, only where they pay

Not more agents. Better decision points in the graph:

- **Ask instead of guessing.** When a brief is ambiguous ("a winger": which side? what does "cheap" mean?), pause the graph and ask the user using LangGraph's interrupt support. One question is cheaper than a wrong search.
- **Retry on a weak final shortlist,** not only on a short candidate list. If every report comes back NO-GO or over budget, send the finder back with that reason.
- **Let the background check follow leads,** with a small cap: if the news mentions an injury, fetch the injury history; if a name is ambiguous, disambiguate by club.

### 12.5 Scoring honesty

- **Character is 20% of the overall score,** but it rests on at most 8 news snippets, and with no news it defaults to 7.5. Show it as a separate flag next to the score, or cut its weight until it is backtested like the model is.
- **Report confidence:** combine data coverage (already computed for tactical fit), data freshness and projection interval width into one confidence label per player.

### 12.6 A service for the frontend

**Done** ([section 10.1](#101-the-website)): `POST /api/scout` streams the run as server-sent events, and the pages do CSV, JSON and print-to-PDF downloads in the browser. Still open:

- Runs and shortlists live in the browser only. Storing runs in SQLite would let a shortlist be shared by link.
- A run takes two to five minutes, In the recorded winger run, 2.6 minutes passed between the agent's first tool call and its second, and the verifier took 1.8 minutes. Loading the model takes 1.8 s and a role search 7 to 13 s, so neither explains the first gap; the agent's next Gemini call (47k input tokens over the run) is the likely suspect and needs profiling. Projecting the verifier's candidates in one batch should cut the second.
