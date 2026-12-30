# AI Scout: interview guide

Everything you need to explain, defend and be grilled on AI Scout. Updated 20 Dec 2026, after the
website, the live deployment and the brief-reading work.

How to use it: read sections 1 to 4 until you can say them without notes. Sections 5 to 9 are the
depth an interviewer reaches when they push. Section 10 is the war stories (problem, cause, fix,
lesson), section 11 the design decisions, section 13 the grilling questions. Cover the answer, say it
out loud, then check.

---

## 1. The 30-second pitch

> "AI Scout turns a plain-English scouting brief into a ranked, verified shortlist. You type something
> like *a world-class, experienced centre-back for Chelsea's 3-4-3, under 150 million pounds, over 28*.
> Gemini reads the brief, including its tone: *world class* sets a minimum level, *experienced* means
> established regulars, and a big budget with *the best* means price shouldn't matter. A Gemini agent
> then searches real data with tools and proposes players. A deterministic verifier checks every name
> against real stats, ages, values, positions and the level asked for, and sends the agent back with
> reasons if too few survive. Background and financial checks run in parallel, and a report writer
> scores each player with transparent formulas. Underneath is a forecast model I fitted on ten seasons
> of data that projects next-season output at the new club with an 80% range. It's live on a website
> that streams the agent's work step by step, and it runs entirely on free data and free hosting."

Three ideas to land in any answer:

- **The LLM reads and proposes; code computes and decides.** Gemini turns words into fields and
  suggests names. Code converts currencies, checks facts, scores and ranks. No name or number reaches
  a report unless the verifier confirms it in real data.
- **One agent, not agents everywhere.** Only the open-ended search is an agent. Parsing, checking and
  scoring are fixed steps, so they are cheap, fast and testable.
- **Measured, not hoped.** The forecast model beat baselines in a rolling backtest (15.8% lower error
  than "same as last season"; 21% for players who changed club). The pipeline has evals for parsing,
  hallucination (acceptance rate) and brief obedience, and 223 offline tests.

---

## 2. What changed, and why (the project's story)

Interviewers love "what did you change and why". This is the honest timeline.

### Version 1: a script that trusted the LLM
A chain of LLM calls: ask Gemini for players, ask it for stats, ask it to write reports. It invented
players, got ages wrong, ignored budgets, and every number was unverifiable. League adjustments were
coefficients I picked by hand.

### Version 2: the graph, the verifier and the model
- Rebuilt as a **LangGraph** pipeline with one agent, a **deterministic verifier**, a loop back with
  feedback, and parallel checks joined by player id.
- Fitted a **forecast model** (shrinkage, ridge, partial pooling, prediction intervals) and proved it
  with a **rolling backtest**. The backtest showed my hand-set coefficients were *worse* than just
  predicting last season (-2.2%), which is why they were replaced.
- **Role search**: style vectors in ChromaDB, role scores, value gap.
- **Free defensive data** (premierleague.com, legaseriea.it, FBref tables) so defenders aren't judged
  on attacking numbers alone.

### Version 3 (the last two days): live, and reading briefs like a scout
1. **Free data only, with outages everywhere.** Understat went into maintenance, transfermarkt.com and
   futwiz.com started answering 403, ClubElo was down. Each got a free fallback (section 7).
2. **A website** with a chat-first page, a live agent graph, pitch maps, a shortlist and report pages,
   fed by a **streaming API** (server-sent events).
3. **Live deployment at zero cost**: a Cloudflare Worker serves the site and forwards `/api` through a
   Cloudflare tunnel to the Python server on my PC, with per-visitor limits (section 8).
4. **Live-run bugs fixed**: NaN breaking the agent, a 32-year-old in an under-23 list, £ read as €,
   "over 28" ignored, streams cut by Cloudflare after 100 s of silence (section 10).
5. **Brief vocabulary and level.** A "world-class £150M centre-back" brief returned cheap veterans at
   mid-table clubs (Kempf at Como, Bell at Mainz). I traced five separate causes and fixed each:
   Gemini now reads level, experience and price attitude; a **calibre** score sets a level floor;
   scoring weights depend on how much price matters; defenders get real defensive ratings; the agent's
   instructions follow the brief. The same brief now returns Kim Min-jae, van Dijk, Marquinhos, Tah,
   Dias, Gabriel and Bremer.
6. **Position and name fixes**: a winger brief returned central midfielders (now checked against where
   players actually start); "Jonathan David" didn't match "Jonathan Christian David".

---

## 3. LangGraph in five ideas

LangGraph runs a program as a graph: boxes (nodes) that each do one job, arrows (edges) saying what
runs next, and one shared dictionary (the state) that every box reads and writes.

1. **State.** One typed dictionary passed through the run: `ScoutingState` in
   `models/workflow_state.py` (the brief, constraints, proposals, verified candidates, rejections,
   per-player check results, reports, messages, errors).
2. **Nodes.** Plain async functions: take the state, do one job, return only the keys they changed.
   `verify_candidates` returns `candidates`, `rejected` and `messages`, nothing else.
3. **Edges.** `add_edge("request_parser", "player_finder")`: after this, run that.
4. **Conditional edges.** A routing function reads the state and picks the next node.
   `route_after_verify` sends the run back to the finder if fewer than 5 candidates survived (and
   attempts are left, and the finder proposed something new), otherwise on to the checks. That is the
   loop.
5. **Reducers.** When nodes write the same key, a reducer says how to combine them. `rejected`,
   `messages` and `errors` use `operator.add` (append). `character_reports` and
   `financial_assessments` use a dict merge keyed by `player_id`, so the two parallel branches never
   overwrite each other.

**Fan-out and join.** The router returns two node names, `["background_checker",
"financial_analyst"]`, so both run in the same superstep. `add_edge([both], "report_writer")` makes the
writer wait for both.

**Why a graph and not a chain?** A chain only goes forward. AI Scout needs a loop with feedback, a
parallel fan-out and join, and one typed shared state so results join by id. `python main.py --graph`
prints it as a Mermaid diagram.

**Words to use**: state, node, conditional edge, reducer, fan-out, join, superstep, `recursion_limit`
(a cap on total steps, 40 here), stream modes (`tasks`, `custom`, `values`: what the website uses).

---

## 4. The architecture on one page

```
 Browser (web/)  --POST /api/scout-->  Cloudflare Worker (worker/index.js)
      ^                                      |  forwards /api/*, sets the visitor's IP header
      | server-sent events                   v
      |                              Cloudflare quick tunnel  -->  FastAPI on my PC (api/server.py)
      |                                                              | one run at a time, visitor caps,
      +--------------------------------------------------------------+ keep-alives every 15 s
                                                                     v
                         LangGraph pipeline (agents/scout_workflow.py)
   request_parser -> player_finder (agent) <-> verifier -> background_checker || financial_analyst -> report_writer
                         |                        |
                    data tools              core/context.py (per-run memo, concurrency limit)
                         |                        |
        forecast/service.py (model, role search)  data_sources/ (Understat, Transfermarkt, news, EA FC)
                         |
        .cache/ (SQLite cache, saved model, ChromaDB index, free datasets)
```

| Step | Kind | What it does |
|---|---|---|
| request_parser | LLM, structured output | Brief -> validated `SearchConstraints`: position, role, system, club, budget as written plus its currency, min/max age, leagues, **level, experience, price attitude**. Code converts currency. Keyword fallback with no key. |
| player_finder | The one agent | Gemini with tools decides what to look up and when it is done, then calls `submit_candidates`. 8 turns per attempt; the last turn forces a submit. Deterministic baseline search if the agent fails. |
| verifier | Deterministic critic | Checks every name against real data and the constraints; each rejection gets a reason; too few survivors -> back to the finder (max 3 attempts). |
| background_checker | Parallel branch | Injuries (Transfermarkt when reachable), news (Serper), a cheap-model read of the news for character, discipline from card counts. |
| financial_analyst | Parallel branch | Market value, contract, wage estimate, value for money, feasibility against the budget. Pure Python. |
| report_writer | Join | Scores each player with weights chosen by the brief, verdicts, similar players, one batched LLM call for all summaries. |

---

## 5. Every important file, explained

### Entry points
| File | What it is | What to say about it |
|---|---|---|
| `main.py` | CLI: run a brief, `--format json`, `--check` (keys and sources), `--graph` (Mermaid). | Same graph as the website; the CLI calls `run_scout`. |
| `api/server.py` | FastAPI: serves `web/`, `GET /api/health`, `POST /api/scout` (SSE), `GET /api/demos`. | One run at a time (asyncio lock, 429 otherwise) because the free Gemini tier is ~15 requests a minute. `RunQuota`: 3 runs per visitor per hour, 40 a day. Keep-alive comments every 15 s. JSON 404 for unknown `/api/*` paths. |
| `api/demo.py` | Records a real run's events with timings into `web/demo/*.json`. | The site replays these when no server is reachable, at real pace (sped up). |
| `config.py` | All settings (pydantic-settings, overridable by env vars). | Models, turn caps, attempt caps, minimum candidates, rate limits, timeouts, exchange rates, cache paths. |

### agents/ (the six nodes)
| File | What to say |
|---|---|
| `scout_workflow.py` | Builds the graph in ~15 lines. `arun_scout` (one result) and `astream_scout` (events as they happen, using LangGraph stream modes `tasks`, `custom`, `values`). |
| `request_parser.py` | Structured Gemini call into `SearchConstraints`. The prompt tells it to read wording and tone, never invent ages, give the budget as written. `to_euros` converts in code. Normalises inverted ages; "world class" with no price word becomes quality first. `as_written` undoes what the model invents (pounds with no £ sign, an age limit for "young"). "hello" gets a reply, not a search. |
| `brief_rules.py` | The keyword reader, used with no key or when every free model is out of quota. Reads each message on its own and lays a follow-up over the earlier brief. The page says when it was used. |
| `player_finder.py` | The agent loop (`run_agent`), its tools, the prompt and the deterministic `baseline_search`. Tools: `find_role_candidates` (model role search with `min_level`, ages, budget, leagues; filtered to the brief's real positions), `project_player`, `search_league_players`, `get_player_stats`, `get_market_profile`, `submit_candidates`. The model's own top names are added to the agent's list (`model_picks`), because the agent only sees what it happens to look up. `forecast_help(c)` builds the instructions from the brief (value vs quality first, level, defenders, experience). `tool_json` makes strictly valid JSON (no NaN). `add_calibre` / `rank_for_level` filter and rank by level. |
| `verifier.py` | The gate. Order: exists in data -> minutes -> broad position -> league -> age known and within min/max -> not already at the club -> value within budget -> projection and role scores attached -> **level floor** -> **starts at the asked position in 30%+ of recent starts** -> **proven means 1500+ minutes** -> everything the brief rules out or requires (`analysis/brief_limits.py`) -> **the buying club's bar**. Also shows the current club when the stats are from an older season. `route_after_verify` is the loop. |
| `background_checker.py` | Per player, concurrently: injury history, news search, cheap-model character read. Logs "left at the default" when injury data is missing, instead of pretending. |
| `financial_analyst.py` | Value for money (attacking output per €1M, adjusted for age and contract, squashed to 0-100), feasibility (Easy / Moderate / Tight / Over budget). |
| `report_writer.py` | Scoring with `WEIGHT_SETS` by price attitude, `defender_fit` from role scores, `fitness` with age decline, verdicts, risks (including age), one batched summary call. Saves the weights used in each report so the page shows the real split. |

### core/ (plumbing every node shares)
| File | What to say |
|---|---|
| `llm.py` | The only way to call Gemini: one client per (model, temperature), `with_structured_output` bound to pydantic schemas, retries with exponential backoff and jitter, a client-side rate limiter (12 a minute), honouring Gemini's "retry in N s", a response cache keyed by a hash of model + schema + messages, and token/latency/cost accounting. When a model is overloaded or out of its daily quota, `structured` hands over to the next free one (`model_chain`), rests the failed one, and stops after 75 s so the caller can fall back. |
| `context.py` | Per-run services in a **ContextVar**: data sources, a concurrency semaphore (5) and a memo so one player's Transfermarkt profile is fetched once per run even when three nodes ask at the same moment. Also loads the forecast service once. |
| `tracing.py` | Dependency-free tracing: wall time per node, every LLM call (tokens, cost, cache hit), tool calls, outbound requests. `emit()` sends custom events into the stream (agent tool calls, verify results) for the live panel. |

### models/ (the typed contracts)
| File | What to say |
|---|---|
| `llm_schemas.py` | What Gemini may return. `SearchConstraints` is the vocabulary of what the system can understand: every field's description is an instruction (e.g. "over 28 means 29", "a bare 10m is EUR", the level synonyms). Adding a field is how "over 28" and "world class" started to work. |
| `player_data.py` | `ProposedCandidate` (what the agent claims) vs `Candidate` (what the verifier confirmed, with sources, projection, role fit, calibre, positions). |
| `scouting_report.py` | `CharacterReport`, `FinancialAssessment`, `ScoutingReport` (scores with bounds, verdict, risks, projection, calibre, weights used). |
| `workflow_state.py` | `ScoutingState` and the reducers. |

### analysis/
| File | What to say |
|---|---|
| `calibre.py` | **New.** Level 0-100 = 50% club strength (Elo between 1450 and 1740), 35% market value lifted for age (+35% a year past 27, log scale, €80M+ is full), 15% minutes. Floors: starter 35, top club 58, world class 77. Dias 94, van Dijk 96, Kempf 32, Bell 24. `club_bar`: what the buying club's regular signings look like, from 689 paid moves since 2017: 24 for a weak side, 51 for Barcelona. |
| `brief_limits.py` | **New.** The hard limits a brief can state: sides and second positions, players, clubs and countries ruled out, goals, height, price range. The finder's filter and the verifier use the same functions, so they can't disagree. `brief_notes` tells the user what couldn't be checked. |
| `club_style.py` | **New.** The buying club's style from its team totals, as league z-scores: possession (0.6 build-up share + 0.4 dominance; the blend stops a side with little of the ball looking patient), chance quality, assisted share. Turns into tactical-fit weights and a centre-back's ball-playing share; also told to the agent and the summary writer. |
| `standing.py` | **New.** His standing at his club over two seasons: rank for xG + xA (talisman = top 2, key player = top 4) and "established" (a regular season, or 2,400 minutes over two). A short last season after a regular one counts the season before. |
| `tactical_fit.py` | Weighted feature profiles per tactical system (slot, guardiola, arteta, **alonso**, conte, general) with coverage reported. For defenders the report writer uses role scores instead. |
| `league_normalizer.py` | Hand-set league coefficients from v1. Still applied to the per-90 stats shown in reports; the fitted model's league effects drive projections. (Honest point: the backtest showed hand-set coefficients lose to the fitted ones.) |
| `player_comparison.py` | Cosine similarity for "similar players" in a report: numpy, because 10-20 players need no database. |
| `metrics_calculator.py` | xT grid and composite metrics from v1. Tested but not used by the pipeline; event data would be needed. |

### data_sources/ (live lookups during a run)
| File | What to say |
|---|---|
| `understat_source.py` | League tables per season; falls back to the latest cached season when understat.com shows its maintenance page. `best_match`: fuzzy names, club as tiebreak, and now "every typed word inside a longer name" for middle names, only when unique. `position_matches`, `position_family`. |
| `transfermarkt_source.py` | Live scraper (age, value, contract, agent, injuries). Currently answers 403. |
| `transfermarkt_dataset.py` | Fallback: the CC0 Transfermarkt dataset on disk. Big-five players first, then every active player elsewhere (for loanees), but only on an exact-ish name (token sort 95+). Also foot, height, nationality and caps, which the verifier checks for briefs like "a tall left-footed English centre-back". |
| `availability.py` | **New.** Injury risk from lineups: share of his club's domestic games he was in the squad for (last season 60%, the one before 40%), longest absence, plus current FPL status. Built once from the lineups file (~7 s), then cached. |
| `fpl.py` | **New.** Fantasy Premier League's public API: status and news for every Premier League player, one request cached for six hours. |
| `news_search.py` | Serper.dev (2,500 free searches a month). |
| `ea_fc_ratings.py` | FUTWIZ ratings scraper (currently 403; optional). |
| `base_source.py` | Retrying HTTP helper; after a 401/403 a host is skipped for 600 s so a blocked site doesn't cost a timeout per player. |
| `data_cache.py` | SQLite cache with TTLs, so free quotas aren't wasted. |

### forecast/ (the model, built offline)
| File | What to say |
|---|---|
| `build.py` | `python -m forecast.build`: load history -> link Understat to Transfermarkt -> team Elo -> player-season table and pairs -> rolling backtest -> final fit -> save the service + a markdown backtest report. `--synthetic` builds offline. |
| `model.py` | `ProjectionModel` (formula in section 6) and `MinutesModel`. |
| `backtest.py` | Rolling-origin evaluation and the term ladder. |
| `table.py` | Player-season rows (per-90s, team totals, shares, Elo, age, position) and season pairs (training rows). |
| `service.py` | What the agent talks to: `candidates(role, ...)` (filters: age on today's date, value, leagues, positions by lineup share, experience, penalties, pass completion, style match) and `project(player, club)`. Joins defensive rates with `with_defensive`. |
| `roles.py` | 14 role profiles (poacher, ball_playing_cb, stopper_cb, ...), style vectors, z-score role scores, value gap. |
| `index.py` | ChromaDB style index, rebuilt only when a data fingerprint changes; numpy fallback. |
| `brief.py` | A rule-based brief reader for the offline CLI (`forecast.predict find`). |
| `predict.py` | CLI to try the model: `find` and `player` commands. |
| `config.py` | Metrics, leagues, position groups, Transfermarkt positions per brief word. |
| `synthetic.py` | Generated leagues with known true effects, so tests can check the fit recovers them. |
| `data/understat_history.py`, `data/understat_archive.py` | Season history; rebuild from the Internet Archive's saved Understat pages when the site is down. |
| `data/clubelo.py`, `data/results_elo.py` | ClubElo snapshots; fallback Elo computed from football-data.co.uk results (K=20, home advantage 65). |
| `data/transfermarkt.py` | The CC0 dataset: birth dates, positions, values, transfers, lineups (where each player actually started). |
| `data/defensive.py`, `pl_stats.py`, `seriea_stats.py`, `fbref_stats.py` | Free defensive/duel/progression data, one provider per league-season so definitions never mix. |

### web/, worker/, deploy/
| File | What to say |
|---|---|
| `web/index.html` + `assets/scout.js` | The chat page: chats saved in the browser with a list and "New scouting"; follow-ups refine the last brief and re-check its shortlist; edit and copy on each prompt; a search survives a reload or a dropped connection (it reattaches to the run on the server). Streams events, live agent graph, results. Falls back to recorded demos and says so. |
| `assets/report.js`, `shortlist.js`, `how.js` | Report page (score breakdown with the real weights, projection ranges, pitch map), shortlist (starred players, stored in the browser), how-it-works page. |
| `assets/common.js`, `viz.js`, `bg.js`, `style.css` | Header, theme and motion toggle, live/demo detection, exports; pitch and graph drawings; the animated background; styles, including the reduced-motion rule that keeps loaders moving. |
| `worker/index.js` | Cloudflare Worker: `/api/*` -> `BACKEND_URL` with the visitor's IP header (overwriting any client value), everything else -> static assets; clear 503s when the backend is off. |
| `wrangler.jsonc` | Worker config: assets from `web/`, `run_worker_first` for `/api/*`. |
| `deploy/live.py` | `python -m deploy.live`: start the server, open a quick tunnel, wait for health, set the Worker's `BACKEND_URL` secret, keep running until Ctrl-C. |
| `DEPLOY.md` | How to deploy, and why there is no free cloud host. |

### evals/ and tests/
| File | What to say |
|---|---|
| `evals/run_evals.py` | Parse suite (16 golden queries, one a prompt injection) and pipeline suite (schema_valid, unique_rate, constraint_pass, acceptance_rate, latency, tokens, cost), optional LLM-as-judge. |
| `evals/brief_eval.py` | Hand-written briefs (43 now; 40 at the last recorded run): **reading** failures (misunderstood) vs **results** failures (broke the brief as read). Last report: 38 of 40 fully correct; reading 178/178; results 159/161. |
| `evals/vocabulary_eval.py` + `vocabulary.json` | 66 briefs in a manager's own words and the fields each must produce, run through the real parser: 65/66 fully right. `--set natural` (45 messier ones: exclusions, follow-ups, Hindi, "hello"): 45/45. `--set natural_holdout` (25, answers written first): 24/25. (Gemini scores from 30 December, before the last few schema fields; rerun when the quota resets.) `--rules` scores the keyword reader. |
| `evals/hidden_gem_backtest.py` | Refits as of past seasons and checks whether the model's picks broke out, against "last season's best" and "most expensive". |
| `tests/` | 223 offline tests (fake Gemini, fictional fixtures, synthetic leagues). `test_live_fixes.py` holds a regression test for every live bug in section 10. CI runs them on every push. |

---

## 6. The forecast model

Predicts a player's per-90 output next season at a given club, with an 80% range. Six Understat
metrics: npxG, xA, shots, key passes, xGChain, xGBuildup. Big five, 2014-15 onward.

```
y_hat = theta * (1 + league[from->to, metric, position]   league tax
                   + beta  * dElo / 100                    team strength change
                   + s     * dStyle                        new team's output per match vs old
                   + gamma * dUsage                        change in his share of the team's output
                   + a     * age_step                      position age curve
                   + d     * trend / theta)                his own recent slope
```

Every term is relative (a % change), so each coefficient reads on its own: "this move costs him 12%".

Four techniques to name and explain:
1. **Shrinkage (empirical Bayes).** 400 minutes at 0.9 xG/90 is probably partly luck, so his rate is
   pulled toward his position's mean, harder with fewer minutes. The strength is fitted per metric
   from a grid (150 to 4,500 minutes).
2. **Ridge regression.** Terms fitted together with a penalty that keeps coefficients small. Fitted on
   `(y_next - theta) / theta` weighted by `theta^2`, which equals fitting the per-90 error.
3. **Partial pooling.** One shared effect per league, plus a per-position deviation penalised more
   (ridge 20 vs 2). Positions borrow strength unless the data says they differ.
4. **Prediction intervals.** Residual variance = a + b x 900 / minutes, so short seasons get wider
   ranges; 80% range = prediction +/- 1.28 SD. A separate ridge model predicts next season's minutes.

### The backtest, with real numbers
Rolling origin: to test season S, fit only on seasons before S. Test seasons 2022-2025.
Minutes-weighted RMSE, improvement against "next season = this season":

| Model | All players | Changed club | Changed league |
|---|---|---|---|
| Hand-set (v1) | -2.2% | -6.3% | -12.2% |
| Ability only (shrinkage) | +13.9% | +16.1% | +16.3% |
| + league, team, style | +15.6% | +20.9% | +21.0% |
| Full model | +15.8% | +21.0% | +21.1% |

80% interval coverage: 0.80-0.84 across metrics (slightly wide, so conservative).

What to say honestly when pushed:
- **Shrinkage does most of the work.** The context terms matter most where it counts, for movers
  (+16% -> +21%), which is the transfer use case.
- **Usage and trend add almost nothing.** They stay in the final fit because they don't hurt and are
  cheap; I'd drop them if they ever cost error. (The old version of this guide said every term had to
  lower error to stay; the accurate statement is the ladder shows each term's contribution and two
  are neutral.)
- **The current build uses Elo computed from domestic results** (ClubElo was down), so team strength
  is comparable within a league but not across leagues; league effects carry the gap.

---

## 7. Free data: the constraint that shaped everything

The rule: no paid data, APIs or hosting. Every source has a fallback, and the code says which one it
used.

| Need | First choice | When it failed | Fallback |
|---|---|---|---|
| Season stats | understat.com | Maintenance page for weeks | Latest cached season: 2025-26 complete for EPL, Serie A, La Liga, and archived part-way for Bundesliga (61%) and Ligue 1 (41%); history rebuilt from the Internet Archive |
| Age, value, contract, club | transfermarkt.com scraper | HTTP 403 | CC0 Transfermarkt dataset (as of 21 Nov 2026), no injuries |
| Team strength | ClubElo API | Down | Own Elo from football-data.co.uk results |
| Defending, duels, progression | (Understat has none) | n/a | premierleague.com and legaseriea.it Opta APIs, FBref tables via a GitHub release |
| News | Serper free tier | n/a | 2,500 searches a month |
| Game ratings | futwiz.com | HTTP 403 | Optional; skipped (host paused 600 s after a 403) |
| Hosting | Hugging Face Docker Space | Now needs PRO (HTTP 402) | Cloudflare Worker + tunnel to my PC |

Talking point: "A blocked site costs one request, not a timeout per player: after a 401/403 the host
is skipped for ten minutes. And an outage never looks like an empty result: degraded steps are listed
in the output."

---

## 8. Website and deployment

- **Streaming.** `astream_scout` turns LangGraph's stream into events: `node_start`, `node_end`,
  `agent_tool`, `agent_submit`, `verify`, then `result`. FastAPI sends them as server-sent events; the
  page animates the graph and logs each tool call as it happens.
- **Why SSE, not WebSockets?** Traffic is one-way (server to browser), SSE is plain HTTP, works
  through Cloudflare and needs no extra protocol handling.
- **Keep-alives.** A stream silent for ~100 s is cut by Cloudflare. The server waits on the next event
  with a 15 s timeout and sends an SSE comment (`: keep-alive`) when nothing arrives.
- **Hosting at zero cost.** Workers can't run the Python stack (pandas, LangGraph, a 311 MB model and
  data bundle); Cloudflare Containers and Hugging Face Docker Spaces cost money; a named tunnel needs
  a domain. So: the Worker serves static files free and forwards `/api/*` through a quick tunnel to
  my PC. `deploy/live.py` automates it, including updating the Worker's secret, because the tunnel
  address changes every start.
- **Abuse protection.** One run at a time; 3 runs per visitor per hour and 40 a day. The Worker
  overwrites the visitor-IP header from Cloudflare's own value, so a client can't fake a new identity
  to dodge the limit. Only the app's API is exposed, not the machine.
- **Demo mode.** With the server off, the site replays recorded runs and says so ("Recorded demo, not
  your brief"), so the site never silently pretends.

---

## 9. Scoring, level and verdicts (current version)

```
overall = tactical * w_t + output * w_o + form * w_form + level * w_l + character * w_c + value_for_money * w_v + fitness * w_f
```

| Weights | tactical | output | form | level | character | value | fitness |
|---|---|---|---|---|---|---|---|
| value brief ("bargain", "hidden gem") | 0.25 | 0.17 | 0.08 | 0.05 | 0.15 | 0.20 | 0.10 |
| balanced (default) | 0.25 | 0.17 | 0.08 | 0.15 | 0.15 | 0.10 | 0.10 |
| quality first ("world class", "money no object") | 0.25 | 0.17 | 0.08 | 0.30 | 0.10 | 0.00 | 0.10 |

- **Tactical fit**: for defenders, a blend of their two role scores weighted by what the system wants
  (possession and back-three sides 65% ball-playing); for others, the system's feature profile.
  When the brief names a club but no coach or system, the club's own style is read from its data
  (`analysis/club_style.py`: possession = build-up share and dominance, xG per shot, share of chances
  made by a pass) and tilts the profile: City come out patient and possession-heavy (ball-playing
  share 0.65), Getafe and Union Berlin direct (0.35-0.39), Villa balanced. A named system wins.
- **Output**: the model's projected role score read as a percentile of players in the role
  (0 -> 50, +1 SD -> 84). The old linear 50 + 15z kept every star in the 60s, so nobody reached a GO.
- **Form** (`analysis/form.py`): last season's xG + xA per 90 against the minutes-weighted two seasons
  before; form = 50 + 125 x fall (down 40% -> 0) or 50 + 85 x rise, clipped to 0-100. The slopes come
  from 2,957 past player-seasons: the next season keeps 65% of a fall but 44% of a rise. A rise is
  measured from the better of the two seasons before, so a recovery isn't growth. The honest caveat: the
  projection already prices in about 95% of a change, so form is a small weight the user asked for, not
  new predictive power. Not used for defenders, or
  without 600 minutes last season and 900 over the two before; then its weight goes to output. A drop
  of 25%+, minutes falling by a third, or goals 4+ away from xG become risk lines. Goals against xG are
  shown, not scored: finishing streaks regress. Why: the user asked why Foden was on a Villa list after
  "his previous seasons". His chances barely fell (0.62 -> 0.59 -> 0.55, form 39); what fell was his
  goals (19 from 11.3 xG in 2023-24, then 7 and 7) and his minutes. Salah (0.99 -> 0.60, form 1) is the
  real decline, and dropped from GO to CAUTION.
- **Level**: calibre (section 5, `analysis/calibre.py`).
- **Fitness**: (10 - injury risk) x 10, minus 8 a year past 32 (past 27 on value briefs, for resale).
  Injury risk comes from **availability** (`data_sources/availability.py`): the share of his club's
  domestic games he was in the matchday squad for over two seasons, plus his longest absence, from the
  Transfermarkt open dataset's lineups; plus Fantasy Premier League's current status (injured, doubtful,
  with the club's news) for Premier League players. Saka 2024-25: 25 of 39 squads, 13-game absence.
- **Verdict**: GO at 70+ with low injury risk, a likely fee inside the budget and a regular's minutes (1,500 last season or 2,400 over two), CAUTION at 50+, NO-GO below 50 or over budget.
- The budget is always a hard cap in the verifier; "value for money" is only how cheap a player is
  inside it. That distinction is the fix for the cheap-veterans bug.
- The LLM writes prose only about the scores it is handed.

---

## 10. War stories: problems, causes, fixes, lessons

Tell these in STAR form (situation, task, action, result). Each has a regression test.

### 1. "World class, £150M" returned cheap veterans (the big one)
- **Situation**: the Chelsea brief returned Kempf (Como), Bell (Mainz, 35), Caracciolo (Pisa, 36).
- **Diagnosis**: I pulled every score behind the list. Every player had output 50 and role score 0, so
  quality didn't separate anyone, and the ranking came down to price. Five causes:
  1. Every centre-back's stopper score was exactly 0: the verifier projected players **without joining
     the defensive data**, unlike the model's own search, so tackle/aerial metrics were missing.
  2. The weights gave 15% to cheapness whatever the brief said, so a €0.6M 35-year-old beat van Dijk.
  3. The brief schema had **no field for level**, so "world class" was simply dropped.
  4. The agent's prompt was hard-coded: "the point is hidden value, not famous names".
  5. The agent ranked centre-backs by xGChain (attacking involvement).
- **Fix**: Gemini reads `level`, `experience`, `price_attitude`; a calibre score with level floors;
  weight sets by price attitude; defender fit from role scores; brief-driven agent instructions; both
  centre-back roles searched.
- **Result**: Kim Min-jae, van Dijk, Marquinhos, Tah, Dias, Gabriel, Akanji, Hancko, Bremer,
  Le Normand. Tested Gemini on 12 differently worded briefs ("best defensive midfielder on the planet",
  "cheap cover for the cup games", "someone who's been there and done it").
- **Lesson**: a silent default (output 50 for everyone) can make a ranking meaningless without any
  error. Look at the distribution of scores, not just the top name.

### 2. NaN broke the agent, silently
- Gemini returned 400 INVALID_ARGUMENT on every agent step; the run fell back to the baseline search
  and still produced a list, so nothing looked broken.
- Cause: pandas NaN serialised by `json.dumps` as `NaN`, which isn't valid JSON.
- Fix: `tool_json` (`allow_nan=False` after converting non-finite numbers to null).
- Lesson: fallbacks hide bugs; that's why degraded steps are reported in the output.

### 3. A 32-year-old in an under-23 shortlist
- João Cancelo passed "under 23". Two causes: he was registered at a club outside the big five, so the
  big-five-only dataset lookup missed him, **and an unknown age passed the age check**.
- Fix: search active players elsewhere on an exact name; an unknown age now fails any age limit.
- Lesson: "unknown" must fail closed on hard constraints.

### 4. £150M became €180M
- Gemini converted the currency itself, with its own rate.
- Fix: Gemini extracts the number *as written* plus a currency; code converts at a fixed rate and the
  page shows both ("≤ £150M (≈ €175.5M)"). Later: a bare "10m" with no symbol stays euros (Gemini had
  assumed pounds because the prompt makes it a Premier League scout).
- Lesson: LLMs read, code computes.

### 5. "Over 28" ignored
- The schema had `max_age` only. If the schema can't hold it, the LLM can't say it. Added `min_age`
  ("over 28 means 29") through the parser, agent tools, verifier and fallback rules.

### 6. Streams cut after 100 seconds
- Runs stuck on "Checking every name". Cloudflare closes a response silent for ~100 s; the verifier
  stage was silent for 2+ minutes; the dropped connection cancelled the run on the server.
- Fix: SSE keep-alive comments every 15 s; the page shows "Connection lost" instead of hanging.
  Verified a stream surviving a 2m13s silent stage.

### 7. A winger brief returned central midfielders
- Understat's position "M" fits any midfielder, so Stöger, Lo Celso and Pablo Torre passed.
- Fix: a player must start at the asked Transfermarkt positions in 30%+ of his recent starts (lineup
  data), in the verifier and in the role search itself.

### 8. Stale club vs loan club
- Tah showed "Bayer Leverkusen" (stats from the 2024-25 cache; he's at Bayern). But Akanji, on loan at
  Inter, would show "Manchester City" if I always trusted Transfermarkt's club.
- Fix: replace the club only when the stats come from an older season.
- Lesson: two sources disagree for different reasons; the rule has to say *when* each one is right.

### 9. Gemini over-reading the brief
- "Someone who's been there and done it" produced an invented minimum age of 29; "a gem nobody's heard
  of" was read as a prospect, and my own rule then capped him at 21.
- Fix: schema descriptions ("experience never sets ages", "a hidden gem is about price, not youth");
  removed the hard 21 cap (23 for prospects, only when no age is given).

### 10. Smaller ones worth one sentence each
- "Jonathan David" didn't match "Jonathan Christian David": a subset-of-words match, only when unique.
- The OS reduced-motion setting froze the loaders: progress indicators exempted, a motion toggle added.
- "4m 60s": rounding seconds before splitting minutes.
- The launcher hung setting the Worker secret: Windows decoded wrangler's emoji output as cp1252;
  subprocess output now decoded as UTF-8.
- Health checks stalled for ~10 s during the verifier: CPU-heavy projections contend for the GIL with
  the event loop. Fixed by war story 11 (the projections now take seconds, not minutes).

### 11. "It's so slow": a search took 2.5 to 5 minutes
- **Measure first.** I watched the live server instead of guessing: no connections to Gemini for
  minutes and three CPU cores flat out, so it wasn't the LLM. Then cProfile on the verifier: one
  player's check took 36 s, ten took 271 s, and **21.5 of every 22 seconds** were in one function,
  `history_features`.
- **Cause**: to project one player it grouped and sorted the entire ten-season history of every
  player. The function was written for training, where every player is needed; at run time it ran
  once per checked player and once per role search, in ten threads fighting over the GIL.
- **Second cause**: the server unpickled the model for every search and rebuilt its 18 s defensive
  table each time, because the cache lived on a fresh object.
- **Fix**: filter the history to the players asked about (identical output, with a test proving it);
  keep the loaded model in memory per process, reloaded only when the file changes; warm the model
  and the data-source checks when the server starts.
- **Result**: ten checks 271 s -> 9 s; a role search 20+ s -> 3 s; a brand-new brief end to end in
  49 s (parse 6, agent 21, verifier 7, checks 12, reports 3), with the same shortlist.
- **Lesson**: a function's cost depends on how it's called. Code that's fine in an offline build can
  be quadratic in a live loop; profile the real path before optimising.

### 12. Nobody ever got a GO
- **Symptom**: every player CAUTION, even Kane and Lautaro.
- **Causes**: injury risk was a default 2 for everyone (transfermarkt.com answers 403, so no injury
  pages), and role scores were mapped linearly (50 + 15z), so a +1 SD striker scored 65.
- **Fix**: availability from data already on disk. A game counts if both clubs are in the same domestic
  league (from `clubs.csv`), so a big club resting players in a cup tie against a lower-league side
  doesn't count against them. Fantasy Premier League's free API supplies current injuries. Role
  scores are now read as percentiles.
- **Check**: calibrated on players whose records I know: Kane 1.9, Gyokeres 1.4, Lautaro 2.8, Dias 4.5,
  Saka (injured now) 7.7. A Chelsea striker brief now gives Lautaro, Kane, Guirassy and Ferran Torres
  a GO and leaves Ekitike (Achilles, out) on CAUTION.

### 13. "How are Raphinha, Rodrygo and Brahim not established?"
- **Symptom**: a Villa brief ("established in La Liga or the Premier League, dominant, the 10 of the
  club, the best goal threat of the team, willing to leave") rejected Raphinha for 1,424 minutes and
  passed Phil Foden, Trossard and Rashford.
- **Causes**: "established" meant 1,500 minutes *last season*, so one injury erased a career; and
  nothing read "the best goal threat of the team", so a club's 4th-choice attacker passed.
- **Fix** (`analysis/standing.py`): established = a regular last season or 2,400 minutes over two; a
  short season after a regular one passes with a note in the report. A new `team_role` field
  (talisman / key player) is checked against his rank at his own club for xG + xA: talisman = top 2.
  Foden was 4th at City in both seasons; Saka, Salah, Yamal, Vinicius, Mbeumo and Rogers were 1st or 2nd.
  Follow-up from the user: "the 10 of the club" meant *Villa's* 10, not his current club's. So
  `team_role_club` says which club: for the buying club, his projected xG + xA per 90 **at Villa** must
  beat Villa's 2nd-best player last season (Rogers, 0.40; Watkins leads on 0.67). The forecast model
  already projects every candidate at the buying club, so this is a comparison, not a new model.
  "Willing to leave" became a note showing his contract end, not a filter, because no data says
  whether someone wants to move. A hard filter there removed everyone except Salah.
- **Result**: Raphinha (GO, 81.6), Salah, Gakpo, then players who are the main threat at their club.
- **Lesson**: write evals in the user's words. The brief eval had passed; the user's phrasing hadn't
  been tested. `evals/vocabulary.json` now holds 65 natural briefs (typos, slang, negation,
  injection) and the fields each must produce: 64/65 read correctly.

### 14. "Connection lost" at 1m 11s
- **Symptom**: the page said the connection dropped; the same brief, sent straight to the server,
  finished in 75 s.
- **Cause**: the quick tunnel resets connections now and then. The search ran inside the HTTP
  stream, so a reset lost it.
- **Fix**: the search runs as a task that outlives the stream; its result is kept for 15 minutes at
  `/api/scout/<run_id>`. The page collects it there if the stream drops, and after a reload it
  reattaches to a search still running.

### 15. Whole seasons were missing, and I had called it "a known gap"
- **Problem:** Kane's newest season showed as 2024-25 and Raphinha's 2023-24 didn't exist. Four recent
  league-seasons were absent (La Liga 2023, Serie A 2022, Bundesliga and Ligue 1 2025).
- **Cause:** Understat was down and the Archive rebuild accepted only complete pages. The Archive cuts
  pages at 1 MiB, which loses the end of the player list, and the newest leagues were only saved mid-season.
- **Fix:** `understat_archive --partial` merges the latest copies: final totals where the cut page has
  them, an earlier whole copy for the rest. Every row carries `season_share`; "did he play enough" rules use
  minutes at full-season pace, per-90 rates and displayed minutes stay as they were, and reports say how much
  of the season they cover. A partial season is refetched when Understat answers again.
- **Checks:** PSG's players sum to 25.3 npxG against 25.0 in Understat's own team table, over 14 matches.
  On the same 4,345 held-out pairs accuracy is unchanged (npxG error 0.0775 -> 0.0773): the gain is
  coverage. Luis Diaz (Bayern) went from judged on an old Liverpool season to top of the Villa list.
- **Lesson:** "documented" isn't the same as "harmless". Check what a gap does to real answers.

### 16. "Are those players honestly obtainable under 70M?"
- **Problem:** four players valued at exactly EUR 70M got a GO on a EUR 70M budget. The check compared
  market value with the budget, and value isn't a fee.
- **Fix:** `analysis/fees.py` fits log(fee / value) on 982 real sales (big-five buyers, since 2017, value
  15M+). English buyers pay about 26% more and each year of age takes off about 4%. Reports show the likely fee, its 80%
  range and the chance it fits the budget; a GO needs two in three.
- **Tested on 326 later deals:** with a budget equal to value it predicted 51% would fit, 53% did; the 80%
  range held 88%. As a point estimate it barely beats market value (0.289 against 0.301 mean log error):
  the honest spread is what it adds.
- **What I didn't add:** a premium for a club's star. I expected one; top-2 attackers sold for +4%, inside noise.
- **Limit:** only clubs that sold are in the data. Whether a club would sell at all is unknown, which is why
  the bar is two in three (a judgement call, not a fitted number).

### 17. A dry run in plain language: 70 briefs nobody had tried
- **What I did:** wrote 45 briefs the way people type ("yo find me a goalie", "striker 60k budget", a brief in
  Hindi, "cheaper, and no one from barcelona"), ran them, and read the answers as a scout would.
- **Silent drops were the main bug.** The tool ignored what it had no field for: players and clubs ruled out,
  goal counts, a second position, wages, loans. It now applies them, or says it can't check them.
- **It searched when it shouldn't.** "hello" ran a three-minute search. "Is Palmer worth 120m?" returned other
  players. Now one gets a reply and the other gets a report on Palmer.
- **Weak names for big clubs.** Barcelona, EUR 80M, got squad strikers and no Harry Kane, though the model ranked
  Kane first. Fixes: the club bar, and the model's own top names checked next to the agent's.
- **A bug of my own.** Players who changed league mid-season had their minutes scaled by the wrong league, so
  Rabiot "played" 6,398 minutes (62 player-seasons affected). Now each spell counts at its own share, no total
  passes 3,420, and the backtest accuracy didn't move.
- **Running out of quota.** My testing used up the free Gemini quota, and one search then took eight minutes: three slow
  tries on each of four models. Now one try each, then the next model, then the keyword rules.
- **The keyword rules were poor:** 21/66, 14/45 and 3/25 briefs right. After a rewrite against the first two sets:
  66/66, 45/45, and **13/25 on the set I hadn't looked at**. That 13/25 is the honest number. I then fixed the bugs it
  showed (24/25 now), so it no longer counts as unseen for the rules.
- **Lesson:** a perfect score on briefs you wrote rules for says little. Keep a set you don't look at.

---

## 11. Architectural decisions and trade-offs

| Decision | Why | Trade-off / alternative |
|---|---|---|
| One agent, fixed steps elsewhere | Known-shape work is cheaper, faster and testable as code | Less "agentic" on paper; I'd argue judgement only pays off in open search |
| Deterministic verifier as critic | Makes hallucination impossible to reach a report, and measurable | Can reject good players when data is missing (e.g. unknown age) |
| LLM extracts, code computes | Currency, ages, scores are exact and testable | Need schema fields for every concept (level, min age) |
| Structured output with pydantic | No JSON-in-prose parsing; invalid output is a retryable failure | Schema descriptions become part of the prompt and need care |
| Per-run ContextVar, not state | Live objects (clients, tasks, memo) shouldn't be serialised into state | Less visible than state; documented in `core/context.py` |
| Reducers keyed by player_id | Parallel branches can't overwrite each other; join by id | Slightly more code than lists |
| Fitted model over hand-set numbers | The backtest showed hand-set loses to "last season" | Needs a build step and a 311 MB bundle |
| Ridge + shrinkage, not gradient boosting | Small data per player, readable coefficients, calibrated intervals | Less flexible; boosting might win on raw error but I couldn't explain each term |
| Calibre from club, value, minutes | Free data that tracks "level" the way scouts mean it | Rewards players at strong clubs; per-league Elo rates a top Ligue 1 club like a top PL club |
| Weights chosen by the brief | The same score can't serve "bargain" and "world class" | Three weight sets set by hand; not fitted yet |
| SSE, one run at a time | Simple, works through Cloudflare, protects the free Gemini quota | No concurrency; a second visitor waits |
| Worker + tunnel to my PC | Free, real backend | The PC must stay on; the tunnel address changes each start |
| Demo replay | The site always works and is honest about it | Recorded runs go stale |

---

## 12. Testing and evals

- **223 offline tests**, no keys: fictional Understat fixtures, a fake Transfermarkt, fake Gemini,
  synthetic leagues with known true parameters. CI on every push (`.github/workflows/ci.yml`).
- Highlights:
  - A made-up name is rejected and the finder retries with that feedback; the loop stops at the cap.
  - Each Transfermarkt profile is fetched once per run though three steps use it.
  - An LLM outage degrades to fallbacks instead of crashing.
  - The synthetic fit recovers the true league and team effects; the backtest never trains on its
    test season.
  - Every live bug has a regression test (`tests/test_live_fixes.py`): NaN-free tool JSON, unknown
    ages failing, £ conversion and min age, quiet streams sending keep-alives, visitor quotas,
    calibre separating world class from veterans, the vocabulary fallback, quality-first ranking,
    defender fit, winger position share, middle-name matching, value briefs and age.
- **Evals**: parse suite (16 golden queries incl. a prompt injection), pipeline suite (acceptance rate
  = share of proposals that survive the verifier: hallucination measured), LLM-as-judge for summary
  faithfulness, brief eval (38/40 briefs fully correct; reading 178/178; results 159/161), hidden-gem
  backtest.
- A point interviewers like: an LLM-only shortlist can't be scored by the hidden-gem backtest, because
  a model trained on later data already knows who broke out. That comparison is left out on purpose.
- **Manual acceptance today**: I ran three very different briefs end to end and compared the output
  with what a human scout would pick (Chelsea world-class centre-back, Arsenal title-push striker,
  Brighton hidden-gem winger).

---

## 13. Grilling: questions and model answers

Say each in about 30 seconds.

**Architecture**
1. *Why only one agent?* Parsing, checking and scoring have a known shape, so fixed code is cheaper,
   faster and testable. Open-ended search is where judgement pays, so only the finder is an agent,
   boxed in by a verifier, an 8-turn cap and a forced submit on the last turn.
2. *Why LangGraph and not a script?* I needed a loop with feedback, a parallel fan-out and join, a
   typed shared state, and streaming of each step to a website. LangGraph gives those as conditional
   edges, multi-target routing, reducers and stream modes.
3. *How do parallel branches not overwrite each other?* Each node returns only its keys; per-player
   results are dicts keyed by player_id with a merge reducer.
4. *Why keep the data sources in a ContextVar?* They are live objects (clients, in-flight tasks, a
   memo) that must not be serialised into state, and every coroutine in a run, including gathered
   ones, sees the same context.
5. *What stops the loop running forever?* Max 3 finder attempts, stop when the finder proposes nothing
   new, 8 tool turns per attempt, and a graph `recursion_limit` of 40.

**LLM reliability**
6. *How do you stop hallucinated players?* The LLM only proposes. Every name must resolve to a real
   record and pass minutes, position (where he actually starts), league, age, club, budget and level.
   Rejections go back with reasons; the survival rate is the acceptance rate eval.
7. *Why not let Gemini rank the players itself?* Its knowledge is frozen and unverifiable, and the
   ranking would be untestable. It reads the brief and proposes; the ranking is a formula I can
   explain, test and change.
8. *Isn't "sentiment analysis" of the brief just keyword matching?* No: Gemini fills the fields from
   tone and synonyms ("a proper leader who's been there", "the best on the planet", "cheap cover for the
   cup"). The regex reader is only the no-key fallback. I tested both on differently worded briefs and
   fixed the misreadings through the schema descriptions.
9. *What if Gemini is down or rate-limited?* Backoff with jitter, honouring "retry in N s", a client
   rate limiter, then keyword parser, baseline search and template summaries.
   Degraded steps are listed.
10. *Prompt injection?* Briefs and tool results are data; the parser returns a fixed schema, so an
   injected instruction can at most fill fields, and the verifier still checks every fact. The parse
   eval includes an injection case.
11. *How do you keep cost down?* Free tier; one batched summary call; the cheap model for news; a
   response cache; one client per model; every run reports tokens and estimated cost.

**Data and modelling**
12. *Explain shrinkage to a non-statistician.* A great rate from 400 minutes is partly luck, so I pull
   it toward the position average, harder when he's played less. How hard is fitted from data.
13. *How do you know the model is good?* Rolling backtest on seasons it never saw: 15.8% lower error
   than "same as last season", 21% for players who changed club, and 80% ranges that cover 80-84%.
14. *Your intervals cover 84%, not 80%. Problem?* They're slightly too wide, so conservative. I'd rather
   that than overconfident; a variance scale factor fitted on the backtest would fix it.
15. *Why ridge and not XGBoost?* Little data per player, and I wanted each coefficient readable ("this
   move costs him 12%") and calibrated intervals. Boosting is a fair comparison to add to the ladder.
16. *Usage and trend don't help. Why are they in?* They're neutral in the backtest and cheap; the ladder
   makes that visible. I'd remove them if they cost error.
17. *Isn't calibre circular, rewarding famous players?* Partly, by design: "world class" means the
   market and top clubs rate him. It's only a floor and 30% of the score on quality-first briefs; output
   and tactical fit still separate players above the floor, which is why Kim ranks above Dias.
18. *How did you choose the floors (77, 58, 35)?* Calibrated by hand on about fifteen players I know
   (Dias 94, van Dijk 96, Bremer 78; Kehrer and Anton at 74-76 were the line). Next step: fit them
   against something objective, e.g. whether players at that calibre start for top-four clubs.
19. *What does calibre get wrong?* Good players at weak clubs (Šeško at Manchester United scored 44),
   and per-league Elo treats a top Ligue 1 club like a top Premier League club.
20. *Why is value for money attacking-only?* A v1 formula (npxG, xA, xGChain per €1M). For defenders it
   undervalues them; on quality-first briefs it carries zero weight, but it should use role scores.
21. *Data leakage in the backtest?* Each test season is fitted only on earlier seasons; ClubElo
   snapshots are taken at season start; the hidden-gem backtest uses values from 1 July after the
   cutoff and no current clubs or positions.

**Engineering and deployment**
22. *Why SSE?* One-way, plain HTTP, works through Cloudflare. Keep-alive comments beat its idle cut.
23. *Is exposing your PC safe?* Only the app's API is forwarded, not the machine; one run at a time;
   per-visitor and daily caps; the Worker overwrites the client-IP header so limits can't be dodged;
   secrets stay in `.env`, never in the repo or the browser.
24. *How would you scale it?* Move the Python server to a paid container, a queue for runs, a shared
   cache (Redis) instead of SQLite, a paid Gemini tier so runs can go in parallel, and precompute
   projections so the verifier isn't CPU-bound.
25. *How did you speed it up?* I measured before touching anything: the server was making no Gemini calls and burning three cores, and a profile showed one training-time function regrouping the whole ten-season history for every player checked. Filtering to the players asked about and keeping the model in memory took a search from minutes to about 50 seconds, with identical results.
26. *What was the hardest bug?* The cheap-veterans ranking, because nothing errored: five small causes
   (missing data join, weights, schema gap, prompt, wrong metric) combined into a plausible-looking but
   wrong list. I found it by printing every score, not just the top name.
27. *How did you test "better than a human scout"?* Honestly: by comparing the output on concrete
   briefs with a list I'd pick myself, and iterating until it matched or beat it (the Brighton winger
   list found players I couldn't have named). It's a manual check; the automated evals cover parsing,
   obedience and hallucination.
28. *Which parts did you write, and which with AI help?* Answer this yourself, honestly. A good frame:
   "I used an AI coding assistant as a pair programmer. I set the requirements and constraints, chose
   the architecture, reviewed every change, ran and judged every live test, and I can explain and
   defend every line." Then prove it by walking through any file in section 5.

---

## 14. Limitations and what's next

- **Data**: big five only (Understat's coverage); cached seasons while Understat is down; Transfermarkt
  dataset snapshot. Availability is a proxy for injuries: a suspension or AFCON also counts as missed,
  and current injury status exists only for the Premier League (FPL). Goalkeepers not modelled.
- **Brief words the data can't check**: "willing to leave" (a note with the contract end, not a
  filter), "homegrown" (approximated by nationality).
- **Calibre**: favours strong clubs; per-league Elo; floors set by hand.
- **Scoring**: three hand-set weight sets; value for money still attacking-only.
- **Speed**: about 50 s a search now, most of it Gemini (the agent's turns, the news reads). Next:
  batch the news reads into one call, and stream progress per player.
- **Free quota**: a few searches a day use up the best Gemini model. After that weaker models, then keyword rules, read the brief.
- **Can't check at all**: goalkeepers, wages, loan deals, leagues outside the big five. The page says so.
- **Hosting**: depends on my PC being on.
- **Next**: fit the calibre floors and weights from data; defensive value for money; pressing and
  defensive style for club profiles (needs defensive data for every league); event data for expected threat; leagues beyond the big five once something can verify
  them.

---

## 15. Before the interview

- [ ] `.\venv\Scripts\python.exe -m pytest -q` and note the count (168 today).
- [ ] `.\venv\Scripts\python.exe main.py --graph` and look at the graph.
- [ ] Read `agents/scout_workflow.py`, `agents/verifier.py` and `analysis/calibre.py` end to end.
- [ ] Run the Chelsea brief live and be able to explain why each of the top five is there (open a
      report page: the score bars show the weights used).
- [ ] Know the six Understat metrics: npxG (non-penalty expected goals), xA (expected assists), shots,
      key passes (passes leading to a shot), xGChain (xG of every possession he's involved in),
      xGBuildup (the same, excluding his shots and key passes).
- [ ] Know the backtest headline: +15.8% overall, +21% for movers, coverage 0.80-0.84.
- [ ] Prepare your honest answer to "what did you write yourself?".
