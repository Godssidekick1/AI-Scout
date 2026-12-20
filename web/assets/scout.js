// The Scout page: a plain chat at first; a run brings the agent graph, the shortlist and the pitch.

import {
  ICON, MARK, DEMOS, header, footer, health, loadDemo, closestDemo, store, esc, num, money, league,
  verdictClass, download, toCSV, slug, sleep, reducedMotion, club,
} from "./common.js";
import { startField } from "./bg.js";
import { pitchSVG, positionsText, graphSVG, graphController } from "./viz.js";

header("index.html");

const field = startField();

const scout = document.getElementById("scout");
const hero = document.getElementById("hero");
const thread = document.getElementById("thread");
const dock = document.getElementById("dock");
const input = document.getElementById("q");
const sendBtn = document.getElementById("send");
const hint = document.getElementById("hint");
const suggest = document.getElementById("suggest");

let live = false;
let busy = false;

sendBtn.innerHTML = ICON.send;
suggest.innerHTML = DEMOS.map(d => `<button type="button" data-q="${esc(d.query)}">${esc(d.label)}</button>`).join("");
suggest.addEventListener("click", e => {
  const b = e.target.closest("button[data-q]");
  if (b) { input.value = b.dataset.q; grow(); submit(); }
});

health().then(h => {
  live = !!(h && h.gemini);
  hint.textContent = live
    ? "Live: runs the real agent on free data. A search takes two to five minutes."
    : (h ? "Demo: the search server has no Gemini key yet, so a brief replays one of three recorded runs."
         : "Demo: the search server is offline or waking up, so a brief replays one of three recorded runs. Reload in a minute for a live search.");
});

// ── composer ──────────────────────────────────────────────────
function grow() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 180) + "px";
  sendBtn.disabled = busy || input.value.trim().length < 3;
}
input.addEventListener("input", grow);
input.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); }
});
document.getElementById("composer").addEventListener("submit", e => { e.preventDefault(); submit(); });
grow();

// The composer glides from the middle of the hero to the bottom of the chat.
function enterChat() {
  if (scout.classList.contains("chatting")) return;
  const before = dock.getBoundingClientRect();
  scout.classList.add("chatting");
  scout.append(dock);
  const after = dock.getBoundingClientRect();
  if (!reducedMotion()) {
    dock.animate([{ transform: `translateY(${before.top - after.top}px)` }, { transform: "none" }],
      { duration: 650, easing: "cubic-bezier(.2,.7,.2,1)" });
  }
  setTimeout(() => { hero.hidden = true; }, 450);
}

async function submit() {
  const q = input.value.trim();
  if (busy || q.length < 3) return;
  busy = true; grow();
  enterChat();
  input.value = ""; grow();
  busy = true; sendBtn.disabled = true;
  try {
    await runQuery(q);
  } finally {
    busy = false; grow(); input.focus();
  }
}

// ── event sources: the live server, or a recorded run ─────────
async function* liveEvents(q) {
  const offline = () => Object.assign(new Error(
    "The search server just went offline. It runs on the owner's computer, so it isn't always on. "
    + "Send a brief again to see a recorded demo run, or come back later for a live search."), { offline: true });
  let r;
  try {
    r = await fetch("api/scout", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ query: q }) });
  } catch { throw offline(); }
  if (r.status === 502 || r.status === 503 || r.status === 530) throw offline();
  if (!r.ok) {
    let msg = `The server said ${r.status}.`;
    try { msg = (await r.json()).detail || msg; } catch { /* not JSON */ }
    if (Array.isArray(msg)) msg = "That request could not be read. Try describing the player in a sentence.";
    throw new Error(msg);
  }
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, i); buf = buf.slice(i + 2);
      const data = block.split("\n").filter(l => l.startsWith("data: ")).map(l => l.slice(6)).join("");
      if (data) yield JSON.parse(data);
    }
  }
}

async function* demoEvents(demo) {
  // Real gaps, squeezed: long waits (the model loading, rate-limit pauses) become about a second.
  let prev = 0;
  for (const e of demo.events) {
    const gap = Math.max(0, e.t - prev); prev = e.t;
    await sleep(reducedMotion() ? 20 : Math.min(gap * 1000, 1600) * 0.55 + 110);
    yield e;
  }
  await sleep(300);
  yield { type: "result", result: demo.result };
}

// ── one exchange ──────────────────────────────────────────────
const STEP_TITLE = {
  request_parser: "Reading the brief",
  player_finder: "The agent is searching",
  verifier: "Checking every name against the data",
  background_checker: "Background, news and money checks",
  financial_analyst: "Background, news and money checks",
  report_writer: "Writing the reports",
};

const TOOL_TEXT = {
  find_role_candidates: a => `Asked the forecast model for ${String(a.role || "role").replace(/_/g, " ")}s` +
    `${a.min_age ? `, ≥ ${a.min_age}` : ""}${a.max_age ? `, ≤ ${a.max_age}` : ""}${a.max_value_m ? `, ≤ €${a.max_value_m}M` : ""}` +
    `${a.leagues?.length && a.leagues.length < 5 ? ` in ${a.leagues.map(league).join(", ")}` : ""}`,
  search_league_players: a => `Searched ${league(a.league)} ${a.position || "players"}${a.sort_by ? ` by ${a.sort_by.replace(/_p90$/, "/90")}` : ""}`,
  get_player_stats: a => `Pulled ${a.name || "a player"}'s stats`,
  get_market_profile: a => `Checked ${a.name || "a player"}'s value and contract`,
  project_player: a => `Projected ${a.name || "a player"} at the new club`,
};
const toolText = (t, a = {}) => (TOOL_TEXT[t] ? TOOL_TEXT[t](a) : `${t.replace(/_/g, " ")}`);

async function runQuery(q) {
  thread.insertAdjacentHTML("beforeend", `<div class="msg-user"><div>${esc(q)}</div></div>`);
  const msg = document.createElement("div");
  msg.className = "msg-ai";
  msg.innerHTML = `
    <div class="ai-head">${MARK}<span>AI Scout</span><span class="faint mode"></span></div>
    <div class="trace">
      <button class="trace-head" type="button" aria-expanded="true">
        <span class="spin" aria-hidden="true"></span><span class="title">Starting</span>
        <span class="faint clock mono">0s</span><span class="chev" aria-hidden="true">${ICON.chev}</span>
      </button>
      <div class="trace-body">
        <div class="graph">${graphSVG()}</div>
        <div class="log" aria-live="polite"></div>
      </div>
    </div>
    <div class="reply" hidden></div>
    <div class="results"></div>`;
  thread.append(msg);
  msg.scrollIntoView({ behavior: "smooth", block: "start" });

  const trace = msg.querySelector(".trace");
  const head = msg.querySelector(".trace-head");
  const title = msg.querySelector(".title");
  const clock = msg.querySelector(".clock");
  const log = msg.querySelector(".log");
  const graph = graphController(msg.querySelector(".graph"));
  head.addEventListener("click", () => {
    trace.classList.toggle("collapsed");
    head.setAttribute("aria-expanded", String(!trace.classList.contains("collapsed")));
  });

  let source, demo = null;
  if (live) {
    source = liveEvents(q);
    msg.querySelector(".mode").textContent = "· live";
  } else {
    const pick = closestDemo(q);
    demo = await loadDemo(pick.id);
    source = demoEvents(demo);
    msg.querySelector(".mode").textContent = `· replaying a recorded run of “${pick.label}”`;
  }

  const t0 = performance.now();
  let shownT = 0;
  const tick = setInterval(() => {
    const s = demo ? shownT : (performance.now() - t0) / 1000;
    clock.textContent = fmtTime(s);
  }, 250);
  const line = (html, cls = "") => {
    const t = demo ? shownT : (performance.now() - t0) / 1000;
    log.insertAdjacentHTML("beforeend", `<div><span class="t">${fmtTime(t)}</span><span class="${cls}">${html}</span></div>`);
    log.scrollTop = log.scrollHeight;
  };

  field.energy(0.75);
  let result = null, tools = 0, proposed = 0;
  try {
    for await (const e of source) {
      if (e.t !== undefined) shownT = e.t;
      switch (e.type) {
        case "node_start":
          graph.start(e.node);
          title.textContent = STEP_TITLE[e.node] || e.node;
          if (e.node === "player_finder") field.energy(1);
          break;
        case "node_end":
          graph.end(e.node);
          nodeLine(e, line);
          if (e.node === "player_finder") proposed += (e.detail?.proposals || []).length;
          if (e.node === "verifier") field.energy(0.6);
          break;
        case "agent_tool":
          tools++;
          line(`${toolText(e.tool, e.args)}`, "tool");
          break;
        case "agent_submit":
          line(`Agent put forward ${e.players.length} names`, "tool");
          break;
        case "verify":
          line(e.ok ? `✓ ${esc(e.name)}` : `✗ ${esc(e.name)} <span class="faint">${esc(e.reason || "")}</span>`, e.ok ? "ok" : "bad");
          break;
        case "error":
          throw new Error(e.message);
        case "result":
          result = e.result;
          break;
      }
    }
  } catch (err) {
    clearInterval(tick);
    field.energy(0.12);
    trace.classList.add("done");
    graph.finish();
    title.textContent = err.offline ? "Server offline" : "Stopped";
    if (err.offline) {
      live = false;
      hint.textContent = "Demo: the search server is offline, so a brief replays one of three recorded runs.";
    }
    const reply = msg.querySelector(".reply");
    reply.hidden = false;
    reply.textContent = err.message || "Something went wrong.";
    return;
  }
  clearInterval(tick);
  if (!result) {
    // The stream ended without a result: the connection dropped (network, or the server stopped).
    field.energy(0.12);
    trace.classList.add("done");
    graph.finish();
    title.textContent = "Connection lost";
    const reply = msg.querySelector(".reply");
    reply.hidden = false;
    reply.textContent = "The connection to the search server dropped before the search finished. Try the brief again.";
    return;
  }

  const secs = demo ? (demo.result?.trace?.total_ms || 0) / 1000 : (performance.now() - t0) / 1000;
  clock.textContent = fmtTime(secs);
  graph.finish();
  trace.classList.add("done");
  const reps = result.reports || [];
  const toolCount = Math.max(result.trace?.tool_calls || 0, tools);   // the trace can miss calls the stream showed
  title.textContent = `Worked for ${fmtTime(secs)} · ${toolCount} tool call${toolCount === 1 ? "" : "s"} · ${result.candidates_verified} confirmed`;
  field.energy(0.12);
  field.burst();
  setTimeout(() => { trace.classList.add("collapsed"); head.setAttribute("aria-expanded", "false"); }, 1400);

  const run = { id: demo ? demo.id : `run-${Date.now().toString(36)}`, query: q, result, at: new Date().toISOString(),
                demoQuery: demo ? demo.query : null };
  store.saveRun(run);
  history.replaceState(null, "", `?run=${encodeURIComponent(run.id)}`);
  await renderAnswer(msg, run, { animate: true, proposed });
}

function nodeLine(e, line) {
  const d = e.detail || {};
  if (e.node === "request_parser" && d.constraints) {
    const c = d.constraints;
    const bits = [c.position, c.tactical_system && `for ${c.tactical_system}`, c.target_team && !String(c.tactical_system || "").includes(c.target_team) && `at ${c.target_team}`,
      c.min_age && `aged ${c.min_age}+`, c.max_age && `≤ ${c.max_age}`,
      c.budget_max_m && (c.budget_stated ? `≤ ${c.budget_stated} (≈ €${c.budget_max_m}M)` : `≤ €${c.budget_max_m}M`)].filter(Boolean);
    line(`Brief: ${esc(bits.join(", "))}`);
  } else if (e.node === "verifier") {
    line(`${(d.verified || []).length} confirmed, ${(d.rejected || []).length} rejected`);
  } else if (e.node === "report_writer") {
    line(`Wrote ${d.reports} report${d.reports === 1 ? "" : "s"}`);
  } else if (e.node === "background_checker") {
    line(`Background checked for ${d.players} players`);
  } else if (e.node === "financial_analyst") {
    line(`Fees and contracts for ${d.players} players`);
  }
  for (const err of e.errors || []) line(esc(err.replace(/^[a-z_]+: /, "")), "faint");
}

const fmtTime = s => {
  const t = Math.round(s);          // round first, or 299.6 s shows as "4m 60s"
  return t < 60 ? `${t}s` : `${Math.floor(t / 60)}m ${String(t % 60).padStart(2, "0")}s`;
};

// ── the answer: reply, freshness note, cards, detail ─────────
async function renderAnswer(msg, run, { animate = false, proposed = 0 } = {}) {
  const { result } = run;
  const reps = result.reports || [];
  const reply = msg.querySelector(".reply");
  reply.hidden = false;
  if (animate) setTimeout(() => msg.querySelector(".trace").scrollIntoView({ behavior: "smooth", block: "start" }), 300);
  await typeOut(reply, replyText(result, proposed), animate);

  const res = msg.querySelector(".results");
  const fresh = freshness(result.errors || []);
  const demoQ = run.demoQuery || DEMOS.find(d => d.id === run.id)?.query;
  const demoNote = !demoQ ? ""
    : (run.query || "").trim() !== demoQ.trim()
      ? `<b>Recorded demo, not your brief.</b> The search server is offline right now, so this replays a saved run of “${esc(demoQ)}”. Reload in a minute and try again for a live search.`
      : `<b>Recorded demo.</b> The search server is offline right now, so this replays a saved run of this brief.`;
  res.innerHTML = `
    ${demoNote ? `<div class="note" style="margin-top:12px">${ICON.warn}<span>${demoNote}</span></div>` : ""}
    ${fresh ? `<div class="note" style="margin-top:12px">${ICON.warn}<span>${fresh}</span></div>` : ""}
    ${reps.length ? `
    <div class="results-head">
      <h3>${reps.length} player${reps.length === 1 ? "" : "s"} · ranked by overall score</h3>
      <div class="actions">
        <button class="btn" data-act="csv" type="button">${ICON.download} CSV</button>
        <button class="btn" data-act="json" type="button">${ICON.download} JSON</button>
      </div>
    </div>
    <div class="players">${reps.map((r, i) => card(r, i, animate)).join("")}</div>
    <div class="detail-slot"></div>` : ""}`;

  res.querySelector('[data-act="csv"]')?.addEventListener("click", () =>
    download(`scout-${slug(run.query)}.csv`, toCSV(reps), "text/csv"));
  res.querySelector('[data-act="json"]')?.addEventListener("click", () =>
    download(`scout-${slug(run.query)}.json`, JSON.stringify({ query: run.query, ...result }, null, 2)));

  const slot = res.querySelector(".detail-slot");
  res.querySelectorAll(".pcard").forEach(el => {
    el.addEventListener("click", e => {
      if (e.target.closest(".star")) return;
      res.querySelectorAll(".pcard").forEach(c => c.classList.toggle("on", c === el));
      const r = reps.find(x => x.player_id === el.dataset.pid);
      slot.innerHTML = detail(r, run);
      wireStar(slot, r, run);
      requestAnimationFrame(() => slot.querySelectorAll(".fill").forEach(f => { f.style.width = f.dataset.w; }));
      if (e.isTrusted) slot.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  });
  res.querySelectorAll(".pcard").forEach(el => wireStar(el, reps.find(x => x.player_id === el.dataset.pid), run));
  if (reps.length) res.querySelector(".pcard").click();
}

function replyText(result, proposed) {
  const reps = result.reports || [];
  if (!reps.length) {
    return "I could not build a shortlist this time. The data did not confirm enough of the names the agent put forward. Try loosening the age or budget limits.";
  }
  const top = reps[0];
  const go = reps.filter(r => r.verdict === "GO").length;
  const checked = Math.max(proposed, result.candidates_verified + (result.rejected || []).length);
  let s = `I checked ${checked} names and the data confirmed ${result.candidates_verified}. `;
  s += `${top.player_name} (${club(top.team)}, ${top.age ?? "age unknown"}) comes out on top with ${num(top.overall_score)}`;
  s += reps[1] ? `, just ahead of ${reps[1].player_name} on ${num(reps[1].overall_score)}. ` : ". ";
  s += go ? `${go} ${go === 1 ? "gets" : "get"} a clean GO. ` : "Nobody gets a clean GO, so treat these as players to watch, not signings yet. ";
  s += "Tap a player to see his numbers and where he actually plays.";
  return s;
}

function freshness(errors) {
  const seasons = {};
  let tm = null, injuries = false;
  for (const e of errors) {
    const m = e.match(/understat: (\w+) \d+ unavailable, using the cached (\S+) season/);
    if (m) (seasons[m[2]] ||= []).push(league(m[1]));
    const t = e.match(/transfermarkt: .*open dataset \(as of ([\d-]+)/);
    if (t) tm = t[1];
    if (/no injury history/.test(e)) injuries = true;
  }
  const parts = [];
  const keys = Object.keys(seasons).sort().reverse();
  if (keys.length) {
    const rest = keys.slice(1).map(s => `${s} for ${seasons[s].join(" and ")}`);
    parts.push(`Understat is down, so stats come from the latest saved season: ${keys[0]}${rest.length ? ` (${rest.join("; ")})` : ""}.`);
  }
  if (tm) parts.push(`Values and contracts come from the Transfermarkt open dataset (${new Date(tm).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" })}).`);
  if (injuries) parts.push("Injury history is unknown.");
  return parts.join(" ");
}

async function typeOut(el, text, animate) {
  if (!animate || reducedMotion()) { el.textContent = text; return; }
  el.innerHTML = `<span></span><span class="caret"></span>`;
  const span = el.firstChild;
  const words = text.split(" ");
  for (let i = 0; i < words.length; i++) {
    span.textContent += (i ? " " : "") + words[i];
    await sleep(22 + Math.random() * 30);
  }
  el.lastChild.remove();
}

function card(r, i, animate) {
  const listed = store.isListed(r.player_id);
  const mins = r.key_stats?.minutes_played;
  return `
  <div class="pcard" role="button" tabindex="0" data-pid="${esc(r.player_id)}" style="${animate ? `animation-delay:${i * 70}ms` : "animation:none"}">
    <span class="rank">${i + 1}</span>
    <div class="name">${esc(r.player_name)}</div>
    <div class="club">${esc(club(r.team))} · ${esc(league(r.league))} · ${r.age ?? "–"}</div>
    <div class="row"><span class="score">${num(r.overall_score)}<small>/100</small></span><span class="verdict ${verdictClass(r.verdict)}">${esc(r.verdict)}</span></div>
    <div class="mini">
      <span>Value<b>${money(r.financial_assessment?.current_market_value_eur)}</b></span>
      <span>Fit<b>${num(r.tactical_fit_score)}</b></span>
      <span>Minutes<b>${mins ? Math.round(mins).toLocaleString() : "–"}</b></span>
    </div>
    <div class="faint" style="font-size:11.5px;margin-top:6px">${esc(positionsText(r.positions))}</div>
    <button class="star${listed ? " on" : ""}" type="button" aria-pressed="${listed}" aria-label="${listed ? "Remove from" : "Add to"} shortlist">${listed ? ICON.starOn : ICON.star}</button>
  </div>`;
}

function wireStar(root, r, run) {
  const b = root.querySelector(".star");
  if (!b || !r) return;
  b.addEventListener("click", e => {
    e.stopPropagation();
    const on = store.toggle(r, run.query);
    document.querySelectorAll(`.star[data-for="${CSS.escape(r.player_id)}"], .pcard[data-pid="${CSS.escape(r.player_id)}"] .star`).forEach(s => {
      s.classList.toggle("on", on); s.innerHTML = on ? ICON.starOn : ICON.star;
      s.setAttribute("aria-pressed", String(on)); s.setAttribute("aria-label", `${on ? "Remove from" : "Add to"} shortlist`);
    });
    const big = document.querySelector(`.detail [data-act="star"][data-for="${CSS.escape(r.player_id)}"]`);
    if (big) big.innerHTML = on ? `${ICON.starOn} On shortlist` : `${ICON.star} Shortlist`;
  });
}

function bar(label, v, max = 100) {
  const w = Math.max(0, Math.min(100, (v / max) * 100));
  return `<div class="bar"><span>${label}</span><span class="track"><span class="fill" data-w="${w}%"></span></span><span class="val">${num(v)}</span></div>`;
}

function detail(r, run) {
  const listed = store.isListed(r.player_id);
  const href = `report.html?run=${encodeURIComponent(run.id)}&p=${encodeURIComponent(r.player_id)}`;
  return `
  <div class="detail card">
    <div>
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
        <h4>${esc(r.player_name)}</h4><span class="verdict ${verdictClass(r.verdict)}">${esc(r.verdict)}</span>
      </div>
      <div class="muted" style="font-size:13px">${esc(club(r.team))} · ${esc(league(r.league))} · ${esc(r.season)} · age ${r.age ?? "–"}</div>
      ${r.why_recommended ? `<p class="why">“${esc(r.why_recommended)}”</p>` : ""}
      <div class="bars">
        ${scoreParts(r).map(([label, v]) => bar(label, v)).join("")}
      </div>
      ${r.executive_summary ? `<p class="muted" style="font-size:13.5px;margin:0 0 12px">${esc(r.executive_summary)}</p>` : ""}
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <a class="btn primary" href="${href}">Full report ${ICON.arrow}</a>
        <button class="btn star-big" type="button" data-act="star" data-for="${esc(r.player_id)}">${listed ? `${ICON.starOn} On shortlist` : `${ICON.star} Shortlist`}</button>
      </div>
    </div>
    <div class="pitch-wrap">
      <div class="cap"><span>Where he starts</span><span class="faint">last two seasons</span></div>
      ${pitchSVG(r.positions)}
      <div class="faint" style="font-size:12px;margin-top:6px">Attacking left to right. Bigger circle, more starts there.</div>
    </div>
  </div>`;
}

// The big shortlist button inside the detail panel.
thread.addEventListener("click", e => {
  const b = e.target.closest('.detail [data-act="star"]');
  if (!b) return;
  const card = thread.querySelector(`.pcard[data-pid="${CSS.escape(b.dataset.for)}"] .star`);
  card?.click();
});
thread.addEventListener("keydown", e => {
  const c = e.target.closest(".pcard");
  if (c && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); c.click(); }
});

// ── coming back to a run (from a report page, or a shared link) ──
(async () => {
  const id = new URLSearchParams(location.search).get("run");
  if (!id) { input.focus(); return; }
  let run = store.run(id);
  if (!run && DEMOS.some(d => d.id === id)) {
    try { const d = await loadDemo(id); run = { id: d.id, query: d.query, result: d.result }; } catch { /* missing */ }
  }
  if (!run) { input.focus(); return; }
  scout.classList.add("chatting"); scout.append(dock); hero.hidden = true;
  thread.insertAdjacentHTML("beforeend", `<div class="msg-user"><div>${esc(run.query)}</div></div>`);
  const msg = document.createElement("div");
  msg.className = "msg-ai";
  const r = run.result;
  msg.innerHTML = `<div class="ai-head">${MARK}<span>AI Scout</span></div>
    <div class="trace done collapsed"><button class="trace-head" type="button" aria-expanded="false"><span class="spin" aria-hidden="true"></span>
      <span class="title">Worked for ${fmtTime((r.trace?.total_ms || 0) / 1000)} · ${r.trace?.tool_calls ?? 0} tool calls · ${r.candidates_verified} confirmed</span>
      <span class="chev" aria-hidden="true">${ICON.chev}</span></button>
      <div class="trace-body"><div class="graph">${graphSVG()}</div><div class="log"></div></div></div>
    <div class="reply" hidden></div><div class="results"></div>`;
  thread.append(msg);
  const g = graphController(msg.querySelector(".graph"));
  for (const n of r.trace?.node_runs || []) { g.start(n); g.end(n); }
  g.finish();
  const log = msg.querySelector(".log");
  log.innerHTML = `<div><span class="t"></span><span>Steps: ${(r.trace?.node_runs || []).map(n => esc(n.replace(/_/g, " "))).join(" → ")}</span></div>
    <div><span class="t"></span><span>${r.trace?.llm_calls ?? 0} model calls, ${r.trace?.source_requests ?? 0} data requests</span></div>`;
  msg.querySelector(".trace-head").addEventListener("click", e => {
    const t = msg.querySelector(".trace"); t.classList.toggle("collapsed");
    e.currentTarget.setAttribute("aria-expanded", String(!t.classList.contains("collapsed")));
  });
  await renderAnswer(msg, run, { animate: false });
})();

// The parts of the overall score with the weights this brief used (a "world class" brief scores level
// and ignores price). Older saved runs have no weights: the original fixed split.
function scoreParts(r) {
  const w = r.score_weights && Object.keys(r.score_weights).length ? r.score_weights
    : { tactical: 0.30, statistical: 0.25, character: 0.20, financial: 0.15, fitness: 0.10 };
  const decline = w.decline_from || 32;
  return [
    ["tactical", "Tactical fit", r.tactical_fit_score],
    ["statistical", "Output", r.statistical_rating],
    ["level", "Level", r.calibre],
    ["character", "Character", r.character_score * 10],
    ["financial", "Value for money", r.financial_viability],
    ["fitness", "Fitness and age", Math.max((10 - r.injury_risk) * 10 - 8 * Math.max(0, (r.age || 0) - decline), 0)],
  ].filter(([k]) => (w[k] || 0) > 0).map(([k, label, v]) => [`${label} · ${Math.round(w[k] * 100)}%`, v ?? 0]);
}
