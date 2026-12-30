// The Scout page: a chat. Chats are saved in this browser (localStorage), listed in the side panel, and
// survive a reload, even mid-search (the page reattaches to the run on the server). A follow-up in the same
// chat refines the last brief and re-checks its shortlist; "New scouting" starts over.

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
const side = document.getElementById("chats");
const chatList = document.getElementById("chat-list");

let live = false;
let busy = false;
let current = null;                 // the open chat
const running = new Map();          // "chatId:turnIndex" -> the turn's element while its run is going

sendBtn.innerHTML = ICON.send;
suggest.innerHTML = DEMOS.map(d => `<button type="button" data-q="${esc(d.query)}">${esc(d.label)}</button>`).join("");
suggest.addEventListener("click", e => {
  const b = e.target.closest("button[data-q]");
  if (b) { input.value = b.dataset.q; grow(); submit(); }
});

const liveHint = "Live: runs the real agent on free data. A search takes about a minute.";
const chatHint = "Follow-ups refine this search (“only left-footed ones”, “cheaper”, “show me others”). New scouting starts over.";
health().then(h => {
  live = !!(h && h.gemini);
  hint.textContent = !live
    ? (h ? "Demo: the search server has no Gemini key yet, so a brief replays one of three recorded runs."
         : "Demo: the search server is offline or waking up, so a brief replays one of three recorded runs. Reload in a minute for a live search.")
    : current?.turns.length ? chatHint : liveHint;
});

// ── saved chats ───────────────────────────────────────────────
const CHATS = "scout.chats";
const chats = {
  all() {
    try { return JSON.parse(localStorage.getItem(CHATS) || "[]"); } catch { return []; }
  },
  get(id) { return this.all().find(c => c.id === id) || null; },
  save(chat) {
    chat.updated = Date.now();
    const list = this.all().filter(c => c.id !== chat.id);
    list.unshift(chat);
    for (;;) {
      try { localStorage.setItem(CHATS, JSON.stringify(list.slice(0, 50))); return; }
      catch {                       // full: trim the oldest chat's logs, then drop old chats
        if (list.length <= 1) return;
        const old = list.pop();
        old.turns.forEach(t => t.runId && store.dropRun(t.runId));
      }
    }
  },
  remove(id) {
    const chat = this.get(id);
    chat?.turns.forEach(t => t.runId && store.dropRun(t.runId));
    localStorage.setItem(CHATS, JSON.stringify(this.all().filter(c => c.id !== id)));
  },
};
let saveTimer = null;
function saveSoon(chat) {           // log lines arrive in bursts: write at most once a second
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => chats.save(chat), 800);
}
const newId = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 6);

function ago(ms) {
  const m = Math.round((Date.now() - ms) / 60000);
  if (m < 1) return "just now";
  if (m < 60) return `${m} min ago`;
  const h = Math.round(m / 60);
  if (h < 24) return `${h} h ago`;
  const d = Math.round(h / 24);
  return d === 1 ? "yesterday" : `${d} days ago`;
}

function renderChatList() {
  const list = chats.all();
  chatList.innerHTML = list.length ? list.map(c => `
    <div class="chat-item${current && c.id === current.id ? " on" : ""}" data-id="${esc(c.id)}" role="button" tabindex="0">
      <span class="chat-title">${esc(c.title)}</span>
      <span class="chat-meta">${c.turns.length} search${c.turns.length === 1 ? "" : "es"} · ${ago(c.updated)}</span>
      <button class="chat-del" type="button" aria-label="Delete this chat" title="Delete">${ICON.x || "×"}</button>
    </div>`).join("") : `<div class="faint chat-empty">Your searches will be saved here, in this browser.</div>`;
}
chatList.addEventListener("click", e => {
  const item = e.target.closest(".chat-item");
  if (!item) return;
  if (e.target.closest(".chat-del")) {
    const c = chats.get(item.dataset.id);
    if (c && confirm(`Delete “${c.title}”?`)) {
      chats.remove(item.dataset.id);
      if (current?.id === item.dataset.id) newChat();
      renderChatList();
    }
    return;
  }
  openChat(item.dataset.id);
  side.classList.remove("open");
});
chatList.addEventListener("keydown", e => {
  if ((e.key === "Enter" || e.key === " ") && e.target.classList.contains("chat-item")) { e.preventDefault(); e.target.click(); }
});
document.getElementById("new-chat").addEventListener("click", () => { newChat(); side.classList.remove("open"); input.focus(); });
const toggle = document.getElementById("chats-toggle");
document.querySelector(".top-right")?.prepend(toggle);         // on phones the chat list opens from the header
toggle.addEventListener("click", () => side.classList.toggle("open"));

function newChat() {
  current = null;
  thread.innerHTML = "";
  scout.classList.remove("chatting");
  hero.hidden = false;
  hero.querySelector(".hero-dock-slot").append(dock);
  history.replaceState(null, "", location.pathname);
  if (live) hint.textContent = liveHint;
  renderChatList();
}

function openChat(id) {
  const chat = chats.get(id);
  if (!chat) { newChat(); return; }
  current = chat;
  thread.innerHTML = "";
  scout.classList.add("chatting"); scout.append(dock); hero.hidden = true;
  history.replaceState(null, "", `?chat=${encodeURIComponent(id)}`);
  chat.turns.forEach((t, i) => {
    const el = running.get(`${chat.id}:${i}`);
    if (el) { thread.append(el); return; }           // its run is going in this tab: put the live view back
    thread.append(restoreTurn(chat, t, i));
  });
  if (live) hint.textContent = chatHint;
  renderChatList();
  requestAnimationFrame(() => thread.lastElementChild?.scrollIntoView({ block: "start" }));
}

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
      { duration: 500, easing: "cubic-bezier(.2,.7,.2,1)" });
  }
  setTimeout(() => { hero.hidden = true; }, 350);
}

async function submit(text) {
  const q = (text ?? input.value).trim();
  if (busy || q.length < 3) return;
  enterChat();
  if (text === undefined) { input.value = ""; }
  if (!current) {
    current = { id: newId(), title: q.length > 60 ? q.slice(0, 57) + "…" : q, turns: [] };
    history.replaceState(null, "", `?chat=${encodeURIComponent(current.id)}`);
  }
  await runTurn(current, q);
}

// What a follow-up refines: every earlier brief in this chat, and the last shortlist.
function previousFor(chat, upto) {
  const done = chat.turns.slice(0, upto).filter(t => t.status === "done" && !store.run(t.runId)?.result?.reply);
  if (!done.length) return null;
  const last = store.run(done[done.length - 1].runId);
  const players = (last?.result?.reports || []).slice(0, 15).map(r => ({ name: r.player_name, team: r.team || "" }));
  return { query: done.map(t => t.q).join(" Then: ").slice(0, 2400), players };
}

// ── edit and copy a prompt ────────────────────────────────────
function userBubble(q) {
  return `<div class="msg-user"><div class="bubble">${esc(q)}</div>
    <div class="msg-tools">
      <button type="button" data-act="copy" title="Copy" aria-label="Copy prompt">${ICON.copy}</button>
      <button type="button" data-act="edit" title="Edit" aria-label="Edit prompt">${ICON.edit}</button>
    </div></div>`;
}
thread.addEventListener("click", async e => {
  const b = e.target.closest(".msg-tools button");
  if (!b) return;
  const turnEl = b.closest(".turn");
  const i = Number(turnEl.dataset.i);
  const q = current?.turns[i]?.q ?? turnEl.querySelector(".bubble").textContent;
  if (b.dataset.act === "copy") {
    try { await navigator.clipboard.writeText(q); } catch { /* blocked: select instead */ }
    b.innerHTML = ICON.check; setTimeout(() => { b.innerHTML = ICON.copy; }, 1200);
    return;
  }
  if (busy) { hint.textContent = "Wait for the current search to finish before editing."; return; }
  const user = turnEl.querySelector(".msg-user");
  user.classList.add("editing");
  user.innerHTML = `<div class="edit-box"><textarea rows="2">${esc(q)}</textarea>
    <div class="edit-actions"><button class="btn" type="button" data-edit="cancel">Cancel</button>
    <button class="btn primary" type="button" data-edit="send">Send</button></div></div>`;
  const ta = user.querySelector("textarea");
  ta.style.height = Math.min(ta.scrollHeight + 4, 260) + "px";
  ta.focus(); ta.setSelectionRange(ta.value.length, ta.value.length);
  const send = async () => {
    const text = ta.value.trim();
    if (text.length < 3) return;
    // Like editing a message in ChatGPT: this search and everything after it are replaced.
    current.turns.slice(i).forEach(t => t.runId && store.dropRun(t.runId));
    current.turns = current.turns.slice(0, i);
    while (turnEl.nextSibling) turnEl.nextSibling.remove();
    turnEl.remove();
    if (i === 0) current.title = text.length > 60 ? text.slice(0, 57) + "…" : text;
    chats.save(current);
    await runTurn(current, text);
  };
  user.querySelector('[data-edit="send"]').addEventListener("click", send);
  user.querySelector('[data-edit="cancel"]').addEventListener("click", () => {
    user.classList.remove("editing");
    user.outerHTML = userBubble(q);
  });
  ta.addEventListener("keydown", ev => {
    if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); send(); }
    if (ev.key === "Escape") user.querySelector('[data-edit="cancel"]').click();
  });
});

// ── event sources: the live server, or a recorded run ─────────
async function* liveEvents(q, previous = null) {
  const offline = () => Object.assign(new Error(
    "The search server just went offline. It runs on the owner's computer, so it isn't always on. "
    + "Send a brief again to see a recorded demo run, or come back later for a live search."), { offline: true });
  let r;
  try {
    r = await fetch("api/scout", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ query: q, previous }) });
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
  let buf = "", runId = null, finished = false;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        const data = block.split("\n").filter(l => l.startsWith("data: ")).map(l => l.slice(6)).join("");
        if (!data) continue;
        const e = JSON.parse(data);
        if (e.type === "start") runId = e.run_id;
        if (e.type === "result" || e.type === "error") finished = true;
        yield e;
      }
    }
  } catch { /* the connection dropped mid-run: fall through and collect the result */ }
  if (finished || !runId) return;
  // The tunnel reset the connection, but the search keeps running on the server: wait for its result.
  yield { type: "reconnecting" };
  const until = Date.now() + 5 * 60 * 1000;
  while (Date.now() < until) {
    await new Promise(res => setTimeout(res, 3000));
    try {
      const p = await fetch(`api/scout/${runId}`);
      if (p.status === 404) return;
      if (!p.ok) continue;
      const j = await p.json();
      if (j.status === "done") { yield j.event; return; }
    } catch { /* still offline: keep trying */ }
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

// After a reload mid-search: the run kept going on the server, so wait for its result there.
async function* resumeEvents(runId) {
  yield { type: "reconnecting" };
  const until = Date.now() + 10 * 60 * 1000;
  while (Date.now() < until) {
    try {
      const p = await fetch(`api/scout/${runId}`);
      if (p.status === 404) {
        yield { type: "error", message: "The search server restarted, so this search was lost. Send it again." };
        return;
      }
      if (p.ok) {
        const j = await p.json();
        if (j.status === "done") { yield j.event; return; }
      }
    } catch { /* offline for a moment: keep trying */ }
    await sleep(3000);
  }
}

function aiShell(done) {
  return `<div class="msg-ai">
    <div class="ai-head">${MARK}<span>AI Scout</span><span class="faint mode"></span></div>
    <div class="trace${done ? " done collapsed" : ""}">
      <button class="trace-head" type="button" aria-expanded="${!done}">
        <span class="spin" aria-hidden="true"></span><span class="title">${done ? "" : "Starting"}</span>
        <span class="faint clock mono">${done ? "" : "0s"}</span><span class="chev" aria-hidden="true">${ICON.chev}</span>
      </button>
      <div class="trace-body">
        <div class="graph">${graphSVG()}</div>
        <div class="log" aria-live="polite"></div>
      </div>
    </div>
    <div class="reply" hidden></div>
    <div class="results"></div></div>`;
}

function turnShell(i, q, done) {
  const el = document.createElement("div");
  el.className = "turn";
  el.dataset.i = i;
  el.innerHTML = userBubble(q) + aiShell(done);
  return el;
}

thread.addEventListener("click", e => {
  const head = e.target.closest(".trace-head");
  if (!head) return;
  const trace = head.closest(".trace");
  trace.classList.toggle("collapsed");
  head.setAttribute("aria-expanded", String(!trace.classList.contains("collapsed")));
});

const logRow = ([t, html, cls]) => `<div><span class="t">${t}</span><span class="${cls || ""}">${html}</span></div>`;

// A saved turn, drawn without animation.
function restoreTurn(chat, t, i) {
  const el = turnShell(i, t.q, true);
  const msg = el.querySelector(".msg-ai");
  const title = msg.querySelector(".title");
  const log = msg.querySelector(".log");
  log.innerHTML = (t.log || []).map(logRow).join("");
  const reply = msg.querySelector(".reply");
  if (t.status === "done") {
    const run = store.run(t.runId);
    title.textContent = run?.result?.reply ? `Answered in ${fmtTime(t.secs || 0)}` : `Worked for ${fmtTime(t.secs || 0)} · ${t.tools || 0} tool call${t.tools === 1 ? "" : "s"} · ${run?.result?.candidates_verified ?? 0} confirmed`;
    if (run) {
      const g = graphController(msg.querySelector(".graph"));
      for (const n of run.result.trace?.node_runs || []) { g.start(n); g.end(n); }
      g.finish();
      renderAnswer(msg, run, { animate: false, proposed: t.proposed || 0 });
    } else {
      reply.hidden = false;
      reply.textContent = "The results of this search were cleared from this browser to make space. Send the brief again to rerun it.";
    }
  } else if (t.status === "running") {
    title.textContent = "Reconnecting…";
    msg.querySelector(".trace").classList.remove("done");
  } else {
    title.textContent = t.status === "offline" ? "Server offline" : "Stopped";
    reply.hidden = false;
    reply.textContent = t.message || "This search did not finish.";
  }
  return el;
}

// One search in a chat: a new turn, or (resume = its index) one that was running when the page reloaded.
async function runTurn(chat, q, resume = null) {
  let i, turn;
  if (resume === null) {
    turn = { q, status: "running", log: [], at: Date.now() };
    chat.turns.push(turn);
    i = chat.turns.length - 1;
  } else {
    i = resume;
    turn = chat.turns[i];
  }
  const previous = resume === null ? previousFor(chat, i) : null;
  chats.save(chat);
  renderChatList();
  if (live) hint.textContent = chatHint;

  const key = `${chat.id}:${i}`;
  const turnEl = turnShell(i, q, false);
  const old = thread.querySelector(`.turn[data-i="${i}"]`);
  if (old && current?.id === chat.id) old.replaceWith(turnEl); else if (current?.id === chat.id) thread.append(turnEl);
  running.set(key, turnEl);
  turnEl.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });
  busy = true; grow();
  try {
    await playTurn(chat, turn, turnEl, q, previous, resume !== null);
  } finally {
    running.delete(key);
    busy = false; grow();
    if (current?.id === chat.id) input.focus();
  }
}

async function playTurn(chat, turn, turnEl, q, previous, resuming) {
  const msg = turnEl.querySelector(".msg-ai");
  const trace = msg.querySelector(".trace");
  const head = msg.querySelector(".trace-head");
  const title = msg.querySelector(".title");
  const clock = msg.querySelector(".clock");
  const log = msg.querySelector(".log");
  const graph = graphController(msg.querySelector(".graph"));
  if (resuming) log.innerHTML = (turn.log || []).map(logRow).join("");

  let source, demo = null;
  if (resuming && turn.serverRun) {
    source = resumeEvents(turn.serverRun);
    msg.querySelector(".mode").textContent = "· live";
  } else if (live) {
    source = liveEvents(q, previous);
    msg.querySelector(".mode").textContent = previous ? "· live · refining your last search" : "· live";
  } else {
    const pick = closestDemo(q);
    demo = await loadDemo(pick.id);
    source = demoEvents(demo);
    msg.querySelector(".mode").textContent = `· replaying a recorded run of “${pick.label}”`;
  }

  const t0 = performance.now() - (resuming ? Date.now() - (turn.at || Date.now()) : 0);
  let shownT = 0;
  const tick = setInterval(() => {
    clock.textContent = fmtTime(demo ? shownT : (performance.now() - t0) / 1000);
  }, 500);
  const line = (html, cls = "") => {
    const t = fmtTime(demo ? shownT : (performance.now() - t0) / 1000);
    log.insertAdjacentHTML("beforeend", logRow([t, html, cls]));
    log.scrollTop = log.scrollHeight;
    turn.log.push([t, html, cls]);
    if (turn.log.length > 150) turn.log.splice(1, 1);
    saveSoon(chat);
  };
  const fail = (status, message, heading) => {
    clearInterval(tick);
    field.energy(0.12);
    trace.classList.add("done");
    graph.finish();
    title.textContent = heading;
    const reply = msg.querySelector(".reply");
    reply.hidden = false;
    reply.textContent = message;
    Object.assign(turn, { status, message });
    chats.save(chat);
  };

  field.energy(0.75);
  let result = null, tools = turn.tools || 0, proposed = turn.proposed || 0;
  try {
    for await (const e of source) {
      if (e.t !== undefined) shownT = e.t;
      switch (e.type) {
        case "start":
          if (e.run_id) { turn.serverRun = e.run_id; chats.save(chat); }
          break;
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
        case "seed":
          line(`Re-checking the ${e.count} players from your last search against the new brief`, "tool");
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
        case "reconnecting":
          title.textContent = "Reconnecting to the search…";
          line("The connection dropped; the search is still running on the server. Waiting for its result…", "faint");
          break;
        case "error":
          throw new Error(e.message);
        case "result":
          result = e.result;
          break;
      }
    }
  } catch (err) {
    if (err.offline) {
      live = false;
      hint.textContent = "Demo: the search server is offline, so a brief replays one of three recorded runs.";
    }
    fail(err.offline ? "offline" : "failed", err.message || "Something went wrong.", err.offline ? "Server offline" : "Stopped");
    return;
  }
  if (!result) {
    fail("failed", "The connection to the search server dropped and the result could not be collected. Try the brief again.",
      "Connection lost");
    return;
  }
  clearInterval(tick);

  const secs = demo ? (demo.result?.trace?.total_ms || 0) / 1000 : (performance.now() - t0) / 1000;
  clock.textContent = fmtTime(secs);
  graph.finish();
  trace.classList.add("done");
  const toolCount = Math.max(result.trace?.tool_calls || 0, tools);   // the trace can miss calls the stream showed
  title.textContent = result.reply ? `Answered in ${fmtTime(secs)}`
    : `Worked for ${fmtTime(secs)} · ${toolCount} tool call${toolCount === 1 ? "" : "s"} · ${result.candidates_verified} confirmed`;
  field.energy(0.12);
  field.burst();
  setTimeout(() => { trace.classList.add("collapsed"); head.setAttribute("aria-expanded", "false"); }, 1400);

  const run = { id: demo ? `${demo.id}-${newId()}` : `run-${newId()}`, query: q, result, at: new Date().toISOString(),
                demoQuery: demo ? demo.query : null };
  store.saveRun(run);
  Object.assign(turn, { status: "done", runId: run.id, secs, tools: toolCount, proposed });
  clearTimeout(saveTimer);
  chats.save(chat);
  renderChatList();
  await renderAnswer(msg, run, { animate: current?.id === chat.id, proposed });
}

function nodeLine(e, line) {
  const d = e.detail || {};
  if (e.node === "request_parser" && d.constraints) {
    const c = d.constraints;
    if (c.request_kind === "not_scouting") return;
    if (c.request_kind === "named_players") return line(`Asked about: ${esc((c.named_players || []).join(", "))}`);
    const bits = [c.position_assumed ? "attacker" : c.position, c.tactical_system && `for ${c.tactical_system}`, c.target_team && !String(c.tactical_system || "").includes(c.target_team) && `at ${c.target_team}`,
      c.second_position && `${c.must_play_both ? "and" : "or"} ${c.second_position}`,
      c.min_age && `aged ${c.min_age}+`, c.max_age && `≤ ${c.max_age}`,
      c.min_goals && `${c.min_goals}+ goals`, c.min_assists && `${c.min_assists}+ assists`, c.max_height_cm && `≤ ${c.max_height_cm} cm`,
      ...[...(c.exclude_players || []), ...(c.exclude_clubs || []), ...(c.exclude_nationalities || [])].map(x => `not ${x}`),
      c.budget_max_m && (c.budget_stated ? `≤ ${c.budget_stated} (≈ €${c.budget_max_m}M)` : c.budget_min_m ? `€${c.budget_min_m}–${c.budget_max_m}M` : `≤ €${c.budget_max_m}M`),
      c.beat_benchmark && c.benchmark_player && `better than ${c.benchmark_player}`].filter(Boolean);
    line(`Brief: ${esc(bits.join(", "))}`);
  } else if (e.node === "verifier") {
    line(`${(d.verified || []).length} confirmed, ${(d.rejected || []).length} rejected`);
  } else if (e.node === "report_writer") {
    if (d.style) line(`No coach named, so tactical fit uses how ${esc(club(d.style.team))} play, from their data: ${esc(d.style.label)}`);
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
  const fresh = result.reply ? "" : freshness(result.errors || []);
  const demoQ = run.demoQuery || DEMOS.find(d => d.id === run.id)?.query;
  const demoNote = !demoQ ? ""
    : (run.query || "").trim() !== demoQ.trim()
      ? `<b>Recorded demo, not your brief.</b> The search server is offline right now, so this replays a saved run of “${esc(demoQ)}”. Reload in a minute and try again for a live search.`
      : `<b>Recorded demo.</b> The search server is offline right now, so this replays a saved run of this brief.`;
  res.innerHTML = `
    ${demoNote ? `<div class="note" style="margin-top:12px">${ICON.warn}<span>${demoNote}</span></div>` : ""}
    ${(result.notes || []).map(n => `<div class="note" style="margin-top:12px">${ICON.warn}<span>${esc(n)}</span></div>`).join("")}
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
  if (result.reply) return result.reply;
  const reps = result.reports || [], c = result.constraints || {}, rejected = result.rejected || [];
  if (c.request_kind === "named_players") return namedText(reps, c, rejected);
  if (!reps.length) {
    const near = rejected.slice(-3).map(r => `${r.name} (${r.reason})`).join("; ");
    return `Nobody in the five leagues met every part of this brief. ${near ? `The last names checked fell on: ${near}. ` : ""}Loosen one of those limits and I'll look again.`;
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

// "Is Palmer worth €120M?", "compare Saka and Raphinha": an answer about them, not a shortlist.
function namedText(reps, c, rejected) {
  const missing = rejected.map(r => `${r.name}: ${r.reason}.`).join(" ");
  if (!reps.length) return `I couldn't judge ${(c.named_players || []).join(" or ")}. ${missing}`;
  const money = r => {
    const f = r.financial_assessment || {};
    if (!f.likely_fee_m) return "";
    let s = `similar deals suggest a fee of about €${Math.round(f.likely_fee_m)}M (${Math.round(f.fee_low_m)}–${Math.round(f.fee_high_m)}M)`;
    if (c.budget_max_m && f.fee_chance != null) {
      s += `, so €${Math.round(c.budget_max_m)}M would be enough about ${Math.round(f.fee_chance * 100)}% of the time if his club sells`;
    }
    return s;
  };
  let s = reps.map((r, i) => {
    const m = money(r);
    return `${r.player_name} (${club(r.team)}, ${r.age ?? "age unknown"}) ${i || reps.length === 1 ? "scores" : "comes out ahead with"} ${num(r.overall_score)}${m ? `; ${m}` : ""}.`;
  }).join(" ");
  if (missing) s += ` ${missing}`;
  return `${s} Open ${reps.length === 1 ? "his card" : "a card"} for the numbers behind it.`;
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
  if (injuries) parts.push("Some players have no availability record, so their injury risk is a default.");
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
      <span>Value<b>${money(r.financial_assessment?.current_market_value_eur)}</b>${r.financial_assessment?.fee_chance != null ? `<small class="faint" title="Likely fee ${money(r.financial_assessment.likely_fee_m)}, from similar deals, if his club sells">${Math.round(r.financial_assessment.fee_chance * 100)}% in budget</small>` : ""}</span>
      <span>Fit<b>${num(r.tactical_fit_score)}</b></span>
      <span>Minutes<b>${mins ? Math.round(mins).toLocaleString() : "–"}${mins && r.season_share < 0.995 ? `<small class="faint" title="The latest archived stats for his league stop ${Math.round(r.season_share * 100)}% of the way through the season"> in ${Math.round(r.season_share * 100)}% of the season</small>` : ""}</b></span>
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
      ${(r.form_trend || []).length ? `<details class="form-trend" style="font-size:13px;margin:0 0 12px">
        <summary class="muted" style="cursor:pointer">Form${r.form_change != null ? `: output ${r.form_change >= 0 ? "up" : "down"} ${Math.abs(Math.round(r.form_change * 100))}% on the two seasons before` : ""}</summary>
        <div class="faint" style="font-size:12.5px;margin-top:6px">${r.form_trend.map(esc).join("<br>")}</div></details>` : ""}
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

// ── on load: the chat in the address bar (a reload), a run linked from a report page, or a new chat ──
(async () => {
  renderChatList();
  const params = new URLSearchParams(location.search);
  let id = params.get("chat");
  const runId = params.get("run");
  if (!id && runId) id = chats.all().find(c => c.turns.some(t => t.runId === runId))?.id;
  if (!id && runId) {
    // An older link to a run that isn't in any chat (a recorded demo, or a run from before chats were saved).
    let run = store.run(runId);
    if (!run && DEMOS.some(d => d.id === runId)) {
      try { const d = await loadDemo(runId); run = { id: `${d.id}-${newId()}`, query: d.query, result: d.result, demoQuery: d.query }; }
      catch { /* missing */ }
    }
    if (run) {
      store.saveRun(run);
      const chat = { id: newId(), title: run.query.slice(0, 60), turns: [{ q: run.query, status: "done", runId: run.id,
        secs: (run.result.trace?.total_ms || 0) / 1000, tools: run.result.trace?.tool_calls || 0, log: [], at: Date.now() }] };
      chats.save(chat);
      id = chat.id;
    }
  }
  if (!id || !chats.get(id)) { newChat(); input.focus(); return; }
  openChat(id);
  // A search that was running when the page reloaded: reattach to it on the server.
  const chat = current, last = chat.turns.length - 1;
  if (last >= 0 && chat.turns[last].status === "running" && !running.has(`${chat.id}:${last}`)) {
    if (chat.turns[last].serverRun) runTurn(chat, chat.turns[last].q, last);
    else { Object.assign(chat.turns[last], { status: "failed", message: "This search was interrupted by a reload. Send it again." });
           chats.save(chat); openChat(chat.id); }
  }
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
    ["form", "Form", r.form_score],
    ["level", "Level", r.calibre],
    ["character", "Character", r.character_score * 10],
    ["financial", "Value for money", r.financial_viability],
    ["fitness", "Fitness and age", Math.max((10 - r.injury_risk) * 10 - 8 * Math.max(0, (r.age || 0) - decline), 0)],
  ].filter(([k]) => (w[k] || 0) > 0).map(([k, label, v]) => [`${label} · ${Math.round(w[k] * 100)}%`, v ?? 0]);
}
