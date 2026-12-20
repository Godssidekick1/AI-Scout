// Shared by every page: header, theme, live/demo detection, storage, formatting, exports.

export const ICON = {
  copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>',
  edit: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/></svg>',
  check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>',
  x: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg>',
  menu: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 6h16M4 12h16M4 18h16"/></svg>',
  send: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5M5 12l7-7 7 7"/></svg>',
  sun: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
  moon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>',
  motion: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12h3l3-7 4 14 3-7h5"/></svg>',
  still: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12h18"/></svg>',
  chev: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9l6 6 6-6"/></svg>',
  star: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1L3.2 9.5l6.1-.9z"/></svg>',
  starOn: '<svg viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1L3.2 9.5l6.1-.9z"/></svg>',
  download: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 4v11M7 10l5 5 5-5M5 20h14"/></svg>',
  print: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M7 9V3h10v6M7 17H4v-7h16v7h-3M7 14h10v7H7z"/></svg>',
  arrow: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg>',
  back: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M19 12H5M11 6l-6 6 6 6"/></svg>',
  warn: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 9v4M12 17h.01M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>',
  plus: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>',
};

export const MARK = `<svg class="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
  <rect x="1.5" y="1.5" width="29" height="29" rx="8" fill="none" stroke="currentColor" stroke-width="1.6" opacity=".9"/>
  <path d="M16 1.5v29" stroke="currentColor" stroke-width="1.2" opacity=".45"/>
  <circle cx="16" cy="16" r="5.2" fill="none" stroke="currentColor" stroke-width="1.2" opacity=".45"/>
  <circle cx="22.5" cy="11" r="3" fill="var(--accent)"/>
</svg>`;

const PAGES = [["index.html", "Scout"], ["shortlist.html", "Shortlist"], ["how.html", "How it works"]];

// ── theme ─────────────────────────────────────────────────────
export function theme() {
  return document.documentElement.dataset.theme;
}
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  localStorage.setItem("scout.theme", t);
  const b = document.getElementById("theme-btn");
  if (b) { b.innerHTML = t === "dark" ? ICON.sun : ICON.moon; b.setAttribute("aria-label", t === "dark" ? "Use light theme" : "Use dark theme"); }
  window.dispatchEvent(new CustomEvent("themechange"));
}
(() => {
  const saved = localStorage.getItem("scout.theme");
  document.documentElement.dataset.theme = saved || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
})();

// ── header ────────────────────────────────────────────────────
export function header(active) {
  const el = document.createElement("header");
  el.className = "top";
  el.innerHTML = `
    <a class="brand" href="index.html">${MARK}<span>AI Scout</span></a>
    <nav class="nav" aria-label="Pages">${PAGES.map(([h, l]) =>
      `<a href="${h}"${h === active ? ' aria-current="page"' : ""}>${l}</a>`).join("")}</nav>
    <div class="top-right">
      <span class="status" id="status" title="Checking the server"><span class="dot"></span><span>Connecting</span></span>
      <button class="icon-btn" id="motion-btn" type="button"></button>
      <button class="icon-btn" id="theme-btn" type="button"></button>
    </div>`;
  document.body.prepend(el);
  document.getElementById("theme-btn").addEventListener("click", () => applyTheme(theme() === "dark" ? "light" : "dark"));
  const mb = document.getElementById("motion-btn");
  mb.innerHTML = motionOn ? ICON.motion : ICON.still;
  mb.title = motionOn ? "Animations on. Click to reduce them" : "Animations reduced (your system setting). Click to turn them on";
  mb.setAttribute("aria-label", mb.title);
  mb.setAttribute("aria-pressed", String(motionOn));
  mb.addEventListener("click", () => { localStorage.setItem("scout.motion", motionOn ? "off" : "on"); location.reload(); });
  applyTheme(theme());
  addEventListener("scroll", () => el.classList.toggle("scrolled", scrollY > 4), { passive: true });
  health().then(h => {
    const s = document.getElementById("status");
    if (h && h.gemini) {
      s.className = "status live";
      s.lastElementChild.textContent = "Live";
      s.title = `Server running with ${h.model}${h.forecast_model ? " and the forecast model" : ""}`;
    } else {
      s.className = "status demo";
      s.lastElementChild.textContent = "Demo";
      s.title = h ? "Server running without GOOGLE_API_KEY: showing recorded runs" : "No server: showing recorded runs";
    }
  });
  return el;
}

// ── server ────────────────────────────────────────────────────
let _health;
export function health() {
  if (!_health) {
    _health = fetch("api/health", { cache: "no-store" })
      .then(r => (r.ok ? r.json() : null))
      .catch(() => null);
  }
  return _health;
}

export async function loadDemo(id) {
  const r = await fetch(`demo/${id}.json`);
  if (!r.ok) throw new Error(`demo ${id} missing`);
  return r.json();
}

export const DEMOS = [
  { id: "winger", label: "Inverted winger for Slot's Liverpool", query: "Find an inverted winger for Slot's Liverpool 4-3-3, under 25, budget 60M" },
  { id: "midfielder", label: "Box-to-box midfielder for Arsenal", query: "Box-to-box midfielder for Arteta's Arsenal, under 26, max 50M" },
  { id: "centreback", label: "Ball-playing centre-back for Chelsea", query: "Ball-playing centre-back under 24 for Chelsea, budget 40M, from outside the Premier League" },
];

// Pick the recorded run closest to what was typed (demo mode only).
export function closestDemo(text) {
  const t = text.toLowerCase();
  const score = d => {
    const words = { winger: ["wing", "wide", "inverted", "inside forward", "liverpool", "slot"],
                    midfielder: ["midfield", "box-to-box", "box to box", "arsenal", "arteta", "cm", "number 8", "no.8"],
                    centreback: ["centre-back", "center-back", "centre back", "center back", "defender", "cb", "chelsea", "ball-playing"] }[d.id];
    return words.reduce((s, w) => s + (t.includes(w) ? 1 : 0), 0);
  };
  return DEMOS.slice().sort((a, b) => score(b) - score(a))[0];
}

// ── storage: runs (session) and shortlist (persistent) ────────
// Runs are kept in localStorage so chats survive a reload; the oldest go when space runs out.
const RUN_INDEX = "scout.runs";
const MAX_RUNS = 60;
export const store = {
  saveRun(run) {
    let idx = [];
    try { idx = JSON.parse(localStorage.getItem(RUN_INDEX) || "[]"); } catch { /* reset */ }
    idx = idx.filter(r => r.id !== run.id);
    const raw = JSON.stringify(run);
    for (;;) {
      try { localStorage.setItem(`scout.run.${run.id}`, raw); break; }
      catch {                                   // full: drop the oldest saved run and try again
        const old = idx.shift();
        if (!old) { sessionStorage.setItem(`scout.run.${run.id}`, raw); return; }
        localStorage.removeItem(`scout.run.${old.id}`);
      }
    }
    idx.push({ id: run.id, at: Date.now() });
    while (idx.length > MAX_RUNS) localStorage.removeItem(`scout.run.${idx.shift().id}`);
    localStorage.setItem(RUN_INDEX, JSON.stringify(idx));
  },
  run(id) {
    const raw = localStorage.getItem(`scout.run.${id}`) || sessionStorage.getItem(`scout.run.${id}`);
    try { return raw ? JSON.parse(raw) : null; } catch { return null; }
  },
  dropRun(id) { localStorage.removeItem(`scout.run.${id}`); },
  shortlist() {
    try { return JSON.parse(localStorage.getItem("scout.shortlist") || "[]"); } catch { return []; }
  },
  isListed(pid) { return this.shortlist().some(r => r.player_id === pid); },
  toggle(report, query) {
    const list = this.shortlist();
    const i = list.findIndex(r => r.player_id === report.player_id);
    if (i >= 0) list.splice(i, 1);
    else list.push({ ...report, _query: query, _saved: new Date().toISOString() });
    localStorage.setItem("scout.shortlist", JSON.stringify(list));
    return i < 0;
  },
  clear() { localStorage.removeItem("scout.shortlist"); },
};

// Find a report by run + player id: a saved run, a demo, or the shortlist.
export async function findReport(runId, pid) {
  let run = runId ? store.run(runId) : null;
  if (!run && runId && DEMOS.some(d => d.id === runId)) {
    const d = await loadDemo(runId);
    run = { id: d.id, query: d.query, result: d.result };
  }
  let report = run?.result?.reports?.find(r => r.player_id === pid);
  if (!report) report = store.shortlist().find(r => r.player_id === pid);
  return report ? { run, report } : null;
}

// ── formatting ────────────────────────────────────────────────
export const LEAGUE = { premier_league: "Premier League", la_liga: "La Liga", bundesliga: "Bundesliga", serie_a: "Serie A", ligue_1: "Ligue 1" };
export const league = k => LEAGUE[k] || k || "";
// Understat lists every club of a mid-season move ("Napoli,Torino").
export const club = t => String(t || "").split(",").map(x => x.trim()).filter(Boolean).join(" / ");
export const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
export const num = (v, d = 0) => (v === null || v === undefined || Number.isNaN(+v) ? "–" : (+v).toFixed(d));
export const money = m => (m === null || m === undefined || !+m ? "–" : `€${(+m).toFixed(+m < 10 ? 1 : 0)}M`);
export const pct = v => (v === null || v === undefined ? "–" : `${v > 0 ? "+" : ""}${Math.round(v * 100)}%`);
export const verdictClass = v => (v === "GO" ? "GO" : v === "NO-GO" ? "NO-GO" : "CAUTION");
export const verdictColor = v => getComputedStyle(document.documentElement).getPropertyValue(
  v === "GO" ? "--go" : v === "NO-GO" ? "--nogo" : "--caution").trim();

// ── exports ───────────────────────────────────────────────────
export function download(name, text, type = "application/json") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

const CSV_COLS = [
  ["player", r => r.player_name], ["team", r => club(r.team)], ["league", r => league(r.league)], ["season", r => r.season],
  ["age", r => r.age], ["verdict", r => r.verdict], ["overall", r => r.overall_score],
  ["tactical_fit", r => r.tactical_fit_score], ["stats", r => r.statistical_rating], ["character", r => r.character_score],
  ["value_for_money", r => r.financial_viability], ["injury_risk", r => r.injury_risk],
  ["market_value_eur_m", r => r.financial_assessment?.current_market_value_eur],
  ["value_is_estimate", r => r.financial_assessment?.market_value_is_estimate],
  ["contract_end", r => r.financial_assessment?.contract_end_date],
  ["minutes", r => r.key_stats?.minutes_played], ["npxG_p90", r => r.key_stats?.npxG_p90], ["xA_p90", r => r.key_stats?.xA_p90],
  ["xGChain_p90", r => r.key_stats?.xGChain_p90], ["role_score", r => r.role_score], ["value_gap", r => r.value_gap],
  ["main_position", r => Object.keys(r.positions || {})[0] || ""], ["summary", r => r.executive_summary],
];
export function toCSV(reports) {
  const cell = v => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [CSV_COLS.map(c => c[0]).join(","), ...reports.map(r => CSV_COLS.map(([, f]) => cell(f(r))).join(","))].join("\n");
}
export const slug = s => String(s || "scout").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 48);

// ── small helpers ─────────────────────────────────────────────
export const sleep = ms => new Promise(r => setTimeout(r, ms));
// Animations follow the system "reduce motion" setting unless the visitor picks with the header
// button (localStorage "scout.motion" = "on" | "off"). Even when reduced, progress indicators
// (spinner, flowing graph edges, the pulse on the running step) keep moving: see style.css.
const motionPref = localStorage.getItem("scout.motion");
const motionOn = motionPref === "on" || (motionPref !== "off" && !matchMedia("(prefers-reduced-motion: reduce)").matches);
document.documentElement.classList.toggle("reduce-motion", !motionOn);
export const reducedMotion = () => !motionOn;
export function footer() {
  const f = document.createElement("footer");
  f.className = "foot";
  f.innerHTML = `AI Scout · the LLM proposes, the data decides · free data: Understat, Transfermarkt open data, premierleague.com, legaseriea.it, ClubElo`;
  document.body.append(f);
}
