// Full report for one player: report.html?run=<run id>&p=<player id>. Print gives the PDF.

import {
  ICON, header, footer, findReport, store, esc, num, money, league, club, verdictClass, verdictColor, download, slug,
} from "./common.js";
import { startField } from "./bg.js";
import { pitchSVG } from "./viz.js";

header("");
footer();
startField().energy(0.06);

const root = document.getElementById("report");
const params = new URLSearchParams(location.search);

const METRIC = {
  npxG: ["Non-penalty xG", "npxG_p90"], xA: ["Expected assists", "xA_p90"], key_passes: ["Key passes", "key_passes_p90"],
  xGChain: ["xG chain", "xGChain_p90"], xGBuildup: ["xG build-up", "xGBuildup_p90"], shots: ["Shots", "shots_p90"],
  goals: ["Goals", "goals_p90"], assists: ["Assists", "assists_p90"],
  tackles: ["Tackles", null], interceptions: ["Interceptions", null], progressive_passes: ["Progressive passes", null],
};
const STAT = [
  ["minutes_played", "Minutes", 0], ["goals", "Goals", 0], ["assists", "Assists", 0],
  ["npxG_p90", "npxG / 90", 2], ["xA_p90", "xA / 90", 2], ["key_passes_p90", "Key passes / 90", 1],
  ["xGChain_p90", "xG chain / 90", 2], ["xGBuildup_p90", "xG build-up / 90", 2], ["shots_p90", "Shots / 90", 1],
];

(async () => {
  const found = await findReport(params.get("run"), params.get("p"));
  if (!found) {
    root.innerHTML = `<div class="empty"><h2>Report not found</h2><p>Reports live in this browser tab. Run a search, then open a player from the results.</p>
      <p><a class="btn primary" href="index.html">Back to Scout</a></p></div>`;
    return;
  }
  const { run, report: r } = found;
  document.title = `${r.player_name} · AI Scout`;
  render(r, run);
})();

function render(r, run) {
  const fa = r.financial_assessment || {};
  const ch = r.character_report || {};
  const back = run ? `index.html?run=${encodeURIComponent(run.id)}` : "shortlist.html";
  const listed = store.isListed(r.player_id);
  const color = verdictColor(r.verdict);
  const C = 2 * Math.PI * 46;

  root.innerHTML = `
  <a class="btn no-print" href="${back}" style="margin-bottom:18px">${ICON.back} ${run ? "Back to results" : "Back to shortlist"}</a>
  <div class="report-head">
    <div>
      <div class="faint" style="font-size:13px">Scouting report${run?.query ? ` · “${esc(run.query)}”` : ""}</div>
      <h1>${esc(r.player_name)}</h1>
      <div class="meta">
        <span class="chip">${esc(club(r.team))}</span><span class="chip">${esc(league(r.league))}</span>
        <span class="chip">Age ${r.age ?? "–"}</span><span class="chip">Stats from ${esc(r.season)}</span>
        <span class="chip">Searched as ${esc(r.position)}</span>
      </div>
      <div class="no-print" style="display:flex;gap:8px;margin-top:16px;flex-wrap:wrap">
        <button class="btn primary" id="pdf" type="button">${ICON.print} Save as PDF</button>
        <button class="btn" id="json" type="button">${ICON.download} JSON</button>
        <button class="btn" id="star" type="button">${listed ? `${ICON.starOn} On shortlist` : `${ICON.star} Shortlist`}</button>
      </div>
    </div>
    <div style="text-align:center">
      <div class="ring" role="img" aria-label="Overall score ${num(r.overall_score)} out of 100, verdict ${esc(r.verdict)}">
        <svg viewBox="0 0 108 108"><circle class="bgc" cx="54" cy="54" r="46"/>
          <circle class="fgc" id="arc" cx="54" cy="54" r="46" stroke="${color}" stroke-dasharray="${C}" stroke-dashoffset="${C}"/></svg>
        <div class="num"><div><b>${num(r.overall_score)}</b><span>of 100</span></div></div>
      </div>
      <span class="verdict ${verdictClass(r.verdict)}" style="display:inline-block;margin-top:8px">${esc(r.verdict)}</span>
    </div>
  </div>

  ${r.why_recommended || r.executive_summary ? `
  <div class="card section" style="margin-top:22px">
    ${r.why_recommended ? `<p class="voice" style="font-size:24px;line-height:1.35;margin:0 0 10px">“${esc(r.why_recommended)}”</p>
      <div class="faint" style="font-size:12.5px;margin-bottom:${r.executive_summary ? 14 : 0}px">Why the finder agent picked him</div>` : ""}
    ${r.executive_summary ? `<p style="margin:0">${esc(r.executive_summary)}</p>` : ""}
  </div>` : ""}

  <div class="grid2">
    <div class="card section">
      <h2>How the score is made</h2>
      <div class="bars">
        ${scoreBars(r).join("")}
      </div>
      <div class="faint" style="font-size:12.5px">Tactical fit used ${Math.round((r.tactical_fit_coverage || 0) * 100)}% of its inputs.
        ${r.calibre != null ? `Level ${Math.round(r.calibre)}/100 from club strength, age-adjusted value and minutes.` : ""}
        ${r.role_score != null ? `Role score ${r.role_score > 0 ? "+" : ""}${num(r.role_score, 2)} (0 is an average player in the role).` : ""}</div>
    </div>
    <div class="card section pitch-wrap">
      <h2>Where he starts</h2>
      ${pitchSVG(r.positions)}
      <div class="faint" style="font-size:12.5px;margin-top:6px">Share of starts over the last two seasons, from Transfermarkt lineups. Attacking left to right.</div>
    </div>
  </div>

  ${projection(r)}

  <div class="card section" style="margin-top:16px">
    <h2>Last season${r.season_share < 0.995 ? ` <span class="faint" style="font-size:13px;font-weight:400">first ${Math.round(r.season_share * 100)}% of it</span>` : ""}</h2>
    <div class="tiles">${STAT.filter(([k]) => r.key_stats?.[k] !== undefined).map(([k, l, d]) =>
      `<div class="tile"><span>${l}</span><b>${k === "minutes_played" ? Math.round(r.key_stats[k]).toLocaleString() : num(r.key_stats[k], d)}</b></div>`).join("")}</div>
  </div>

  <div class="grid2">
    <div class="card section"><h2>Strengths</h2>${list(r.strengths, "good", "None stood out in the data.")}</div>
    <div class="card section"><h2>Weaknesses</h2>${list(r.weaknesses, "bad", "None stood out in the data.")}</div>
  </div>

  <div class="grid2">
    <div class="card section">
      <h2>Money</h2>
      <dl class="kv">
        <dt>Market value</dt><dd>${money(fa.current_market_value_eur)}${fa.market_value_is_estimate ? " <span class='faint'>(estimate)</span>" : ""}</dd>
        ${fa.likely_fee_m ? `<dt>Likely fee</dt><dd>${money(fa.likely_fee_m)} <span class="faint">(${Math.round(fa.fee_low_m)}–${Math.round(fa.fee_high_m)}M)</span></dd>
        ${fa.fee_chance != null ? `<dt>Within budget</dt><dd>${Math.round(fa.fee_chance * 100)}% <span class="faint">if his club sells</span></dd>` : ""}` : ""}
        <dt>Contract until</dt><dd>${esc(fa.contract_end_date || "–")}${fa.years_remaining ? ` <span class="faint">(${num(fa.years_remaining, 1)} yrs)</span>` : ""}</dd>
        <dt>Estimated wage</dt><dd>${fa.estimated_wage_weekly_eur ? `€${Math.round(fa.estimated_wage_weekly_eur / 1000)}k / week` : "–"}</dd>
        <dt>Agent</dt><dd>${esc(fa.agent || "–")}</dd>
        <dt>Deal difficulty</dt><dd>${esc(fa.transfer_feasibility || "–")}</dd>
        <dt>Value gap</dt><dd>${r.value_gap != null ? `${r.value_gap > 0 ? "+" : ""}${Math.round(r.value_gap * 100)}%` : "–"}</dd>
      </dl>
      ${fa.likely_fee_m ? `<div class="faint" style="font-size:12.5px;margin-top:10px">Likely fee: what big-five clubs have paid since 2017 for players of his value and age, with an 80% range. Clubs that refuse to sell never show up in that data.</div>` : ""}
      ${r.value_gap != null ? `<div class="faint" style="font-size:12.5px;margin-top:10px">Value gap: how much more his forecast output is worth than his price. Above zero means cheap for what he does.</div>` : ""}
    </div>
    <div class="card section">
      <h2>Character and risk</h2>
      <dl class="kv" style="margin-bottom:12px">
        <dt>Attitude</dt><dd>${num(r.character_score, 1)} / 10</dd>
        <dt>Injury risk</dt><dd>${num(r.injury_risk, 1)} / 10${(ch.injury_history || []).length ? "" : " <span class='faint'>(no history found)</span>"}</dd>
      </dl>
      ${(ch.injury_history || []).length ? `<div class="faint" style="font-size:12.5px;margin:-4px 0 12px">
        ${ch.injury_history.map(esc).join("<br>")}
        ${(ch.sources || []).includes("transfermarkt_lineups") ? "<br>From matchday squads in the Transfermarkt open dataset: a missed game can also be a suspension or a national-team tournament." : ""}</div>` : ""}
      ${(r.form_trend || []).length ? `<div style="font-size:13.5px;margin:0 0 12px">
        <div class="muted" style="margin-bottom:4px">Form${r.form_change != null ? `: output ${r.form_change >= 0 ? "up" : "down"} ${Math.abs(Math.round(r.form_change * 100))}% on the two seasons before` : ""}</div>
        <div class="faint" style="font-size:12.5px">${r.form_trend.map(esc).join("<br>")}</div></div>` : ""}
      ${list(r.risk_factors, "warn", "No risks flagged.")}
      ${(ch.discipline_issues || []).length ? `<details style="margin-top:12px;font-size:13.5px"><summary class="muted" style="cursor:pointer">What the news says (${ch.discipline_issues.length})</summary>
        ${list(ch.discipline_issues, "", "")}</details>` : ""}
    </div>
  </div>

  <div class="grid2">
    <div class="card section"><h2>Similar players</h2>${list(r.similar_players, "", "No close matches in the data.")}
      ${Object.keys(r.benchmark_comparison || {}).length ? `<div class="faint" style="font-size:12.5px;margin-top:10px">${Object.entries(r.benchmark_comparison).map(([k, v]) => `Similarity to ${esc(k)}: ${Math.round(v * 100)}%`).join("<br>")}</div>` : ""}
    </div>
    <div class="card section"><h2>Where this came from</h2>
      <div style="display:flex;gap:6px;flex-wrap:wrap">${(r.data_sources || []).map(s => `<span class="chip">${esc(SRC[s] || s)}</span>`).join("")}</div>
      <p class="faint" style="font-size:12.5px;margin:12px 0 0">The finder agent proposes names. Every number on this page comes from the data, not from the model.</p>
    </div>
  </div>`;

  requestAnimationFrame(() => {
    document.getElementById("arc").style.strokeDashoffset = String(C * (1 - (r.overall_score || 0) / 100));
    root.querySelectorAll(".fill").forEach(f => { f.style.width = f.dataset.w; });
  });
  document.getElementById("pdf").addEventListener("click", () => print());
  document.getElementById("json").addEventListener("click", () =>
    download(`${slug(r.player_name)}-report.json`, JSON.stringify(r, null, 2)));
  document.getElementById("star").addEventListener("click", e => {
    const on = store.toggle(r, run?.query || r._query || "");
    e.currentTarget.innerHTML = on ? `${ICON.starOn} On shortlist` : `${ICON.star} Shortlist`;
  });
}

const SRC = { forecast: "Forecast model", serper_news: "News search", transfermarkt: "Transfermarkt", transfermarkt_dataset: "Transfermarkt open data", understat: "Understat", futwiz: "EA FC ratings" };

function bar(label, v) {
  const w = Math.max(0, Math.min(100, v));
  return `<div class="bar" style="grid-template-columns:150px 1fr 38px"><span>${label}</span><span class="track"><span class="fill" data-w="${w}%"></span></span><span class="val">${num(v)}</span></div>`;
}

function list(items, cls, empty) {
  if (!items || !items.length) return `<p class="faint" style="margin:0;font-size:14px">${empty}</p>`;
  return `<ul class="list ${cls}">${items.map(i => `<li>${esc(i)}</li>`).join("")}</ul>`;
}

function projection(r) {
  const p = r.projection || {};
  const keys = Object.keys(p).filter(k => k.startsWith("pred_")).map(k => k.slice(5)).filter(k => p[`lo_${k}`] !== undefined);
  if (!keys.length) return "";
  const rows = keys.map(k => {
    const [label, statKey] = METRIC[k] || [k, null];
    const lo = p[`lo_${k}`], hi = p[`hi_${k}`], pred = p[`pred_${k}`];
    const now = statKey ? r.key_stats?.[statKey] : undefined;
    const top = Math.max(hi, now ?? 0) * 1.15 || 1;
    const x = v => `${(v / top) * 100}%`;
    return `<div class="range"><span>${label}</span><span class="rt">
        <span class="band" style="left:${x(lo)};width:calc(${x(hi)} - ${x(lo)})"></span>
        <span class="mid" style="left:${x(pred)}"></span>
        ${now !== undefined ? `<span class="now" style="left:${x(now)}" title="Last season ${num(now, 2)}"></span>` : ""}
      </span><span class="mono" style="text-align:right">${num(pred, 2)}</span></div>`;
  }).join("");
  return `
  <div class="card section" style="margin-top:16px">
    <h2>Next season at the new club, per 90</h2>
    ${rows}
    <div class="faint" style="font-size:12.5px;margin-top:10px">Bar: forecast with its 80% range. Ring: last season.
      ${p.expected_minutes ? `Expected minutes: ${Math.round(p.expected_minutes).toLocaleString()}.` : ""}
      The model beats “same as last season” by 16% on held-out seasons.</div>
  </div>`;
}

// The weights behind the overall score: they change with the brief (a "world class, money no object"
// brief puts level first and price at zero). Older saved reports have none: the original fixed split.
function scoreBars(r) {
  const w = r.score_weights && Object.keys(r.score_weights).length ? r.score_weights
    : { tactical: 0.30, statistical: 0.25, character: 0.20, financial: 0.15, fitness: 0.10 };
  const parts = [
    ["tactical", "Tactical fit", r.tactical_fit_score],
    ["statistical", "Output", r.statistical_rating],
    ["form", "Form", r.form_score],
    ["level", "Level", r.calibre],
    ["character", "Character", r.character_score * 10],
    ["financial", "Value for money", r.financial_viability],
    ["fitness", "Fitness and age", Math.max((10 - r.injury_risk) * 10 - 8 * Math.max(0, (r.age || 0) - (w.decline_from || 32)), 0)],
  ];
  return parts.filter(([k]) => (w[k] || 0) > 0 && k !== "decline_from")
    .map(([k, label, v]) => bar(`${label} · ${Math.round(w[k] * 100)}%`, v ?? 0));
}
