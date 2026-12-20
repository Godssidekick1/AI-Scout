// Shortlist: every starred player across runs, side by side. Stored in this browser only.

import { ICON, header, footer, store, esc, num, money, league, club, verdictClass, download, toCSV } from "./common.js";
import { startField } from "./bg.js";
import { pitchSVG, positionsText } from "./viz.js";

header("shortlist.html");
footer();
startField().energy(0.06);

const root = document.getElementById("shortlist");
let sortKey = "overall_score", sortDir = -1, selected = null;

const COLS = [
  ["player_name", "Player", r => `<b>${esc(r.player_name)}</b><div class="faint" style="font-size:12px">${esc(club(r.team))} · ${esc(league(r.league))}</div>`],
  ["age", "Age", r => r.age ?? "–", true],
  ["overall_score", "Score", r => num(r.overall_score), true],
  ["verdict", "Verdict", r => `<span class="verdict ${verdictClass(r.verdict)}">${esc(r.verdict)}</span>`],
  ["tactical_fit_score", "Fit", r => num(r.tactical_fit_score), true],
  ["statistical_rating", "Output", r => num(r.statistical_rating), true],
  ["value", "Value", r => money(r.financial_assessment?.current_market_value_eur), true],
  ["value_gap", "Value gap", r => (r.value_gap != null ? `${r.value_gap > 0 ? "+" : ""}${Math.round(r.value_gap * 100)}%` : "–"), true],
  ["pos", "Plays", r => `<span class="muted">${esc(positionsText(r.positions))}</span>`, false, "wrap"],
];
const val = (r, k) => (k === "value" ? r.financial_assessment?.current_market_value_eur : r[k]) ?? -Infinity;

function render() {
  const list = store.shortlist();
  if (!list.length) {
    root.innerHTML = `<div class="empty"><h2>Your shortlist is empty</h2>
      <p>Star a player in the results and he lands here, with every run you keep.</p>
      <p><a class="btn primary" href="index.html">Start scouting</a></p></div>`;
    return;
  }
  list.sort((a, b) => {
    const x = val(a, sortKey), y = val(b, sortKey);
    return (typeof x === "string" ? x.localeCompare(y) : x - y) * sortDir;
  });
  if (!selected || !list.some(r => r.player_id === selected)) selected = list[0].player_id;
  const sel = list.find(r => r.player_id === selected);

  root.innerHTML = `
    <div style="display:flex;align-items:end;gap:12px;flex-wrap:wrap;margin-bottom:18px">
      <div><h1 class="voice" style="font-weight:400;font-size:40px">Shortlist</h1>
        <div class="muted">${list.length} player${list.length === 1 ? "" : "s"}, saved in this browser.</div></div>
      <div style="margin-left:auto;display:flex;gap:8px">
        <button class="btn" id="csv" type="button">${ICON.download} CSV</button>
        <button class="btn" id="json" type="button">${ICON.download} JSON</button>
        <button class="btn" id="clear" type="button">Clear</button>
      </div>
    </div>
    <div class="card" style="overflow-x:auto">
      <table class="cmp">
        <thead><tr>${COLS.map(([k, l, , n]) => `<th scope="col" data-k="${k}" aria-sort="${k === sortKey ? (sortDir < 0 ? "descending" : "ascending") : "none"}"${n ? ' style="text-align:right"' : ""}>${l}${k === sortKey ? (sortDir < 0 ? " ↓" : " ↑") : ""}</th>`).join("")}<th></th></tr></thead>
        <tbody>${list.map(r => `<tr data-pid="${esc(r.player_id)}" style="cursor:pointer${r.player_id === selected ? ";background:var(--accent-soft)" : ""}">
          ${COLS.map(([k, , f, n, cls]) => `<td${n ? ' class="n"' : cls ? ` class="${cls}"` : ""}>${f(r)}</td>`).join("")}
          <td><a class="btn" href="report.html?p=${encodeURIComponent(r.player_id)}" style="padding:5px 9px">Report</a></td></tr>`).join("")}</tbody>
      </table>
    </div>
    <div class="grid2">
      <div class="card section">
        <h2>${esc(sel.player_name)}</h2>
        <p class="voice" style="font-size:20px;line-height:1.4;margin:0 0 10px">${esc(sel.why_recommended || sel.executive_summary || "")}</p>
        <div class="faint" style="font-size:12.5px">Saved from “${esc(sel._query || "a search")}”</div>
      </div>
      <div class="card section pitch-wrap"><h2>Where he starts</h2>${pitchSVG(sel.positions)}</div>
    </div>`;

  root.querySelectorAll("th[data-k]").forEach(th => th.addEventListener("click", () => {
    if (sortKey === th.dataset.k) sortDir *= -1; else { sortKey = th.dataset.k; sortDir = th.dataset.k === "player_name" ? 1 : -1; }
    render();
  }));
  root.querySelectorAll("tbody tr").forEach(tr => tr.addEventListener("click", e => {
    if (e.target.closest("a")) return;
    selected = tr.dataset.pid; render();
  }));
  document.getElementById("csv").addEventListener("click", () => download("shortlist.csv", toCSV(list), "text/csv"));
  document.getElementById("json").addEventListener("click", () => download("shortlist.json", JSON.stringify(list, null, 2)));
  document.getElementById("clear").addEventListener("click", () => {
    if (confirm("Remove every player from the shortlist?")) { store.clear(); render(); }
  });
}
render();
