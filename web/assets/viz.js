// Two drawings shared by the pages: the pitch (where a player starts) and the agent graph.

import { esc } from "./common.js";

// ── pitch ─────────────────────────────────────────────────────
// Transfermarkt lineup positions -> spot on a pitch attacking left to right (his team's left is the top).
const SLOT = {
  "Goalkeeper": ["GK", 16, 68], "Centre-Back": ["CB", 42, 68], "Left-Back": ["LB", 52, 22], "Right-Back": ["RB", 52, 114],
  "Defensive Midfield": ["DM", 76, 68], "Central Midfield": ["CM", 102, 68], "Left Midfield": ["LM", 112, 24], "Right Midfield": ["RM", 112, 112],
  "Attacking Midfield": ["AM", 130, 68], "Left Winger": ["LW", 160, 28], "Right Winger": ["RW", 160, 108],
  "Second Striker": ["SS", 156, 68], "Centre-Forward": ["CF", 190, 68],
};
const ALIAS = { "Attack": "Centre-Forward", "Midfield": "Central Midfield", "Defender": "Centre-Back", "Left Wing-Back": "Left-Back", "Right Wing-Back": "Right-Back" };

export function pitchSVG(shares = {}, { id = "" } = {}) {
  const entries = Object.entries(shares)
    .map(([k, v]) => [SLOT[k] ? k : ALIAS[k], +v])
    .filter(([k, v]) => k && v > 0);
  const on = new Map();
  for (const [k, v] of entries) on.set(k, (on.get(k) || 0) + v);

  const lines = `
    <rect class="turf" x="2" y="2" width="206" height="132" rx="5"/>
    <rect class="ln" x="4" y="4" width="202" height="128" rx="3"/>
    <line class="ln" x1="105" y1="4" x2="105" y2="132"/>
    <circle class="ln" cx="105" cy="68" r="16"/>
    <rect class="ln" x="4" y="38" width="26" height="60"/><rect class="ln" x="180" y="38" width="26" height="60"/>
    <rect class="ln" x="4" y="54" width="9" height="28"/><rect class="ln" x="197" y="54" width="9" height="28"/>
    <path class="ln" d="M30 58 A12 12 0 0 1 30 78"/><path class="ln" d="M180 58 A12 12 0 0 0 180 78"/>`;
  let slots = "", spots = "", i = 0;
  const ordered = [...on.entries()].sort((a, b) => a[1] - b[1]);  // biggest drawn last
  for (const [name, [ab, x, y]] of Object.entries(SLOT)) {
    if (!on.has(name)) slots += `<circle class="slot" cx="${x}" cy="${y}" r="2.2"><title>${esc(name)}</title></circle>`;
  }
  for (const [name, v] of ordered) {
    const [ab, x, y] = SLOT[name];
    const r = 6 + Math.sqrt(v) * 13;
    spots += `<g><circle class="spot" cx="${x}" cy="${y}" r="${r.toFixed(1)}" style="animation-delay:${80 + i++ * 90}ms"><title>${esc(name)}: ${Math.round(v * 100)}% of starts</title></circle>
      <text class="lbl" x="${x}" y="${y + (r > 11 ? 0 : 3)}">${ab}</text>
      <text class="pct" x="${x}" y="${r > 11 ? y + 9 : y + r + 8}">${Math.round(v * 100)}%</text></g>`;
  }
  const label = entries.length
    ? `Share of starts: ${[...on.entries()].sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${Math.round(v * 100)}%`).join(", ")}`
    : "No lineup data for this player";
  return `<svg class="pitch" viewBox="0 0 210 136" role="img" aria-label="${esc(label)}"${id ? ` id="${id}"` : ""}>${lines}${slots}${spots}
    ${entries.length ? "" : `<text class="pct" x="105" y="72" style="font-size:9px">No lineup data</text>`}</svg>`;
}

export function positionsText(shares = {}) {
  const top = Object.entries(shares).sort((a, b) => b[1] - a[1]);
  if (!top.length) return "No lineup data";
  return top.slice(0, 3).map(([k, v]) => `${(SLOT[k] || SLOT[ALIAS[k]] || [k])[0]} ${Math.round(v * 100)}%`).join(" · ");
}

// ── agent graph ───────────────────────────────────────────────
export const NODES = {
  request_parser:     { label: "Read brief",   x: 88,  y: 6 },
  player_finder:      { label: "Finder agent", x: 16,  y: 64, agent: true },
  verifier:           { label: "Verifier",     x: 160, y: 64 },
  background_checker: { label: "Background",   x: 16,  y: 130 },
  financial_analyst:  { label: "Money",        x: 160, y: 130 },
  report_writer:      { label: "Reports",      x: 88,  y: 190 },
};
const EDGES = [
  ["request_parser", "player_finder", "M140 34 C140 50 68 46 68 64"],
  ["player_finder", "verifier", "M120 74 L160 74"],
  ["verifier", "player_finder", "M160 84 L120 84", "retry"],
  ["verifier", "background_checker", "M212 92 C212 112 68 108 68 130"],
  ["verifier", "financial_analyst", "M212 92 L212 130"],
  ["background_checker", "report_writer", "M68 158 C68 176 140 172 140 190"],
  ["financial_analyst", "report_writer", "M212 158 C212 176 140 172 140 190"],
];

export function graphSVG() {
  const edges = EDGES.map(([a, b, d, kind]) =>
    `<path class="edge${kind ? " " + kind : ""}" data-from="${a}" data-to="${b}" d="${d}"${kind === "retry" ? ' stroke-dasharray="3 3"' : ""}/>`).join("");
  const nodes = Object.entries(NODES).map(([id, n]) => `
    <g class="node" data-node="${id}">
      <rect class="pulse" x="${n.x}" y="${n.y}" width="104" height="28" rx="9"/>
      <rect x="${n.x}" y="${n.y}" width="104" height="28" rx="9"/>
      <text x="${n.x + 52}" y="${n.y + 18}" text-anchor="middle">${n.label}${n.agent ? " ✦" : ""}</text>
    </g>`).join("");
  return `<svg viewBox="0 0 280 222" role="img" aria-label="The pipeline: read brief, finder agent with verifier loop, background and money checks in parallel, then reports">${edges}${nodes}
    <text x="140" y="104" text-anchor="middle" style="font-size:8.5px;fill:var(--text-3)">retry if &lt; 5 confirmed</text></svg>`;
}

// Drive a rendered graph from run events.
export function graphController(root) {
  const node = id => root.querySelector(`.node[data-node="${id}"]`);
  const edgesInto = id => root.querySelectorAll(`.edge[data-to="${id}"]`);
  let finderRuns = 0;
  return {
    start(id) {
      const n = node(id); if (!n) return;
      n.classList.remove("done"); n.classList.add("run");
      if (id === "player_finder" && ++finderRuns > 1) {
        root.querySelector('.edge.retry')?.classList.add("live");
      } else {
        edgesInto(id).forEach(e => { if (!e.classList.contains("retry")) e.classList.add("live"); });
      }
    },
    end(id) {
      const n = node(id); if (!n) return;
      n.classList.remove("run"); n.classList.add("done");
      edgesInto(id).forEach(e => { e.classList.remove("live"); if (!e.classList.contains("retry") || finderRuns > 1) e.classList.add("done"); });
    },
    finish() {
      root.querySelectorAll(".node").forEach(n => { n.classList.remove("run"); });
      root.querySelectorAll(".edge.live").forEach(e => e.classList.replace("live", "done"));
    },
    reset() {
      finderRuns = 0;
      root.querySelectorAll(".node").forEach(n => n.classList.remove("run", "done"));
      root.querySelectorAll(".edge").forEach(e => e.classList.remove("live", "done"));
    },
  };
}
