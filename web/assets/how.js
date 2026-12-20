// How it works: the graph plays a run on a loop, steps rise in as you scroll.

import { header, footer, sleep, reducedMotion } from "./common.js";
import { startField } from "./bg.js";
import { graphSVG, graphController } from "./viz.js";

header("how.html");
footer();
startField().energy(0.18);

const host = document.getElementById("big-graph");
host.innerHTML = graphSVG();
host.querySelector("svg").style.maxWidth = "460px";
host.querySelector("svg").style.margin = "0 auto";
const g = graphController(host);

const seen = new IntersectionObserver(entries => {
  for (const e of entries) if (e.isIntersecting) { e.target.classList.add("seen"); seen.unobserve(e.target); }
}, { threshold: 0.2 });
document.querySelectorAll(".step").forEach((s, i) => { s.style.transitionDelay = `${i * 60}ms`; seen.observe(s); });

// A run with one retry, played forever while the graph is on screen.
const SCRIPT = [
  ["start", "request_parser", 700], ["end", "request_parser", 200],
  ["start", "player_finder", 1800], ["end", "player_finder", 200],
  ["start", "verifier", 1300], ["end", "verifier", 300],
  ["start", "player_finder", 1300], ["end", "player_finder", 200],
  ["start", "verifier", 1100], ["end", "verifier", 200],
  ["start", "background_checker", 0], ["start", "financial_analyst", 1300],
  ["end", "background_checker", 0], ["end", "financial_analyst", 200],
  ["start", "report_writer", 900], ["end", "report_writer", 2200],
];
let visible = true;
new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(host);

(async () => {
  if (reducedMotion()) { for (const [a, n] of SCRIPT) g[a](n); g.finish(); return; }
  for (;;) {
    g.reset();
    for (const [a, n, wait] of SCRIPT) {
      while (!visible) await sleep(300);
      g[a](n);
      await sleep(wait);
    }
    g.finish();
    await sleep(600);
  }
})();
