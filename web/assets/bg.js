// The animated background: faint pitch markings with players' runs drifting across as a flow field.
// `field.energy(0..1)` speeds it up while a run is going; `field.burst()` sends a sweep on results.

import { reducedMotion } from "./common.js";

export function startField(canvas = document.getElementById("field")) {
  if (!canvas) return { energy() {}, burst() {} };
  const ctx = canvas.getContext("2d");
  let W = 0, H = 0, dpr = 1, t = 0, target = 0.12, energy = 0.12, sweep = -1;
  let colors = read();
  const N = 140;
  const parts = Array.from({ length: N }, () => spawn());

  function read() {
    const cs = getComputedStyle(document.documentElement);
    return { chalk: cs.getPropertyValue("--chalk").trim(), dot: cs.getPropertyValue("--particle").trim(), accent: cs.getPropertyValue("--accent").trim() };
  }
  function spawn(x) {
    return { x: x ?? Math.random(), y: Math.random(), life: Math.random(), speed: 0.6 + Math.random() * 0.8, trail: [] };
  }
  function resize() {
    dpr = Math.min(devicePixelRatio || 1, 2);
    W = canvas.clientWidth; H = canvas.clientHeight;
    canvas.width = W * dpr; canvas.height = H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  addEventListener("resize", resize);
  addEventListener("themechange", () => { colors = read(); });
  resize();

  // smooth flow angle at (x, y): a couple of slow sine fields, like runs bending around a defence
  const angle = (x, y) => Math.sin(x * 3.1 + t * 0.15) * 0.9 + Math.cos(y * 4.3 - t * 0.11) * 0.7 + Math.sin((x + y) * 2.2 + t * 0.07) * 0.4;

  function pitch() {
    // a full pitch fitted to the viewport, very faint
    const m = Math.min(W, H) * 0.06;
    const pw = W - 2 * m, ph = H - 2 * m;
    ctx.strokeStyle = colors.chalk; ctx.lineWidth = 1.2;
    ctx.strokeRect(m, m, pw, ph);
    ctx.beginPath(); ctx.moveTo(W / 2, m); ctx.lineTo(W / 2, H - m); ctx.stroke();
    const r = Math.min(pw, ph) * 0.13;
    ctx.beginPath(); ctx.arc(W / 2, H / 2, r, 0, Math.PI * 2); ctx.stroke();
    const bw = pw * 0.13, bh = ph * 0.44, gw = pw * 0.045, gh = ph * 0.2;
    ctx.strokeRect(m, H / 2 - bh / 2, bw, bh); ctx.strokeRect(W - m - bw, H / 2 - bh / 2, bw, bh);
    ctx.strokeRect(m, H / 2 - gh / 2, gw, gh); ctx.strokeRect(W - m - gw, H / 2 - gh / 2, gw, gh);
    ctx.beginPath(); ctx.arc(m + bw, H / 2, r * 0.7, -1.0, 1.0); ctx.stroke();
    ctx.beginPath(); ctx.arc(W - m - bw, H / 2, r * 0.7, Math.PI - 1.0, Math.PI + 1.0); ctx.stroke();
  }

  // Idle (no search running) it draws every third frame, and nothing while the tab is hidden: the
  // full-rate field made long chats lag.
  let skip = 0;
  function frame() {
    if (!reducedMotion()) requestAnimationFrame(frame);
    if (document.hidden) return;
    const idle = target <= 0.15 && energy <= 0.2 && sweep < 0;
    if (idle && (skip = (skip + 1) % 3) !== 0) return;
    draw(idle ? 3 : 1);
  }
  function draw(steps) {
    for (let k = 1; k < steps; k++) { energy += (target - energy) * 0.03; t += 0.016 * (0.6 + energy * 2.2); }
    energy += (target - energy) * 0.03;
    t += 0.016 * (0.6 + energy * 2.2);
    ctx.clearRect(0, 0, W, H);
    pitch();

    const active = Math.floor(N * (0.35 + 0.65 * energy));
    ctx.lineWidth = 1.1;
    for (let i = 0; i < active; i++) {
      const p = parts[i];
      const a = angle(p.x, p.y);
      const v = 0.0007 * p.speed * (0.6 + energy * 3.2);
      p.x += Math.cos(a) * v * (H / W) + v * 0.6;     // a drift towards the right-hand goal
      p.y += Math.sin(a) * v;
      p.life += 0.004;
      p.trail.push([p.x * W, p.y * H]);
      if (p.trail.length > 18) p.trail.shift();
      if (p.x > 1.02 || p.y < -0.02 || p.y > 1.02 || p.life > 1.6) Object.assign(p, spawn(Math.random() * 0.2), { trail: [] });
      if (p.trail.length > 1) {
        ctx.strokeStyle = colors.dot;
        ctx.globalAlpha = Math.min(1, 0.06 + energy * 0.75) * Math.sin(Math.min(p.life, 1.57));
        ctx.beginPath(); ctx.moveTo(p.trail[0][0], p.trail[0][1]);
        for (const [x, y] of p.trail) ctx.lineTo(x, y);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    if (sweep >= 0) {               // results arrived: one vertical line sweeps across the pitch
      sweep += 0.018;
      const x = sweep * W;
      const g = ctx.createLinearGradient(x - 120, 0, x, 0);
      g.addColorStop(0, "transparent"); g.addColorStop(1, colors.accent);
      ctx.globalAlpha = 0.16 * (1 - sweep);
      ctx.fillStyle = g; ctx.fillRect(x - 120, 0, 120, H);
      ctx.globalAlpha = 1;
      if (sweep > 1) sweep = -1;
    }
  }
  if (reducedMotion()) draw(1); else frame();
  return {
    energy(v) { target = Math.max(0.05, Math.min(1, v)); },
    burst() { sweep = 0; },
  };
}
