// Two small charts: dots with mean and spread, and lines over epochs. Marks have tooltips; each page also has a table.
import { h, s, MODELS } from "./lib.js";

const tip = h("div", { id: "tip", hidden: true });
document.body.append(tip);

function showTip(text, x, y) {
  tip.textContent = text;
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(4, Math.min(innerWidth - r.width - 4, x + 14))}px`;
  tip.style.top = `${y + r.height + 20 > innerHeight ? y - r.height - 12 : y + 16}px`;
}
const hideTip = () => { tip.hidden = true; };
function hover(e, text) {
  e.addEventListener("pointermove", (ev) => showTip(text, ev.clientX, ev.clientY));
  e.addEventListener("pointerleave", hideTip);
  return e;
}

function ticks(lo, hi, want = 5) {
  const raw = (hi - lo) / want, p = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map((m) => m * p).find((v) => v >= raw), out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}

// rows: one per model with seed42, seed43, seed44, mean and sd
export function dotPlot(rows, title, models) {
  const W = 560, left = 170, right = 24, rowH = 44, top = 10, H = top + models.length * rowH + 48;
  const all = rows.flatMap((r) => [r.seed42, r.seed43, r.seed44, r.mean - r.sd, r.mean + r.sd]);
  const pad = (Math.max(...all) - Math.min(...all)) * 0.08 || 1, lo = Math.min(...all) - pad, hi = Math.max(...all) + pad;
  const x = (v) => left + ((v - lo) / (hi - lo)) * (W - left - right);
  const words = rows.map((r) => `${MODELS[r.model]} mean ${r.mean.toFixed(2)}, standard deviation ${r.sd.toFixed(2)}`).join("; ");
  const svg = s("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${title}. ${words}` });
  for (const t of ticks(lo, hi)) {
    svg.append(s("line", { class: "grid", x1: x(t), x2: x(t), y1: top, y2: H - 44 }), s("text", { x: x(t), y: H - 27, "text-anchor": "middle" }, String(t)));
  }
  svg.append(s("text", { x: (left + W - right) / 2, y: H - 7, "text-anchor": "middle" }, title));
  models.forEach((m, i) => {
    const y = top + rowH * (i + 0.5), r = rows.find((q) => q.model === m.key);
    svg.append(s("text", { class: "strong", x: 4, y: y + 5 }, m.label));
    if (!r) {
      svg.append(s("text", { x: left, y: y + 5 }, "pending"));
      return;
    }
    const g = s("g", { class: `s-${m.key}` },
      s("line", { class: "range", x1: x(r.mean - r.sd), x2: x(r.mean + r.sd), y1: y, y2: y }),
      s("line", { class: "mean", x1: x(r.mean), x2: x(r.mean), y1: y - 13, y2: y + 13 }),
      hover(s("rect", { class: "hit", x: left, y: y - rowH / 2, width: W - left - right, height: rowH }), `${m.label}\nmean ${r.mean.toFixed(2)}, standard deviation ${r.sd.toFixed(2)}`));
    for (const seed of [42, 43, 44]) {
      g.append(hover(s("circle", { class: "dot ring", cx: x(r[`seed${seed}`]), cy: y, r: 6 }), `${m.label}, seed ${seed}\n${r[`seed${seed}`].toFixed(2)}`));
    }
    svg.append(g);
  });
  return svg;
}

// series: [{ key, label, points: [{ x, y }] }]; y is null where there is no reading
export function lineChart(series, { yLabel, xLabel = "epoch", digits = 1, yMin = null, yMax = null, until = null }) {
  const W = 760, H = 320, left = 52, right = 16, top = 12, bottom = 48;
  const pts = series.flatMap((q) => q.points), xs = [...new Set(pts.map((p) => p.x))].sort((a, b) => a - b), ys = pts.map((p) => p.y).filter((v) => v != null);
  const x0 = xs[0], x1 = xs.at(-1), lo = yMin ?? Math.min(...ys), hi = yMax ?? Math.max(...ys) * 1.05;
  const X = (v) => left + ((v - x0) / (x1 - x0 || 1)) * (W - left - right), Y = (v) => H - bottom - ((v - lo) / (hi - lo || 1)) * (H - top - bottom);
  const svg = s("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${yLabel} by ${xLabel}: ${series.map((q) => q.label).join(", ")}` });
  for (const t of ticks(lo, hi)) {
    svg.append(s("line", { class: "grid", x1: left, x2: W - right, y1: Y(t), y2: Y(t) }), s("text", { x: left - 7, y: Y(t) + 4, "text-anchor": "end" }, String(t)));
  }
  for (const t of ticks(x0, x1, 8)) svg.append(s("text", { x: X(t), y: H - 28, "text-anchor": "middle" }, String(t)));
  svg.append(s("text", { x: (left + W) / 2, y: H - 7, "text-anchor": "middle" }, `${xLabel} (vertical axis: ${yLabel})`));
  for (const q of series) {
    let d = "", pen = false;
    for (const p of q.points) {
      if (until != null && p.x > until) break;
      if (p.y == null) { pen = false; continue; } // a missing reading breaks the line, so gaps stay visible
      d += `${pen ? "L" : "M"}${X(p.x).toFixed(1)} ${Y(p.y).toFixed(1)}`;
      pen = true;
    }
    svg.append(s("path", { class: `line s-${q.key}`, d }));
  }
  const cross = s("line", { class: "cross", y1: top, y2: H - bottom, visibility: "hidden" });
  const area = s("rect", { class: "hit", x: left, y: top, width: W - left - right, height: H - top - bottom });
  area.addEventListener("pointermove", (e) => {
    const b = svg.getBoundingClientRect(), v = x0 + ((((e.clientX - b.left) / b.width) * W - left) / (W - left - right)) * (x1 - x0);
    const near = xs.reduce((a, c) => (Math.abs(c - v) < Math.abs(a - v) ? c : a), x0);
    cross.setAttribute("x1", X(near));
    cross.setAttribute("x2", X(near));
    cross.setAttribute("visibility", "visible");
    const lines = series.map((q) => {
      const p = q.points.find((a) => a.x === near);
      return `${q.label}: ${!p ? "stopped" : p.y == null ? "no reading" : p.y.toFixed(digits)}`;
    });
    showTip(`${xLabel} ${near}\n${lines.join("\n")}`, e.clientX, e.clientY);
  });
  area.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  svg.append(cross, area);
  return svg;
}

export const legend = (models) => h("div", { class: "row" }, models.map((m) => h("span", { class: "chip" }, h("i", { class: `m-${m.key}` }), m.label)));
