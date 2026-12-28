// Behind the scenes: shows one recorded run step by step. Used live on the Real page and from saved records on the Demo page.
import { api, className, h, MODELS, save, stage } from "./lib.js";
import { lineChart } from "./charts.js";

const short = (v) => (v < 10 ? v.toFixed(2) : v.toFixed(1));
const why = (c) => (c.kept ? `Kept as box ${c.number}` : c.reason === "duplicate" ? `Dropped: same thing as box ${c.of} (overlap ${Math.round(100 * c.iou)}%)` : "Dropped: over the limit of 300 boxes");

function logText(r) {
  let at = 0;
  const lines = r.steps.map((q) => {
    const line = `${at.toFixed(2).padStart(9)} ms  ${q.name.padEnd(20)} ${short(q.ms).padStart(8)} ms  ${q.where.padEnd(12)} ${q.shape}`;
    at += q.ms;
    return line;
  });
  return [`${MODELS[r.model]}, seed ${r.seed}, on ${r.device_name}`, "  started  step                     took  on           output", ...lines, `${at.toFixed(2).padStart(9)} ms  done`].join("\n");
}

export function showBehind(root, r, photoUrl) {
  const c = r.counts, kept = r.candidates.filter((d) => d.kept), dropped = r.candidates.filter((d) => !d.kept);
  const total = r.steps.reduce((a, q) => a + q.ms, 0), most = Math.max(...r.steps.map((q) => q.ms));
  const view = stage(photoUrl, r.width, r.height, "Photo with the boxes of the chosen step");
  const picture = h("img", { alt: "", class: "map" }), words = h("p", { class: "caption", "aria-live": "polite" }), frame = h("div", { class: "frame" });
  const n = (v) => v.toLocaleString("en");
  const says = {
    "Read the photo": `The photo is ${r.width} × ${r.height} pixels.`,
    Resize: "The network gets a smaller copy with numbers from 0 to 1.",
    WaveGate: r.gate && `For this photo the gate gives alpha ${r.gate.alpha.toFixed(3)}. The learned strength gamma is ${r.gate.gamma.toFixed(4)}.`,
    "Static Haar filter": r.gate && `There is no gate here. The learned strength gamma is ${r.gate.gamma.toFixed(4)}.`,
    Backbone: "Bright places are where the coarse features respond most.",
    Neck: "The fine scale, used for small objects. Bright places respond most.",
    Head: `The network makes ${n(c.cells)} guesses. ${n(c.weak)} score ${r.floor} or less and go at once. These ${n(c.candidates)} are left.`,
    "Choose boxes": `Many of the ${n(c.candidates)} show the same object. The best-scoring box stays, and boxes of the same class that overlap it by more than ${100 * r.iou}% go. ${n(c.kept)} stay.`,
    "Back to photo size": `The final ${n(c.kept)} boxes on the original photo. The other pages hide the weaker ones with the score slider.`,
  };
  let at = 0, timer = null;

  function go(i) {
    at = i;
    const name = r.steps[i].name, map = name === "Backbone" ? r.maps[3] : name === "Neck" ? r.maps[1] : null;
    if (map) { picture.src = map.image; picture.alt = `${map.name}, mean strength`; }
    frame.replaceChildren(map ? picture : view.root);
    view.set(name === "Head" ? [{ items: r.candidates }] : ["Choose boxes", "Back to photo size"].includes(name) ? [{ items: kept }] : []);
    words.textContent = says[name];
    rows.forEach((row, k) => row.setAttribute("aria-pressed", String(k === i)));
  }
  const stop = () => { clearInterval(timer); timer = null; play.textContent = "Play the steps"; };
  const rows = r.steps.map((q, i) => h("button", { type: "button", class: "step", title: q.text, onclick: () => { stop(); go(i); } },
    h("span", {}, q.name), h("span", { class: "ms" }, `${short(q.ms)} ms`), h("span", { class: "meter" }, meter(q.ms / most)), h("span", { class: "shape" }, `${q.where}: ${q.shape}`)));
  const play = h("button", { type: "button", class: "main play", onclick: () => {
    if (timer) { stop(); return; }
    go(0);
    play.textContent = "Pause";
    timer = setInterval(() => {
      if (!root.isConnected || at === r.steps.length - 1) { stop(); return; }
      go(at + 1);
    }, 1800);
  } }, "Play the steps");

  // the table of candidates, with its own picture so that a row can be found on the photo
  const spot = stage(photoUrl, r.width, r.height, "Photo with the candidate boxes"), body = h("tbody");
  const sets = { All: r.candidates, Kept: kept, Dropped: dropped };
  const choose = (name) => {
    for (const b of filter.children) b.setAttribute("aria-pressed", String(b.textContent === name));
    spot.set([{ items: sets[name] }]);
    body.replaceChildren(...sets[name].map((d) => h("tr", { tabindex: 0, class: d.kept ? "kept" : null, onpointerenter: () => spot.highlight(d), onfocus: () => spot.highlight(d), onpointerleave: () => spot.highlight(null), onblur: () => spot.highlight(null) },
      h("td", {}, className(d.name)), h("td", { class: "n" }, d.score.toFixed(3)), h("td", { class: "n" }, String(d.stride)), h("td", {}, why(d)))));
  };
  const filter = h("div", { class: "group", role: "group", "aria-label": "Candidates shown" }, Object.keys(sets).map((k) => h("button", { type: "button", onclick: () => choose(k) }, k)));

  const { maps, ...plain } = r, json = JSON.stringify(plain, null, 1), copied = h("span", { role: "status" });
  root.replaceChildren(
    h("section", { class: "show" }, frame, h("div", { class: "words" },
      h("div", { class: "row" }, play, h("span", {}, `${short(total)} ms in all, on ${r.device_name}`)), words, h("div", { class: "steps", role: "group", "aria-label": "Steps" }, rows),
      h("p", { class: "note" }, "The times are measured; the playback is slowed down. The clocks wait for the GPU after every step, so a normal run is a little faster."))),
    h("section", { class: "stack" }, h("h3", {}, "How the boxes were chosen"),
      h("p", {}, `${n(c.cells)} guesses, ${n(c.candidates)} above a score of ${r.floor}, ${n(c.duplicate)} dropped as duplicates${c.limit ? `, ${n(c.limit)} over the limit` : ""}, ${n(c.kept)} kept.`),
      filter,
      h("div", { class: "two" }, h("div", {}, spot.root), h("div", { class: "scroll tall", tabindex: 0, role: "region", "aria-label": "Candidates" },
        h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Class"), h("th", { class: "n" }, "Score"), h("th", { class: "n" }, "Cell, pixels"), h("th", {}, "Decision"))), body))),
      h("p", { class: "note" }, `Point at a row to find it on the photo.${c.candidates > r.candidates.length ? ` The table has the best ${r.candidates.length} of ${n(c.candidates)}.` : ""}`)),
    h("section", { class: "stack" }, h("h3", {}, "What the layers respond to"), h("div", { class: "maps" }, maps.map((m) => h("figure", {}, h("img", { src: m.image, alt: `${m.name}: mean strength of its features` }), h("figcaption", {}, `${m.name} (${m.shape})`)))),
      h("p", { class: "note" }, "Mean strength over all channels, with each picture stretched to its own range: yellow is strong, purple is weak. Colours cannot be compared between pictures.")),
    h("section", { class: "stack" }, h("h3", {}, "Record of this run"), h("pre", { class: "log", tabindex: 0 }, logText(r)),
      h("div", { class: "row" }, h("button", { type: "button", class: "copy", onclick: async () => {
        try { await navigator.clipboard.writeText(json); copied.textContent = "Copied."; } catch { copied.textContent = "The browser did not allow copying. Use the download."; }
      } }, "Copy as JSON"), h("button", { type: "button", class: "json", onclick: () => save(new Blob([json], { type: "application/json" }), `run-${r.model}-seed${r.seed}.json`) }, "Download JSON"), copied)));
  choose("All");
  go(0);
}

function meter(part) {
  const bar = document.createElement("i");
  bar.style.width = `${Math.max(1, 100 * part)}%`;
  return bar;
}

// Live readings of the GPU, asked for only while `open()` is true and the tab is visible.
export function watchGpu(root, open) {
  const readings = [], began = performance.now();
  let busy = false;
  const text = h("p", { class: "gpu" }, "Reading the GPU."), chart = h("div");
  root.replaceChildren(text, chart);
  async function tick() {
    if (busy || !open() || document.hidden) return;
    busy = true;
    try {
      const g = await api("/api/gpu");
      if (!g.present) { text.textContent = "No NVIDIA GPU was found, so the models run on the CPU and there are no readings to show."; return; }
      const show = (v, unit, digits = 0) => (v == null ? "not reported" : `${v.toFixed(digits)}${unit}`);
      text.textContent = `${g.name}: ${show(g.utilisation, "%")} busy, ${show(g.memory_used == null ? null : g.memory_used / 1024, "", 1)} of ${show(g.memory_total == null ? null : g.memory_total / 1024, " GB", 1)} memory, ${show(g.temperature, " °C")}, ${show(g.power, " W")}`;
      const x = Math.round((performance.now() - began) / 1000), last = readings.at(-1);
      if (last && x - last.x > 5) readings.push({ x: last.x + 1, y: null }); // the panel was closed: leave a gap
      if (!last || x > last.x) readings.push({ x, y: g.utilisation });
      if (readings.length > 90) readings.shift();
      if (readings.length > 1) chart.replaceChildren(lineChart([{ key: "gpu", label: "GPU busy", points: readings }], { yLabel: "GPU busy, percent", xLabel: "seconds", digits: 0, yMin: 0, yMax: 100 }));
    } catch (e) { text.textContent = e.message; } finally { busy = false; }
  }
  setInterval(tick, 1000);
  tick();
}
