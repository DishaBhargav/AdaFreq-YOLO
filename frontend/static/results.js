// The Results page: every number comes from /api/results, which reads the committed result files.
import { $, api, chip, CLASSES, className, h, pick } from "./lib.js";
import { dotPlot, legend, lineChart } from "./charts.js";

const ABOUT = {
  rtts_corrected_labels: "4,322 real foggy photos never used in training, with the motorcycles restored. This is the main test.",
  rtts_original_labels: "The same photos with the labels as we got them. They have no motorcycles, so the mean covers 4 classes.",
  rtts_difficult_ignored: "Boxes that the RTTS authors marked as difficult count neither for nor against a model.",
  dawn_val: "206 photos of the kind used in training. They also chose the best epoch, so this is not an independent test.",
};
const f2 = (v) => v.toFixed(2), pm = (r) => (r ? `${f2(r.mean)} ± ${f2(r.sd)}` : "pending");
let data, metric = "mAP50", seed = 42;

const table = (head, body) => h("table", {}, h("thead", {}, h("tr", {}, head.map((t, i) => h("th", { class: i ? "n" : null, scope: "col" }, t)))),
  h("tbody", {}, body.map((r) => h("tr", {}, r.map((c, i) => (i ? h("td", { class: "n" }, c) : h("th", { scope: "row" }, c)))))));

function scores() {
  const scoring = $("scoring").value, name = metric === "mAP50" ? "mAP50" : "mAP50-95";
  const rows = data.summary.filter((r) => r.scoring === scoring && r.metric === metric), mean = rows.filter((r) => r.class === "mean");
  const row = (m, c) => rows.find((r) => r.model === m.key && r.class === c);
  $("about").textContent = ABOUT[scoring];
  $("plot").replaceChildren(dotPlot(mean, `${name}, percent`, data.models));
  $("table").replaceChildren(table(["Model", "42", "43", "44", "Mean", "SD"], data.models.map((m) => {
    const r = row(m, "mean");
    return [chip(m.label, `m-${m.key}`), ...(r ? [r.seed42, r.seed43, r.seed44, r.mean, r.sd].map(f2) : ["pending", "", "", "", ""])];
  })));
  $("classes").replaceChildren(table(["Class", ...data.models.map((m) => m.label)],
    CLASSES.filter((c) => rows.some((r) => r.class === c)).map((c) => [className(c), ...data.models.map((m) => pm(row(m, c)))])));
}
function curves() {
  const series = data.models.map((m) => ({ key: m.key, label: m.label, points: (data.curves[`${m.key}_100ep_seed${seed}`] || []).map((p) => ({ x: p.epoch, y: p[metric] })) })).filter((q) => q.points.length);
  $("curves").replaceChildren(series.length ? lineChart(series, { yLabel: metric === "mAP50" ? "mAP50" : "mAP50-95" }) : h("p", {}, "No training record found."));
}

for (const b of $("metric").children) b.addEventListener("click", () => { metric = b.dataset.value; pick($("metric").children, metric); scores(); curves(); });
const seeds = $("seed").querySelectorAll("button");
for (const b of seeds) b.addEventListener("click", () => { seed = +b.dataset.value; pick(seeds, seed); curves(); });
$("scoring").addEventListener("change", scores);

// ---- replay of one run
let timer = null;
const stop = () => { clearInterval(timer); timer = null; $("play").textContent = "Play"; };
function replay() {
  const run = $("which").value, key = run.split("_100ep")[0], curve = data.curves[run] || [], readings = data.gpu[run] || [], at = +$("epoch").value;
  const e = curve[at - 1], end = curve.at(-1);
  if (!e) return;
  const near = readings.reduce((a, g) => (!a || Math.abs(g.minute - e.minute) < Math.abs(a.minute - e.minute) ? g : a), null);
  const gpu = near && Math.abs(near.minute - e.minute) < 1 ? `GPU ${near.busy.toFixed(0)}% busy, ${near.memory.toFixed(1)} GB in use, ${near.temperature.toFixed(0)} °C, ${near.power.toFixed(0)} W` : "no GPU reading at this time";
  $("now").textContent = `Epoch ${at} of ${curve.length}, minute ${e.minute.toFixed(1)}: mAP50 ${f2(e.mAP50)}, mAP50-95 ${f2(e.mAP50_95)}; ${gpu}.`;
  $("replayscore").replaceChildren(lineChart([{ key, label: "mAP50", points: curve.map((p) => ({ x: p.epoch, y: p.mAP50 })) }], { yLabel: "mAP50", until: at, yMin: 0 }));
  if (!readings.length) { $("replaygpu").replaceChildren(h("p", {}, "The GPU was not logged during this run.")); return; }
  const points = [{ x: 0, y: null }];
  for (const g of readings) {
    if (g.minute - points.at(-1).x > 1.5) points.push({ x: (g.minute + points.at(-1).x) / 2, y: null }); // a hole in the log stays a hole
    points.push({ x: g.minute, y: g.busy });
  }
  if (end.minute > points.at(-1).x) points.push({ x: end.minute, y: null });
  $("replaygpu").replaceChildren(lineChart([{ key, label: "GPU busy", points }], { yLabel: "percent busy", xLabel: "minutes", digits: 0, until: e.minute, yMin: 0, yMax: 100 }));
}
function chooseRun() {
  stop();
  $("epoch").max = (data.curves[$("which").value] || [1]).length;
  $("epoch").value = $("epoch").max;
  replay();
}
$("which").addEventListener("change", chooseRun);
$("epoch").addEventListener("input", () => { stop(); replay(); });
$("play").addEventListener("click", () => {
  if (timer) { stop(); return; }
  if ($("epoch").value === $("epoch").max) $("epoch").value = 1;
  $("play").textContent = "Pause";
  replay();
  timer = setInterval(() => {
    $("epoch").value = +$("epoch").value + 1;
    replay();
    if ($("epoch").value === $("epoch").max) stop();
  }, 120);
});

try {
  data = await api("/api/results");
  $("legend").append(legend(data.models));
  scores();
  curves();
  chooseRun();
  const runs = Object.entries(data.curves);
  $("runs").append(table(["Run", "Epochs run", "Best epoch", "Best mAP50-95", "mAP50 there"], runs.map(([k, c]) => {
    const best = c.reduce((a, b) => (b.mAP50_95 > a.mAP50_95 ? b : a));
    return [k, String(c.length), String(best.epoch), f2(best.mAP50_95), f2(best.mAP50)];
  })));
  $("sources").append(...runs.flatMap(([k], i) => [i ? ", " : "", h("a", { href: `/source/training_runs/${k}/results.csv` }, k.replace("_100ep_", " "))]));
  $("onoff").append(table(["Seed", "gamma", "mAP50 on", "mAP50 off", "Change", "mAP50-95 on", "mAP50-95 off"], data.seeds.map((s) => {
    const [on, off] = ["on", "off"].map((g) => data.gate.find((r) => r.seed === s && r.gate === g)), d = off.mAP50 - on.mAP50;
    return [String(s), on.gamma.toFixed(4), f2(on.mAP50), f2(off.mAP50), `${d >= 0 ? "+" : "−"}${f2(Math.abs(d))}`, f2(on.mAP50_95), f2(off.mAP50_95)];
  })));
  const kinds = ["fog", "rain", "sand", "snow", "RTTS"];
  $("alpha").append(table(["Seed", ...kinds], data.seeds.map((s) => [String(s), ...kinds.map((k) => data.alpha.find((a) => +a.seed === s && a.weather === k).alpha_mean.toFixed(3))])));
} catch (e) { $("problem").textContent = e.message; }
if (location.hash) document.querySelector(location.hash)?.scrollIntoView();
