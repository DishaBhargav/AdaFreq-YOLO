// The guided demo: photo, then each model in turn. Works from saved results; "Run live" replaces them with a fresh run.
import { showBehind } from "./behind.js";
import { $, api, counted, h, MODELS, pick, stage } from "./lib.js";

const STEPS = ["photo", "baseline", "adafreq", "static_haar"], SHOWN = 0.25;
const ORDER = { photo: "Photo", baseline: "Baseline", adafreq: "AdaFreq", static_haar: "Static Haar" };
let data, photo, view, step = 0, truth = false, timer = null, live = {}, inside = "adafreq";

const button = (value, text, click) => h("button", { type: "button", "data-value": value, onclick: click }, text);
const found = (model) => (live[photo.file]?.[model] || photo.results[model]);

function draw() {
  const key = STEPS[step], layers = [];
  let boxes = [];
  if (key !== "photo") {
    boxes = found(key).detections.filter((d) => d.score >= SHOWN);
    layers.push({ items: boxes });
  }
  if (truth) layers.unshift({ items: photo.truth, truth: true });
  view.set(layers);
  pick($("steps").children, key);
  $("title").textContent = key === "photo" ? `A photo in ${photo.weather === "sand" ? "a sandstorm" : photo.weather}` : MODELS[key];
  $("caption").textContent = key === "photo"
    ? `The dataset's labels list ${counted(photo.truth)} here. Press Run to see what each model finds.`
    : `It finds ${counted(boxes)} with a score of ${SHOWN} or more. The labels list ${counted(photo.truth)}.`;
  const run = key !== "photo" && live[photo.file]?.[key];
  $("origin").textContent = key === "photo" ? "" : run
    ? `Live run on the ${run.device === "cuda" ? "GPU" : "CPU"}, seed ${run.seed}: ${run.ms.toFixed(0)} ms. This is a rough demo time, not a speed benchmark.`
    : `Saved result, seed ${data.model_seed}.`;
  $("back").disabled = step === 0;
  $("next").disabled = step === STEPS.length - 1;
}
function stop() { clearInterval(timer); timer = null; $("run").textContent = "Run"; }
function go(to) { step = Math.max(0, Math.min(STEPS.length - 1, to)); draw(); if (step === STEPS.length - 1) stop(); }

function choosePhoto(p) {
  stop();
  photo = p;
  step = 0;
  $("problem").textContent = "";
  view = stage(`/demo-image/${encodeURIComponent(p.file)}`, p.width, p.height, `Road photo in ${p.weather}`);
  $("frame").replaceChildren(view.root);
  pick($("photos").children, p.file);
  draw();
  behind();
}
async function behind() {
  if (!$("behind").open) return;
  const p = photo, model = inside;
  pick($("which").children, model);
  try {
    const saved = await api(`/api/demo-behind/${encodeURIComponent(p.file)}`);
    if (p === photo && model === inside) showBehind($("behindout"), saved[model], `/demo-image/${encodeURIComponent(p.file)}`);
  } catch { $("behindout").replaceChildren(h("p", { class: "error" }, "This demo has no saved record. Build the demo again.")); }
}
function chooseWeather(w) {
  const photos = data.photos.filter((p) => p.weather === w);
  pick($("weather").children, w);
  $("photos").replaceChildren(...photos.map((p, i) => h("button", { type: "button", "data-value": p.file, "aria-label": `${w} photo ${i + 1}`, onclick: () => choosePhoto(p) },
    h("img", { src: `/demo-image/${encodeURIComponent(p.file)}`, alt: "" }))));
  choosePhoto(photos[0]);
}

async function runLive() {
  stop();
  const p = photo, results = {};
  $("live").disabled = true;
  $("problem").textContent = "";
  try {
    for (const model of STEPS.slice(1)) {
      $("live").textContent = `Running ${ORDER[model]}…`;
      const form = new FormData();
      form.set("model", model);
      form.set("seed", data.model_seed);
      form.set("sample", `demo/${p.file}`);
      results[model] = await api("/api/detect", form);
    }
    live[p.file] = results;
    if (photo === p) go(step || 1);
  } catch (e) {
    $("problem").textContent = `${e.message} The saved results still work.`;
  }
  $("live").disabled = false;
  $("live").textContent = "Run live";
}

$("run").addEventListener("click", () => {
  if (timer) { stop(); return; }
  go(1);
  timer = setInterval(() => go(step + 1), 3500);
  $("run").textContent = "Pause";
});
$("back").addEventListener("click", () => { stop(); go(step - 1); });
$("next").addEventListener("click", () => { stop(); go(step + 1); });
$("truth").addEventListener("click", () => { truth = !truth; $("truth").setAttribute("aria-pressed", String(truth)); draw(); });
$("live").addEventListener("click", runLive);
$("behind").addEventListener("toggle", behind);
for (const b of $("which").children) b.addEventListener("click", () => { inside = b.dataset.value; behind(); });
const full = () => (document.fullscreenElement ? document.exitFullscreen() : $("show").requestFullscreen());
$("full").addEventListener("click", full);
document.addEventListener("fullscreenchange", () => { $("full").textContent = document.fullscreenElement ? "Leave full screen" : "Full screen"; });
addEventListener("keydown", (e) => {
  if (!data?.built || e.ctrlKey || e.altKey || e.metaKey) return;
  if (e.key === "ArrowRight") { stop(); go(step + 1); }
  else if (e.key === "ArrowLeft") { stop(); go(step - 1); }
  else if (e.key.toLowerCase() === "f") full();
});

try {
  data = await api("/api/demo");
  $("missing").hidden = data.built;
  $("built").hidden = !data.built;
  if (data.built) {
    $("weather").append(...[...new Set(data.photos.map((p) => p.weather))].map((w) => button(w, w[0].toUpperCase() + w.slice(1), () => chooseWeather(w))));
    $("steps").append(...STEPS.map((k, i) => button(k, ORDER[k], () => { stop(); go(i); })));
    chooseWeather(data.photos[0].weather);
  }
} catch (e) {
  $("missing").hidden = false;
  $("missing").replaceChildren(h("p", { class: "error" }, e.message));
}
