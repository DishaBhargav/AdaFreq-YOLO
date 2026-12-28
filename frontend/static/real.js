// The Real page: choose photos, run the three models, then filter, compare, save and look behind the scenes.
import { showBehind, watchGpu } from "./behind.js";
import { $, api, chip, CLASSES, className, counted, h, MODELS, pick, save, stage } from "./lib.js";

const KEYS = Object.keys(MODELS), COLOURS = ["#ff8a2b", "#ff74b8", "#4db1ff", "#ffe04a", "#3ddc91"];
const done = new Map(); // finished runs: photo -> seed -> results per model
let seed = 42, photo = null, mine = [], results = {}, views = {}, shown = new Set(CLASSES), least = 0.25, truth = false, turn = 0;

const passes = (d) => d.score >= least && shown.has(d.name);
const layers = (key) => [...(truth && photo.truth ? [{ items: photo.truth.filter((d) => shown.has(d.name)), truth: true }] : []), { items: results[key].detections.filter(passes) }];
const complete = () => KEYS.every((k) => results[k]);

// ---- the three result cards
function waiting(key, text, busy) {
  const place = h("div", { class: `stage waiting${busy ? " busy" : ""}` }, text);
  views[key].place.replaceWith(place);
  views[key].place = place;
}
function fill(key) {
  const v = views[key], r = results[key], found = r.detections.filter(passes);
  if (!v.stage) {
    v.stage = stage(photo.url, r.width, r.height, `Photo with boxes from ${MODELS[key]}`);
    v.place.replaceWith(v.stage.root);
    v.place = v.stage.root;
  }
  v.stage.set(layers(key));
  const list = h("ul", { class: "finds", "aria-label": `Boxes from ${MODELS[key]}` }, found.map((d) => {
    const on = () => v.stage.highlight(d), off = () => v.stage.highlight(null);
    return h("li", {}, h("button", { type: "button", onpointerenter: on, onpointerleave: off, onfocus: on, onblur: off, onclick: on }, `${className(d.name)} ${d.score.toFixed(2)}`));
  }));
  v.body.replaceChildren(h("h2", {}, chip(MODELS[key], `m-${key}`)), h("p", { class: "count" }, `Finds ${counted(found)}.`), list,
    h("p", { class: "note" }, `${r.ms.toFixed(0)} ms on the ${r.device === "cuda" ? "GPU" : "CPU"}, seed ${r.seed}. A rough demo time, not a speed benchmark.`),
    h("button", { type: "button", class: "picture", onclick: () => savePicture(key) }, "Save this picture"));
}
function drawWipe() {
  $("compare").hidden = !complete();
  if (!complete()) return;
  const side = (key, cls) => {
    const st = stage(photo.url, results[key].width, results[key].height, `${MODELS[key]} boxes`);
    st.root.classList.add(cls);
    st.set(layers(key));
    return st.root;
  };
  $("wipe").replaceChildren(side($("left").value, "first"), side($("right").value, "second"), h("div", { class: "bar" }));
  cut();
}
function cut() {
  const over = $("wipe").querySelector(".second");
  if (!over) return;
  over.style.clipPath = `inset(0 0 0 ${$("split").value}%)`;
  $("wipe").querySelector(".bar").style.left = `calc(${$("split").value}% - 1.5px)`;
}
function refresh() {
  for (const k of KEYS) if (results[k]) fill(k);
  drawWipe();
}
const buttons = (off) => {
  for (const id of ["run", "runall", "rungate", "runbehind", "work"]) $(id).disabled = off || !photo;
  $("csv").disabled = off || !done.size;
};

// Show the chosen photo and seed, with their results if they were run before. Any answer still on its way is ignored.
function show() {
  turn += 1;
  results = done.get(photo)?.get(seed) || {};
  for (const id of ["problem", "state"]) $(id).textContent = "";
  for (const id of ["gateout", "behindout"]) $(id).replaceChildren();
  views = {};
  $("trio").replaceChildren(...KEYS.map((k) => {
    const place = photo ? h("div", { class: "stage" }, h("img", { src: photo.url, alt: "The chosen photo" })) : h("div", { class: "stage waiting" }, "Choose a photo first.");
    const body = h("div", { class: "text" }, h("h2", {}, chip(MODELS[k], `m-${k}`)));
    views[k] = { place, body };
    return h("article", { "data-model": k }, place, body);
  }));
  refresh();
  if (photo && !complete()) $("state").textContent = "Ready. Press Run.";
  buttons(false);
}

// ---- choosing photos
function setPhoto(next) {
  photo = next;
  if (!photo?.truth) truth = false;
  $("truth").setAttribute("aria-pressed", String(truth));
  $("truth").hidden = !photo?.truth;
  pick($("samples").children, photo?.sample);
  pick($("mine").children, mine.indexOf(photo));
  show();
}
function setFiles(files) {
  const bad = [], good = [];
  for (const f of files) {
    if (!/\.(jpe?g|png|webp|bmp)$/i.test(f.name)) bad.push(`${f.name}: use a JPG, PNG, WebP or BMP picture.`);
    else if (f.size > 15 * 1024 * 1024) bad.push(`${f.name}: this picture is larger than 15 MB. Use a smaller one.`);
    else good.push({ file: f, name: f.name, url: URL.createObjectURL(f) });
  }
  for (const p of mine) { URL.revokeObjectURL(p.url); done.delete(p); }
  mine = good;
  $("mine").replaceChildren(...mine.map((p, i) => h("button", { type: "button", "data-value": i, "aria-label": `Your photo ${p.name}`, onclick: () => setPhoto(p) }, h("img", { src: p.url, alt: "" }))));
  $("mine").hidden = $("runall").hidden = mine.length < 2;
  $("runall").textContent = `Run all ${mine.length} photos`;
  setPhoto(mine[0] || null);
  $("problem").textContent = bad.join(" ");
}

// ---- running
function form(extra) {
  const f = new FormData();
  for (const [k, v] of Object.entries({ ...extra, seed })) f.set(k, v);
  if (photo.sample) f.set("sample", photo.sample);
  else f.set("image", photo.file, photo.file.name);
  return f;
}
function fail(e) {
  $("problem").textContent = photo?.file && mine.length > 1 ? `${photo.name}: ${e.message}` : e.message;
  if (e.weights) $("noweights").hidden = false;
}
// Runs the three models on the chosen photo. Returns "done", "failed", or "left" if something else was chosen meanwhile.
async function run() {
  done.get(photo)?.delete(seed);
  show();
  const now = turn, target = photo, at = seed;
  buttons(true);
  for (const k of KEYS) waiting(k, "Waiting");
  try {
    for (const k of KEYS) {
      $("state").textContent = `Running ${MODELS[k]}. The first run loads the model.`;
      waiting(k, "Running", true);
      const r = await api("/api/detect", form({ model: k }));
      if (now !== turn) return "left";
      results[k] = r;
      fill(k);
    }
  } catch (e) {
    if (now !== turn) return "left";
    show();
    fail(e);
    return "failed";
  }
  if (!done.has(target)) done.set(target, new Map());
  done.get(target).set(at, results);
  drawWipe();
  $("state").textContent = "Done.";
  buttons(false);
  return "done";
}
$("run").addEventListener("click", run);
$("runall").addEventListener("click", async () => {
  const all = mine, failed = [];
  for (const p of all) {
    setPhoto(p);
    const end = await run();
    if (end === "left") return;
    if (end === "failed") failed.push($("problem").textContent);
  }
  $("state").textContent = `Done. ${all.length - failed.length} of ${all.length} photos finished.`;
  $("problem").textContent = failed.join(" ");
});

// One extra measurement for the chosen photo: button, what to say, the request and what to do with the answer.
function measure(button, box, text, ask, use) {
  $(button).addEventListener("click", async () => {
    const now = turn;
    buttons(true);
    $("problem").textContent = "";
    $(box).replaceChildren(h("p", {}, text));
    try {
      const r = await ask();
      if (now !== turn) return;
      use(r, $(box));
    } catch (e) {
      if (now !== turn) return;
      $(box).replaceChildren(h("p", { class: "error" }, e.message));
      if (e.weights) $("noweights").hidden = false;
    }
    buttons(false);
  });
}
measure("rungate", "gateout", "Running WaveGate.", () => api("/api/wavegate", form({})), (r, box) => {
  const pic = (src, title, text) => h("article", {}, h("img", { src, alt: title }), h("div", { class: "text" }, h("h3", {}, title), h("p", { class: "note" }, text)));
  box.replaceChildren(
    h("p", {}, `For this photo alpha is ${r.alpha.toFixed(3)} and the learned gamma is ${r.gamma.toFixed(4)}. WaveGate changes a pixel value by ${(100 * r.mean_change).toFixed(3)}% of the full range on average, and by ${(100 * r.max_change).toFixed(1)}% at most.`),
    h("div", { class: "trio" }, pic(r.before, "Before", "The photo at network size."), pic(r.after, "After", "What YOLO11s receives."),
      pic(r.difference, `Difference, made ${r.factor} times stronger`, "Without this the change would be too small to see. Grey means no change.")),
    h("p", { class: "note" }, `AdaFreq, seed ${r.seed}, on the ${r.device === "cuda" ? "GPU" : "CPU"}.`));
});
measure("runbehind", "behindout", "Running and measuring.", () => api("/api/behind", form({ model: $("which").value })), (r, box) => showBehind(box, r, photo.url));
measure("work", "workout", "Running the model again and again for 10 seconds.", async () => {
  const end = performance.now() + 10_000, now = turn, model = $("which").value;
  let n = 0, device;
  while (performance.now() < end && now === turn) {
    device = (await api("/api/detect", form({ model }))).device;
    n += 1;
  }
  return { n, device, model };
}, (r, box) => box.replaceChildren(h("p", {}, `${MODELS[r.model]} ran ${r.n} times in 10 seconds on the ${r.device === "cuda" ? "GPU" : "CPU"}. This includes sending the photo to the app each time, so it is not a speed benchmark.`)));

// ---- downloads
const stem = (p) => p.name.replace(/\.[^.]+$/, "");
async function savePicture(key) {
  const r = results[key], img = new Image(), name = `${stem(photo)}-${key}-seed${r.seed}.png`, boxes = layers(key).at(-1).items;
  img.src = photo.url;
  await img.decode();
  const c = h("canvas", { width: r.width, height: r.height }), g = c.getContext("2d"), size = Math.max(12, Math.round(r.width / 70));
  g.drawImage(img, 0, 0, r.width, r.height);
  g.font = `600 ${size}px "Segoe UI", sans-serif`;
  g.textBaseline = "top";
  for (const d of boxes) {
    const [x1, y1, x2, y2] = d.box, text = `${className(d.name)} ${d.score.toFixed(2)}`, w = g.measureText(text).width + size * 0.5, tall = size * 1.35, y = y1 >= tall ? y1 - tall : y1;
    g.strokeStyle = g.fillStyle = COLOURS[d.cls];
    g.lineWidth = Math.max(2, size / 6);
    g.strokeRect(x1, y1, x2 - x1, y2 - y1);
    g.fillRect(Math.min(x1, r.width - w), y, w, tall);
    g.fillStyle = "#0b1216";
    g.fillText(text, Math.min(x1, r.width - w) + size * 0.25, y + size * 0.1);
  }
  c.toBlob((b) => save(b, name));
}
$("csv").addEventListener("click", () => {
  const cell = (v) => (/[",\n]/.test(v) ? `"${String(v).replaceAll('"', '""')}"` : v), rows = [["photo", "model", "seed", "class", "score", "x1", "y1", "x2", "y2"]];
  for (const [p, seeds] of done) for (const [s, runs] of seeds) for (const k of KEYS) for (const d of runs[k].detections.filter(passes)) rows.push([p.name, k, s, d.name, d.score, ...d.box]);
  save(new Blob([rows.map((r) => r.map(cell).join(",")).join("\r\n") + "\r\n"], { type: "text/csv" }), "detections.csv");
});

// ---- controls
$("file").addEventListener("change", () => { if ($("file").files.length) setFiles([...$("file").files]); });
for (const t of ["dragover", "dragenter"]) $("drop").addEventListener(t, (e) => { e.preventDefault(); $("drop").classList.add("over"); });
for (const t of ["dragleave", "drop"]) $("drop").addEventListener(t, () => $("drop").classList.remove("over"));
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files.length) { $("file").value = ""; setFiles([...e.dataTransfer.files]); } });
const seeds = $("seeds").querySelectorAll("button");
for (const b of seeds) b.addEventListener("click", () => { seed = +b.dataset.value; pick(seeds, seed); show(); });
$("score").addEventListener("input", () => { least = +$("score").value; $("scoreout").textContent = least.toFixed(2); refresh(); });
$("classes").append(...CLASSES.map((c, i) => {
  const b = h("button", { type: "button", "aria-pressed": "true", "data-value": c }, chip(className(c), `i${i}`));
  b.addEventListener("click", () => {
    if (shown.has(c)) shown.delete(c); else shown.add(c);
    b.setAttribute("aria-pressed", String(shown.has(c)));
    refresh();
  });
  return b;
}));
$("truth").addEventListener("click", () => { truth = !truth; $("truth").setAttribute("aria-pressed", String(truth)); refresh(); });
$("left").addEventListener("change", drawWipe);
$("right").addEventListener("change", drawWipe);
$("split").addEventListener("input", cut);
$("behind").addEventListener("toggle", () => { if ($("behind").open && !$("gpu").children.length) watchGpu($("gpu"), () => $("behind").open); });

show();
try {
  const [status, demo] = await Promise.all([api("/api/status"), api("/api/demo")]);
  $("noweights").hidden = KEYS.some((k) => status.weights[k].length);
  if (demo.built) {
    const samples = demo.photos.map((p) => ({ sample: `demo/${p.file}`, name: p.file, url: `/demo-image/${encodeURIComponent(p.file)}`, truth: p.truth, weather: p.weather }));
    $("samples").append(...samples.map((p) => h("button", { type: "button", "data-value": p.sample, "aria-label": `Demo photo, ${p.weather}: ${p.name}`, onclick: () => setPhoto(p) }, h("img", { src: p.url, alt: "" }))));
    $("sampling").hidden = false;
  }
  const [split, name] = ["split", "photo"].map((k) => new URLSearchParams(location.search).get(k));
  if (split && name) {
    const at = `${encodeURIComponent(split)}/${encodeURIComponent(name)}`, t = await api(`/api/data/${at}`);
    setPhoto({ sample: `${split}/${name}`, name, url: `/data-image/${at}`, truth: t.truth });
  }
} catch (e) { fail(e); }
