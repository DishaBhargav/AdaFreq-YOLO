// The Real page: choose a photo, run the three models, then filter and compare the boxes in the browser.
import { $, api, chip, CLASSES, className, counted, h, MODELS, pick, stage } from "./lib.js";

const KEYS = Object.keys(MODELS);
let seed = 42, photo = null, results = {}, views = {}, shown = new Set(CLASSES), least = 0.25, truth = false, turn = 0;

const visible = (key) => results[key].detections.filter((d) => d.score >= least && shown.has(d.name));
const layers = (key) => [...(truth && photo.truth ? [{ items: photo.truth.filter((d) => shown.has(d.name)), truth: true }] : []), { items: visible(key) }];

function card(key) {
  const body = h("div", { class: "text" }, h("h2", {}, chip(MODELS[key], `m-${key}`)));
  const place = h("div", { class: "stage waiting" }, photo ? "Press Run to see its boxes." : "Choose a photo first.");
  return { root: h("article", { "data-model": key }, place, body), place, body };
}
function resetCards() {
  views = Object.fromEntries(KEYS.map((k) => [k, card(k)]));
  $("trio").replaceChildren(...KEYS.map((k) => views[k].root));
  $("compare").hidden = true;
}

function fill(key) {
  const v = views[key], r = results[key], found = visible(key);
  v.stage.set(layers(key));
  const list = h("ul", { class: "finds", "aria-label": `Boxes from ${MODELS[key]}` }, found.map((d) => {
    const b = h("button", { type: "button" }, `${className(d.name)} ${d.score.toFixed(2)}`);
    b.addEventListener("pointerenter", () => v.stage.highlight(d));
    b.addEventListener("pointerleave", () => v.stage.highlight(null));
    b.addEventListener("focus", () => v.stage.highlight(d));
    b.addEventListener("blur", () => v.stage.highlight(null));
    b.addEventListener("click", () => v.stage.highlight(d));
    return h("li", {}, b);
  }));
  v.body.replaceChildren(h("h2", {}, chip(MODELS[key], `m-${key}`)),
    h("p", { class: "count" }, `Finds ${counted(found)}.`), list,
    h("p", { class: "note" }, `${r.ms.toFixed(0)} ms on the ${r.device === "cuda" ? "GPU" : "CPU"}, seed ${r.seed}. A rough demo time, not a speed benchmark.`));
}

function drawWipe() {
  if (KEYS.some((k) => !results[k])) return;
  const side = (key, cls) => {
    const st = stage(photo.url, results[key].width, results[key].height, `${MODELS[key]} boxes`);
    st.root.classList.add(cls);
    st.set(layers(key));
    return st.root;
  };
  const bar = h("div", { class: "bar" });
  $("wipe").replaceChildren(side($("left").value, "first"), side($("right").value, "second"), bar);
  $("compare").hidden = false;
  cut();
}
function cut() {
  const at = $("split").value, over = $("wipe").querySelector(".second");
  if (!over) return;
  over.style.clipPath = `inset(0 0 0 ${at}%)`;
  $("wipe").querySelector(".bar").style.left = `calc(${at}% - 1.5px)`;
}
function refresh() {
  for (const k of KEYS) if (results[k]) fill(k);
  drawWipe();
}

function clearResults() {
  turn += 1;
  results = {};
  $("problem").textContent = "";
  $("state").textContent = "";
  $("gateout").replaceChildren();
  resetCards();
  if (photo) {
    for (const k of KEYS) views[k].place.replaceWith(views[k].place = h("div", { class: "stage" }, h("img", { src: photo.url, alt: "The chosen photo" })));
  }
}
function setPhoto(next) {
  if (photo?.file) URL.revokeObjectURL(photo.url);
  photo = next;
  truth = false;
  $("truth").setAttribute("aria-pressed", "false");
  $("truth").hidden = !photo?.truth;
  $("run").disabled = $("rungate").disabled = !photo;
  pick($("samples").children, photo?.sample);
  clearResults();
}
async function setFile(file) {
  const bad = (text) => { setPhoto(null); $("problem").textContent = text; };
  if (!/\.(jpe?g|png|webp|bmp)$/i.test(file.name)) return bad("Use a JPG, PNG, WebP or BMP picture.");
  if (file.size > 15 * 1024 * 1024) return bad("This picture is larger than 15 MB. Use a smaller one.");
  setPhoto({ file, url: URL.createObjectURL(file) });
}
function form(extra) {
  const f = new FormData();
  for (const [k, v] of Object.entries({ ...extra, seed })) f.set(k, v);
  if (photo.sample) f.set("sample", photo.sample);
  else f.set("image", photo.file, photo.file.name);
  return f;
}
function fail(e) {
  $("problem").textContent = e.message;
  if (e.weights) $("noweights").hidden = false;
}

$("run").addEventListener("click", async () => {
  clearResults();
  const mine = turn;
  $("run").disabled = $("rungate").disabled = true;
  for (const k of KEYS) views[k].place.replaceWith(views[k].place = h("div", { class: "stage waiting" }, "Waiting"));
  try {
    for (const k of KEYS) {
      $("state").textContent = `Running ${MODELS[k]}. The first run loads the model.`;
      views[k].place.textContent = "Running";
      views[k].place.classList.add("busy");
      const r = await api("/api/detect", form({ model: k }));
      if (mine !== turn) return;
      results[k] = r;
      views[k].stage = stage(photo.url, r.width, r.height, `Photo with boxes from ${MODELS[k]}`);
      views[k].place.replaceWith(views[k].stage.root);
      fill(k);
    }
    $("state").textContent = "Done.";
    drawWipe();
  } catch (e) {
    if (mine !== turn) return; // another photo or seed was chosen meanwhile
    clearResults();
    fail(e);
  }
  $("run").disabled = $("rungate").disabled = !photo;
});

$("rungate").addEventListener("click", async () => {
  const mine = turn;
  $("rungate").disabled = true;
  $("problem").textContent = "";
  $("gateout").replaceChildren(h("p", {}, "Running WaveGate."));
  try {
    const r = await api("/api/wavegate", form({}));
    if (mine !== turn) return;
    const pic = (src, title, text) => h("article", {}, h("img", { src, alt: title }), h("div", { class: "text" }, h("h3", {}, title), h("p", { class: "note" }, text)));
    $("gateout").replaceChildren(
      h("p", {}, `For this photo alpha is ${r.alpha.toFixed(3)} and the learned gamma is ${r.gamma.toFixed(4)}. WaveGate changes a pixel value by ${(100 * r.mean_change).toFixed(3)}% of the full range on average, and by ${(100 * r.max_change).toFixed(1)}% at most.`),
      h("div", { class: "trio" }, pic(r.before, "Before", "The photo at network size."), pic(r.after, "After", "What YOLO11s receives."),
        pic(r.difference, `Difference, made ${r.factor} times stronger`, "Without this the change would be too small to see. Grey means no change.")),
      h("p", { class: "note" }, `AdaFreq, seed ${r.seed}, on the ${r.device === "cuda" ? "GPU" : "CPU"}.`));
  } catch (e) {
    if (mine !== turn) return;
    $("gateout").replaceChildren();
    fail(e);
  }
  $("rungate").disabled = !photo;
});

$("file").addEventListener("change", () => { if ($("file").files[0]) setFile($("file").files[0]); });
for (const t of ["dragover", "dragenter"]) $("drop").addEventListener(t, (e) => { e.preventDefault(); $("drop").classList.add("over"); });
for (const t of ["dragleave", "drop"]) $("drop").addEventListener(t, () => $("drop").classList.remove("over"));
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) { $("file").value = ""; setFile(e.dataTransfer.files[0]); } });
for (const b of $("seeds").querySelectorAll("button")) {
  b.addEventListener("click", () => {
    if (seed === +b.dataset.value) return;
    seed = +b.dataset.value;
    pick($("seeds").querySelectorAll("button"), seed);
    clearResults();
    $("run").disabled = $("rungate").disabled = !photo;
    if (photo) $("state").textContent = `Seed ${seed} chosen. Press Run.`;
  });
}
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

resetCards();
try {
  const [status, demo] = await Promise.all([api("/api/status"), api("/api/demo")]);
  $("noweights").hidden = KEYS.some((k) => status.weights[k].length);
  if (demo.built) {
    const use = (p) => { $("file").value = ""; setPhoto({ sample: `demo/${p.file}`, url: `/demo-image/${encodeURIComponent(p.file)}`, truth: p.truth }); };
    $("samples").append(...demo.photos.map((p) => h("button", { type: "button", "data-value": `demo/${p.file}`, "aria-label": `Demo photo, ${p.weather}: ${p.file}`, onclick: () => use(p) }, h("img", { src: `/demo-image/${encodeURIComponent(p.file)}`, alt: "" }))));
    $("sampling").hidden = false;
  }
  const [split, name] = ["split", "photo"].map((k) => new URLSearchParams(location.search).get(k));
  if (split && name) {
    const at = `${encodeURIComponent(split)}/${encodeURIComponent(name)}`, t = await api(`/api/data/${at}`);
    setPhoto({ sample: `${split}/${name}`, url: `/data-image/${at}`, truth: t.truth });
  }
} catch (e) { fail(e); }
