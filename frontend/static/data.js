// The photo browser on the Real data page.
import { $, api, chip, CLASSES, className, counted, h, pick, stage } from "./lib.js";

const PAGE = 24;
const FAIR = {
  val: "Used to choose the best epoch, so the models are slightly fitted to it.",
  train: "The models learned from this photo, so good boxes here prove nothing.",
  rtts: "Used for testing only, never for training.",
};
let split = "val", names = [], at = 0, name = null, truth = null, view = null, boxes = true, original = false, asked = 0;
const url = (n) => `${split}/${encodeURIComponent(n)}`;

function draw() {
  const items = original && truth.original ? truth.original : truth.truth;
  view.set(boxes ? [{ items }] : []);
  $("count").textContent = `${original && truth.original ? "The original labels list" : "The labels list"} ${counted(items)}.`;
}
async function open(n) {
  const mine = (asked += 1);
  try {
    const t = await api(`/api/data/${url(n)}`);
    if (mine !== asked) return;
    name = n;
    truth = t;
    view = stage(`/data-image/${url(n)}`, t.width, t.height, `Dataset photo ${n}`);
    $("frame").replaceChildren(view.root);
    $("name").textContent = n;
    $("open").href = `/real?split=${split}&photo=${encodeURIComponent(n)}`;
    $("original").hidden = !t.original;
    $("fair").textContent = FAIR[split];
    $("problem").textContent = "";
    pick($("gallery").children, n);
    draw();
  } catch (e) { $("problem").textContent = e.message; }
}
function page() {
  const part = names.slice(at, at + PAGE);
  $("gallery").replaceChildren(...part.map((n) => h("button", { type: "button", "data-value": n, "aria-label": n, onclick: () => open(n) }, h("img", { src: `/data-image/${url(n)}`, alt: "", loading: "lazy" }))));
  $("where").textContent = names.length ? `${at + 1} to ${at + part.length} of ${names.length.toLocaleString("en")}` : "No photos with this class.";
  $("prev").disabled = at === 0;
  $("next").disabled = at + PAGE >= names.length;
  $("viewer").hidden = !names.length;
  if (part.length) open(part[0]);
}
async function load() {
  const cls = $("class").value, mine = (asked += 1);
  pick($("splits").children, split);
  try {
    const r = await api(`/api/data/${split}${cls === "" ? "" : `?class=${cls}`}`);
    if (mine !== asked) return;
    names = r.names;
    at = 0;
    page();
  } catch (e) { $("problem").textContent = e.message; }
}

for (const b of $("splits").children) b.addEventListener("click", () => { split = b.dataset.value; load(); });
$("class").addEventListener("change", load);
$("prev").addEventListener("click", () => { at -= PAGE; page(); });
$("next").addEventListener("click", () => { at += PAGE; page(); });
$("boxes").addEventListener("click", () => { boxes = !boxes; $("boxes").setAttribute("aria-pressed", String(boxes)); draw(); });
$("original").addEventListener("click", () => { original = !original; $("original").setAttribute("aria-pressed", String(original)); draw(); });
$("key").append(...CLASSES.map((c, i) => chip(className(c), `i${i}`)));

try {
  const { dataset } = await api("/api/status");
  const have = Object.keys(dataset).filter((k) => dataset[k]);
  $("nodata").hidden = have.length > 0;
  $("browse").hidden = !have.length;
  for (const b of $("splits").children) b.disabled = !dataset[b.dataset.value];
  if (have.length) { split = have.includes("val") ? "val" : have[0]; load(); }
} catch (e) { $("nodata").hidden = false; $("nodata").replaceChildren(h("p", { class: "error" }, e.message)); }
