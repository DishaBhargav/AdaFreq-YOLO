// Shared helpers: building elements, talking to the app, and drawing boxes on a photo.
export const MODELS = { baseline: "Baseline YOLO11s", adafreq: "AdaFreq (WaveGate)", static_haar: "Static Haar" };
export const CLASSES = ["person", "bicycle", "car", "motorcycle", "bus_truck"];
export const className = (c) => (c === "bus_truck" ? "bus or truck" : c);
export const $ = (id) => document.getElementById(id);

export function h(tag, props = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v === true) e.setAttribute(k, "");
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  e.append(...children.flat().filter((c) => c != null));
  return e;
}

export function s(tag, props = {}, ...children) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(props)) if (v != null) e.setAttribute(k, v);
  e.append(...children.flat());
  return e;
}

export async function api(url, body) {
  let r;
  try {
    r = await fetch(url, body ? { method: "POST", body } : {});
  } catch {
    throw new Error("The app is not answering. Check that its terminal window is still open.");
  }
  const data = await r.json().catch(() => ({ error: "The app sent an answer that could not be read." }));
  if (!r.ok) throw Object.assign(new Error(data.error), { weights: data.weights });
  return data;
}

const MANY = { person: "people", bus_truck: "buses or trucks" };
export const plural = (n, c) => `${n} ${n === 1 ? className(c) : MANY[c] || c + "s"}`;
export function counted(items) {
  const parts = CLASSES.map((c) => [items.filter((d) => d.name === c).length, c]).filter(([n]) => n).map(([n, c]) => plural(n, c));
  if (!parts.length) return "nothing";
  return parts.length > 1 ? parts.slice(0, -1).join(", ") + " and " + parts.at(-1) : parts[0];
}

export const chip = (text, cls) => h("span", { class: "chip" }, h("i", { class: cls }), text);
export const pick = (buttons, value) => { for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.value === String(value))); };

export function save(blob, name) {
  const a = h("a", { href: URL.createObjectURL(blob), download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// A photo with layers of boxes on top. A layer is { items, truth }; an item has cls, name, box and (if found by a model) score.
export function stage(src, width, height, alt) {
  const svg = s("svg", { viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true" });
  const root = h("div", { class: "stage" }, h("img", { src, alt, width, height }), svg);
  let layers = [], hot = null;

  function tag(d, size) {
    const text = d.score == null ? className(d.name) : `${className(d.name)} ${d.score.toFixed(2)}`, w = text.length * size * 0.56 + size * 0.6, tall = size * 1.4;
    const y = d.box[1] >= tall ? d.box[1] - tall : d.box[1], x = Math.max(0, Math.min(d.box[0], width - w));
    return s("g", { class: "tag" },
      s("rect", { x, y, width: w, height: tall, class: `f${d.cls}` }),
      s("text", { x: x + size * 0.3, y: y + size * 1.05, "font-size": size }, text));
  }

  function draw() {
    const size = 13 * (width / (root.clientWidth || width));
    svg.replaceChildren(...layers.map(({ items, truth }) => s("g", { class: truth ? "truth" : "found" }, items.map((d) => {
      const [x1, y1, x2, y2] = d.box, at = { x: x1, y: y1, width: Math.max(1, x2 - x1), height: Math.max(1, y2 - y1) };
      const g = s("g", { class: hot && !truth ? (hot === d ? "hot" : "dimmed") : "" },
        s("rect", { ...at, class: "under" }), s("rect", { ...at, class: truth ? "box" : `box c${d.cls}` }));
      if (!truth && (hot === d || (!hot && items.length <= 14))) g.append(tag(d, size));
      if (!truth) g.addEventListener("pointerenter", () => { if (hot !== d) set(d); });
      return g;
    }))));
  }
  function set(d) {
    hot = d;
    draw();
    root.dispatchEvent(new CustomEvent("hot", { detail: d }));
  }
  svg.addEventListener("pointerleave", () => { if (hot) set(null); });
  new ResizeObserver(draw).observe(root);
  return { root, set(l) { layers = l; hot = null; draw(); }, highlight: (d) => { hot = d; draw(); } };
}
