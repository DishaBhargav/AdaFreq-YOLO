"""Make a corrected copy of the RTTS labels with the missing motorcycles added.

The project copy of RTTS lost every motorbike box. This reads the official VOC XML
annotations, checks that they describe the same images as the current labels, and writes
a NEW labels folder. The existing labels are not changed.

  python data_scripts/restore_rtts_motorcycles.py --xml HazeDetection/Annotations --labels unified_weather/labels/rtts_test --out unified_weather/labels/rtts_test_5cls
"""
import argparse
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

CLASS_ID = {"person": 0, "bicycle": 1, "car": 2, "motorbike": 3, "bus": 4}


def read_xml(path):
    root = ET.parse(path).getroot()
    w, h = (float(root.findtext(f"size/{k}")) for k in ("width", "height"))
    boxes = []
    for o in root.findall("object"):
        x1, y1, x2, y2 = (float(o.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append((o.findtext("name").strip().lower(), x1, y1, x2, y2))
    return w, h, boxes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xml", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tolerance", type=float, default=2.0, help="largest box difference in pixels")
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"STOP: {a.out} already exists; nothing was overwritten")

    labels = sorted(a.labels.glob("*.txt"))
    missing = [t.stem for t in labels if not (a.xml / f"{t.stem}.xml").exists()]
    if not labels or missing:
        raise SystemExit(f"STOP: {len(labels)} label files, {len(missing)} without XML, e.g. {missing[:5]}")

    result, before, added, names, unmatched, skipped = {}, Counter(), Counter(), Counter(), [], []
    for t in labels:
        rows = [r.split() for r in t.read_text().splitlines() if r.strip()]
        w, h, boxes = read_xml(a.xml / f"{t.stem}.xml")
        names.update(b[0] for b in boxes)
        free = list(boxes)
        for r in rows:
            c, (x, y, bw, bh) = int(r[0]), map(float, r[1:])
            before[c] += 1
            mine = ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)
            hit = next((b for b in free if CLASS_ID.get(b[0]) == c
                        and max(abs(m - n) for m, n in zip(mine, b[1:])) <= a.tolerance), None)
            if hit:
                free.remove(hit)
            else:
                unmatched.append((t.name, r))
        lines = [" ".join(r) for r in rows]
        for name, x1, y1, x2, y2 in boxes:
            if name != "motorbike":
                continue
            x1, x2, y1, y2 = max(x1, 0), min(x2, w), max(y1, 0), min(y2, h)
            if x2 <= x1 or y2 <= y1:
                skipped.append(t.name)
                continue
            lines.append(f"3 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            added[3] += 1
        result[t.name] = "\n".join(lines) + ("\n" if lines else "")

    print("XML objects:", dict(names))
    print("Current labels by class:", dict(sorted(before.items())))
    print(f"Current boxes with no matching XML box: {len(unmatched)} of {sum(before.values())}", unmatched[:5])
    print(f"Motorcycles to add: {added[3]} (skipped outside the image: {len(skipped)})")
    if before[3]:
        raise SystemExit("STOP: these labels already contain motorcycles")
    if len(unmatched) > 0.01 * sum(before.values()):
        raise SystemExit("STOP: the XML files do not describe the same boxes; nothing was written")
    a.out.mkdir(parents=True)
    for name, text in result.items():
        (a.out / name).write_text(text)
    print("DONE", a.out)


if __name__ == "__main__":
    main()
