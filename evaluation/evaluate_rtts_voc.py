"""Score checkpoints on RTTS twice: counting every box, and ignoring boxes marked "difficult".

RTTS uses Pascal VOC annotations. In the VOC protocol a "difficult" object is neither required
nor penalised: a detection on it is ignored, and missing it costs nothing. Published RTTS scores
list about 29,600 boxes, which matches the non-difficult ones. Both scores use the same detections.

  python -m evaluation.evaluate_rtts_voc --data data_5cls.yaml --xml HazeDetection/Annotations \
      --out results baseline=a/best.pt adafreq=b/best.pt
"""
import argparse
import csv
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from ultralytics import YOLO
from ultralytics.utils.metrics import compute_ap

import models.adafreq_trainer  # noqa: F401  (needed to load AdaFreq checkpoints)

NAMES = {"person": ("person",), "bicycle": ("bicycle",), "car": ("car",),
         "motorbike": ("motorcycle",), "bus": ("bus_truck", "bus")}
IOUS = np.linspace(0.5, 0.95, 10)


def load_truth(xml_dir, stems):
    truth = {c: {} for c in NAMES}
    for stem in stems:
        by_class = defaultdict(list)
        for o in ET.parse(xml_dir / f"{stem}.xml").getroot().findall("object"):
            box = [float(o.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")]
            by_class[o.findtext("name").strip().lower()].append(box + [float(o.findtext("difficult") == "1")])
        for c, rows in by_class.items():
            if c in truth:
                truth[c][stem] = np.array(rows)
    return truth


def iou_matrix(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def match(detections, truth, ignore_difficult):
    """For each IoU threshold mark detections as right (1), wrong (0) or ignored (-1)."""
    scores, marks = [], []
    for stem, d in detections.items():
        d = d[np.argsort(-d[:, 4], kind="stable")]
        mark = np.zeros((len(d), len(IOUS)), int)
        if stem in truth:
            g = truth[stem]
            hard = g[:, 4].astype(bool) & ignore_difficult
            iou = iou_matrix(d[:, :4], g[:, :4])
            for t, threshold in enumerate(IOUS):
                free = np.ones(len(g), bool)
                for i in range(len(d)):
                    # Prefer a normal object; fall back to a difficult one, which is ignored.
                    ok = (iou[i] >= threshold) & free
                    if (ok & ~hard).any():
                        j = np.where(ok & ~hard, iou[i], -1).argmax()
                        free[j], mark[i, t] = False, 1
                    elif ((iou[i] >= threshold) & hard).any():
                        mark[i, t] = -1
        scores.append(d[:, 4])
        marks.append(mark)
    return (np.concatenate(scores), np.concatenate(marks)) if scores else (np.zeros(0), np.zeros((0, len(IOUS)), int))


def average_precision(scores, marks, n_truth):
    order, ap = np.argsort(-scores, kind="stable"), np.zeros(len(IOUS))
    for t in range(len(IOUS)):
        m = marks[order, t]
        m = m[m >= 0]
        if len(m) and n_truth:
            tp = m.cumsum()
            ap[t] = compute_ap(tp / n_truth, tp / np.arange(1, len(m) + 1))[0]
    return ap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", metavar="NAME=CHECKPOINT")
    p.add_argument("--data", required=True)
    p.add_argument("--xml", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0")
    a = p.parse_args()
    out = a.out.resolve()
    if out.exists():
        raise SystemExit(f"STOP: {out} already exists. Choose a new --out; nothing was overwritten")
    out.mkdir(parents=True)

    rows, truth = [], None
    for item in a.models:
        name, path = item.split("=", 1)
        yolo = YOLO(path)
        ids = {c: next(i for w in wanted for i, n in yolo.names.items() if n == w) for c, wanted in NAMES.items()}
        result = yolo.val(data=a.data, split="test", imgsz=a.imgsz, batch=a.batch, device=a.device, workers=2,
                          save_json=True, plots=False, project=str(out), name=name)
        saved = json.loads((Path(result.save_dir) / "predictions.json").read_text())
        files = [Path(f) for f in yolo_files(a.data)]
        if truth is None:
            truth = load_truth(a.xml, [f.stem for f in files])
        offset = 0 if min(s["category_id"] for s in saved) == 0 else 1  # Ultralytics versions differ here
        found = {i: defaultdict(list) for i in ids.values()}
        for s in saved:
            c = s["category_id"] - offset
            if c in found:
                x, y, w, h = s["bbox"]
                found[c][Path(s.get("file_name", str(s["image_id"]))).stem].append((x, y, x + w, y + h, s["score"]))
        for protocol, ignore in (("all_boxes", False), ("ignore_difficult", True)):
            per_class = []
            for c, i in ids.items():
                n = sum(int((g[:, 4] == 0).sum()) if ignore else len(g) for g in truth[c].values())
                det = {s: np.array(v) for s, v in found[i].items()}
                ap = average_precision(*match(det, truth[c], ignore), n)
                per_class.append(ap)
                rows.append(dict(model=name, protocol=protocol, **{"class": c}, boxes=n, mAP50=ap[0], mAP50_95=ap.mean()))
            m = np.array(per_class)
            rows.append(dict(model=name, protocol=protocol, **{"class": "mean"}, boxes=sum(r["boxes"] for r in rows[-5:]),
                             mAP50=m[:, 0].mean(), mAP50_95=m.mean()))
    with open(out / "rtts_voc_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['model']:<18}{r['protocol']:<18}{r['class']:<11}{r['boxes']:>7}  mAP50 {r['mAP50']:.4f}  mAP50-95 {r['mAP50_95']:.4f}")
    print("DONE", out / "rtts_voc_results.csv")


def yolo_files(data):
    from ultralytics.data.utils import IMG_FORMATS, check_det_dataset
    folder = Path(check_det_dataset(data)["test"])
    return sorted(f for f in folder.iterdir() if f.suffix[1:].lower() in IMG_FORMATS)


if __name__ == "__main__":
    main()
