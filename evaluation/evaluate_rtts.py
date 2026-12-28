"""Evaluate checkpoints on the RTTS test split and save overall and per-class numbers.

  python -m evaluation.evaluate_rtts --data data.yaml --out results baseline=a/best.pt adafreq=b/best.pt
"""
import argparse
import csv
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

import models.adafreq_trainer  # noqa: F401  (needed to load AdaFreq checkpoints)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", metavar="NAME=CHECKPOINT")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0")
    a = p.parse_args()

    out = Path(a.out).resolve()
    if out.exists():
        raise SystemExit(f"STOP: {out} already exists. Choose a new --out; nothing was overwritten")
    out.mkdir(parents=True)
    common = dict(data=a.data, split="test", imgsz=a.imgsz, batch=a.batch, device=a.device, workers=2, project=str(out))
    rows = []
    for item in a.models:
        name, path = item.split("=", 1)
        has_gate = hasattr(YOLO(path).model.model[0], "wave_gate")
        # Metrics and PR/F1 curves use the standard low threshold.
        m = YOLO(path).val(name=f"{name}_metrics", plots=True, **common)
        # A readable confusion matrix needs a normal working threshold.
        YOLO(path).val(name=f"{name}_confusion_conf025", conf=0.25, plots=True, **common)
        info = dict(model=name, wave_gate=has_gate, ultralytics=ultralytics.__version__, torch=torch.__version__)
        rows.append({**info, "class": "mean", "labels": int(m.nt_per_class.sum()), "precision": m.box.mp,
                     "recall": m.box.mr, "mAP50": m.box.map50, "mAP50_95": m.box.map})
        for i, c in enumerate(m.box.ap_class_index):
            pr, rc, ap50, ap = m.class_result(i)
            rows.append({**info, "class": m.names[int(c)], "labels": int(m.nt_per_class[int(c)]),
                         "precision": pr, "recall": rc, "mAP50": ap50, "mAP50_95": ap})
    with open(out / "rtts_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['model']:<16}{r['class']:<12}{r['labels']:>7}  P {r['precision']:.4f}  R {r['recall']:.4f}  "
              f"mAP50 {r['mAP50']:.4f}  mAP50-95 {r['mAP50_95']:.4f}")
    print("DONE", out / "rtts_results.csv")


if __name__ == "__main__":
    main()
