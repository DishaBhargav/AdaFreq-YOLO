"""Build a bigger training set: DAWN train plus Pascal VOC photos, most with synthetic fog.

VOC images are kept if they show a person, bicycle, car, motorbike or bus. Fog follows
IA-YOLO (Liu et al., AAAI 2022): I = J*t + A*(1-t), t = exp(-beta*d), A = 0.5,
beta = 0.05 + 0.01*i with i in 0..9, d = -0.04*(distance to centre) + sqrt(longer side).
Unlike IA-YOLO, each photo is used once: fogged with probability 2/3, otherwise left clear.
Validation and test images are not touched.

  python data_scripts/add_foggy_voc.py --voc VOCdevkit --base unified_weather --out unified_weather_vocfog
"""
import argparse
import hashlib
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

CLASS_ID = {"person": 0, "bicycle": 1, "car": 2, "motorbike": 3, "bus": 4}
SETS = ("VOC2007", "VOC2012")


def add_fog(image, level):
    h, w = image.shape[:2]
    y, x = np.ogrid[:h, :w]
    distance = np.sqrt((y - h // 2) ** 2 + (x - w // 2) ** 2)
    depth = -0.04 * distance + np.sqrt(max(h, w))
    t = np.exp(-(0.05 + 0.01 * level) * depth)[..., None]
    return np.clip((image / 255.0 * t + 0.5 * (1 - t)) * 255, 0, 255).astype(np.uint8)


def read_labels(xml):
    root = ET.parse(xml).getroot()
    w, h = (float(root.findtext(f"size/{k}")) for k in ("width", "height"))
    rows = []
    for o in root.findall("object"):
        # VOC marks objects that are hard even for people as "difficult"; they are not scored in VOC.
        if o.findtext("name") not in CLASS_ID or o.findtext("difficult") == "1":
            continue
        x1, y1, x2, y2 = (float(o.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, y1, x2, y2 = max(x1 - 1, 0), max(y1 - 1, 0), min(x2, w), min(y2, h)
        rows.append((CLASS_ID[o.findtext("name")], (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
    return rows


def write_image(job):
    source, target, level = job
    if level is None:
        shutil.copy2(source, target)
    else:
        cv2.imwrite(str(target), add_fog(cv2.imread(str(source)), level), [cv2.IMWRITE_JPEG_QUALITY, 95])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--voc", type=Path, required=True, help="VOCdevkit folder with VOC2007 and VOC2012 trainval")
    p.add_argument("--base", type=Path, required=True, help="unified_weather dataset; read only")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sets", nargs="+", default=SETS)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"STOP: {a.out} already exists; nothing was overwritten")

    held_out = {sha(f) for s in ("val", "rtts_test") for f in (a.base / "images" / s).iterdir()}
    images, labels = a.out / "images" / "train", a.out / "labels" / "train"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)

    counts, objects, dropped = Counter(), Counter(), []
    for f in sorted((a.base / "images" / "train").iterdir()):
        if sha(f) in held_out:
            dropped.append(f.name)
            continue
        text = (a.base / "labels" / "train" / f"{f.stem}.txt").read_text()
        shutil.copy2(f, images / f.name)
        (labels / f"{f.stem}.txt").write_text(text)
        counts["dawn"] += 1
        objects.update(int(r.split()[0]) for r in text.splitlines() if r.strip())

    rng, jobs = random.Random(a.seed), []
    for s in a.sets:
        for stem in sorted((a.voc / s / "ImageSets" / "Main" / "trainval.txt").read_text().split()):
            rows = read_labels(a.voc / s / "Annotations" / f"{stem}.xml")
            if not rows:
                continue
            source, name = a.voc / s / "JPEGImages" / f"{stem}.jpg", f"{s.lower()}_{stem}"
            level = rng.randrange(10) if rng.random() < 2 / 3 else None
            if sha(source) in held_out:
                dropped.append(name)
                continue
            jobs.append((source, images / f"{name}.jpg", level))
            (labels / f"{name}.txt").write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in rows))
            objects.update(r[0] for r in rows)
            counts["voc_clear" if level is None else "voc_fog"] += 1
    with ProcessPoolExecutor() as pool:
        list(pool.map(write_image, jobs, chunksize=32))

    # Validation stays exactly as it is, so the best epoch is chosen the same way as before.
    for kind in ("images", "labels"):
        shutil.copytree(a.base / kind / "val", a.out / kind / "val")

    n = len(list(images.iterdir()))
    assert n == len(list(labels.iterdir())) == sum(counts.values()), "image and label counts differ"
    summary = dict(train_images=n, sources=dict(counts), objects_by_class=dict(sorted(objects.items())),
                   dropped_because_in_val_or_test=dropped, seed=a.seed, sets=list(a.sets))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("DONE", a.out)


if __name__ == "__main__":
    main()
