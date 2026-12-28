"""Build the Demo page from the local DAWN validation photos, using the real models.

  python -m frontend.build_demo --dataset path/to/unified_weather --weights path/to/models

Rule for choosing photos: for each weather type (from the file name), sort the validation photos by name,
leave out any that are also in the training folder, and take 3 at random with seed 0. Scores are not looked at.
The photos stay on this computer: the DAWN licence does not allow sharing them.
"""
import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

from .app import HERE, decode
from .dataset import NAMES, WEATHER, read_labels, weather_of
from .detector import MODELS, Detector
from .trace import trace

SEED, PER_TYPE, MODEL_SEED = 0, 3, 42


def choose(val, train):
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    seen = {digest(p) for p in train.iterdir()} if train.is_dir() else set()
    files = [p for p in sorted(val.iterdir(), key=lambda p: p.name) if digest(p) not in seen]
    rng, picked = random.Random(SEED), []
    for w in WEATHER:
        picked += [(w, p) for p in sorted(rng.sample([f for f in files if weather_of(f.name) == w], PER_TYPE), key=lambda p: p.name)]
    return picked


def truth(label, width, height):
    out = []
    for c, x, y, w, h in read_labels(label):
        out.append(dict(cls=c, name=NAMES[c], box=[round((x - w / 2) * width, 1), round((y - h / 2) * height, 1), round((x + w / 2) * width, 1), round((y + h / 2) * height, 1)]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True, help="folder with images/val, images/train and labels/val")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=HERE / "demo_data")
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"STOP: {a.out} already exists. Move it away to build the demo again; nothing was overwritten")
    detector, photos, behind = Detector(a.weights, a.device), [], {}
    picked = choose(a.dataset / "images/val", a.dataset / "images/train")
    for w, file in picked:
        start = time.perf_counter()
        image = decode(file.read_bytes(), file.name)
        ms = 1000 * (time.perf_counter() - start)
        h, wd = image.shape[:2]
        photos.append(dict(file=file.name, weather=w, width=wd, height=h, truth=truth(a.dataset / "labels/val" / f"{file.stem}.txt", wd, h),
                           results={m: detector.detect(m, MODEL_SEED, image) for m in MODELS}))
        behind[file.name] = {m: detector.on_device(lambda m=m: trace(detector, m, MODEL_SEED, image, ms)) for m in MODELS}
        print(w, file.name)
    (a.out / "images").mkdir(parents=True)
    (a.out / "behind").mkdir()
    for name, record in behind.items():
        (a.out / "behind" / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")
    for _, file in picked:
        shutil.copy2(file, a.out / "images" / file.name)
    (a.out / "demo.json").write_text(json.dumps(dict(model_seed=MODEL_SEED, rule_seed=SEED, device=detector.device, photos=photos)), encoding="utf-8")
    print("DONE", a.out)


if __name__ == "__main__":
    main()
