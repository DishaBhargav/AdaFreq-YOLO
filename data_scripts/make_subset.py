"""Copy a few photos of each split into a new small dataset, to check quickly that an installation works.
Scores from it mean nothing.

  python data_scripts/make_subset.py --data ../datasets/unified_weather --out ../datasets/small_check
"""
import argparse
import random
import shutil
from pathlib import Path

NAMES = ["person", "bicycle", "car", "motorcycle", "bus_truck"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="unified_weather folder; read only")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=int, default=16)
    p.add_argument("--val", type=int, default=8)
    p.add_argument("--test", type=int, default=20)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"STOP: {a.out} already exists; nothing was overwritten")
    rng, picked = random.Random(0), {}
    for split, n in (("train", a.train), ("val", a.val), ("rtts_test_5cls", a.test)):
        images = sorted((a.data / "images" / split).glob("*.*"))
        if len(images) < n:
            raise SystemExit(f"STOP: {a.data / 'images' / split} has {len(images)} photos, {n} are needed")
        picked[split] = rng.sample(images, n)
        missing = [i.name for i in picked[split] if not (a.data / "labels" / split / f"{i.stem}.txt").is_file()]
        if missing:
            raise SystemExit(f"STOP: no label file in labels/{split} for {missing[:3]}")
    for split, images in picked.items():
        for kind in ("images", "labels"):
            (a.out / kind / split).mkdir(parents=True)
        for i in images:
            shutil.copy2(i, a.out / "images" / split / i.name)
            shutil.copy2(a.data / "labels" / split / f"{i.stem}.txt", a.out / "labels" / split / f"{i.stem}.txt")
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    (a.out / "data.yaml").write_text(f'path: "{a.out.resolve().as_posix()}"\ntrain: images/train\nval: images/val\ntest: images/rtts_test_5cls\nnames:\n{names}\n', encoding="utf-8")
    print("DONE", a.out / "data.yaml")


if __name__ == "__main__":
    main()
