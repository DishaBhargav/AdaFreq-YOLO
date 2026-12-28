"""Counts and photos of the real data. The counts come from a committed file; the photos only from this computer."""
import json
from collections import Counter
from pathlib import Path

NAMES = ["person", "bicycle", "car", "motorcycle", "bus_truck"]
WEATHER = {"fog": ("fog", "mist", "haze"), "rain": ("rain",), "sand": ("sand", "dust"), "snow": ("snow",)}
SUMMARY = Path(__file__).resolve().parent / "data_summary.json"
# key: (title, images folder, labels folder, original labels folder)
SPLITS = {"val": ("DAWN validation", "images/val", "labels/val", None),
          "train": ("DAWN training", "images/train", "labels/train", None),
          "rtts": ("RTTS test", "images/rtts_test_5cls", "labels/rtts_test_5cls", "labels/rtts_test")}


def weather_of(name):
    kinds = [w for w, words in WEATHER.items() if any(x in name.lower() for x in words)]
    return kinds[0] if len(kinds) == 1 else None


def read_labels(file):
    if not file.is_file():
        return []
    return [(int(float(p[0])), *map(float, p[1:5])) for p in (line.split() for line in file.read_text().splitlines()) if p]


def count_boxes(folder):
    c = Counter(r[0] for f in folder.glob("*.txt") for r in read_labels(f))
    return {n: c[i] for i, n in enumerate(NAMES)}


def summary():
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


class Dataset:
    def __init__(self, folder):
        self.folder, self.index = Path(folder).resolve() if folder else None, {}

    def present(self, split):
        return bool(self.folder) and (self.folder / SPLITS[split][1]).is_dir()

    def files(self, split):
        """Names of the photos in a split, each with the classes in its labels."""
        if split not in self.index:
            _, images, labels, _ = SPLITS[split]
            self.index[split] = {p.name: sorted({r[0] for r in read_labels(self.folder / labels / f"{p.stem}.txt")})
                                 for p in sorted((self.folder / images).iterdir(), key=lambda p: p.name)} if self.present(split) else {}
        return self.index[split]

    def path(self, split, name):
        return self.folder / SPLITS[split][1] / name if split in SPLITS and name in self.files(split) else None

    def truth(self, split, name):
        from PIL import Image
        with Image.open(self.path(split, name)) as im:
            w, h = im.size
        box = lambda r: dict(cls=r[0], name=NAMES[r[0]], box=[round((r[1] - r[3] / 2) * w, 1), round((r[2] - r[4] / 2) * h, 1), round((r[1] + r[3] / 2) * w, 1), round((r[2] + r[4] / 2) * h, 1)])
        _, _, labels, original = SPLITS[split]
        stem = Path(name).stem
        out = dict(width=w, height=h, truth=[box(r) for r in read_labels(self.folder / labels / f"{stem}.txt")])
        if original:
            out["original"] = [box(r) for r in read_labels(self.folder / original / f"{stem}.txt")]
        return out
