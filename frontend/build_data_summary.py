"""Count the real dataset files and write frontend/data_summary.json, which the Real data page shows.

  python -m frontend.build_data_summary --dataset path/to/unified_weather --xml path/to/RTTS/Annotations
"""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from .dataset import NAMES, SPLITS, SUMMARY, WEATHER, count_boxes, weather_of

XML_NAMES = {"person": "person", "bicycle": "bicycle", "car": "car", "motorbike": "motorcycle", "bus": "bus_truck"}


def build(dataset, xml):
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    out = dict(splits={})
    for key, (title, images, labels, original) in SPLITS.items():
        files = list((dataset / images).iterdir())
        s = dict(title=title, images=len(files), boxes=count_boxes(dataset / labels))
        if original:
            s["original_boxes"] = count_boxes(dataset / original)
        else:
            w = Counter(weather_of(p.name) or "unknown" for p in files)
            s["weather"] = {k: w[k] for k in [*WEATHER, "unknown"] if w[k]}
        out["splits"][key] = s
    train, val = ({sha(p) for p in (dataset / SPLITS[k][1]).iterdir()} for k in ("train", "val"))
    out["validation_images_also_in_training"] = sum(sha(p) in train for p in (dataset / SPLITS["val"][1]).iterdir())
    out["photos_in_both_training_and_validation"] = len(train & val)
    out["rtts_images_in_train_or_val"] = sum(sha(p) in train | val for p in (dataset / SPLITS["rtts"][1]).iterdir())
    official, difficult = Counter(), Counter()
    for f in xml.glob("*.xml"):
        for o in ET.parse(f).getroot().iter("object"):
            n = XML_NAMES[o.findtext("name").strip()]
            official[n] += 1
            difficult[n] += o.findtext("difficult") == "1"
    out["official_rtts"] = dict(boxes={n: official[n] for n in NAMES}, difficult={n: difficult[n] for n in NAMES})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--xml", type=Path, required=True)
    p.add_argument("--out", type=Path, default=SUMMARY)
    a = p.parse_args()
    a.out.write_text(json.dumps(build(a.dataset, a.xml), indent=1) + "\n", encoding="utf-8")
    print("DONE", a.out)


if __name__ == "__main__":
    main()
