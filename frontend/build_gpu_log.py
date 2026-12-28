"""Cut the GPU log of the training day into runs and write experiments_rtts/gpu_log.csv, which the replay shows.

  python -m frontend.build_gpu_log --log path/to/gpu_log.csv

Only readings taken between the start and the end of a run (runs_index.csv) are kept. Readings are never filled in:
logging began at 13:37, so the first three runs have none and baseline seed 43 has them only from its ninth minute.
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path

from .detector import MODELS, SEEDS, run_name
from .results import FOLDER, rows

COLUMNS = ["utilisation_pct", "memory_used_mib", "temperature_c", "power_w"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--out", type=Path, default=FOLDER / "gpu_log.csv")
    a = p.parse_args()
    readings = [(datetime.strptime(r["timestamp"], "%Y/%m/%d %H:%M:%S.%f"), r) for r in rows(a.log)]
    index = {r["name"]: r for r in rows(FOLDER / "runs_index.csv")}
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["run", "minute", *COLUMNS])
        for name in (run_name(m, s) for m in MODELS for s in SEEDS):
            start, end = (datetime.fromisoformat(index[name][k]) for k in ("start", "end"))
            for at, r in readings:
                if start <= at <= end:
                    out.writerow([name, f"{(at - start).total_seconds() / 60:.2f}", *(r[c] for c in COLUMNS)])
    print("DONE", a.out)


if __name__ == "__main__":
    main()
