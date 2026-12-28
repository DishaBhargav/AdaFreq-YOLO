"""Read the committed result files for the Results and About pages. Nothing here is typed in by hand."""
import csv
import json
from pathlib import Path

from .detector import MODELS, SEEDS, run_name

FOLDER = Path(__file__).resolve().parent.parent / "experiments_rtts"


def rows(path):
    if not path.is_file():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]


def flat_yaml(path):
    """args.yaml is a flat list of `key: value` lines."""
    pairs = (line.split(":", 1) for line in path.read_text(encoding="utf-8").splitlines() if ":" in line)
    return {k.strip(): v.strip().strip("'\"") for k, v in pairs}


def results(folder=FOLDER):
    number = lambda r, keys: {k: (float(v) if k in keys else v) for k, v in r.items()}
    seeds = {f"seed{s}" for s in SEEDS}
    summary = [number(r, seeds | {"mean", "sd"}) for r in rows(folder / "summary_mean_sd.csv")]
    curves = {}
    for m in MODELS:
        for s in SEEDS:
            c = rows(folder / "training_runs" / run_name(m, s) / "results.csv")
            if c:
                curves[run_name(m, s)] = [dict(epoch=int(r["epoch"]), minute=round(float(r["time"]) / 60, 2), mAP50=100 * float(r["metrics/mAP50(B)"]), mAP50_95=100 * float(r["metrics/mAP50-95(B)"])) for r in c]
    gate = [dict(seed=int(r["seed"]), gate=r["gate"], gamma=float(r["trained_gamma"]), mAP50=100 * float(r["mAP50"]), mAP50_95=100 * float(r["mAP50_95"]))
            for r in rows(folder / "wavegate_off" / "wavegate_off_results.csv") if r["class"] == "mean"]
    alpha = [number(r, {"images", "gamma", "alpha_mean", "alpha_sd", "alpha_min", "alpha_max", "mean_abs_input_change"}) for r in rows(folder / "wavegate_analysis" / "summary.csv")]
    gpu = {}
    for r in rows(folder / "gpu_log.csv"):
        gpu.setdefault(r["run"], []).append(dict(minute=float(r["minute"]), busy=float(r["utilisation_pct"]), memory=float(r["memory_used_mib"]) / 1024, temperature=float(r["temperature_c"]), power=float(r["power_w"])))
    have = {r["model"] for r in summary}
    return dict(models=[dict(key=k, label=v, pending=k not in have) for k, v in MODELS.items()], seeds=list(SEEDS), summary=summary, curves=curves, gate=gate, alpha=alpha, gpu=gpu)


def settings(folder=FOLDER):
    run = folder / "training_runs" / run_name("adafreq", 42)
    args = flat_yaml(run / "args.yaml")
    env = json.loads(next(run.glob("environment*.json")).read_text(encoding="utf-8"))
    val = json.loads((folder / "wavegate_off" / "validator_settings.json").read_text(encoding="utf-8"))
    return dict(args=args, env=env, val=val)


def facts(folder=FOLDER):
    """Numbers quoted in the text of the pages, worked out from the result files."""
    r = results(folder)
    get = lambda scoring, model, metric="mAP50": next(x for x in r["summary"] if (x["scoring"], x["metric"], x["class"], x["model"]) == (scoring, metric, "mean", model))
    rtts = {m: get("rtts_corrected_labels", m) for m in MODELS}
    pairs = {s: (next(g for g in r["gate"] if g["seed"] == s and g["gate"] == "on"), next(g for g in r["gate"] if g["seed"] == s and g["gate"] == "off")) for s in SEEDS}
    alpha = [a for a in r["alpha"] if a["weather"] in ("fog", "rain", "sand", "snow")]
    wide = {s: [a["alpha_mean"] for a in alpha if int(a["seed"]) == s] for s in SEEDS}
    every = [a for a in r["alpha"] if a["weather"] in ("all", "RTTS")]
    dawn = {m: get("dawn_val", m) for m in MODELS}
    return dict(rtts=rtts, dawn=dawn, gap=rtts["adafreq"]["mean"] - rtts["baseline"]["mean"], pairs=pairs,
                gate_change=max(abs(a["mAP50"] - b["mAP50"]) for a, b in pairs.values()),
                alpha_seed={s: next(a["alpha_mean"] for a in every if int(a["seed"]) == s and a["weather"] == "all") for s in SEEDS},
                alpha_weather_spread=max(max(v) - min(v) for v in wide.values()),
                change_low=100 * min(a["mean_abs_input_change"] for a in every), change_high=100 * max(a["mean_abs_input_change"] for a in every))
