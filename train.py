"""Train AdaFreq-YOLO, the Static Haar ablation or the plain YOLO11s baseline with identical settings.

  python train.py --model adafreq  --data data.yaml --out runs --name adafreq_100ep_seed42
  python train.py --model baseline --data data.yaml --out runs --name baseline_100ep_seed42
  python train.py --resume runs/adafreq_100ep_seed42/weights/last.pt --data data.yaml --out runs --name adafreq_100ep_seed42_resumed

With --name, a resumed run continues in a new copy of its folder and the interrupted run stays as it was.
Without --name it continues in the folder where it was first started, even if last.pt was moved.
"""
import argparse
import ctypes
import json
import platform
import shutil
import sys
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from models.adafreq_trainer import AdaFreqDetectionTrainer
from models.static_haar_trainer import StaticHaarTrainer

# model name: (trainer, attribute that holds its frequency module, label)
MODELS = {
    "adafreq": (AdaFreqDetectionTrainer, "wave_gate", "WaveGate"),
    "static_haar": (StaticHaarTrainer, "static_haar", "Static Haar"),
    "baseline": (DetectionTrainer, None, None),
}

SETTINGS = dict(
    imgsz=640, batch=8, optimizer="AdamW", lr0=0.001, lrf=0.01, momentum=0.937,
    weight_decay=0.0005, warmup_epochs=3, patience=20, close_mosaic=10,
    amp=False, deterministic=True, workers=2, fraction=1.0,
)


def kind_of(model):
    """Say which of the three models this is, from the module attached to its first layer."""
    for kind, (_, attribute, _) in MODELS.items():
        if attribute and hasattr(model.model[0], attribute):
            return kind
    return "baseline"


def gate_of(model):
    attribute = MODELS[kind_of(model)][1]
    return getattr(model.model[0], attribute) if attribute else None


def check_setup(trainer):
    """Stop before the first epoch if the run is not what was asked for."""
    n_train = len(trainer.train_loader.dataset)
    n_val = len(trainer.test_loader.dataset)
    gate = gate_of(trainer.model)
    print(f"CHECK images: train {n_train}, val {n_val}")
    print(f"CHECK optimizer: {type(trainer.optimizer).__name__}, lr0 {trainer.args.lr0}, "
          f"momentum {trainer.args.momentum}, batch {trainer.args.batch}, seed {trainer.args.seed}, amp {trainer.amp}")
    if trainer.expected_images and (n_train, n_val) != trainer.expected_images:
        raise SystemExit(f"STOP: expected {trainer.expected_images} train/val images, found {(n_train, n_val)}")
    if kind_of(trainer.model) != trainer.kind:
        raise SystemExit(f"STOP: asked for {trainer.kind} but the model is {kind_of(trainer.model)}")
    if gate is not None:
        label = MODELS[trainer.kind][2]
        optimised = {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
        if any(id(p) not in optimised for p in gate.parameters()):
            raise SystemExit(f"STOP: {label} is not in the optimizer")
        print(f"CHECK {label}: {sum(p.numel() for p in gate.parameters())} parameters, gamma {gate.gamma.item():.5f}")


def keep_windows_awake():
    """Stop idle sleep while this process runs. It changes no Windows setting."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def write_record(trainer):
    record = dict(
        ultralytics=ultralytics.__version__, torch=torch.__version__, python=platform.python_version(),
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        args={k: str(v) for k, v in vars(trainer.args).items()},
    )
    (Path(trainer.save_dir) / f"environment_from_epoch_{trainer.start_epoch + 1}.json").write_text(json.dumps(record, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=tuple(MODELS))
    p.add_argument("--data", required=True)
    p.add_argument("--weights", default="yolo11s.pt")
    p.add_argument("--out", default="runs")
    p.add_argument("--name")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=SETTINGS["imgsz"])
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=SETTINGS["workers"], help="data loading processes")
    p.add_argument("--expect", type=int, nargs=2, metavar=("TRAIN", "VAL"), help="stop unless the image counts match")
    p.add_argument("--resume", help="last.pt of an interrupted run")
    a = p.parse_args()
    keep_windows_awake()
    target = Path(a.out).resolve() / a.name if a.name else None
    if target and target.exists():
        raise SystemExit(f"STOP: {target} already exists. Choose a new --name; nothing was overwritten")

    if a.resume:
        saved = torch.load(a.resume, map_location="cpu", weights_only=False)
        if saved.get("epoch", -1) < 0 or saved.get("optimizer") is None:
            raise SystemExit("STOP: this run already finished, so there is nothing to resume")
        kind = kind_of(saved.get("ema") or saved["model"])
        kwargs = dict(resume=True, data=a.data, device=a.device)
        if target:
            last = Path(a.resume).resolve()
            shutil.copytree(last.parent.parent, target)
            a.resume = str(target / "weights" / last.name)
            kwargs["save_dir"] = str(target)
        yolo = YOLO(a.resume)
    else:
        if not a.model or not a.name:
            p.error("--model and --name are required for a new run")
        kind, yolo = a.model, YOLO(a.weights)
        kwargs = {**SETTINGS, "imgsz": a.imgsz, "fraction": a.fraction, "workers": a.workers, "data": a.data, "epochs": a.epochs,
                  "seed": a.seed, "device": a.device, "project": str(target.parent), "name": a.name, "exist_ok": False}

    base = MODELS[kind][0]
    trainer = type(base.__name__, (base,), {"kind": kind, "expected_images": tuple(a.expect) if a.expect else None})
    yolo.add_callback("on_train_start", check_setup)
    yolo.add_callback("on_train_start", write_record)
    yolo.train(trainer=trainer, **kwargs)

    best = YOLO(str(yolo.trainer.best))
    gate = gate_of(best.model)
    if kind_of(best.model) != kind:
        raise SystemExit(f"STOP: best.pt is not a {kind} model")
    print("DONE", yolo.trainer.best, f"| {MODELS[kind][2]} gamma {gate.gamma.item():.5f}" if gate is not None else "| plain YOLO11s")


if __name__ == "__main__":
    main()
