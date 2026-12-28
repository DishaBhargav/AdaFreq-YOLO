"""Load the trained checkpoints and run them on one image. Importing this file does not load torch."""
import base64
import csv
import hashlib
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "experiments_rtts" / "weights_manifest.csv"
MODELS = {"baseline": "Baseline YOLO11s", "adafreq": "AdaFreq (WaveGate)", "static_haar": "Static Haar"}
MODULES = {"adafreq": "wave_gate", "static_haar": "static_haar"}
SEEDS = (42, 43, 44)
IMGSZ, IOU, MAX_DET = 640, 0.7, 300
FLOOR = 0.05  # lowest score returned; the page filters from here upwards


class WeightsMissing(Exception):
    pass


class WeightsWrong(Exception):
    pass


def run_name(model, seed):
    return f"{model}_100ep_seed{seed}"


def expected_sha(run):
    with open(MANIFEST, encoding="utf-8") as f:
        return next((r["sha256"] for r in csv.DictReader(f) if r["run"] == run and r["file"] == "best.pt"), None)


class Detector:
    def __init__(self, weights, device="auto"):
        self.weights, self.asked, self.device = Path(weights).resolve(), device, None
        self.loaded, self.lock = {}, threading.Lock()

    def path(self, model, seed):
        """Accept the release layout, a models/ folder inside it, or a training output folder."""
        run = run_name(model, seed)
        for p in (self.weights / run / "best.pt", self.weights / "models" / run / "best.pt", self.weights / run / "weights" / "best.pt"):
            if p.is_file():
                return p
        raise WeightsMissing(f"No model file for {MODELS[model]}, seed {seed}. Unzip the release file and start the app with --weights pointing to its models folder.")

    def available(self):
        found = {}
        for m in MODELS:
            found[m] = []
            for s in SEEDS:
                try:
                    self.path(m, s)
                    found[m].append(s)
                except WeightsMissing:
                    pass
        return found

    def pick_device(self):
        import torch
        if self.asked in ("cpu", "cuda"):
            return self.asked
        if not torch.cuda.is_available():
            return "cpu"
        free, total = torch.cuda.mem_get_info()
        # Leave the GPU alone when another program is already working on it.
        return "cuda" if total - free < 2 * 1024**3 else "cpu"

    def model(self, model, seed):
        if self.device is None:
            self.device = self.pick_device()
        key = (model, seed, self.device)
        if key not in self.loaded:
            path = self.path(model, seed)
            # A .pt file can run code when opened, so only open the files listed in the manifest.
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha(run_name(model, seed)):
                raise WeightsWrong(f"The model file for {MODELS[model]}, seed {seed} is not the published one. Download the release file again.")
            from ultralytics import YOLO

            import models.adafreq_trainer  # noqa: F401  (the checkpoints need these to load)
            import models.static_haar_trainer  # noqa: F401
            yolo = YOLO(str(path))
            first, wanted = yolo.model.model[0], MODULES.get(model)
            if any(hasattr(first, a) != (a == wanted) for a in MODULES.values()):
                raise WeightsWrong(f"The model file for seed {seed} is not a {MODELS[model]} model.")
            self.loaded[key] = yolo
            import numpy as np
            self._predict(yolo, np.zeros((IMGSZ, IMGSZ, 3), np.uint8))  # the first call is slow, so do not time it
        return self.loaded[key]

    def _predict(self, yolo, bgr):
        return yolo.predict(bgr, imgsz=IMGSZ, conf=FLOOR, iou=IOU, max_det=MAX_DET, device=0 if self.device == "cuda" else "cpu", verbose=False)[0]

    def on_device(self, work):
        """Run on the chosen device; if the GPU runs out of memory, move to the CPU and try once more."""
        with self.lock:
            try:
                return work()
            except Exception as e:
                if self.device != "cuda" or type(e).__name__ != "OutOfMemoryError":
                    raise
                import torch
                self.loaded.clear()
                torch.cuda.empty_cache()
                self.device = "cpu"
                return work()

    def detect(self, model, seed, bgr):
        def work():
            yolo = self.model(model, seed)
            start = time.perf_counter()
            r = self._predict(yolo, bgr)
            ms = (time.perf_counter() - start) * 1000
            boxes = [dict(cls=int(c), name=r.names[int(c)], score=round(float(s), 4), box=[round(float(v), 1) for v in b])
                     for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
            return dict(model=model, seed=seed, device=self.device, ms=round(ms, 1), width=bgr.shape[1], height=bgr.shape[0], floor=FLOOR, detections=boxes)
        return self.on_device(work)

    def wavegate(self, seed, bgr):
        """Run only the trained WaveGate on the network input and show what it changed."""
        def work():
            import cv2
            import numpy as np
            import torch
            from ultralytics.data.augment import LetterBox
            gate = self.model("adafreq", seed).model.model[0].wave_gate
            small = LetterBox((IMGSZ, IMGSZ), auto=True, stride=32)(image=bgr)
            weight = next(gate.parameters())
            x = torch.from_numpy(small[..., ::-1].transpose(2, 0, 1).copy()).to(weight.device, weight.dtype)[None] / 255
            seen = []
            hook = gate.weather_gate.register_forward_hook(lambda m, i, o: seen.append(float(o.flatten()[0])))
            with torch.inference_mode():
                y = gate(x)
            hook.remove()
            diff = (y - x)[0].float().cpu().numpy().transpose(1, 2, 0)
            top = float(np.quantile(np.abs(diff), 0.995))
            factor = max(1, int(0.45 / top)) if top > 0 else 1
            after = (y[0].float().cpu().numpy().transpose(1, 2, 0).clip(0, 1) * 255).round().astype(np.uint8)[..., ::-1]
            shown = ((0.5 + diff * factor).clip(0, 1) * 255).round().astype(np.uint8)[..., ::-1].copy()
            text = f"difference x{factor}"
            cv2.rectangle(shown, (0, 0), (12 + 11 * len(text), 30), (20, 20, 20), -1)
            cv2.putText(shown, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            png = lambda im: "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", im)[1].tobytes()).decode()
            return dict(seed=seed, device=self.device, alpha=seen[0], gamma=float(gate.gamma), factor=factor, mean_change=float(np.abs(diff).mean()),
                        max_change=float(np.abs(diff).max()), before=png(small), after=png(after), difference=png(shown))
        return self.on_device(work)
