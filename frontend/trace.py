"""Behind the scenes: run one photo through one model and record what really happens at each step.

The steps are Ultralytics' own (preprocess, network, non-maximum suppression). This file only adds clocks
and keeps copies of what passes through, so the final boxes are the ones that a normal run gives.
"""
import base64
import shutil
import subprocess
import time

from .detector import FLOOR, IMGSZ, IOU, MAX_DET, MODULES

NMS_LIMIT = 200  # candidates sent to the page, best scores first
PARTS = [("backbone", 0, 10), ("neck", 11, 22), ("head", 23, 23)]


def png(image):
    import cv2
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", image)[1].tobytes()).decode()


def heat(feature):
    """Mean strength over all channels, stretched so that the strongest place is brightest."""
    import cv2
    import numpy as np
    a = feature[0].abs().mean(0).float().cpu().numpy()
    a = (a - a.min()) / max(float(a.max() - a.min()), 1e-9)
    image = cv2.applyColorMap((a * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    scale = max(1, round(320 / image.shape[1]))
    return png(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST))


def trace(detector, model, seed, bgr, decode_ms):
    """Measured on the device that the app uses. Called through detector.on_device, which holds the lock."""
    import torch
    from torchvision.ops import box_iou
    from ultralytics.utils import nms, ops
    yolo = detector.model(model, seed)
    detector._predict(yolo, bgr)  # sets the limits below, and warms up this picture size so that the clocks are steady
    p, cuda = yolo.predictor, detector.device == "cuda"
    net = p.model.backend.model
    layers, module = net.model, getattr(net.model[0], MODULES.get(model, "none"), None)
    assert type(layers[23]).__name__ == "Detect" and len(layers) == 24

    def now():
        if cuda:
            torch.cuda.synchronize()  # wait until the GPU has really finished
        return time.perf_counter()

    clock, seen, hooks = {}, {}, []
    def time_between(first, last, name):
        hooks.append(first.register_forward_pre_hook(lambda _, a: clock.__setitem__(name + " in", now())))
        hooks.append(last.register_forward_hook(lambda _, a, o: clock.__setitem__(name + " out", now())))

    try:
        for name, first, last in PARTS:
            time_between(layers[first], layers[last], name)
        hooks.append(layers[0].register_forward_hook(lambda _, a, o: seen.__setitem__("first", o)))
        hooks.append(layers[23].register_forward_pre_hook(lambda _, a: seen.__setitem__("scales", list(a[0]))))
        if module is not None:
            time_between(module, module, "gate")
            if hasattr(module, "weather_gate"):
                hooks.append(module.weather_gate.register_forward_hook(lambda _, a, o: seen.__setitem__("alpha", float(o.flatten()[0]))))
        with torch.inference_mode():
            t0 = now()
            x = p.preprocess([bgr])
            t1 = now()
            raw = p.inference(x)
            t2 = now()
            preds = raw[0] if isinstance(raw, (list, tuple)) else raw
            out, index = nms.non_max_suppression(preds, FLOOR, IOU, max_det=MAX_DET, return_idxs=True)
            t3 = now()
            final = out[0].clone()
            final[:, :4] = ops.scale_boxes(x.shape[2:], final[:, :4], bgr.shape)
            t4 = now()
    finally:
        for hook in hooks:
            hook.remove()
    if module is not None and "gate out" not in clock:
        raise RuntimeError("the module in front of YOLO11s did not run")

    ms = lambda a, b: round(1000 * (b - a), 3)
    gate = ms(clock["gate in"], clock["gate out"]) if module is not None else None
    size = lambda t: " × ".join(str(v) for v in t.shape[1:])
    steps = [dict(name="Read the photo", ms=round(decode_ms, 3), shape=f"3 × {bgr.shape[0]} × {bgr.shape[1]}", where="CPU", text="The file is decoded into pixels."),
             dict(name="Resize", ms=ms(t0, t1), shape=size(x), where="CPU and GPU" if cuda else "CPU", text=f"Longest side {IMGSZ}, borders filled with grey, values from 0 to 1.")]
    on = "GPU" if cuda else "CPU"
    if gate is not None:
        steps.append(dict(name="WaveGate" if model == "adafreq" else "Static Haar filter", ms=gate, shape=size(x), where=on, text="The small module in front of YOLO11s."))
    steps += [dict(name="Backbone", ms=round(ms(clock["backbone in"], clock["backbone out"]) - (gate or 0), 3), shape=size(seen["scales"][2]), where=on, text="Layers 0 to 10 turn pixels into features."),
              dict(name="Neck", ms=ms(clock["neck in"], clock["neck out"]), shape="; ".join(size(s) for s in seen["scales"]), where=on, text="Layers 11 to 22 mix fine and coarse features at three scales."),
              dict(name="Head", ms=ms(clock["head in"], clock["head out"]), shape=size(preds), where=on, text="Layer 23 writes one box and five class scores for every grid cell."),
              dict(name="Choose boxes", ms=ms(t2, t3), shape=f"{len(final)} boxes", where=on, text="Weak and duplicate boxes are removed."),
              dict(name="Back to photo size", ms=ms(t3, t4), shape=f"{len(final)} boxes", where=on, text="Box corners are scaled to the original photo.")]

    # Every candidate above the lowest score, and why it stayed or went.
    names, scores = yolo.names, preds[0, 4:].amax(0)
    cells = torch.nonzero(scores > FLOOR).flatten()
    cells = cells[scores[cells].argsort(descending=True, stable=True)]
    cls = preds[0, 4:, cells].argmax(0)
    small = ops.xywh2xyxy(preds[0, :4, cells].T)
    big = ops.scale_boxes(x.shape[2:], small.clone(), bgr.shape)
    offset = small + cls[:, None] * 7680  # as Ultralytics does, so that only boxes of one class compete
    kept = set(index[0].tolist())
    is_kept = torch.tensor([c in kept for c in cells.tolist()], dtype=torch.bool)
    rank = {int(c): i + 1 for i, c in enumerate(index[0].tolist())}
    kept_at = torch.nonzero(is_kept).flatten().tolist()
    iou = box_iou(offset, offset[kept_at]).cpu() if kept_at else None
    limits = torch.tensor([s.shape[2] * s.shape[3] for s in seen["scales"]]).cumsum(0).tolist()
    candidates, dropped = [], dict(duplicate=0, limit=0)
    for i, (cell, c, s, b) in enumerate(zip(cells.tolist(), cls.tolist(), scores[cells].tolist(), big.tolist())):
        row = dict(cls=c, name=names[c], score=round(s, 4), box=[round(v, 1) for v in b], stride=(8, 16, 32)[sum(cell >= k for k in limits)], kept=cell in kept)
        if row["kept"]:
            row["number"] = rank[cell]
        else:
            rivals = [(float(iou[i, k]), j) for k, j in enumerate(kept_at) if j < i and float(iou[i, k]) > IOU]
            if rivals:
                best = max(rivals)
                row.update(reason="duplicate", of=rank[int(cells[best[1]])], iou=round(best[0], 3))
            else:
                row["reason"] = "limit"
            dropped[row["reason"]] += 1
        candidates.append(row)
    detections = [dict(cls=int(r[5]), name=names[int(r[5])], score=round(float(r[4]), 4), box=[round(float(v), 1) for v in r[:4]]) for r in final.tolist()]

    maps = [dict(name="After the first layer", shape=size(seen["first"]), image=heat(seen["first"]))]
    maps += [dict(name=f"{n} scale, one cell per {k} pixels", shape=size(s), image=heat(s)) for n, k, s in zip(("Fine", "Middle", "Coarse"), (8, 16, 32), seen["scales"])]
    return dict(model=model, seed=seed, device=detector.device, device_name=torch.cuda.get_device_name() if cuda else "CPU",
                width=bgr.shape[1], height=bgr.shape[0], floor=FLOOR, iou=IOU, steps=steps,
                gate=dict(alpha=seen.get("alpha", 1.0), gamma=float(module.gamma)) if module is not None else None,
                counts=dict(cells=int(preds.shape[2]), weak=int(preds.shape[2]) - len(cells), candidates=len(cells), kept=len(final), **dropped),
                candidates=candidates[:NMS_LIMIT], detections=detections, maps=maps)


FIELDS = {"utilization.gpu": "utilisation", "memory.used": "memory_used", "memory.total": "memory_total", "temperature.gpu": "temperature", "power.draw": "power"}


def gpu():
    """The driver's own reading for the whole GPU, whatever program is using it. None without an NVIDIA GPU."""
    tool = shutil.which("nvidia-smi")
    if not tool:
        return None
    try:
        out = subprocess.run([tool, f"--query-gpu=name,{','.join(FIELDS)}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        name, *values = [v.strip() for v in out.stdout.splitlines()[0].split(",")]
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return None
    def number(v):
        try:
            return float(v)
        except ValueError:
            return None  # the driver says "[N/A]"
    return dict(name=name, **{k: number(v) for k, v in zip(FIELDS.values(), values)})
