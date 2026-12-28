"""Routes, bad input, and whether the numbers and boxes are the real ones."""
import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from frontend import results as result_files
from frontend.app import HERE, NAV, create_app
from frontend.detector import MODELS, SEEDS, run_name

from .conftest import DATA, WEIGHTS

PAGES = [url for _, url, _ in NAV]


def png(size=(64, 48)):
    b = io.BytesIO()
    Image.new("RGB", size, (120, 130, 140)).save(b, "PNG")
    return b.getvalue()


def detect(client, data=None, name="a.png", **form):
    form = {"model": "baseline", "seed": "42", **form}
    if data is not None:
        form["image"] = (io.BytesIO(data), name)
    return client.post("/api/detect", data=form, content_type="multipart/form-data")


def demo():
    return json.loads((HERE / "demo_data/demo.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", PAGES)
def test_pages_open_with_and_without_models(client, bare, path):
    assert client.get(path).status_code == 200
    assert bare.test_client().get(path).status_code == 200


def test_unknown_page_and_foreign_host(client):
    assert client.get("/nothing").status_code == 404
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 403


def test_every_source_link_opens(client):
    import re
    links = {x for p in PAGES for x in re.findall(r'href="(/source/[^"]+)"', client.get(p).text)}
    links |= {f"/source/training_runs/{run_name(m, s)}/results.csv" for m in MODELS for s in SEEDS}
    assert len(links) > 15
    for link in links:
        assert client.get(link).status_code == 200, link


@pytest.mark.parametrize("path", ["/source/../README.md", "/source/..%2f..%2fREADME.md", "/source/C:/Windows/win.ini", "/data-image/val/..%2f..%2fdata.yaml", "/data-image/other/a.jpg", "/demo-image/..%2fdemo.json", "/demo-image/demo.json"])
def test_no_way_out_of_the_folders(client, path):
    assert client.get(path).status_code in (403, 404)


@pytest.mark.parametrize("data,name,status", [(b"hello", "a.txt", 400), (b"hello", "a.jpg", 400), (b"", "a.png", 400), (b"GIF89a" + b"0" * 50, "a.png", 400), (png()[:60], "a.png", 400), (b"0" * (16 * 1024 * 1024), "a.jpg", 413), (png((8000, 6000)), "a.png", 413)])
def test_bad_files_get_a_plain_message(client, data, name, status):
    r = detect(client, data, name)
    assert r.status_code == status and len(r.json["error"]) > 10


def test_wrong_choices(client):
    assert detect(client, png(), seed="45").status_code == 400
    assert detect(client, png(), seed="x").status_code == 400
    assert detect(client, png(), model="other").status_code == 400
    assert detect(client).status_code == 400
    assert detect(client, sample="demo/../demo.json").status_code == 404
    assert client.get("/api/detect").status_code == 405


def test_missing_and_wrong_model_files(bare, tmp_path):
    r = detect(bare.test_client(), png())
    assert r.status_code == 503 and r.json["weights"]
    f = tmp_path / run_name("baseline", 42) / "best.pt"
    f.parent.mkdir()
    f.write_bytes(b"not a model")
    r = detect(create_app(tmp_path).test_client(), png())
    assert r.status_code == 503 and "not the published one" in r.json["error"]


def test_without_demo_or_dataset(bare):
    c = bare.test_client()
    assert c.get("/api/demo").json == {"built": False}
    assert c.get("/api/data/val").json == {"present": False, "names": []}


@pytest.mark.parametrize("kind", ["JPEG", "PNG", "WEBP", "BMP"])
def test_all_file_types_and_grey_pictures(client, kind):
    for mode in ("RGB", "L"):
        b = io.BytesIO()
        Image.new(mode, (200, 90)).save(b, kind)
        r = detect(client, b.getvalue(), "a." + kind.lower())
        assert r.status_code == 200 and (r.json["width"], r.json["height"]) == (200, 90)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("seed", SEEDS)
def test_boxes_equal_a_direct_ultralytics_run(app, client, model, seed):
    """The app must show what the checkpoint gives when Ultralytics opens the photo file itself."""
    import models.adafreq_trainer  # noqa: F401
    import models.static_haar_trainer  # noqa: F401
    from ultralytics import YOLO
    yolo, total = YOLO(str(Path(WEIGHTS) / run_name(model, seed) / "best.pt")), 0
    for p in demo()["photos"][::4]:
        got = detect(client, model=model, seed=str(seed), sample=f"demo/{p['file']}").json
        r = yolo.predict(str(HERE / "demo_data/images" / p["file"]), imgsz=640, conf=0.05, iou=0.7, max_det=300, device=0 if got["device"] == "cuda" else "cpu", verbose=False)[0]
        assert [d["cls"] for d in got["detections"]] == r.boxes.cls.int().tolist()
        if len(r.boxes):
            assert np.allclose([d["box"] for d in got["detections"]], r.boxes.xyxy.cpu().numpy(), atol=0.11)
            assert np.allclose([d["score"] for d in got["detections"]], r.boxes.conf.cpu().numpy(), atol=1e-3)
        total += len(r.boxes)
    assert total > 0


@pytest.mark.parametrize("least", [0.25, 0.5, 0.8])
def test_slider_equals_a_new_run(app, client, least):
    """Filtering the found boxes in the browser gives the same as running again with a higher limit."""
    yolo = app.detector.model("adafreq", 42)
    for p in demo()["photos"][::3]:
        got = detect(client, model="adafreq", sample=f"demo/{p['file']}").json
        r = yolo.predict(str(HERE / "demo_data/images" / p["file"]), imgsz=640, conf=least, iou=0.7, max_det=300, device=0 if got["device"] == "cuda" else "cpu", verbose=False)[0]
        assert sorted(round(float(s), 2) for s in r.boxes.conf) == pytest.approx(sorted(round(d["score"], 2) for d in got["detections"] if d["score"] > least), abs=0.011)


def test_saved_demo_equals_a_live_run(client):
    for p in demo()["photos"]:
        for m in MODELS:
            live = detect(client, model=m, sample=f"demo/{p['file']}").json
            saved = p["results"][m]
            assert [d["name"] for d in live["detections"] if d["score"] >= 0.06] == [d["name"] for d in saved["detections"] if d["score"] >= 0.06]
            for a, b in zip(live["detections"], saved["detections"]):
                if a["score"] >= 0.06:
                    assert a["score"] == pytest.approx(b["score"], abs=0.01) and a["box"] == pytest.approx(b["box"], abs=1.5)


@pytest.mark.parametrize("seed", SEEDS)
def test_wavegate_values(client, seed):
    r = client.post("/api/wavegate", data={"seed": seed, "sample": f"demo/{demo()['photos'][0]['file']}"}).json
    index = list(csv.DictReader(open(result_files.FOLDER / "wavegate_analysis/summary.csv", encoding="utf-8")))
    row = next(x for x in index if x["seed"] == str(seed) and x["weather"] == "all")
    assert r["gamma"] == pytest.approx(float(row["gamma"]), abs=1e-5)
    assert float(row["alpha_min"]) - 0.002 <= r["alpha"] <= float(row["alpha_max"]) + 0.002
    assert 0 < r["mean_change"] < 0.01 and all(r[k].startswith("data:image/png") for k in ("before", "after", "difference"))


def test_results_equal_the_source_files(client):
    got = client.get("/api/results").json
    source = list(csv.DictReader(open(result_files.FOLDER / "summary_mean_sd.csv", encoding="utf-8")))
    assert len(got["summary"]) == len(source) == 138
    for a, b in zip(got["summary"], source):
        assert a == {k: v if k in ("scoring", "metric", "class", "model") else float(v) for k, v in b.items()}
        three = [a[f"seed{s}"] for s in SEEDS]
        assert a["mean"] == pytest.approx(np.mean(three), abs=0.011) and a["sd"] == pytest.approx(np.std(three, ddof=1), abs=0.011)
    assert len(got["curves"]) == 9
    for name, curve in got["curves"].items():
        rows = list(csv.DictReader(open(result_files.FOLDER / "training_runs" / name / "results.csv", encoding="utf-8")))
        assert [c["mAP50"] for c in curve] == [pytest.approx(100 * float(r["metrics/mAP50(B)"])) for r in rows]


def test_pending_when_scores_are_absent(tmp_path):
    r = result_files.results(tmp_path)
    assert r["summary"] == [] and all(m["pending"] for m in r["models"])


def test_data_summary_equals_the_label_files(client):
    from frontend.dataset import SPLITS, count_boxes
    summary = json.loads((HERE / "data_summary.json").read_text(encoding="utf-8"))
    for key, (_, images, labels, _) in SPLITS.items():
        assert len(client.get(f"/api/data/{key}").json["names"]) == summary["splits"][key]["images"]
        assert count_boxes(Path(DATA) / labels) == summary["splits"][key]["boxes"]


def test_nothing_is_written(client):
    before = {p for p in HERE.rglob("*") if "__pycache__" not in p.parts}
    detect(client, png())
    assert {p for p in HERE.rglob("*") if "__pycache__" not in p.parts} == before


@pytest.mark.parametrize("model", MODELS)
def test_behind_the_scenes_is_the_normal_run(client, model):
    """The recorded run ends in the same boxes, and every candidate is accounted for."""
    for p in demo()["photos"][::3]:
        form = {"model": model, "seed": "43", "sample": f"demo/{p['file']}"}
        r, normal = client.post("/api/behind", data=form).json, client.post("/api/detect", data=form).json
        assert r["detections"] == normal["detections"]
        c, rows = r["counts"], r["candidates"]
        assert c["weak"] + c["candidates"] == c["cells"] and c["kept"] + c["duplicate"] + c["limit"] == c["candidates"]
        assert len(rows) == min(200, c["candidates"]) and [x["score"] for x in rows] == sorted((x["score"] for x in rows), reverse=True)
        kept = {x["number"]: x for x in rows if x["kept"]}
        for i, d in enumerate(r["detections"], 1):
            if i in kept:
                assert (kept[i]["name"], kept[i]["score"]) == (d["name"], d["score"]) and kept[i]["box"] == pytest.approx(d["box"], abs=0.11)
        for x in rows:
            if not x["kept"]:
                assert x["reason"] == "duplicate" and x["iou"] > 0.7 and kept[x["of"]]["name"] == x["name"] and kept[x["of"]]["score"] >= x["score"]
        names = [s["name"] for s in r["steps"]]
        assert ("WaveGate" in names) == (model == "adafreq") and ("Static Haar filter" in names) == (model == "static_haar")
        assert all(s["ms"] > 0 for s in r["steps"]) and len(r["maps"]) == 4


def test_saved_records_match_the_saved_boxes(client):
    for p in demo()["photos"]:
        record = client.get(f"/api/demo-behind/{p['file']}").json
        for m in MODELS:
            assert record[m]["detections"] == p["results"][m]["detections"]
    assert client.get("/api/demo-behind/other.jpg").status_code == 404


def test_gpu_reading(client, monkeypatch):
    import frontend.trace
    r = client.get("/api/gpu").json
    if r["present"]:
        assert 0 <= r["utilisation"] <= 100 and 0 <= r["memory_used"] <= r["memory_total"]
    monkeypatch.setattr(frontend.trace.shutil, "which", lambda _: None)
    assert client.get("/api/gpu").json == {"present": False}


def test_works_on_the_cpu():
    c = create_app(WEIGHTS, "cpu").test_client()
    r = c.post("/api/behind", data={"model": "adafreq", "seed": "42", "sample": f"demo/{demo()['photos'][0]['file']}"}).json
    assert r["device"] == "cpu" and r["device_name"] == "CPU" and r["detections"]


def test_gpu_log_is_shown_as_recorded(client):
    source = list(csv.DictReader(open(result_files.FOLDER / "gpu_log.csv", encoding="utf-8")))
    got = client.get("/api/results").json["gpu"]
    assert sum(len(v) for v in got.values()) == len(source) == 308
    assert "adafreq_100ep_seed42" not in got  # not logged, and not filled in
    assert [r["busy"] for v in got.values() for r in v] == [float(r["utilisation_pct"]) for r in source]
