"""Local web app for the AdaFreq-YOLO experiments. Start it from the repository root:

  python -m frontend.app --weights path/to/models
"""
import argparse
import json
import mimetypes
import os
import re
import time
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException

from . import dataset as data_files
from . import results as result_files
from .detector import MODELS, SEEDS, Detector, WeightsMissing, WeightsWrong

HERE = Path(__file__).resolve().parent
mimetypes.add_type("text/javascript", ".js")  # some Windows computers register .js as plain text
KINDS = {"JPEG": {"jpg", "jpeg"}, "PNG": {"png"}, "WEBP": {"webp"}, "BMP": {"bmp"}}
NAV = [("home", "/", "Overview"), ("demo", "/demo", "Demo"), ("real", "/real", "Real"), ("data", "/data", "Real data"), ("results", "/results", "Results"), ("questions", "/questions", "Questions"), ("about", "/about", "About")]
MAX_BYTES, MAX_PIXELS = 15 * 1024 * 1024, 40_000_000


class BadInput(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def decode(data, filename):
    """Return the picture as an array, or explain why it cannot be used. Nothing is written to disk."""
    import io
    import warnings

    import cv2
    import numpy as np
    from PIL import Image
    ending = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ending not in set().union(*KINDS.values()):
        raise BadInput("Use a JPG, PNG, WebP or BMP picture.")
    if len(data) > MAX_BYTES:
        raise BadInput("This picture is larger than 15 MB. Use a smaller one.", 413)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=list(KINDS)) as im:
                if im.width * im.height > MAX_PIXELS:
                    raise BadInput("This picture has more than 40 million pixels. Use a smaller one.", 413)
                im.load()
    except BadInput:
        raise
    except Exception:
        raise BadInput("This file could not be opened as a picture. It may be damaged or renamed from another type.") from None
    array = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)  # as Ultralytics reads files
    if array is None:
        raise BadInput("This picture could not be decoded.")
    return array


def create_app(weights=None, device=None, demo=None, dataset=None):
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=MAX_BYTES + 64 * 1024, JSON_SORT_KEYS=False)
    app.json.sort_keys = False
    detector = app.detector = Detector(weights or os.environ.get("ADAFREQ_WEIGHTS") or HERE / "weights", device or os.environ.get("ADAFREQ_DEVICE", "auto"))
    demo = Path(demo or HERE / "demo_data").resolve()
    photos = data_files.Dataset(dataset or os.environ.get("ADAFREQ_DATA"))

    def demo_data():
        file = demo / "demo.json"
        return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None

    def demo_names():
        return {p["file"] for p in (demo_data() or {"photos": []})["photos"]}

    def choice(name, allowed, kind=str):
        try:
            value = kind(request.form.get(name, ""))
        except ValueError:
            value = None
        if value not in allowed:
            raise BadInput(f"Unknown {name}. Choose one of: {', '.join(map(str, allowed))}.")
        return value

    def picture():
        sample = request.form.get("sample")
        if sample:  # "demo/<photo>" or "<split>/<photo>", only names that the app itself lists
            place, _, name = sample.partition("/")
            path = demo / "images" / name if place == "demo" and name in demo_names() else photos.path(place, name)
            if path is None or not path.is_file():
                raise BadInput("This photo is not on this computer.", 404)
            return decode(path.read_bytes(), name)
        file = request.files.get("image")
        if file is None or not file.filename:
            raise BadInput("Choose a picture first.")
        return decode(file.read(), file.filename)

    @app.before_request
    def local_only():
        # Other websites must not be able to reach this app through a borrowed host name.
        if not re.fullmatch(r"(127\.0\.0\.1|localhost)(:\d+)?", request.host):
            abort(403)

    @app.after_request
    def headers(r):
        r.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data: blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        r.headers["X-Content-Type-Options"] = "nosniff"
        r.headers["Referrer-Policy"] = "no-referrer"
        if request.path.startswith("/api/"):
            r.headers["Cache-Control"] = "no-store"
        return r

    @app.errorhandler(BadInput)
    def bad_input(e):
        return jsonify(error=str(e)), e.status

    @app.errorhandler(WeightsMissing)
    @app.errorhandler(WeightsWrong)
    def weights_problem(e):
        return jsonify(error=str(e), weights=True), 503

    @app.errorhandler(HTTPException)
    def http_error(e):
        message = {404: "This page does not exist.", 413: "This picture is larger than 15 MB. Use a smaller one.", 403: "This app only answers on this computer."}.get(e.code, e.description)
        if request.path.startswith("/api/"):
            return jsonify(error=message), e.code
        return render_template("error.html", code=e.code, message=message), e.code

    @app.errorhandler(Exception)
    def unexpected(e):
        app.logger.exception("request failed")
        message = "Something went wrong while running the model. The terminal window shows the details."
        return (jsonify(error=message), 500) if request.path.startswith("/api/") else (render_template("error.html", code=500, message=message), 500)

    @app.context_processor
    def shared():
        return dict(models=MODELS, seeds=SEEDS, nav=NAV)

    @app.get("/")
    def home():
        return render_template("home.html", page="home", f=result_files.facts(), data=data_files.summary())

    @app.get("/demo")
    def demo_page():
        return render_template("demo.html", page="demo")

    @app.get("/real")
    def real_page():
        return render_template("real.html", page="real")

    @app.get("/data")
    def data_page():
        return render_template("data.html", page="data", data=data_files.summary(), names=data_files.NAMES)

    @app.get("/results")
    def results_page():
        return render_template("results.html", page="results", f=result_files.facts())

    @app.get("/questions")
    def questions_page():
        return render_template("questions.html", page="questions", f=result_files.facts(), data=data_files.summary(), s=result_files.settings())

    @app.get("/about")
    def about_page():
        return render_template("about.html", page="about", names=data_files.NAMES, **result_files.settings())

    @app.get("/source/<path:name>")
    def source(name):
        """The committed file behind a number, as plain text."""
        if name == "data_summary.json":
            return send_from_directory(HERE, name, mimetype="text/plain")
        if Path(name).suffix not in {".csv", ".md", ".txt", ".yaml", ".json"}:
            abort(404)
        return send_from_directory(result_files.FOLDER, name, mimetype="text/plain")

    @app.get("/api/status")
    def status():
        data = demo_data()
        return jsonify(models=MODELS, seeds=SEEDS, weights=detector.available(), device=detector.device, samples=[dict(file=p["file"], weather=p["weather"]) for p in data["photos"]] if data else [],
                       dataset={k: photos.present(k) for k in data_files.SPLITS})

    @app.get("/api/results")
    def api_results():
        return jsonify(result_files.results())

    @app.get("/api/demo")
    def api_demo():
        data = demo_data()
        return jsonify(built=True, **data) if data else jsonify(built=False)

    @app.get("/demo-image/<name>")
    def demo_image(name):
        if name not in demo_names():
            abort(404)
        return send_from_directory(demo / "images", name)

    @app.get("/api/data/<split>")
    def api_data(split):
        if split not in data_files.SPLITS:
            abort(404)
        if not photos.present(split):
            return jsonify(present=False, names=[])
        cls = request.args.get("class", type=int)
        return jsonify(present=True, names=[n for n, c in photos.files(split).items() if cls is None or cls in c])

    @app.get("/api/data/<split>/<name>")
    def api_truth(split, name):
        if photos.path(split, name) is None:
            abort(404)
        return jsonify(photos.truth(split, name))

    @app.get("/data-image/<split>/<name>")
    def data_image(split, name):
        path = photos.path(split, name)
        if path is None:
            abort(404)
        return send_from_directory(path.parent, name)

    @app.post("/api/detect")
    def api_detect():
        model, seed = choice("model", MODELS), choice("seed", SEEDS, int)
        return jsonify(detector.detect(model, seed, picture()))

    @app.post("/api/wavegate")
    def api_wavegate():
        return jsonify(detector.wavegate(choice("seed", SEEDS, int), picture()))

    @app.post("/api/behind")
    def api_behind():
        from .trace import trace
        model, seed, start = choice("model", MODELS), choice("seed", SEEDS, int), time.perf_counter()
        image = picture()
        ms = 1000 * (time.perf_counter() - start)
        return jsonify(detector.on_device(lambda: trace(detector, model, seed, image, ms)))

    @app.get("/api/demo-behind/<name>")
    def api_demo_behind(name):
        """The saved step-by-step records of one demo photo, one per model."""
        if name not in demo_names() or not (demo / "behind" / f"{name}.json").is_file():
            abort(404)
        return send_from_directory(demo / "behind", f"{name}.json")

    @app.get("/api/gpu")
    def api_gpu():
        from .trace import gpu
        reading = gpu()
        return jsonify(present=reading is not None, **(reading or {}))

    return app


def main():
    p = argparse.ArgumentParser(description="Local web app for the AdaFreq-YOLO experiments")
    p.add_argument("--weights", help="folder with the unzipped models (default: frontend/weights)")
    p.add_argument("--dataset", help="unified_weather folder, for the photo browser on the Real data page")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), help="auto uses the GPU only when nothing else is using it")
    p.add_argument("--port", type=int, default=5000)
    a = p.parse_args()
    app = create_app(a.weights, a.device, dataset=a.dataset)
    if not any(app.detector.available().values()):
        print(f"No model files found in {app.detector.weights}. Results, About and a built demo still work; see frontend/README.md.")
    print(f"Open http://127.0.0.1:{a.port}")
    app.run(host="127.0.0.1", port=a.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
