"""Tests need the released model files and, for some, the dataset:

  set ADAFREQ_WEIGHTS=path\\to\\models   set ADAFREQ_DATA=path\\to\\unified_weather
  python -m pytest frontend/tests
"""
import os
import threading
from pathlib import Path

import pytest
from werkzeug.serving import make_server

from frontend.app import HERE, create_app

WEIGHTS, DATA = os.environ.get("ADAFREQ_WEIGHTS"), os.environ.get("ADAFREQ_DATA")


@pytest.fixture(scope="session")
def app():
    if not WEIGHTS or not DATA or not (HERE / "demo_data" / "demo.json").is_file():
        pytest.skip("needs ADAFREQ_WEIGHTS, ADAFREQ_DATA and a built demo")
    return create_app(WEIGHTS, dataset=DATA)


@pytest.fixture(scope="session")
def client(app):
    return app.test_client()


@pytest.fixture(scope="session")
def bare(tmp_path_factory):
    """The app as someone sees it who has only cloned the repository."""
    empty = tmp_path_factory.mktemp("empty")
    return create_app(empty, demo=empty, dataset=empty)


def serve(app):
    server = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture(scope="session")
def url(app):
    server = serve(app)
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(scope="session")
def bare_url(bare):
    server = serve(bare)
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(scope="session")
def shots():
    folder = Path(HERE) / "screenshots"
    folder.mkdir(exist_ok=True)
    return folder
