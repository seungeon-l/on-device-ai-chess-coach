"""Sample photos -> CNNs -> HTTP server -> Stockfish. Skipped where Stockfish is not installed."""
import json
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from wsgiref.simple_server import make_server

import pytest

from chess_vision import CORNER_NPU_MODEL, BoardReader
from coach import START_FRAME, Coach, start_engine
from server import RequestLog, WebServer, make_app

PHOTOS = sorted((Path(__file__).resolve().parents[1] / "sample_photos").glob("*.jpg"))
FRAMES = """
aaaaaaaa000000000000000055555555 aaaaaaaa000000000040000055155555
aaaaaa2a000000800040000055155555 aaaaaa2a000000800440000055155545
8aaaaa2a080000800440000055155545 8aaaaa2a080000810440000055155445
8aa2aa2a082000810440000055155445 8aa2aa1a082000800440000055155445
""".split()
MOVES = [None, "e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "Qxf7#"]


@pytest.fixture
def url():
    try:
        engine = start_engine()
    except FileNotFoundError:
        pytest.skip("Stockfish is not installed")
    with make_server("127.0.0.1", 0, make_app(Coach(engine, 0.05)),
                     server_class=WebServer, handler_class=RequestLog) as httpd:
        Thread(target=httpd.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{httpd.server_port}"
        httpd.shutdown()
    engine.quit()


def post(url, frame):
    request = Request(url + "/api/observation", data=frame, headers={"Content-Type": "application/octet-stream"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def test_sample_photos_replay_scholars_mate(url):
    reader = BoardReader(corner_model=CORNER_NPU_MODEL)
    assert len(PHOTOS) == len(FRAMES)
    for photo, expected, san in zip(PHOTOS, FRAMES, MOVES):
        frame = reader.read(photo)
        assert frame.hex() == expected, photo.name
        state = post(url, frame)
        assert state["status"] == ("move" if san else "setup")
        assert (state["last_move"] or {}).get("san") == san
    assert state["fen"] == "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"
    assert state["analysis"]["result"] == "1-0"


def test_http_status_codes(url):
    with urlopen(url + "/") as response:
        assert response.status == 200
    with urlopen(url + "/api/state") as response:
        version = json.load(response)["version"]
    with urlopen(f"{url}/api/state?since={version}") as response:
        assert response.status == 204
    assert len(post(url, START_FRAME)["analysis"]["moves"]) == 3
    for path, body, kind, expected in [("/missing", None, "", 404),
                                       ("/api/observation", b"short", "application/octet-stream", 400),
                                       ("/api/observation", bytes(16), "text/plain", 415),
                                       ("/api/rematch", b"", "", 409)]:
        with pytest.raises(HTTPError) as error:
            urlopen(Request(url + path, data=body, headers={"Content-Type": kind}))
        assert error.value.code == expected
