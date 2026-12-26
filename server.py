"""Local web UI and binary observation endpoint. Keep one active game per server."""
import argparse
import json
import sys
from pathlib import Path
from socketserver import ThreadingMixIn
from threading import Lock
from uuid import uuid4
from urllib.parse import parse_qs
from wsgiref.simple_server import make_server, WSGIServer, WSGIRequestHandler

import chess.engine

from coach import Coach, start_engine


def make_app(coach):
    lock = Lock()
    game_id = uuid4().hex
    page = Path(__file__).with_name("index.html").read_bytes()

    def view():
        return dict(coach.state(), game_id=game_id, version=f"{game_id}-{coach.revision}",
                    svg=coach.board_svg())

    def app(env, start_response):
        nonlocal coach, game_id
        path, method = env["PATH_INFO"], env["REQUEST_METHOD"]
        code, kind = "200 OK", "application/json"
        data = {}
        if (method, path) == ("GET", "/"):
            data, kind = page, "text/html; charset=utf-8"
        elif (method, path) == ("GET", "/api/state"):
            since = parse_qs(env.get("QUERY_STRING", "")).get("since", [""])[0]
            with lock:
                version = f"{game_id}-{coach.revision}"
                if since == version:
                    code, data = "204 No Content", b""
                else:
                    data = view()
        elif (method, path) == ("POST", "/api/rematch"):
            with lock:
                if env.get("HTTP_IF_MATCH") != f'"{game_id}"' or not (coach.analysis and coach.analysis["result"]):
                    code, data = "409 Conflict", {"error": "This game is no longer available for a rematch."}
                else:
                    coach = Coach(coach.engine, coach.seconds)
                    game_id = uuid4().hex
                    data = view()
        elif (method, path) == ("POST", "/api/observation"):
            if env.get("CONTENT_TYPE", "").split(";")[0] != "application/octet-stream":
                code, data = "415 Unsupported Media Type", {"error": "Set Content-Type to application/octet-stream."}
            elif env.get("CONTENT_LENGTH") != "16":
                code, data = "400 Bad Request", {"error": "Send exactly 16 bytes per observation."}
            else:
                frame = env["wsgi.input"].read(16)
                with lock:
                    try:
                        coach.observe(frame)
                        data = coach.state()
                    except ValueError as exc:
                        code, data = "400 Bad Request", {"error": str(exc)}
                    except (chess.engine.EngineError, TimeoutError, OSError) as exc:
                        print(f"Stockfish: {exc}", file=sys.stderr, flush=True)
                        code, data = "503 Service Unavailable", {"error": "Stockfish could not analyze the position. Check the server log.", **coach.state()}
        else:
            code, data = "404 Not Found", {"error": "No route matches this request."}
        body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        start_response(code, [("Content-Type", kind), ("Content-Length", str(len(body))),
                              ("Cache-Control", "no-store")])
        return [body]
    return app


class WebServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


class RequestLog(WSGIRequestHandler):
    def log_request(self, code="-", size="-"):
        if not (self.path.startswith("/api/state") and str(code) in ("200", "204")):
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stockfish", help="Stockfish executable path")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--time", type=float, default=0.5, help="engine search time in seconds")
    args = parser.parse_args()
    if args.time <= 0:
        parser.error("--time must be positive")
    engine = start_engine(args.stockfish)
    try:
        with make_server("127.0.0.1", args.port, make_app(Coach(engine, args.time)),
                         server_class=WebServer, handler_class=RequestLog) as httpd:
            print(f"{engine.id['name']} · http://127.0.0.1:{args.port} · Waiting for the first observation", flush=True)
            httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.quit()


if __name__ == "__main__":
    main()
