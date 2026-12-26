"""Packed CNN observations, move tracking, and Stockfish analysis."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from time import perf_counter

import chess
import chess.engine
import chess.svg


START_FRAME = bytes.fromhex("AAAAAAAA 00000000 00000000 55555555")
MAX_MISMATCHES = 2


def cells_for(board):
    """a8..h8, then a7..h7, through a1..h1."""
    cells = [0] * 64
    for square, piece in board.piece_map().items():
        cells[square ^ 56] = 1 if piece.color == chess.WHITE else 2
    return cells


def pack(cells):
    if len(cells) != 64 or any(cell not in (0, 1, 2) for cell in cells):
        raise ValueError("Provide 64 squares, each encoded as 0 (empty), 1 (white), or 2 (black).")
    frame = bytearray()
    for offset in range(0, 64, 4):
        a, b, c, d = cells[offset:offset + 4]
        frame.append((a << 6) | (b << 4) | (c << 2) | d)
    return bytes(frame)


def unpack(frame):
    if len(frame) != 16:
        raise ValueError("Each observation must contain exactly 16 bytes.")
    cells = [(byte >> shift) & 3 for byte in frame for shift in (6, 4, 2, 0)]
    if 3 in cells:
        raise ValueError("The observation contains the reserved two-bit value 11.")
    return cells


def distance(left, right):
    return sum(a != b for a, b in zip(left, right))


def match_move(board, observed):
    """Return (status, move, mismatch count). Compare only legal successors."""
    candidates = [(distance(cells_for(board), observed), None)]
    for move in list(board.legal_moves):
        if move.promotion and move.promotion != chess.QUEEN:
            continue
        board.push(move)
        try:
            candidates.append((distance(cells_for(board), observed), move))
        finally:
            board.pop()
    candidates.sort(key=lambda candidate: candidate[0])
    score, move = candidates[0]
    if score > MAX_MISMATCHES or (len(candidates) > 1 and candidates[1][0] == score):
        return "uncertain", None, score
    return ("move" if move else "unchanged"), move, score


def start_engine(path=None):
    executable = path or os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish")
    if not executable and Path("/usr/games/stockfish").is_file():
        executable = "/usr/games/stockfish"
    if not executable:
        raise FileNotFoundError("Install Stockfish or set STOCKFISH_PATH to its executable.")
    engine = chess.engine.SimpleEngine.popen_uci(executable, timeout=15)
    if "UCI_ShowWDL" in engine.options:
        engine.configure({"UCI_ShowWDL": True})
    return engine


def white_wdl(info, ply):
    """Return White win / draw / Black win as percentages, always from White's POV."""
    if "wdl" in info:
        wdl = info["wdl"].white()
    else:
        wdl = info["score"].white().wdl(model="sf", ply=ply)
    return [value / 10 for value in wdl]


def analyse(engine, board, seconds, game=None):
    outcome = board.outcome()
    if outcome:
        winner = outcome.winner
        wdl = [int(winner == chess.WHITE), int(winner is None), int(winner == chess.BLACK)]
        return {"best": None, "moves": [], "wdl": [100 * value for value in wdl],
                "result": outcome.result(), "source": "result"}

    # A separate root evaluation provides the same pre-move baseline for all candidates.
    baseline = engine.analyse(board, chess.engine.Limit(time=seconds * 0.4), game=game)
    current = white_wdl(baseline, board.ply())
    side = 0 if board.turn == chess.WHITE else 2
    lines = engine.analyse(board, chess.engine.Limit(time=seconds * 0.6), multipv=3, game=game)
    moves = []
    for line in lines:
        if not line.get("pv"):
            continue
        move = line["pv"][0]
        win = white_wdl(line, board.ply())[side]
        moves.append({"san": board.san(move), "uci": move.uci(),
                      "from": chess.square_name(move.from_square), "to": chess.square_name(move.to_square),
                      "win_pct": win, "delta_pp": round(win - current[side], 1)})
    if not moves:
        raise chess.engine.EngineError("Stockfish returned no candidate moves.")
    return {"best": moves[0], "moves": moves, "wdl": current, "result": None,
            "source": "engine" if "wdl" in baseline else "score"}


class Coach:
    """One standard game. The HTTP handler serializes access to the board and engine."""

    def __init__(self, engine, seconds=0.5):
        self.engine = engine
        self.seconds = seconds
        self.board = chess.Board()
        self.game = object()
        self.history = []
        self.ready = False
        self.last_move = None
        self.analysis = None
        self.status = "waiting"
        self.mismatches = None
        self.revision = 0
        self.match_ms = self.engine_ms = None

    def observe(self, frame):
        started = perf_counter()
        observed = unpack(frame)
        if self.analysis and self.analysis["result"]:
            status = "unchanged" if observed == cells_for(self.board) else "finished"
            if status != self.status:
                self.status = status
                self.revision += 1
            return status
        move = None
        if self.ready:
            status, move, score = match_move(self.board, observed)
        else:
            score = distance(cells_for(self.board), observed)
            status = "setup" if score == 0 else "need_setup"
        self.match_ms = (perf_counter() - started) * 1000
        self.mismatches, self.status = score, status
        self.revision += 1
        if status in ("uncertain", "need_setup"):
            return status
        if move:
            self.last_move = {"san": self.board.san(move), "uci": move.uci()}
            self.board.push(move)
        self.ready = True
        if status in ("move", "setup") or self.analysis is None:
            self.analysis = None
            self.engine_ms = None
            started = perf_counter()
            try:
                self.analysis = analyse(self.engine, self.board, self.seconds, self.game)
                self.history.append({"ply": self.board.ply(), "wdl": self.analysis["wdl"]})
            except (chess.engine.EngineError, TimeoutError, OSError):
                self.status = "engine_error"
                raise
            self.engine_ms = (perf_counter() - started) * 1000
        return status

    def state(self):
        return {"revision": self.revision, "status": self.status, "ready": self.ready,
                "fen": self.board.fen() if self.ready else None, "ply": self.board.ply(),
                "turn": "white" if self.board.turn else "black", "last_move": self.last_move,
                "analysis": self.analysis, "history": self.history.copy(), "mismatches": self.mismatches,
                "match_ms": self.match_ms, "engine_ms": self.engine_ms,
                "engine": self.engine.id.get("name", "Stockfish")}

    def board_svg(self):
        board = self.board if self.ready else chess.Board.empty()
        last = board.peek() if board.move_stack else None
        return chess.svg.board(board=board, lastmove=last, coordinates=False, size=512,
                               colors={"square light": "#eff2f3", "square dark": "#8b9da2",
                                       "square light lastmove": "#c5ddd0", "square dark lastmove": "#95b9a6"})
