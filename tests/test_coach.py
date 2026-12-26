"""Move matching and the 16-byte interface. No camera, model or engine needed."""
import random

import chess
import pytest

from coach import START_FRAME, cells_for, match_move, pack, unpack

# Morphy vs. Duke of Brunswick and Count Isouard, Paris 1858: captures, queenside castling, checkmate.
OPERA_GAME = ("e4 e5 Nf3 d6 d4 Bg4 dxe5 Bxf3 Qxf3 dxe5 Bc4 Nf6 Qb3 Qe7 Nc3 c6 Bg5 b5 Nxb5 cxb5 "
              "Bxb5+ Nbd7 O-O-O Rd8 Rxd7 Rxd7 Rd1 Qe6 Bxd7+ Nxd7 Qb8+ Nxb8 Rd8#").split()


def test_start_position_round_trip():
    cells = cells_for(chess.Board())
    assert pack(cells) == START_FRAME
    assert unpack(START_FRAME) == cells


@pytest.mark.parametrize("frame", [b"", bytes(15), bytes(17), b"\xff" * 16])
def test_unpack_rejects_invalid_frames(frame):
    with pytest.raises(ValueError):
        unpack(frame)


def test_recovers_every_move_of_the_opera_game():
    board = chess.Board()
    for san in OPERA_GAME:
        expected = board.parse_san(san)
        after = board.copy()
        after.push(expected)
        assert match_move(board, cells_for(after)) == ("move", expected, 0)
        board = after
    assert board.is_checkmate()


def test_same_position_is_unchanged():
    board = chess.Board()
    assert match_move(board, cells_for(board)) == ("unchanged", None, 0)


@pytest.mark.parametrize("corrupted", [1, 2])
def test_noisy_readings_never_give_a_wrong_move(corrupted):
    rng = random.Random(416)
    board = chess.Board()
    for san in OPERA_GAME:
        expected = board.parse_san(san)
        after = board.copy()
        after.push(expected)
        cells = cells_for(after)
        for square in rng.sample(range(64), corrupted):
            cells[square] = rng.choice([value for value in range(3) if value != cells[square]])
        status, move, _ = match_move(board, cells)
        assert (status, move) in [("move", expected), ("uncertain", None)]
        board = after
