"""Send saved board photos to the coach and print the decoded squares."""
import argparse
import time
from pathlib import Path

from chess_vision import BoardReader, CORNER_NPU_MODEL, unpack
from cnn_client import send_observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", nargs="*", type=Path, help="Photos in move order")
    args = parser.parse_args()
    photos = args.photos or sorted(Path(__file__).with_name("sample_photos").glob("*.jpg"))
    if not photos:
        parser.error("No sample photos found. Pass one or more photo paths.")

    reader = BoardReader(corner_model=CORNER_NPU_MODEL)
    print(f"Inference device: {reader.device} / Board detection: corner CNN")
    for photo in photos:
        started = time.perf_counter()
        data = reader.read(str(photo))
        elapsed_ms = (time.perf_counter() - started) * 1000
        cells = unpack(data)
        state = send_observation(data)
        print(f"\n{photo}\n  hex = {data.hex()} ({elapsed_ms:.0f} ms)  status={state['status']}")
        for row in range(8):
            print("  " + " ".join(".WB?"[cell] for cell in cells[row * 8:(row + 1) * 8]))


if __name__ == "__main__":
    main()
