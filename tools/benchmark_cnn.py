"""Measure CNN inference latency on the Rubik Pi 3.

Runs each model on a fixed random input: FP32 ONNX on the CPU (ONNX Runtime),
INT8 TFLite on the CPU (no delegate) and INT8 TFLite on the NPU (QNN delegate, HTP backend).
Only the model call is timed (no pre-processing). Prints the median and writes a CSV.

    python3 tools/benchmark_cnn.py                     # 20 warm-up runs, 200 timed runs
    python3 tools/benchmark_cnn.py --runs 500 --csv latency.csv

FP32 needs onnxruntime (pip install onnxruntime); without it those rows are skipped.
"""
import argparse
import csv
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chess_vision.corners import CORNER_CPU_MODEL, CORNER_NPU_MODEL, CornerDetector  # noqa: E402
from chess_vision.infer import CPU_MODEL, NPU_MODEL, BoardReader  # noqa: E402

CASES = [
    # name, model path, NPU delegate, input shape
    ("CNN1 corners", CORNER_CPU_MODEL, False, (1, 3, 256, 256)),
    ("CNN1 corners", CORNER_NPU_MODEL, False, (1, 3, 256, 256)),
    ("CNN1 corners", CORNER_NPU_MODEL, True, (1, 3, 256, 256)),
    ("CNN2 squares", CPU_MODEL, False, (64, 3, 64, 64)),
    ("CNN2 squares", NPU_MODEL, False, (64, 3, 64, 64)),
    ("CNN2 squares", NPU_MODEL, True, (64, 3, 64, 64)),
]


def load(name, path, npu):
    if name.startswith("CNN1"):
        return CornerDetector(path, npu=npu)
    return BoardReader(path, npu=npu)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--csv", default="cnn_latency.csv", help="output CSV path")
    args = parser.parse_args()

    print(f"Host: {platform.machine()}, {platform.platform()}, Python {platform.python_version()}")
    print(f"{args.warmup} warm-up runs, {args.runs} timed runs per case, model call only\n")
    print(f"{'Model':<14}{'File':<22}{'Run on':<10}{'Median ms':>10}{'Mean ms':>10}{'P95 ms':>10}")
    rows = []
    rng = np.random.default_rng(0)
    for name, path, npu, shape in CASES:
        try:
            model = load(name, path, npu)
        except ImportError as error:
            print(f"{name:<14}{path.name:<22}skipped ({error})")
            continue
        device = model.device
        precision = "INT8" if path.suffix == ".tflite" else "FP32"
        if npu and device != "NPU":
            print(f"{name:<14}{path.name:<22}skipped (NPU delegate not available)")
            continue
        x = np.ascontiguousarray(rng.random(shape, dtype=np.float32))
        for _ in range(args.warmup):
            model.logits(x)
        times = []
        for _ in range(args.runs):
            started = time.perf_counter()
            model.logits(x)
            times.append((time.perf_counter() - started) * 1000)
        times.sort()
        median, mean, p95 = statistics.median(times), statistics.fmean(times), times[int(0.95 * (len(times) - 1))]
        print(f"{name:<14}{path.name:<22}{precision + ' ' + device:<10}{median:>10.2f}{mean:>10.2f}{p95:>10.2f}")
        rows.append({"model": name, "file": path.name, "precision": precision, "device": device,
                     "median_ms": f"{median:.3f}", "mean_ms": f"{mean:.3f}", "p95_ms": f"{p95:.3f}", "runs": args.runs})
    with open(args.csv, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]) if rows else ["model"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {args.csv}")


if __name__ == "__main__":
    main()
