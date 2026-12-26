"""One photo -> 128 bits (16 bytes).

Convention: square index i = 0 (a8) ... 63 (h1), row by row from the top left with White at the bottom.
      2 bits per square: 00 empty, 01 white, 10 black. Square 0 is in the top 2 bits. 16 bytes, big-endian.
      python-chess square index = i ^ 56.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from . import board as B

IN = 64
MODELS = Path(__file__).resolve().parent / "models"
NPU_MODEL = MODELS / "square_w8a8.tflite"     # INT8, for the Rubik Pi 3 NPU
CPU_MODEL = MODELS / "square.onnx"            # FP32, for the CPU with onnxruntime


def pack(cells):
    value = 0
    for c in cells:
        value = (value << 2) | int(c)
    return value.to_bytes(16, "big")


def unpack(data):
    value = int.from_bytes(data, "big")
    return [(value >> (2 * (63 - i))) & 0b11 for i in range(64)]


def _tflite_interpreter(path, npu):
    try:
        from ai_edge_litert.interpreter import Interpreter, load_delegate
    except ImportError:
        from tflite_runtime.interpreter import Interpreter, load_delegate
    if npu:
        try:
            import ctypes
            ctypes.CDLL("libQnnTFLiteDelegate.so")       # raises OSError here if it is missing
            # Rubik Pi 3: run on the Hexagon NPU (HTP) through the Qualcomm QNN delegate
            d = load_delegate("libQnnTFLiteDelegate.so", {"backend_type": "htp"})
            return Interpreter(model_path=str(path), experimental_delegates=[d]), "NPU"
        except (ValueError, OSError) as e:
            print("Could not load the NPU delegate. Using the CPU:", e, file=sys.stderr)
    return Interpreter(model_path=str(path)), "CPU"


class BoardReader:
    """Runs the INT8 TFLite model on the NPU by default. Without the NPU delegate it runs on the CPU, as self.device shows.
    Pass an .onnx file as model_path to run with ONNX Runtime (CPU)."""

    def __init__(self, model_path=NPU_MODEL, npu=True, corner_model=None):
        """With corner_model, the corner CNN finds the board (any background, board rotated up to ±40 degrees). Without it, the brightness-based detector is used."""
        self.tfl = None
        self.corners = None
        if corner_model is not None:
            from .corners import CornerDetector
            self.corners = CornerDetector(corner_model, npu)
        if str(model_path).endswith(".tflite"):
            self.tfl, self.device = _tflite_interpreter(model_path, npu)
            self.tfl.allocate_tensors()
            self._in = self.tfl.get_input_details()[0]["index"]
            self._out = self.tfl.get_output_details()[0]["index"]
        else:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            self.device = "CPU"

    def logits(self, x):
        """64x3x64x64 float32 (RGB, 0 to 1) -> 64x3 logits."""
        if self.tfl is not None:
            self.tfl.set_tensor(self._in, x)
            self.tfl.invoke()
            return self.tfl.get_tensor(self._out)
        return self.sess.run(None, {"squares": x})[0]

    def probs(self, image):
        """BGR photo -> 64x3 probabilities (empty / white / black)."""
        warped, _, _ = B.detect_and_warp(image, self.corners.find_outer if self.corners else None)
        x = np.stack([cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (IN, IN), interpolation=cv2.INTER_AREA) for c in B.crops(warped)])
        x = np.ascontiguousarray(x.astype(np.float32).transpose(0, 3, 1, 2) / 255)
        z = self.logits(x)
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def read(self, image):
        """Photo path or BGR array -> 16 bytes."""
        if not isinstance(image, np.ndarray):
            image = B.load(image)
        return pack(self.probs(image).argmax(1))
