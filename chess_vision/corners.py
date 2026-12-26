"""Corner CNN inference: frame -> the four outer corners of the board. Replaces board.find_outer.

Does not depend on background brightness, and the board may be rotated in the frame (up to ±40 degrees; beyond that it cannot be told apart from a board turned by 90 degrees).
Requires numpy, opencv, and either onnxruntime (.onnx) or ai-edge-litert (.tflite).

    from chess_vision.corners import CornerDetector
    det = CornerDetector(CORNER_NPU_MODEL)
    outer = det.find_outer(bgr_image)        # 4x2: top left, top right, bottom right, bottom left. RuntimeError if not found
"""
import itertools
import sys
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent / "models"
CORNER_NPU_MODEL = MODELS / "corner_w8a8.tflite"   # INT8, for the Rubik Pi 3 NPU
CORNER_CPU_MODEL = MODELS / "corner.onnx"          # FP32, for the CPU with onnxruntime
IN = 256
OUT = 128
SIGMA = 1.5


def letterbox(img, size=IN):
    """Shrink with the aspect ratio kept and centre on a square. Returns (image, scale, x margin, y margin)."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((size, size, 3), np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = small
    return out, s, ox, oy


def to_input(pts, s, ox, oy):
    """Original coordinates -> 256-pixel input coordinates."""
    return (np.asarray(pts, np.float32) + 0.5) * s - 0.5 + [ox, oy]


def from_input(pts, s, ox, oy):
    return (np.asarray(pts, np.float32) - [ox, oy] + 0.5) / s - 0.5


def order_upright(pts):
    """Sort four points clockwise, starting at the top left so that the top edge is as horizontal as possible."""
    pts = np.asarray(pts, np.float32)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    best = max(range(4), key=lambda k: (pts[(k + 1) % 4, 0] - pts[k, 0]) / (np.linalg.norm(pts[(k + 1) % 4] - pts[k]) + 1e-6))
    return np.roll(pts, -best, axis=0)


def decode(logits, min_peak=0.25, min_iou=0.75):
    """2x128x128 logits -> (4x2 corners in 256-pixel input coordinates, confidence) or None."""
    p = 1 / (1 + np.exp(-logits.astype(np.float32)))
    heat, mask = p[0], (p[1] > 0.5).astype(np.uint8)
    peak = (heat == cv2.dilate(heat, np.ones((5, 5), np.uint8))) & (heat > min_peak)
    ys, xs = np.nonzero(peak)
    if len(xs) < 4:
        return None
    top = np.argsort(-heat[ys, xs])[:6]
    cand = []
    for y, x in zip(ys[top], xs[top]):
        y0, y1, x0, x1 = max(0, y - 2), min(OUT, y + 3), max(0, x - 2), min(OUT, x + 3)
        w = heat[y0:y1, x0:x1]
        gy, gx = np.mgrid[y0:y1, x0:x1]
        cand.append(((gx * w).sum() / w.sum(), (gy * w).sum() / w.sum(), heat[y, x]))   # sub-pixel position by weighted mean
    cand = np.array(cand, np.float32)
    best, best_score = None, -1
    area_m = mask.sum()
    for combo in itertools.combinations(range(len(cand)), 4):
        q = order_upright(cand[list(combo), :2])
        if not cv2.isContourConvex(q.reshape(4, 1, 2)):
            continue
        sides = [np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]
        if min(sides) / max(sides) < 0.7:
            continue
        fill = np.zeros((OUT, OUT), np.uint8)
        cv2.fillConvexPoly(fill, np.round(q).astype(np.int32), 1)
        inter = (fill & mask).sum()
        iou = inter / (fill.sum() + area_m - inter + 1e-6)     # overlap between the corner quadrilateral and the mask
        score = iou + 0.1 * cand[list(combo), 2].mean()
        if iou >= min_iou and score > best_score:
            best, best_score = q, score
    if best is None:
        return None
    return (best + 0.5) * (IN / OUT) - 0.5, float(best_score)


class CornerDetector:
    """An .onnx model_path runs on ONNX Runtime (CPU), a .tflite one on TFLite (tries the NPU delegate when npu=True)."""

    def __init__(self, model_path=CORNER_NPU_MODEL, npu=True):
        self.tfl = None
        if str(model_path).endswith(".tflite"):
            from .infer import _tflite_interpreter
            self.tfl, self.device = _tflite_interpreter(model_path, npu)
            self.tfl.allocate_tensors()
            self._in = self.tfl.get_input_details()[0]["index"]
            self._out = self.tfl.get_output_details()[0]["index"]
        else:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            self.device = "CPU"

    def logits(self, x):
        """1x3x256x256 float32 (RGB, 0 to 1) -> 2x128x128 logits."""
        if self.tfl is not None:
            self.tfl.set_tensor(self._in, x)
            self.tfl.invoke()
            return self.tfl.get_tensor(self._out)[0]
        return self.sess.run(None, {"frame": x})[0][0]

    def _once(self, img):
        lb, s, ox, oy = letterbox(img)
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255
        res = decode(self.logits(np.ascontiguousarray(x)))
        if res is None:
            return None
        return from_input(res[0], s, ox, oy), res[1]

    def find_outer(self, img, passes=2):
        """BGR frame -> four outer corners (original coordinates). passes=2 rectifies the detected board and looks again for precision."""
        res = self._once(img)
        if res is None:
            raise RuntimeError("Could not detect the chessboard in the image.")
        quad = res[0]
        for _ in range(passes - 1):
            # Looking again at the rectified board (no rotation, board fills 74% of the input) makes the corners much more precise
            lo, size = 0.13 * IN, 0.74 * IN
            dst = np.array([[lo, lo], [lo + size, lo], [lo + size, lo + size], [lo, lo + size]], np.float32)
            H = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
            crop = cv2.warpPerspective(img, H, (IN, IN), flags=cv2.INTER_AREA)
            res2 = self._once(crop)
            if res2 is None:
                break
            quad = cv2.perspectiveTransform(res2[0][None].astype(np.float32), np.linalg.inv(H))[0]
        return quad.astype(np.float32)

