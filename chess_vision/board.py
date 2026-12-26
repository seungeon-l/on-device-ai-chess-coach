"""Board detection, rectification (warp) and square cropping.

Convention: White at the bottom, Black at the top. Square index i = row*8 + col, row 0 = rank 8 (top), col 0 = file a (left).
So 0 = a8, 7 = h8, 56 = a1, 63 = h1.
"""
import cv2
import numpy as np

BOARD_PX = 512          # side of the rectified board (64 px per square)
SQ = BOARD_PX // 8
PAD = 64                # margin kept around the rectified board (tall pieces on the edge lean outwards)
CROP = 96               # side of a square crop (1.5 times the square)
DET_SCALE = 0.25        # downscaling used for detection


def load(path):
    """Read as BGR with the EXIF orientation applied."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def _order(pts):
    """Order four points as top left, top right, bottom right, bottom left."""
    pts = np.asarray(pts, np.float32)
    s = pts.sum(1)
    d = pts[:, 0] - pts[:, 1]
    return np.array([pts[s.argmin()], pts[d.argmax()], pts[s.argmax()], pts[d.argmin()]], np.float32)


def find_outer(img):
    """Four corners of the outer edge of the black border (original coordinates)."""
    small = cv2.resize(img, None, fx=DET_SCALE, fy=DET_SCALE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    dark = (gray < 70).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if area < 0.05 * gray.size:
            continue
        rect = cv2.minAreaRect(hull)
        w, h = rect[1]
        if min(w, h) / max(w, h) < 0.8:
            continue
        for eps in (0.02, 0.03, 0.05, 0.08):
            approx = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
            if len(approx) == 4:
                best = approx.reshape(4, 2)
                break
        if best is None:
            best = cv2.boxPoints(rect)
        break
    if best is None:
        raise RuntimeError("Could not detect the chessboard in the image.")
    return _order(best) / DET_SCALE


def _warp_from(img, quad, size, pad=0):
    dst = np.array([[pad, pad], [pad + size, pad], [pad + size, pad + size], [pad, pad + size]], np.float32)
    H = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(img, H, (size + 2 * pad, size + 2 * pad), flags=cv2.INTER_AREA), H


def _checker_score(gray, quad, n=160):
    """How well quad matches a checker pattern when read as an 8x8 grid."""
    w, _ = _warp_from(gray, quad, n)
    w = w.astype(np.float32)
    s = n // 8
    m = s // 4
    cells = w.reshape(8, s, 8, s).transpose(0, 2, 1, 3)[:, :, m:s - m, m:s - m]
    med = np.median(cells.reshape(8, 8, -1), axis=2)
    rr, cc = np.indices((8, 8))
    sign = np.where((rr + cc) % 2 == 0, 1.0, -1.0)   # a8 (0,0) is a light square
    return float((med * sign).mean())


# Position of the 64-square area (x0, y0, x1, y1) when the outer border is warped to [0,1]^2. Measured on photos of the empty board.
INNER_NORM = (0.0575, 0.0588, 0.9362, 0.9438)
_N = 800


def _rect_score(g, r):
    """Checker-pattern match of rectangle r=(x0,y0,x1,y1) [pixels] in g, the grey image warped by the outer border."""
    x0, y0, x1, y1 = r
    src = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    dst = np.array([[0, 0], [64, 0], [64, 64], [0, 64]], np.float32)
    w = cv2.warpPerspective(g, cv2.getPerspectiveTransform(src, dst), (64, 64), flags=cv2.INTER_AREA)
    cells = w.astype(np.float32).reshape(8, 8, 8, 8).transpose(0, 2, 1, 3)[:, :, 2:6, 2:6]
    med = np.median(cells.reshape(8, 8, -1), axis=2)
    rr, cc = np.indices((8, 8))
    return float((med * np.where((rr + cc) % 2 == 0, 1.0, -1.0)).mean())   # a8 is a light square


def _fit_lines(profile, lo0, hi0, lo1, hi1):
    """Exhaustively search a 1-D edge profile for the (start, end) whose 7 inner grid lines best fall on edges."""
    a = np.arange(lo0, hi0 + 1)[:, None, None].astype(np.float32)
    b = np.arange(lo1, hi1 + 1)[None, :, None].astype(np.float32)
    k = np.arange(1, 8)[None, None, :] / 8.0
    pos = np.clip(np.rint(a + (b - a) * k).astype(int), 0, len(profile) - 1)
    score = profile[pos].sum(2)
    i, j = np.unravel_index(score.argmax(), score.shape)
    return lo0 + i, lo1 + j


def refine_inner(img, outer, init=None, span=0.025):
    """Find the four corners (original coordinates) of the actual 64-square area from the outer border."""
    init = init or INNER_NORM
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g, H = _warp_from(gray, outer, _N)
    g = cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    m = int(0.15 * _N)
    px = cv2.GaussianBlur(np.median(gx[m:-m], axis=0)[None], (5, 1), 0)[0]
    py = cv2.GaussianBlur(np.median(gy[:, m:-m], axis=1)[None], (5, 1), 0)[0]
    lim = [(int((v - span) * _N), int((v + span) * _N)) for v in init]
    x0, x1 = _fit_lines(px, *lim[0], *lim[2])
    y0, y1 = _fit_lines(py, *lim[1], *lim[3])
    score = _rect_score(g, (x0, y0, x1, y1))
    pts = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], np.float32)
    inner = cv2.perspectiveTransform(pts, np.linalg.inv(H))[0]
    return inner, score, [v / _N for v in (x0, y0, x1, y1)]


def warp_board(img, inner):
    """Warp the 64-square area to a BOARD_PX square with a PAD margin on every side."""
    out, _ = _warp_from(img, inner, BOARD_PX, PAD)
    return out


def detect_and_warp(img, outer_fn=None):
    """outer_fn finds the four outer corners. Default: brightness-based find_outer. Use CornerDetector.find_outer for the corner CNN."""
    outer = (outer_fn or find_outer)(img)
    inner, score, _ = refine_inner(img, outer)
    return warp_board(img, inner), inner, score


def crops(warped):
    """Return the 64 square crops (CROP x CROP) of the rectified board in index order."""
    out = []
    m = (CROP - SQ) // 2
    for i in range(64):
        r, c = divmod(i, 8)
        y0 = PAD + r * SQ - m
        x0 = PAD + c * SQ - m
        out.append(warped[y0:y0 + CROP, x0:x0 + CROP])
    return out


def square_name(i):
    r, c = divmod(i, 8)
    return "abcdefgh"[c] + str(8 - r)
