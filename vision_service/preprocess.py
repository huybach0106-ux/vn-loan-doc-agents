"""OpenCV preprocessing for photographed documents: grayscale, upscale, denoise, deskew, contrast."""

from __future__ import annotations

import cv2
import numpy as np


def load_image(data: bytes) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError("Could not decode image")
    return arr


def estimate_skew(gray: np.ndarray) -> float:
    """Correction angle (degrees, for rotate()) from the dominant orientation of text lines.

    Dark pixels are dilated horizontally into line blobs; the median angle of the long blobs'
    minimum-area rectangles is the page skew. Robust for small rotations (|angle| < 15°).
    """
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, gray.shape[1] // 40), 3))
    blobs = cv2.dilate(bw, kernel, iterations=1)
    contours, _ = cv2.findContours(blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles = []
    for c in contours:
        rect = cv2.minAreaRect(c)
        (w, h) = rect[1]
        if max(w, h) < gray.shape[1] * 0.15 or min(w, h) == 0:
            continue
        # Orientation of the rectangle's long edge, independent of OpenCV's angle convention.
        pts = cv2.boxPoints(rect)
        edges = [pts[(i + 1) % 4] - pts[i] for i in range(4)]
        dx, dy = max(edges, key=lambda e: float(np.hypot(*e)))
        ang = float(np.degrees(np.arctan2(dy, dx)))
        ang = (ang + 90) % 180 - 90  # fold into [-90, 90)
        if abs(ang) <= 20:  # text lines are near-horizontal; ignore vertical borders
            angles.append(ang)
    # With y pointing down this median is exactly the correction angle rotate() expects.
    return float(np.median(angles)) if angles else 0.0


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def remove_colored_marks(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Paint light reddish pixels (watermarks, faded stamps) with the paper colour.

    Only *bright* red pixels are removed: where a watermark overlaps dark body text the blend is
    dark, so the text stroke survives. Returns the cleaned image and the fraction removed.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red_low = cv2.inRange(hsv, (0, 20, 140), (12, 255, 255))
    red_high = cv2.inRange(hsv, (160, 20, 140), (180, 255, 255))
    mask = red_low | red_high
    out = img.copy()
    out[mask > 0] = np.median(img.reshape(-1, 3), axis=0).astype(np.uint8)  # paper colour
    return out, float((mask > 0).mean())


ALL_STEPS = ("marks", "upscale", "denoise", "deskew", "clahe")


def preprocess(img: np.ndarray, min_width: int = 1400, steps: tuple[str, ...] = ALL_STEPS) -> tuple[np.ndarray, dict]:
    """Run the enabled steps; `steps` makes each one easy to ablate in evaluation."""
    info: dict = {}
    if img.ndim == 3 and "marks" in steps:
        img, frac = remove_colored_marks(img)
        info["marks_removed"] = round(frac, 4)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if "upscale" in steps and gray.shape[1] < min_width:  # OCR accuracy drops sharply on small text
        scale = min_width / gray.shape[1]
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        info["upscale"] = round(scale, 2)
    if "denoise" in steps:
        gray = cv2.fastNlMeansDenoising(gray, h=10)
    if "deskew" in steps:
        angle = estimate_skew(gray)
        if abs(angle) > 0.3:
            gray = rotate(gray, angle)
        info["deskew_deg"] = round(angle, 2)
    if "clahe" in steps:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return gray, info
