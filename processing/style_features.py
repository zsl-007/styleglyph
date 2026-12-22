"""Robust, interpretable visual descriptors for authorized design references."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any
import cv2
import numpy as np

@dataclass(frozen=True)
class StyleFeatures:
    foreground_rgb: tuple[int, int, int]
    background_rgb: tuple[int, int, int]
    foreground_ratio: float
    edge_density: float
    blur_score: float
    stroke_width_px: float
    foreground_std_rgb: tuple[float, float, float]
    grayscale_histogram: tuple[float, ...]
    edge_transition_ratio: float
    stroke_width_p10_px: float
    stroke_width_p90_px: float
    mask_threshold: float
    mask_quality: str
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

def _border_pixels(rgb: np.ndarray, fraction: float = 0.12) -> np.ndarray:
    h, w = rgb.shape[:2]
    dy, dx = max(1, round(h*fraction)), max(1, round(w*fraction))
    return np.concatenate((rgb[:dy].reshape(-1,3), rgb[-dy:].reshape(-1,3),
                           rgb[:,:dx].reshape(-1,3), rgb[:,-dx:].reshape(-1,3)))

def _foreground_mask(rgb: np.ndarray, gray: np.ndarray, background: np.ndarray):
    delta = np.linalg.norm(rgb.astype(np.float32)-background.astype(np.float32), axis=2)
    positive = delta[delta > 2.0]
    if positive.size:
        # Use the lower nonzero distance quantile, not a high quantile that can
        # equal the foreground maximum and make a strict-threshold mask empty.
        threshold = float(np.clip(np.percentile(positive, 30) * 0.45, 8.0, 64.0))
        mask = (delta >= threshold).astype(np.uint8)
    else:
        threshold = 8.0
        mask = np.zeros(gray.shape, dtype=np.uint8)

    # If color distance is uninformative, infer foreground polarity from the
    # border luminance and Otsu thresholding.
    if int(mask.sum()) < max(3, mask.size // 2000):
        border_gray = np.concatenate((gray[0,:], gray[-1,:], gray[:,0], gray[:,-1]))
        border_level = float(np.median(border_gray))
        otsu_value, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if border_level >= otsu_value:
            candidate = (gray < otsu_value).astype(np.uint8)
        else:
            candidate = (gray > otsu_value).astype(np.uint8)
        if int(candidate.sum()) > 0:
            mask = candidate
            threshold = float(otsu_value)

    # Suppress isolated one-pixel noise without eroding thin strokes.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    cleaned = np.zeros_like(mask)
    for idx in range(1, count):
        if int(stats[idx, cv2.CC_STAT_AREA]) >= 2:
            cleaned[labels == idx] = 1
    if int(cleaned.sum()) >= max(2, int(mask.sum() * 0.35)):
        mask = cleaned
    ratio = float(mask.mean())
    quality = "ok" if 0.002 <= ratio <= 0.75 else "review"
    return mask, threshold, quality

def extract_style_features(region_rgb: np.ndarray) -> StyleFeatures:
    if not isinstance(region_rgb, np.ndarray) or region_rgb.ndim != 3 or region_rgb.shape[2] != 3:
        raise ValueError("region_rgb must be an HxWx3 RGB numpy array")
    if min(region_rgb.shape[:2]) < 3:
        raise ValueError("reference region must be at least 3x3 pixels")
    rgb = np.ascontiguousarray(np.clip(region_rgb,0,255).astype(np.uint8))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bg = np.median(_border_pixels(rgb), axis=0)
    mask, threshold, quality = _foreground_mask(rgb, gray, bg)
    pixels = rgb[mask > 0]
    fg = np.median(pixels,axis=0) if len(pixels) else np.array([32,32,32])
    std = np.std(pixels.astype(np.float32),axis=0) if len(pixels) else np.zeros(3)
    edges = cv2.Canny(gray,60,160)
    dist = cv2.distanceTransform(mask,cv2.DIST_L2,3)
    widths = dist[mask > 0]*2.0
    lap = cv2.Laplacian(gray,cv2.CV_32F).var()
    hist = cv2.calcHist([gray],[0],None,[16],[0,256]).flatten().astype(np.float64)
    hist /= max(float(hist.sum()),1.0)
    edge_band = cv2.dilate(edges, np.ones((3,3),np.uint8)) > 0
    transition = ((gray > 8) & (gray < 247) & edge_band)
    return StyleFeatures(
        tuple(int(v) for v in fg), tuple(int(v) for v in bg), float(mask.mean()),
        float(np.count_nonzero(edges)/edges.size), float(1/(1+float(lap))),
        float(np.median(widths)) if widths.size else 0.0,
        tuple(float(round(v,3)) for v in std),
        tuple(float(round(v,6)) for v in hist),
        float(transition.sum()/max(int(edge_band.sum()),1)),
        float(np.percentile(widths,10)) if widths.size else 0.0,
        float(np.percentile(widths,90)) if widths.size else 0.0,
        float(round(threshold,3)), quality,
    )
