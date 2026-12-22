"""Interpretable visual statistics for authorized design-reference regions."""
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
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

def _border_pixels(rgb: np.ndarray, fraction: float = 0.12) -> np.ndarray:
    h, w = rgb.shape[:2]
    dy, dx = max(1, round(h*fraction)), max(1, round(w*fraction))
    return np.concatenate((rgb[:dy].reshape(-1,3), rgb[-dy:].reshape(-1,3),
                           rgb[:,:dx].reshape(-1,3), rgb[:,-dx:].reshape(-1,3)))

def extract_style_features(region_rgb: np.ndarray) -> StyleFeatures:
    if not isinstance(region_rgb, np.ndarray) or region_rgb.ndim != 3 or region_rgb.shape[2] != 3:
        raise ValueError("region_rgb must be an HxWx3 RGB numpy array")
    if min(region_rgb.shape[:2]) < 3:
        raise ValueError("reference region must be at least 3x3 pixels")
    rgb = np.ascontiguousarray(np.clip(region_rgb,0,255).astype(np.uint8))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bg = np.median(_border_pixels(rgb), axis=0)
    delta = np.linalg.norm(rgb.astype(np.float32)-bg.astype(np.float32), axis=2)
    mask = (delta > max(12.0, float(np.percentile(delta,68)))).astype(np.uint8)
    if int(mask.sum()) < max(3, mask.size//1000):
        mask = (gray < np.percentile(gray,35)).astype(np.uint8)
    pixels = rgb[mask > 0]
    fg = np.median(pixels,axis=0) if len(pixels) else np.array([32,32,32])
    std = np.std(pixels.astype(np.float32),axis=0) if len(pixels) else np.zeros(3)
    edges = cv2.Canny(gray,60,160)
    dist = cv2.distanceTransform(mask,cv2.DIST_L2,3)
    widths = dist[mask > 0]*2.0
    lap = cv2.Laplacian(gray,cv2.CV_32F).var()
    hist = cv2.calcHist([gray],[0],None,[16],[0,256]).flatten().astype(np.float64)
    hist /= max(float(hist.sum()),1.0)
    # Count intermediate-intensity pixels near detected edges as a simple anti-aliasing proxy.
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
    )
