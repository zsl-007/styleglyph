"""Transparent, low-level style diagnostics for marked preview experiments."""
from __future__ import annotations
from typing import Any
import math
from processing.style_features import StyleFeatures

def compare_style_features(reference: StyleFeatures, candidate: StyleFeatures) -> dict[str, Any]:
    """Return interpretable deltas; deliberately not a perceptual-quality score."""
    color_delta = math.sqrt(sum((a-b)**2 for a,b in zip(reference.foreground_rgb,candidate.foreground_rgb)))
    stroke_ratio = None
    if reference.stroke_width_px > 0:
        stroke_ratio = round(candidate.stroke_width_px / reference.stroke_width_px, 4)
    return {
        "foreground_rgb_euclidean_delta": round(color_delta, 3),
        "stroke_width_ratio_candidate_to_reference": stroke_ratio,
        "foreground_ratio_abs_delta": round(abs(candidate.foreground_ratio-reference.foreground_ratio), 6),
        "edge_density_abs_delta": round(abs(candidate.edge_density-reference.edge_density), 6),
        "reference_mask_quality": reference.mask_quality,
        "candidate_mask_quality": candidate.mask_quality,
        "interpretation": "Diagnostic pixel metrics only; not a perceptual similarity score or proof of style transfer.",
    }
