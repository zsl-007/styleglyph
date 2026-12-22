"""Geometric glyph-region descriptors; does not identify or reconstruct a font."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np

def analyze_glyph_structure(region_rgb: np.ndarray) -> dict[str, Any]:
    if not isinstance(region_rgb, np.ndarray) or region_rgb.ndim != 3 or region_rgb.shape[2] != 3:
        raise ValueError("region_rgb must be an HxWx3 RGB numpy array")
    if min(region_rgb.shape[:2]) < 3:
        raise ValueError("region must be at least 3x3 pixels")
    rgb=np.ascontiguousarray(np.clip(region_rgb,0,255).astype(np.uint8))
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    border=np.concatenate((gray[0,:],gray[-1,:],gray[:,0],gray[:,-1]))
    threshold=min(245.0,max(10.0,float(np.median(border))-24.0))
    binary=(gray.astype(np.float32)<threshold).astype(np.uint8)
    count, labels, stats, centroids=cv2.connectedComponentsWithStats(binary,8)
    components=[]
    for i in range(1,count):
        x,y,w,h,area=[int(v) for v in stats[i]]
        if area < 2: continue
        components.append({"x":x,"y":y,"width":w,"height":h,"area":area,
                           "centroid":[round(float(centroids[i,0]),2),round(float(centroids[i,1]),2)],
                           "aspect_ratio":round(w/max(h,1),4)})
    contours,_=cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    contour_areas=[float(cv2.contourArea(c)) for c in contours]
    hproj=binary.sum(axis=1).astype(int).tolist()
    vproj=binary.sum(axis=0).astype(int).tolist()
    ys,xs=np.where(binary>0)
    bounds=None
    if len(xs):
        x0,x1,y0,y1=int(xs.min()),int(xs.max()),int(ys.min()),int(ys.max())
        bounds={"x":x0,"y":y0,"width":x1-x0+1,"height":y1-y0+1,
                "aspect_ratio":round((x1-x0+1)/max(y1-y0+1,1),4)}
    return {"threshold_gray":round(threshold,2),"foreground_pixels":int(binary.sum()),
            "component_count":len(components),"components":components,
            "contour_count":len(contours),"contour_area_total":round(sum(contour_areas),2),
            "bounding_box":bounds,"horizontal_projection":hproj,
            "vertical_projection":vproj,
            "note":"Binary geometric descriptors only; no OCR, semantic recognition, or font identification."}
