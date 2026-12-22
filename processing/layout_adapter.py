"""Safe text-layout measurement; no image painting or modification."""
from dataclasses import dataclass
from PIL import ImageFont
@dataclass(frozen=True)
class LayoutFit:
    font_size: int
    horizontal_scale: float
    measured_width: float
    measured_height: float

def measure_text_fit(text: str, font_path: str, box_width: int, box_height: int, max_horizontal_compression: float=0.82) -> LayoutFit:
    if not text: raise ValueError("text must not be empty")
    if box_width < 1 or box_height < 1: raise ValueError("box dimensions must be positive")
    if not 0.5 <= max_horizontal_compression <= 1.0: raise ValueError("compression limit must be between 0.5 and 1.0")
    for size in range(max(8,int(box_height*0.9)),7,-1):
        font=ImageFont.truetype(font_path,size)
        left,top,right,bottom=font.getbbox(text)
        width,height=float(right-left),float(bottom-top)
        scale=min(1.0,(box_width*0.96)/max(1.0,width))
        if height <= box_height*0.86 and scale >= max_horizontal_compression:
            return LayoutFit(size,scale,width,height)
    raise ValueError("text cannot fit without exceeding the compression limit")
