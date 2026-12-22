"""Compact reference-conditioned glyph renderer; no pretrained weights."""
from __future__ import annotations
import torch
from torch import nn

class ConvBlock(nn.Module):
    def __init__(self, a: int, b: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(a,b,3,padding=1), nn.GroupNorm(8 if b >= 8 else 1,b), nn.SiLU(),
            nn.Conv2d(b,b,3,padding=1), nn.GroupNorm(8 if b >= 8 else 1,b), nn.SiLU())
    def forward(self, x):
        return self.layers(x)

class StyleGlyphNet(nn.Module):
    """U-Net-like conditional renderer for paired, aligned authorized samples."""
    def __init__(self, base_channels: int = 32):
        super().__init__()
        if base_channels < 8 or base_channels % 8:
            raise ValueError("base_channels must be a positive multiple of 8")
        c=base_channels
        self.style_encoder=nn.Sequential(ConvBlock(3,c),nn.AvgPool2d(2),ConvBlock(c,c*2),nn.AvgPool2d(2),ConvBlock(c*2,c*4))
        self.glyph_encoder=nn.Sequential(ConvBlock(1,c),nn.AvgPool2d(2),ConvBlock(c,c*2),nn.AvgPool2d(2),ConvBlock(c*2,c*4))
        self.fusion=ConvBlock(c*8,c*4)
        self.decoder=nn.Sequential(nn.Upsample(scale_factor=2,mode="bilinear",align_corners=False),ConvBlock(c*4,c*2),
            nn.Upsample(scale_factor=2,mode="bilinear",align_corners=False),ConvBlock(c*2,c),nn.Conv2d(c,3,1),nn.Sigmoid())
    def forward(self,style_rgb:torch.Tensor,glyph_mask:torch.Tensor)->torch.Tensor:
        if style_rgb.ndim!=4 or style_rgb.shape[1]!=3: raise ValueError("style_rgb must be [B,3,H,W]")
        if glyph_mask.ndim!=4 or glyph_mask.shape[1]!=1: raise ValueError("glyph_mask must be [B,1,H,W]")
        if style_rgb.shape[0]!=glyph_mask.shape[0] or style_rgb.shape[-2:]!=glyph_mask.shape[-2:]:
            raise ValueError("style_rgb and glyph_mask dimensions must match")
        if style_rgb.shape[-2]%4 or style_rgb.shape[-1]%4:
            raise ValueError("input height and width must be divisible by 4")
        features=torch.cat((self.style_encoder(style_rgb),self.glyph_encoder(glyph_mask)),dim=1)
        return self.decoder(self.fusion(features))
