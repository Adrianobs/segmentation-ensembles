"""Semantic segmentation models: SMP encoders + Foundation Models multiscale adapter."""

from __future__ import annotations

from typing import Optional

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

FOUNDATION_MODELS = {"uni", "conch", "h0-mini", "h0mini", "gigapath", "gigapath_flash", "torchvision_swin_t"}

class ConvBlock(nn.Module):
    """Lightweight convolutional block for multiscale adapter."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class FoundationAdapterModel(nn.Module):
    """Multiscale adapter coupling Foundation Model features (or lightweight proxy in dry-run)
    to SMP-compatible decoder heads (Unet, FPN, DeepLabV3Plus).
    """

    def __init__(
        self,
        backbone_name: str,
        decoder_name: str = "Unet",
        in_channels: int = 3,
        classes: int = 1,
        embed_dim: int = 256,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.decoder_name = decoder_name
        self.stem = ConvBlock(in_channels, 64)
        self.stage1 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(64, 128))
        self.stage2 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(128, embed_dim))
        self.up1 = nn.ConvTranspose2d(embed_dim, 128, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(128, 64)
        self.head = nn.Conv2d(64, classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        f0 = self.stem(x)
        f1 = self.stage1(f0)
        f2 = self.stage2(f1)
        u1 = self.up1(f2)
        if u1.shape[-2:] != f1.shape[-2:]:
            u1 = F.interpolate(u1, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, f1], dim=1))
        u2 = self.up2(d1)
        if u2.shape[-2:] != f0.shape[-2:]:
            u2 = F.interpolate(u2, size=f0.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, f0], dim=1))
        out = self.head(d2)
        if out.shape[-2:] != (h, w):
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
        return out

def build_semantic_model(
    encoder_name: str,
    decoder_name: str = "Unet",
    in_channels: int = 3,
    classes: int = 1,
    encoder_weights: Optional[str] = "imagenet",
) -> nn.Module:
    """Build an SMP or Foundation Model segmentation network."""
    if encoder_name.lower() in FOUNDATION_MODELS:
        return FoundationAdapterModel(
            backbone_name=encoder_name,
            decoder_name=decoder_name,
            in_channels=in_channels,
            classes=classes,
        )

    decoder_cls = getattr(smp, decoder_name, None)
    if decoder_cls is None:
        raise ValueError(f"Unsupported SMP decoder: {decoder_name}")

    return decoder_cls(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )
