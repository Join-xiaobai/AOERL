"""Fixed-Layout Raw-Channel RF/IQ U-Net Controls (Proposal Sec. 6.2).

Strict fixed-index baseline with ZERO physical metadata theta and ZERO embedded DAS:
  - Reshapes/resizes arbitrary raw complex IQ [B, M, E, T] onto a fixed channel-index tensor [B, 2, 64, 64]
    (preserving channel index ordering only; no probe coordinates, no transmit parameters).
  - Applies a standard 4-stage 2D U-Net (~1.2M params, GroupNorm + SiLU + skip connections) directly
    mapping fixed-layout raw channels to complex image [B, Nz, Nx].
  - Used in two strict protocols:
      B0a: Pooled Fixed-Layout RF U-Net (jointly trained on all families)
      B0b: Family-Specific Fixed-Layout RF U-Net (separate specialist trained per acquisition family)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.operator_schema import AcquisitionOperator


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FixedLayoutRFUNet(nn.Module):
    """Standard 4-stage 2D U-Net operating on fixed-index raw IQ tensors without theta or DAS."""

    def __init__(self, fixed_h: int = 64, fixed_w: int = 64, base_ch: int = 32):
        super().__init__()
        self.fixed_h = fixed_h
        self.fixed_w = fixed_w
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 6

        self.enc1 = ConvBlock(2, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.bot = ConvBlock(c3, c4)

        self.dec3 = ConvBlock(c4 + c3, c3)
        self.dec2 = ConvBlock(c3 + c2, c2)
        self.dec1 = ConvBlock(c2 + c1, c1)
        self.head = nn.Conv2d(c1, 2, 1)

    def _to_fixed_layout(self, iq: torch.Tensor) -> torch.Tensor:
        """Map [B, M, E, T] complex IQ to fixed index layout [B, 2, fixed_h, fixed_w] (no theta)."""
        if iq.ndim == 3:
            iq = iq.unsqueeze(0)
        bsz, n_tx, n_el, n_ax = iq.shape
        # Standard fixed-layout representation: stack transmits & elements along width, fast-time along height
        x = torch.stack([iq.real, iq.imag], dim=1)  # [B, 2, M, E, T]
        x = x.permute(0, 1, 4, 2, 3).reshape(bsz, 2, n_ax, n_tx * n_el)
        return F.interpolate(x, size=(self.fixed_h, self.fixed_w), mode="bilinear", align_corners=False)

    def forward(
        self,
        iq: torch.Tensor,
        theta: AcquisitionOperator,
        grid_xyz: torch.Tensor,
    ) -> torch.Tensor:
        # Deliberately ignores theta (fixed-layout control!)
        _ = theta
        nz, nx = grid_xyz.shape[0], grid_xyz.shape[1]
        x = self._to_fixed_layout(iq)
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        b = self.bot(F.avg_pool2d(e3, 2))

        d3 = self.dec3(torch.cat([F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        out = self.head(d1)
        if out.shape[-2:] != (nz, nx):
            out = F.interpolate(out, size=(nz, nx), mode="bilinear", align_corners=False)
        return torch.complex(out[:, 0], out[:, 1])
