"""Color-space helpers: sRGB <-> CIE Lab (D65), vectorised for torch tensors."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_RGB_TO_XYZ = torch.tensor(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=torch.float32,
)
_XYZ_TO_RGB = torch.tensor(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=torch.float32,
)
_WHITE = torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float32)

_LAB_EPS = 216.0 / 24389.0
_LAB_KAPPA = 24389.0 / 27.0


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """[..., 3] sRGB in [0,1] -> Lab (L in [0,100], a/b roughly [-128,127])."""
    lin = srgb_to_linear(rgb)
    m = _RGB_TO_XYZ.to(dtype=rgb.dtype, device=rgb.device)
    xyz = lin @ m.T
    xyz = xyz / _WHITE.to(dtype=rgb.dtype, device=rgb.device)
    f = torch.where(
        xyz > _LAB_EPS,
        xyz.clamp_min(_LAB_EPS).pow(1.0 / 3.0),
        (_LAB_KAPPA * xyz + 16.0) / 116.0,
    )
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return torch.stack([L, a, b], dim=-1)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Inverse of rgb_to_lab; result is clamped to sRGB gamut."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    x = torch.where(fx.pow(3) > _LAB_EPS, fx.pow(3), (116.0 * fx - 16.0) / _LAB_KAPPA)
    y = torch.where(L > 8.0, ((L + 16.0) / 116.0).pow(3), L / _LAB_KAPPA)
    z = torch.where(fz.pow(3) > _LAB_EPS, fz.pow(3), (116.0 * fz - 16.0) / _LAB_KAPPA)
    xyz = torch.stack([x, y, z], dim=-1) * _WHITE.to(dtype=lab.dtype, device=lab.device)
    lin = xyz @ _XYZ_TO_RGB.to(dtype=lab.dtype, device=lab.device).T
    return linear_to_srgb(lin)


# ---------------------------------------------------------------------------
# Mask utilities
# ---------------------------------------------------------------------------


def gaussian_blur(mask: torch.Tensor, radius: float) -> torch.Tensor:
    """Gaussian blur for [B,H,W] masks.  Radius in pixels (sigma = r/2)."""
    if radius <= 0:
        return mask
    sigma = max(radius / 2.0, 1e-3)
    k = int(math.ceil(3 * sigma)) * 2 + 1
    x = torch.arange(k, dtype=mask.dtype, device=mask.device) - k // 2
    g = torch.exp(-(x * x) / (2 * sigma * sigma))
    g = g / g.sum()
    m = mask.unsqueeze(1)
    pad = k // 2
    # Tiny images cannot take reflect padding larger than their size; fall back
    # to replicate padding (or skip blur when the image is smaller than 2 px).
    if m.shape[-1] > 1 and pad < m.shape[-1]:
        m = F.conv2d(F.pad(m, (pad, pad, 0, 0), mode="reflect"), g.view(1, 1, 1, k))
    elif m.shape[-1] > 1:
        m = F.conv2d(F.pad(m, (pad, pad, 0, 0), mode="replicate"), g.view(1, 1, 1, k))
    if m.shape[-2] > 1 and pad < m.shape[-2]:
        m = F.conv2d(F.pad(m, (0, 0, pad, pad), mode="reflect"), g.view(1, 1, k, 1))
    elif m.shape[-2] > 1:
        m = F.conv2d(F.pad(m, (0, 0, pad, pad), mode="replicate"), g.view(1, 1, k, 1))
    return m.squeeze(1)


