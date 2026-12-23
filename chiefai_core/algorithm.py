"""Architecture-render color matching ("追色") core for ComfyUI.

Pure PyTorch + NumPy.  No external model, no network, no extra packages.

Designed for architectural renders / visualization, not portraits:

Modes (UI labels: 全图 / 室外 / 室内 / 天空 / 光影)
------------------------------------------------
full           : 全图 — global Lab statistics transfer (target <- source)
exterior       : 室外 — facade (non-sky) statistics transfer, sky at 50% mix
interior       : 室内 — global transfer with highlight protection
sky            : 天空 — sky region only
lightfield     : 光影 — tonal-band lighting transfer: replicates the reference's
                 highlight colour temperature, shadow hue and key/fill
                 brightness while keeping the target's material albedo texture

Common controls
---------------
strength        : 0..1, overall mix weight
feather         : region mask edge feather in pixels
keep_luminance  : lock target L*; only transfer chroma (a*, b*) — prevents
                  brightness / exposure shifts, keeps render lighting intact
low_freq        : (advanced) compute source stats on low-pass version so grain
                  / noise from the reference is not copied
max_gain        : clamp standard-deviation gain to avoid harsh contrast

All modes are heuristics based on colour statistics and simple region
detection (sky = blue-dominant + bright + top-of-frame prior).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .color import gaussian_blur, lab_to_rgb, rgb_to_lab


# ---------------------------------------------------------------------------
# Region heuristics for architecture renders
# ---------------------------------------------------------------------------


def heuristic_sky(img: torch.Tensor) -> torch.Tensor:
    """Soft sky probability [B,H,W] in [0,1].

    Sky in renders is usually: bright, blue-cyan dominant (b > r), low
    saturation-or-gradient, and located in the upper part of the frame.  We
    combine these with soft gates so warm sunsets and overcast skies still
    pass (top prior) while blue glass reflections in the lower half are less
    likely to be misread.
    """
    b, h, w, _ = img.shape
    r, g, bl = img[..., 0], img[..., 1], img[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * bl
    # blue-ish and bright
    blue_dom = torch.sigmoid(((bl - r) * 12.0 - 0.15) / 0.12)
    bright = torch.sigmoid((lum - 0.42) / 0.08)
    sat = (bl - r).clamp(min=0)
    not_too_sat = torch.exp(-((sat - 0.25) / 0.30) ** 2)
    yy = torch.linspace(0, 1, h, device=img.device, dtype=img.dtype).view(1, h, 1)
    top_prior = torch.sigmoid((0.62 - yy) / 0.14)  # 1 in the top half
    m = blue_dom * bright * not_too_sat * (0.25 + 0.75 * top_prior)
    m = gaussian_blur(m.expand(b, -1, -1), max(1.0, min(h, w) / 200.0))
    return m.clamp(0.0, 1.0)


def heuristic_sky_warm(img: torch.Tensor) -> torch.Tensor:
    """Fallback for warm / sunset skies: top area, bright, not grey."""
    b, h, w, _ = img.shape
    lum = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    yy = torch.linspace(0, 1, h, device=img.device, dtype=img.dtype).view(1, h, 1)
    top = torch.sigmoid((0.42 - yy) / 0.10)
    bright = torch.sigmoid((lum - 0.5) / 0.1)
    m = top * bright
    return gaussian_blur(m.expand(b, -1, -1), max(1.0, min(h, w) / 200.0)).clamp(0.0, 1.0)


def heuristic_facade(img: torch.Tensor) -> torch.Tensor:
    """Building / non-sky probability (1 - sky-ish)."""
    return (1.0 - heuristic_sky(img)).clamp(0.0, 1.0)


def _sky(img: torch.Tensor) -> torch.Tensor:
    """Sky mask with automatic warm/cool fallback."""
    s = heuristic_sky(img)
    # If the detected cool sky is tiny, try the warm-sky fallback.
    if float(s.mean()) < 0.02:
        return heuristic_sky_warm(img)
    return s


# ---------------------------------------------------------------------------
# Mask selection
# ---------------------------------------------------------------------------


def region_mask(img: torch.Tensor, region: str) -> torch.Tensor:
    b, h, w, _ = img.shape
    ones = lambda: torch.ones((b, h, w), dtype=img.dtype, device=img.device)
    if region in ("full", "lighting", "ambient", "all_regions", "interior", "lightfield"):
        return ones()
    if region == "sky":
        return _sky(img)
    if region == "facade":
        return (1.0 - _sky(img)).clamp(0.0, 1.0)
    if region == "exterior":
        return (1.0 - _sky(img)).clamp(0.0, 1.0)
    return ones()




# ---------------------------------------------------------------------------
# Chinese mode localization
# ---------------------------------------------------------------------------

# Canonical (internal) mode keys <-> Chinese UI labels.
MODE_LABELS = {
    "全图": "full",
    "室外": "exterior",
    "室内": "interior",
    "天空": "sky",
    "光影": "lightfield",
}
# 旧中文标签别名（不显示在选择列表里，仅解析兼容）
_MODE_ALIASES = {"全图追色": "full"}
MODE_LABELS_INV = {v: k for k, v in MODE_LABELS.items()}
# Back-compat: English keys still accepted by the algorithm function.
_ENGLISH_ALIASES = {v: v for v in MODE_LABELS.values()}


def resolve_mode(mode: str) -> str:
    """Accept Chinese labels (preferred) or legacy English keys."""
    if mode in _ENGLISH_ALIASES:
        return _ENGLISH_ALIASES[mode]
    if mode in MODE_LABELS:
        return MODE_LABELS[mode]
    if mode in _MODE_ALIASES:
        return _MODE_ALIASES[mode]
    raise ValueError(
        "未知的模式: %r，可选：%s" % (mode, "、".join(MODE_LABELS.keys()))
    )


# ---------------------------------------------------------------------------
# Lab statistics matching
# ---------------------------------------------------------------------------


def _stats(x: torch.Tensor, w: torch.Tensor):
    """x [B,N,3], w [B,N] -> mean/std [B,1,3]."""
    w = w.clamp_min(1e-6)
    ws = w.sum(dim=1, keepdim=True).clamp_min(1e-6)
    mean = (x * w.unsqueeze(-1)).sum(dim=1, keepdim=True) / ws.unsqueeze(-1)
    var = (((x - mean) ** 2) * w.unsqueeze(-1)).sum(dim=1, keepdim=True) / ws.unsqueeze(-1)
    return mean, torch.sqrt(var.clamp_min(1e-8))


def match_lab(
    lab_t: torch.Tensor,
    lab_s: torch.Tensor,
    w_t: torch.Tensor,
    w_s: torch.Tensor,
    *,
    transfer_l: bool = True,
    transfer_c: bool = True,
    max_gain: float = 2.5,
    min_gain: float = 0.4,
    mask_apply: torch.Tensor | None = None,
) -> torch.Tensor:
    """Move target Lab statistics toward source Lab statistics (closed form).

    `w_t`/`w_s` are the statistics masks.  `mask_apply` (optional) limits where
    the mapped Lab is written back into the returned field; outside it the
    original target Lab is kept (so multiple region passes can be composed).
    """
    b, h, w, _ = lab_t.shape
    xt = lab_t.reshape(b, -1, 3)
    xs = lab_s.reshape(b, -1, 3)
    wt = w_t.reshape(b, -1)
    ws = w_s.reshape(b, -1)
    m_t, s_t = _stats(xt, wt)
    m_s, s_s = _stats(xs, ws)
    gain = (s_s / s_t.clamp_min(1e-3)).clamp(min_gain, max_gain)

    out = xt.clone()
    if transfer_l:
        out[..., 0] = (xt[..., 0] - m_t[..., 0]) * gain[..., 0] + m_s[..., 0]
        L = out[..., 0]
        L = torch.where(L > 96.0, 96.0 + 4.0 * torch.tanh((L - 96.0) / 4.0), L)
        L = torch.where(L < 4.0, 4.0 - 4.0 * torch.tanh((4.0 - L) / 4.0), L)
        out[..., 0] = L.clamp(0.0, 100.0)
    if transfer_c:
        out[..., 1] = (xt[..., 1] - m_t[..., 1]) * gain[..., 1] + m_s[..., 1]
        out[..., 2] = (xt[..., 2] - m_t[..., 2]) * gain[..., 2] + m_s[..., 2]
    out = out.reshape(b, h, w, 3)

    if mask_apply is not None:
        a = mask_apply.unsqueeze(-1).clamp(0.0, 1.0)
        out = lab_t * (1.0 - a) + out * a
    return out


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------


def _alpha_for(region_t: torch.Tensor, feather: int, strength: float, region: str) -> torch.Tensor:
    if region in ("full", "lighting", "ambient", "all_regions", "interior", "lightfield"):
        alpha = torch.ones_like(region_t)
    elif feather > 0:
        alpha = gaussian_blur(region_t, feather)
    else:
        alpha = region_t
    return (alpha * strength).clamp(0.0, 1.0)




# ---------------------------------------------------------------------------
# 光影模式：按明暗分区复刻参考图的光线色温、暗部色相
# ---------------------------------------------------------------------------


def _tonal_weights(L: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Soft tonal bands (shadow / midtone / highlight) from Lab L* [B,N].

    Bands are normalised so each sums to 1 per batch: prevents the
    numerically-dominant highlight population from swamping the shadows in
    the weighted stats, and guarantees equal contribution regardless of how
    bright a render is.
    """
    shadow = torch.exp(-(((L - 18.0) / 16.0) ** 2)) + 0.35 * torch.exp(-(((L - 32.0) / 18.0) ** 2))
    mid = torch.exp(-(((L - 50.0) / 22.0) ** 2)).clamp_min(0.02)
    high = torch.exp(-(((L - 80.0) / 16.0) ** 2))
    norm = lambda w: w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return norm(shadow), norm(mid), norm(high)


def _weighted_mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [B,N,3] or [B,N], w [B,N] -> weighted mean [B,1,3] or [B,1]."""
    w = w.clamp_min(1e-6)
    ws = w.sum(dim=1, keepdim=True).clamp_min(1e-6)
    if x.dim() == 3:
        return (x * w.unsqueeze(-1)).sum(dim=1, keepdim=True) / ws.unsqueeze(-1)
    return (x * w).sum(dim=1, keepdim=True) / ws


def _lab_shift_band(
    lab: torch.Tensor,   # [B,H,W,3]
    w: torch.Tensor,     # [B,H,W] weights for this band
    delta_a: torch.Tensor,
    delta_b: torch.Tensor,
    delta_L: torch.Tensor,
    *,
    keep_L: bool,
    strength: float,
) -> torch.Tensor:
    """Apply a soft chroma/lightness shift weighted by band membership."""
    ww = (w * strength).clamp(0.0, 1.0)
    out = lab.clone()
    if not keep_L:
        out[..., 0] = (out[..., 0] + ww * delta_L).clamp(0.0, 100.0)
    out[..., 1] = (out[..., 1] + ww * delta_a).clamp(-128.0, 127.0)
    out[..., 2] = (out[..., 2] + ww * delta_b).clamp(-128.0, 127.0)
    return out


def apply_lightfield(
    target: torch.Tensor,
    source: torch.Tensor,
    lab_t: torch.Tensor,
    lab_s: torch.Tensor,
    *,
    strength: float,
    keep_luminance: bool,
    max_gain: float,
    use_low_freq: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Photographic light-field transfer.

    Reproduces the reference's *lighting* rather than its surface colours:

    * **Highlight / key light** (bright pixels): shifts toward the reference's
      highlight colour and, unless keep_luminance, its highlight lightness
      (controls overall key-light warmth/coolness).
    * **Shadow / fill colour**: shifts the target's dark tones' a*/b* toward
      the reference's shadow chroma (e.g. teal-ish shadows, cool night fill).
    * **Midtones**: small, gentle chroma-only nudge to bridge the two so there
      is no banding between highlight and shadow treatments.

    Local material albedo (relative color variation) is preserved; only the
    tonal-band offsets are transferred.  A luminance-preserving mode only
    touches a*/b*.
    """
    b, h, w, _ = lab_t.shape
    b = int(b)

    if use_low_freq:
        k = max(1, int(round(min(h, w) / 220)))
        # blur only the reference to estimate its lighting, not its material
        ls = _box_blur(lab_s, k)
    else:
        ls = lab_s

    xt = lab_t.reshape(b, -1, 3)          # [B,N,3]
    xs = ls.reshape(b, -1, 3)             # [B,N,3]

    # Reference tonal-band statistics (weights [B,N], normalised per image)
    Ls = xs[..., 0]
    Ls_lo = torch.quantile(Ls, 0.2, dim=1, keepdim=True)
    Ls_hi = torch.quantile(Ls, 0.8, dim=1, keepdim=True)
    ws_sh = (Ls <= Ls_lo).to(Ls.dtype)
    ws_hi = (Ls >= Ls_hi).to(Ls.dtype)
    ws_mid = 1.0 - ws_sh - ws_hi
    ws_sh = ws_sh / ws_sh.sum(dim=1, keepdim=True).clamp_min(1e-6)
    ws_hi = ws_hi / ws_hi.sum(dim=1, keepdim=True).clamp_min(1e-6)
    ws_mid = ws_mid / ws_mid.sum(dim=1, keepdim=True).clamp_min(1e-6)
    m_sh = _weighted_mean(xs, ws_sh)      # [B,1,3]
    m_mid = _weighted_mean(xs, ws_mid)
    m_hi = _weighted_mean(xs, ws_hi)

    # Target tonal-band statistics (same percentile partition, per image)
    Lt = xt[..., 0]
    Lt_lo = torch.quantile(Lt, 0.2, dim=1, keepdim=True)
    Lt_hi = torch.quantile(Lt, 0.8, dim=1, keepdim=True)
    wt_sh = (Lt <= Lt_lo).to(Lt.dtype)
    wt_hi = (Lt >= Lt_hi).to(Lt.dtype)
    wt_mid = 1.0 - wt_sh - wt_hi
    wt_sh = wt_sh / wt_sh.sum(dim=1, keepdim=True).clamp_min(1e-6)
    wt_hi = wt_hi / wt_hi.sum(dim=1, keepdim=True).clamp_min(1e-6)
    wt_mid = wt_mid / wt_mid.sum(dim=1, keepdim=True).clamp_min(1e-6)
    mt_sh = _weighted_mean(xt, wt_sh)
    mt_mid = _weighted_mean(xt, wt_mid)
    mt_hi = _weighted_mean(xt, wt_hi)

    # Chroma offsets per band (a*, b*), clamped so a reference cannot cause a
    # colour cast blow-out.
    da_sh = (m_sh[..., 1] - mt_sh[..., 1]).clamp(-45.0, 45.0)   # [B,1]
    db_sh = (m_sh[..., 2] - mt_sh[..., 2]).clamp(-45.0, 45.0)
    da_hi = (m_hi[..., 1] - mt_hi[..., 1]).clamp(-45.0, 45.0)
    db_hi = (m_hi[..., 2] - mt_hi[..., 2]).clamp(-45.0, 45.0)
    # Midtones: gentle interpolation of the two, never more than 60%.
    da_mid = ((m_mid[..., 1] - mt_mid[..., 1]) * 0.6).clamp(-25.0, 25.0)
    db_mid = ((m_mid[..., 2] - mt_mid[..., 2]) * 0.6).clamp(-25.0, 25.0)

    # Lightness offsets (only applied when keep_luminance is off).  Highlights
    # track the reference's highlight level; shadows gently follow its depth.
    dL_hi = ((m_hi[..., 0] - mt_hi[..., 0]).clamp(-1.0, 1.0) * min(max_gain, 2.5)) / 100.0
    dL_sh = ((m_sh[..., 0] - mt_sh[..., 0]).clamp(-1.0, 1.0) * 0.6) / 100.0

    # Smooth per-pixel weighting: a soft ramp across L* so there is no banding
    # at the percentile boundaries.  Hard set memberships above are only used
    # to estimate the global per-band statistics.
    Ln = (lab_t[..., 0] / 100.0).reshape(b, -1)            # [B,N] in 0..1
    soft_sh = (1.0 - torch.sigmoid((Ln - 0.30) / 0.11))    # dark tones
    soft_hi = torch.sigmoid((Ln - 0.68) / 0.12)            # bright tones
    soft_mid = (1.0 - soft_sh - soft_hi).clamp(0.0, 1.0)  # bridge

    out = xt.clone()  # [B,N,3]

    def _apply(w, da, db, dL=None):
        nonlocal out
        out[..., 1] = out[..., 1] + w * da
        out[..., 2] = out[..., 2] + w * db
        if dL is not None:
            out[..., 0] = out[..., 0] + w * dL

    _apply(soft_sh, da_sh, db_sh, None if keep_luminance else dL_sh)
    _apply(soft_mid, da_mid, db_mid)
    _apply(soft_hi, da_hi, db_hi, None if keep_luminance else dL_hi)
    out = out.reshape(b, h, w, 3)
    out[..., 0] = out[..., 0].clamp(0.0, 100.0)
    out[..., 1] = out[..., 1].clamp(-128.0, 127.0)
    out[..., 2] = out[..., 2].clamp(-128.0, 127.0)

    mapped_rgb = lab_to_rgb(out)
    if keep_luminance:
        # Chroma-only remap can drift L* slightly after round-tripping through
        # sRGB / gamut clipping; restore the target's L* structure exactly.
        out_rgb_lab = rgb_to_lab(mapped_rgb)
        out_rgb_lab[..., 0] = lab_t[..., 0]
        mapped_rgb = lab_to_rgb(out_rgb_lab)
    alpha = torch.full((b, h, w), float(strength), dtype=target.dtype, device=target.device).clamp(0.0, 1.0)
    result = target * (1.0 - alpha.unsqueeze(-1)) + mapped_rgb * alpha.unsqueeze(-1)
    if keep_luminance:
        # Blending mixed chroma+original can still shift apparent L*; re-lock it.
        rl = rgb_to_lab(result)
        rl[..., 0] = lab_t[..., 0]
        result = lab_to_rgb(rl)
    # Preview: show tonal band map (shadow→dark, mid→grey, highlight→bright)
    preview = (
        soft_sh.reshape(b, h, w) * 0.22
        + soft_mid.reshape(b, h, w) * 0.55
        + soft_hi.reshape(b, h, w) * 1.0
    ).clamp(0.0, 1.0)
    return result.clamp(0.0, 1.0), preview


def apply_color_match(
    target: torch.Tensor,
    source: torch.Tensor,
    *,
    mode: str = "full",
    strength: float = 0.8,
    feather: int = 5,
    keep_luminance: bool = False,
    low_freq: bool = True,
    max_gain: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Color-match `target` toward `source`; returns (result, mask_preview)."""
    mode = resolve_mode(mode)
    if source.shape[1:3] != target.shape[1:3]:
        source = F.interpolate(
            source.permute(0, 3, 1, 2), size=target.shape[1:3], mode="bicubic", align_corners=False
        ).permute(0, 2, 3, 1).clamp(0, 1)

    lab_t = rgb_to_lab(target)
    lab_s = rgb_to_lab(source)

    if low_freq:
        k = max(1, int(round(min(target.shape[1:3]) / 160)))
        lab_s = _box_blur(lab_s, k)

    if mode == "lightfield":
        return apply_lightfield(
            target, source, lab_t, lab_s,
            strength=float(strength),
            keep_luminance=bool(keep_luminance),
            max_gain=float(max_gain),
            use_low_freq=bool(low_freq),
        )

    region_t = region_mask(target, mode)
    region_s = region_mask(source, mode)

    if mode == "lighting":
        transfer_l, transfer_c = True, False
    elif keep_luminance:
        transfer_l, transfer_c = False, True
    else:
        transfer_l, transfer_c = True, True

    if mode == "ambient":
        # Ambient: transfer *low-frequency* colour field only.  The mapped
        # Lab is heavily blurred for chroma, preserving target micro-detail.
        mapped = match_lab(
            lab_t, lab_s, region_t, region_s,
            transfer_l=not keep_luminance, transfer_c=True, max_gain=max_gain,
        )
        k2 = max(1, int(round(min(target.shape[1:3]) / 90)))
        mapped = _box_blur(mapped, k2)
        mapped_rgb = lab_to_rgb(mapped)
        alpha = torch.ones_like(region_t) * strength
        result = target * (1.0 - alpha.unsqueeze(-1)) + mapped_rgb * alpha.unsqueeze(-1)
        return result.clamp(0.0, 1.0), alpha.clamp(0.0, 1.0)

    if mode in ("exterior", "facade"):
        # Match statistics on the facade (non-sky) area of target/source, then
        # apply with a soft mix: full on facade, reduced (0.5x) on sky.
        facade = region_t if mode == "facade" else (1.0 - _sky(target)).clamp(0.0, 1.0)
        facade_s = region_s if mode == "facade" else (1.0 - _sky(source)).clamp(0.0, 1.0)
        mapped = match_lab(
            lab_t, lab_s, facade, facade_s,
            transfer_l=not keep_luminance, transfer_c=True, max_gain=max_gain,
        )
        mapped_rgb = lab_to_rgb(mapped)
        a = _alpha_for(facade, feather, strength, mode)
        if mode == "exterior":
            # sky keeps half the effect so the sky is not over-graded
            a = torch.where(facade > 0.5, a, a * 0.5)
        result = target * (1.0 - a.unsqueeze(-1)) + mapped_rgb * a.unsqueeze(-1)
        return result.clamp(0.0, 1.0), a.clamp(0.0, 1.0)

    if mode == "interior":
        # Global transfer with soft highlight protection (windows / bright
        # daylight openings keep their target look more strongly).
        lab = lab_t
        L = lab[..., 0]
        highlight = torch.sigmoid((L - 80.0) / 6.0)  # 1 for very bright areas
        mapped_all = match_lab(
            lab_t, lab_s, region_t, region_s,
            transfer_l=not keep_luminance, transfer_c=True, max_gain=max_gain,
        )
        mapped_rgb = lab_to_rgb(mapped_all)
        mix = (strength * (1.0 - 0.55 * highlight)).clamp(0.0, 1.0)
        result = target * (1.0 - mix.unsqueeze(-1)) + mapped_rgb * mix.unsqueeze(-1)
        return result.clamp(0.0, 1.0), mix

    mapped_all = match_lab(
        lab_t, lab_s, region_t, region_s,
        transfer_l=transfer_l, transfer_c=transfer_c, max_gain=max_gain,
    )
    mapped_rgb = lab_to_rgb(mapped_all)
    alpha = _alpha_for(region_t, feather, strength, mode)
    if mode in ("facade", "sky"):
        # Only touch the selected region; leave the rest of the render intact.
        alpha = (alpha * (region_t > 0.35).to(alpha.dtype)).clamp(0.0, 1.0)
    result = target * (1.0 - alpha.unsqueeze(-1)) + mapped_rgb * alpha.unsqueeze(-1)
    return result.clamp(0.0, 1.0), alpha


def _box_blur(x: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0:
        return x
    y = x.permute(0, 3, 1, 2)
    y = F.avg_pool2d(F.pad(y, (k, k, k, k), mode="reflect"), 2 * k + 1, stride=1)
    return y.permute(0, 2, 3, 1)
