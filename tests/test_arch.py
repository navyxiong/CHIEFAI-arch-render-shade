"""Architecture-render self-test for the color-matching node.

Generates two synthetic "building render" scenes (cool daytime vs warm sunset
reference), runs every mode, and writes a contact sheet.

Usage:
    python tests/test_arch.py [out_contact.png]
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chiefai_core.algorithm import apply_color_match  # noqa: E402


def render_scene(h=384, w=512, bg_top=(0.35, 0.55, 0.85), bg_bottom=(0.75, 0.82, 0.90),
                 wall=(0.72, 0.70, 0.66), glass=(0.20, 0.30, 0.40), tint=(1.0, 1.0, 1.0), seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (yy / h)[..., None]
    img = np.array(bg_top)[None, None] * (1 - t) + np.array(bg_bottom)[None, None] * t
    # horizon
    hz = int(h * 0.72)
    img[hz:] = np.array([0.45, 0.44, 0.40])
    # building volume (center-right)
    bx0, bx1, by0, by1 = int(w * 0.18), int(w * 0.82), int(h * 0.25), hz
    img[by0:by1, bx0:bx1] = np.array(wall)
    # floor lines
    for y in range(by0 + 20, by1, 26):
        img[y:y + 2, bx0:bx1] = np.array(wall) * 0.55
    # window strips
    for x in range(bx0 + 12, bx1 - 12, 34):
        for y in range(by0 + 8, by1 - 10, 26):
            img[y:y + 18, x:x + 22] = np.array(glass) * (0.85 + 0.3 * rng.random())
    # left tree blob
    cy, cx = int(h * 0.62), int(w * 0.08)
    m = ((xx - cx) / (w * 0.06)) ** 2 + ((yy - cy) / (h * 0.12)) ** 2 < 1
    img[m] = np.array([0.18, 0.32, 0.18])
    # ground shadow
    ground = img[hz:]
    ground *= 0.9
    img = np.clip(img * np.array(tint), 0, 1)
    img = np.clip(img + rng.normal(0, 0.008, img.shape), 0, 1)
    return img.astype(np.float32)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "contact_arch.png"
    target = torch.from_numpy(render_scene(tint=(1.0, 1.0, 1.0)))[None]
    source = torch.from_numpy(
        render_scene(bg_top=(0.95, 0.55, 0.25), bg_bottom=(1.0, 0.82, 0.62),
                     wall=(0.88, 0.72, 0.58), glass=(0.45, 0.28, 0.18),
                     tint=(1.06, 0.98, 0.86))
    )[None]

    def to_img(t):
        return Image.fromarray((t[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))

    modes = ["全图", "室外", "室内", "天空", "光影"]
    imgs = [to_img(target), to_img(source)]
    for mode in modes:
        for keep in (False, True):
            res, mask = apply_color_match(target, source, mode=mode, strength=0.8, feather=5, keep_luminance=keep)
            panel = Image.new("RGB", (target.shape[2] * 2, target.shape[1]))
            panel.paste(to_img(res), (0, 0))
            panel.paste(to_img(mask.unsqueeze(-1).expand(-1, -1, -1, 3)), (target.shape[2], 0))
            imgs.append(panel)
    cols = 3
    tw, th = imgs[0].size
    rws = (len(imgs) + cols - 1) // cols
    sheet = Image.new("RGB", (tw * cols, th * rws), (20, 20, 20))
    for i, im in enumerate(imgs):
        sheet.paste(im, ((i % cols) * tw, (i // cols) * th))
    sheet.save(out)
    print("wrote", out, sheet.size)


if __name__ == "__main__":
    main()
