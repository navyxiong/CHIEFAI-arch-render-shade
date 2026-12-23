"""ComfyUI 自定义节点：CHIEFAI-ARCH-RENDER-SHADE（建筑效果图追色）

中文界面优先；参数键沿用 image_target / image_source / mode / strength /
feather / keep_luminance。模式值为中文（全图 / 室外 / 室内 / 天空 / 光影），内部仍接受旧
英文值（full / exterior / …）以兼容已有工作流。

纯 PyTorch + NumPy，不调用任何外部模型、网络或第三方服务。
"""
from __future__ import annotations

import torch

from .chiefai_core.algorithm import MODE_LABELS, MODE_LABELS_INV, apply_color_match

try:  # ComfyUI 运行环境
    import comfy.model_management as mm

    def _device():
        return mm.get_torch_device()
except Exception:  # 方便单元测试/离线导入
    def _device():
        return torch.device("cpu")


# ComfyUI 节点类 ID（纯 ASCII，注册到 NODE_CLASS_MAPPINGS 的键）
NODE_NAME = "CHIEFAIArchRenderShade"
# ComfyUI 界面上显示的节点名（自由文本，可中文）
NODE_DISPLAY_NAME = "CHIEFAI-ARCH-RENDER-SHADE"

# 界面可选模式（仅保留 全图 / 室外 / 室内 / 天空 / 新增 光影）
MODE_CHOICES = ["全图", "室外", "室内", "天空", "光影"]


class CHIEFAIArchRenderShade:
    """将目标建筑效果图的色调、氛围追到参考图（image_source）。"""

    CATEGORY = "图像/色彩"
    FUNCTION = "match"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("结果图像", "遮罩预览")
    DESCRIPTION = (
        "CHIEFAI-ARCH-RENDER-SHADE（建筑效果图追色）：以参考图（image_source）的色调为基准，"
        "对目标图（image_target）做 Lab 色彩统计迁移。纯像素算法，不调用任何外部模型/网络。"
        "支持全图、室外、室内、天空、光影五种模式。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_target": ("IMAGE", {"tooltip": "目标图：需要被追色的建筑效果图"}),
                "image_source": ("IMAGE", {"tooltip": "参考图：提供色调/氛围的参考效果图"}),
                "mode": (
                    MODE_CHOICES,
                    {
                        "default": "全图",
                        "tooltip": "追色模式：全图 / 室外 / 室内 / 天空 / 光影（重点复刻参考图光线色温与暗部色相）",
                    },
                ),
                "strength": (
                    "FLOAT",
                    {"default": 0.80, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "追色强度，0=不变，1=完全追到参考色"},
                ),
                "feather": (
                    "INT",
                    {"default": 5, "min": 0, "max": 200, "step": 1, "tooltip": "遮罩边缘羽化半径（像素）"},
                ),
                "keep_luminance": (
                    "BOOLEAN",
                    {"default": False, "label_on": "保持原图明暗", "label_off": "允许明暗变化", "tooltip": "开启后只迁移色度（a*/b*），保持目标图让明暗不变"},
                ),
            },
            "optional": {
                "low_freq": ("BOOLEAN", {"default": True, "label_on": "开启", "label_off": "关闭", "tooltip": "只用低频统计，避免把参考图颗粒/噪声带过来"}),
                "max_gain": ("FLOAT", {"default": 2.5, "min": 0.4, "max": 4.0, "step": 0.1, "tooltip": "对比度增益上限，防止过冲"}),
            },
        }

    def match(self, image_target, image_source, mode="全图", strength=0.80, feather=5,
              keep_luminance=False, low_freq=True, max_gain=2.5):
        device = _device()
        t = image_target.to(device=device, dtype=torch.float32)
        s = image_source.to(device=device, dtype=torch.float32)
        if t.dim() == 3:
            t = t.unsqueeze(0)
        if s.dim() == 3:
            s = s.unsqueeze(0)
        # 单张参考图时自动广播到目标图批次
        if s.shape[0] != t.shape[0]:
            if s.shape[0] == 1:
                s = s.expand(t.shape[0], -1, -1, -1).contiguous()
            elif t.shape[0] == 1:
                t = t.expand(s.shape[0], -1, -1, -1).contiguous()
        result, preview = apply_color_match(
            t, s,
            mode=mode,
            strength=float(strength),
            feather=int(feather),
            keep_luminance=bool(keep_luminance),
            low_freq=bool(low_freq),
            max_gain=float(max_gain),
        )
        return (result.to("cpu").clamp(0.0, 1.0), preview.to("cpu").clamp(0.0, 1.0))


NODE_CLASS_MAPPINGS = {
    NODE_NAME: CHIEFAIArchRenderShade,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    NODE_NAME: NODE_DISPLAY_NAME,
}

# 供 ComfyUI / 其他代码读取的模式中文标签 <-> 内部键
__all__ = [
    "CHIEFAIArchRenderShade",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "MODE_LABELS",
    "MODE_LABELS_INV",
]
