# CHIEFAI-ARCH-RENDER-SHADE · ComfyUI 节点

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-custom%20node-7c3aed)](https://github.com/comfyanonymous/ComfyUI)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![No model](https://img.shields.io/badge/model-none%20%2F%20offline-0ea5e9)](#与参考节点的差异)

> 把一个参考效果图的**色调 / 氛围 / 光影气质**迁移到目标的建筑效果图上。
> **纯像素色彩算法，不调用任何外部模型、网络或第三方服务。** 即拖即用。

显示名：**CHIEFAI-ARCH-RENDER-SHADE** ｜ 节点类 ID：`CHIEFAIArchRenderShade` ｜ 包名：`chiefai-arch-render-shade`

---

## 效果预览

![各模式对比](docs/assets/modes_contact_sheet.png)

> 左上两张依次为「目标图」「参考图」，其余为各模式结果（左）与遮罩预览（右）。
> 合成测试图仅用于展示模式差异，`docs/assets/generate_preview.py` 可复现。

## 特性

- 🎨 **建筑场景模式**：全图 / 室外 / 室内 / 天空 / 光影，一套节点覆盖常见追色诉求
- 🏠 **室外不跑偏**：天空单独减免强度，避免把蓝天追成参考的暖橘色
- 🪟 **室内保高光**：自动保护窗户、亮部，渲染曝光感不丢
- 💡 **光影模式**：分别学参考图的亮部偏什么色、暗部偏什么色，复刻光感氛围，建筑本身的材质颜色不乱改
- ⚖️ **保明暗**：打开 `keep_luminance` 只学参考图的颜色，不动你原图的亮暗曝光
- 🧹 **不搬噪点**：`low_freq` 打开时不会把参考图的颗粒、压缩噪点当成颜色带进来
- 🔌 **零依赖**：仅使用 ComfyUI 自带的 torch / numpy；无模型下载、无联网
- 🈶 **中文界面**：模式和界面全中文（参数内部名保持英文以便老工作流继续用）

## 安装

**方式一：手动（推荐）**

```bash
cd ComfyUI/custom_nodes/
git clone https://github.com/<your-name>/chiefai-arch-render-shade.git
# 或下载 Release 中的 ZIP 解压到 custom_nodes/
```

重启 ComfyUI，在节点搜索里输入 **CHIEFAI** 或 **追色** 即可找到。

**方式二：ComfyUI Manager**

本仓库提交到 [ComfyUI Registry](https://registry.comfy.org/) 后，可在 Manager 里搜索 `chiefai-arch-render-shade` 一键安装，或在 ComfyUI 中通过节点显示名 **CHIEFAI-ARCH-RENDER-SHADE** 找到节点。

## 输入 / 输出

| 类型 | 名称 | 说明 |
|---|---|---|
| 输入 | `image_target` | 目标图：要被追色的建筑效果图（IMAGE） |
| 输入 | `image_source` | 参考图：提供色调/氛围的参考图（IMAGE，单张即可自动广播到批次） |
| 输出 | `结果图像` | 追色后的图片（IMAGE） |
| 输出 | `遮罩预览` | 本次生效区域遮罩（MASK，可接预览节点查看） |

## 每个参数是干嘛的（人话版）

| 参数 | 它是干什么的 | 怎么调 |
|---|---|---|
| `image_target` 目标图 | 要调色的那张建筑效果图 | 接原图 |
| `image_source` 参考图 | 你想“照它那样”的参考图，节点从它身上取颜色、光感 | 接参考图，尺寸不用一致 |
| `mode` 模式 | 决定按什么思路追色：整张一起追（全图）、只追建筑不动天（室外）、室内保亮部（室内）、只调天（天空）、只复刻光感和暗部色相（光影） | 日常用 `全图`；氛围感用 `光影` |
| `strength` 强度 | 追色有多重。0 = 完全不动，1 = 完全按参考图来，0.8 就是“八成像参考” | 觉得过了就往下调，觉得不够就往上加 |
| `feather` 羽化 | 只在 室外 / 室内 / 天空 这几个“分区”模式有用：让改动区域和没改区域的交界过渡柔和，不留生硬边界。数字越大过渡越宽 | 默认 5 一般够用；出现明显交界线就调大 |
| `keep_luminance` 保持明暗 | 开着 = 只学参考图的颜色，**不动你原图的亮暗/曝光**；关着 = 颜色和明暗都跟着参考学 | 建筑效果图建议**开**，避免把渲染的曝光带跑偏 |
| `low_freq` 低频统计（高级） | 开着 = 只看参考图大面积的颜色氛围，不把参考图的噪点、颗粒、压缩痕迹搬进来 | 默认**开**即可；想更贴近参考细节才关 |
| `max_gain` 最大增益（高级） | 参考图对比度比原图强很多时，防止画面被拉爆、过曝 | 默认 2.5；发现高光爆了或对比过猛就调小 |

**输出说明**

- `结果图像`：追色后的图。
- `遮罩预览`：这次实际改变了哪些区域的“黑白图”（白=改得多，黑=没动）。可以接个预览节点看，白色区域不对就说明模式选得不合适。

> 提示：`全图` / `光影` 是整张图处理，`feather` 不起作用；`室外` / `室内` / `天空` 才有分区羽化效果。

## 模式怎么选（人话版）

| 模式 | 干什么的 | 什么时候用 |
|---|---|---|
| **全图** | 整张图统一按参考图的颜色调，最直接 | 日常追色、不确定选啥时 |
| **室外** | 重点是建筑本身按参考图调，天空只稍微带一点（一半力度） | 室外效果图，怕蓝天被染成参考图那种暖橘色 |
| **室内** | 整张图跟着调，但窗户、亮部会自动“收着点”不乱动 | 室内效果图，怕亮的地方被拉爆或颜色跑掉 |
| **天空** | 只改天空，建筑和地面一点不动 | 只想把天色调成参考图那样 |
| **光影** | 不照搬参考图的颜色，而是学它的**光感**：高光偏暖/偏冷、暗部是什么色调（比如夜里的蓝紫阴影），让画面氛围像参考图 | 想要参考图那种氛围，但又不想把建筑原本的材质颜色改掉 |

> 说明：老版本工作流里存的英文模式名（`full` / `exterior` / `interior` / `sky` / `lightfield`）和旧名称「全图追色」还能用，会自动对上现在的中文模式。

## 用法建议

- 日常追色：`全图` + `keep_luminance=开`（改色调不改曝光）
- 光影氛围：`光影`，复刻参考图的光线色温与暗部色相，强弱由 `strength` 控制
- 室外大图：`室外`，天空不跑色
- 分开精修：可单独用 `天空` 调天，再用 `室外` 调立面

## 与参考节点的差异

| | 原参考节点 | 本节点 |
|---|---|---|
| 模式 | 人像向：skin / clothing / background / lighting | 建筑向：全图 / 室外 / 室内 / 天空 / 光影 |
| 模型 | 未知（未公开仓库/下载） | 无，纯像素算法，零下载 |
| 依赖 | 未知 | 仅 torch + numpy |
| 权重 | — | 公开 OSS 许可，可自由修改 |

## 开发与测试

```bash
pip install torch numpy pillow
python tests/test_arch.py /tmp/preview.png
```

测试会生成合成“建筑效果图”（冷调白天目标 vs 暖调日落参考），跑全部模式并输出对比拼图。

## 目录结构

```
.
├── __init__.py              # ComfyUI 入口：节点注册、中文参数、模式标签
├── chiefai_core/
│   ├── algorithm.py         # 追色核心：模式逻辑、Lab 统计迁移、天空/区域启发式
│   └── color.py             # sRGB ↔ CIE Lab、高斯模糊等色彩工具
├── tests/test_arch.py       # 合成建筑图自测，生成预览拼图
├── docs/assets/             # 预览图
├── requirements.txt         # numpy, pillow（torch 由 ComfyUI 自带）
├── LICENSE                  # MIT
├── CHANGELOG.md
├── CONTRIBUTING.md
└── .github/                 # Issue/PR 模板、CI
```

## 常见问题

**Q：需要下载模型吗？**
不需要。节点只在像素颜色上做统计计算，还有一套简单的天空/区域判断规则，不加载任何 AI 模型，断网也能用。

**Q：天空识别不准怎么办？**
节点靠“偏蓝、偏亮、在画面上方”这些特征来判断天空，暖色日落也有备选判断。如果你的天空很特殊导致认错，可以改用 `全图` 或把 `strength` 调低；不要把 `strength` 拉满。

**Q：结果偏暗/偏亮？**
打开 `keep_luminance`（只改颜色不改亮暗）；或把 `strength`、`max_gain` 调小。

**Q：光影模式主要改什么？**
简单说就是把参考图的亮部偏什么色、暗部偏什么色学过来（比如亮部偏暖、暗部偏蓝紫），中间亮度的地方只轻轻带一点，建筑材质本身的颜色和纹理尽量不动。觉得改太多，调低 `strength` 或打开 `keep_luminance`。

**Q：为什么没看到节点？**
确认目录在 `ComfyUI/custom_nodes/chiefai-arch-render-shade/`（直接包含 `__init__.py`），重启 ComfyUI，在 Console 里搜索 `CHIEFAIArchRenderShade` 是否有报错。

## License

[MIT](LICENSE) © 2026
