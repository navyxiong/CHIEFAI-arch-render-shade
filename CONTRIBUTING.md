# 贡献指南

感谢愿意改进本节点！请遵循以下约定。

## 开发环境

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch numpy pillow
python tests/test_arch.py /tmp/preview.png   # 生成多模式对比图
```

把仓库软链/复制到 `ComfyUI/custom_nodes/chiefai-arch-render-shade` 后在 ComfyUI 里实测。

## 提交 PR

1. Fork 并基于 `main` 开分支；
2. 改动保持：**中文界面优先、保留英文参数键兼容、不引入外部模型/网络调用**；
3. 新增模式请同步更新：
   - `chiefai_core/algorithm.py` 的 `MODE_LABELS` / `apply_color_match`
   - `__init__.py` 的 `MODE_CHOICES`（自动从 `MODE_LABELS` 读取）
   - `README.md` 模式表、`CHANGELOG.md`
4. 跑通 `python tests/test_arch.py`，并在 PR 描述里贴上对比图或模式输出；
5. 命名规则：节点类 ID、包名、仓库名只用 ASCII 字母数字与 `-`/`_`/`.`，不以数字或特殊字符开头、不连续特殊字符、不含 `ComfyUI`；节点显示名使用全大写英文 `CHIEFAI-ARCH-RENDER-SHADE`；
6. 代码风格：Python 3.10+，类型标注，纯 torch/numpy。

## 报告 Bug / 提需求

请用 Issue 模板填写：ComfyUI 版本、系统、输入图片尺寸、所选模式、期望/实际效果，以及遮罩预览截图（如有）。
