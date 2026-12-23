# Changelog

## [1.1.1] - 2026-12-23

### 变更
- 内部包重命名：`shunshade_core` → `chiefai_core`
- 内部函数/方法重命名：`apply_shade` → `apply_color_match`，节点 `FUNCTION`/方法 `shade` → `match`
- 清除所有参考节点相关命名残留（`shun*` / `瞬*`）

## [1.1.0] - 2026-12-23

### 变更
- 模式精简为 **全图 / 室外 / 室内 / 天空 / 光影** 五种（移除 建筑主体、环境光、明暗、全部区域）
- **新增「光影」模式（`lightfield`）**：按高光/中间调/暗部分区，复刻参考图的光线色温、明暗部色相与高光强弱，保留目标材质本色与纹理对比
- 默认模式名改为「全图」；旧中文标签「全图追色」仍可解析为「全图」

### 兼容
- 算法层仍接受旧英文键 `full` / `exterior` / `interior` / `sky` 以及 `lightfield`

## [1.0.0] - 2026-12-23

### 新增
- 建筑效果图追色节点 **CHIEFAI-ARCH-RENDER-SHADE**（英文全大写显示名，界面中文），节点类 ID `CHIEFAIArchRenderShade`，包名 `chiefai-arch-render-shade`
- 8 个面向建筑场景的模式：全图追色 / 室外 / 室内 / 建筑主体 / 天空 / 环境光 / 明暗 / 全部区域
- 天空启发式（含暖色日落回退）、室内高光保护、低频环境光迁移
- 可选参数 `low_freq`、`max_gain`；`keep_luminance` 只迁移色度
- 合成建筑图测试 `tests/test_arch.py`，输出多模式对比拼图
- GitHub 发布配套：README、MIT LICENSE、CHANGELOG、CONTRIBUTING、Issue/PR 模板、CI

### 兼容
- 仍接受旧英文模式键（`full` / `exterior` / `interior` / `facade` / `sky` / `ambient` / `lighting` / `all_regions`）
