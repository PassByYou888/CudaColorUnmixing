# CudaColorUnmixing

> **Z 系开源项目导航**：本项目属于 Z 系开源生态。项目入口 [zpascal.net/capabilities.html?cat=vision](https://zpascal.net/capabilities.html?cat=vision) · 能力与下载总览 [zpascal.net](https://zpascal.net/) · 桌面工作台 [Z-Studio](https://zpascal.net/zstudio.html) · 开源主页 [GitHub @PassByYou888](https://github.com/PassByYou888) · 问题反馈 [Issues](https://github.com/PassByYou888/CudaColorUnmixing/issues)

> 中文版：[README.md](README.md) | English version: [README_en.md](README_en.md)

> **开发理念：以人类为中心，借助 AI 的力量。** 老张的所有项目都坚持这一原则：离开 AI 之后，人类仍然可以胜任并接手现有的开发。例如，你现在使用一个仓库的代码继续开发，可以完全脱离 AI，依靠源码、文档和常规工程流程独立完成；AI 只是加速开发的力量，不是接手项目的门槛。

这是下述论文所提出的软颜色分割（Soft Color Segmentation）方法的 CUDA 移植版：

> Yağiz Aksoy, Tunç Ozan Aydin, Aljoša Smolić, and Marc Pollefeys.
> Unmixing-Based Soft Color Segmentation for Image Manipulation.
> ACM Trans. Graph. 36, 2, Article 19 (March 2017).
> DOI: https://doi.org/10.1145/3002176

本移植所基于的原始 CPU 实现是 Yağiz Aksoy 的
[ColorUnmixing](https://github.com/yaksoy/ColorUnmixing)。
本项目用 CUDA 后端以及与后端无关的接口重新实现了同一套流水线，
因此可以在相同输入上对比 CPU 与 CUDA 两条路径。

---

## 它能做什么

给定一张 32 位 BGRA BMP 图像，流水线会把图像分解为一组带逐像素 Alpha 通道的
软颜色分段（“图层”）。每个图层包含：

- `layer_XX_color.bmp`   - 纯色图层（RGB）
- `layer_XX_alpha.bmp`   - 逐像素 Alpha
- `layer_XX_overlay.bmp` - Photoshop 风格叠加图层
- `refined_XX_*.bmp`     - 经过抠图细化（matte refinement）后的同类文件

把所有图层叠加回去即可还原原始图像（Alpha 相加合成，细节见论文）。

---

## 架构

```
src/common/    CPU 后端、主机端操作、IO、求解器、流水线
src/cuda/      CUDA 后端、设备端内核、warp 级批量求解器
tests/         cpu_smoke、cuda_smoke、bmp_smoke、l2_verify、l3_verify、l4_verify
color-unmixing/ 原作者提供的 CPU 参考实现
```

`src/common/backend.hpp` 中的 `IBackend` 接口把每个阶段（亮度、梯度、
引导滤波、正态分布、逐像素求解）分派给 CPU 或 CUDA 实现。
`src/common/pipeline.cpp` 中的流水线与后端无关。

批量求解器（`src/cuda/batch_solver.cu`）为每个像素分配一个 warp，
让 L-BFGS + ALM 全部在 GPU 上运行。L-BFGS 历史、梯度缓冲以及增广拉格朗日
状态都存放在共享内存中。

---

## 构建

```powershell
.\build.ps1
```

预设 `cuda` 会构建 `unmixing_common`、`unmixing_cuda`、全部冒烟测试以及
验证程序。`CMakePresets.json` 中定义了 `cpu`、`cuda`、`vulkan`、`all` 等预设。

目前 `CMakeLists.txt` 中的 CUDA 架构为 `52;61`。如果你的目标 GPU 不同，
请调整 `CMAKE_CUDA_ARCHITECTURES`。

---

## 用法

合成渐变图像（无需输入文件）：

```powershell
.\build\cuda\Release\cuda_smoke.exe 64 64 out_cuda
.\build\cuda\Release\cpu_smoke.exe  64 64 out
```

指定后端的真实图像处理：

```powershell
.\build\cuda\Release\bmp_smoke.exe leaves.bmp out_cuda cuda
.\build\cuda\Release\bmp_smoke.exe leaves.bmp out_cpu  cpu
```

原始参考实现也可直接运行：

```powershell
.\build\cuda\color-unmixing\Release\color-unmixing.exe leaves.bmp out_ref
```

---

## 验证

提供三级验证：

- 程序 — 检查内容
- `l2_verify` — 逐像素 CPU 求解器对比独立的 CPU 参考实现
- `l3_verify` — 逐像素 CPU 求解器对比 CUDA 批量求解器，1000 个随机像素
- `l4_verify` — 真实图像上 CPU 与 CUDA 的完整流水线对比

当前结果以及像素级检查在严格容差下不能通过的原因，见 `docs/VALIDATION.md`。

---

## 已知限制

CPU 与 CUDA 后端产生的分解在结构上完全一致（图层数量相同、种子序列相同），
但在像素级别约 1-5% 的像素存在差异。根本原因：L-BFGS + ALM 优化是非凸的，
并且 Eigen（顺序归约）与 CUDA warp 级归约（蝶形归约）的浮点归约顺序不同。
一旦迭代值相差约 1e-16，外层 ALM 循环就会放大差异，部分像素会收敛到不同的局部极小值。

这不是 CUDA 移植的缺陷。`l2_verify` 中独立的 CPU 参考实现仅在 CPU 侧也能复现
同样的多解行为。数据见 `docs/VALIDATION.md`。

如果确实需要 CPU/CUDA 输出逐位一致，把 `batch_solver.cu` 中的 warp 归约换成
顺序归约后重跑测试。代价是性能下降约 10-30 倍，而且由于外层 ALM 循环仍可能
发散，并不保证结果一致。

---

## 参考文献

- 原始论文：https://doi.org/10.1145/3002176
- 原始 CPU 实现：https://github.com/yaksoy/ColorUnmixing
- 基于颜色解混的绿幕抠像（前身表述）：
  https://doi.org/10.1145/2980179.2980235

---

## 许可

MIT。见 `LICENSE`。`color-unmixing/` 下的参考实现保留其上游仓库原有的 MIT 许可。

---

## 环境要求

- CMake 3.25 或更高版本
- Visual Studio 2022 及 C++ 工具集
- CUDA Toolkit 12.6（已测试）
- Eigen 3（通过 vcpkg）
- NLopt（仅用于参考目标 `color-unmixing`）
- 带 `x64-windows-static` triplet 的 vcpkg

---

## 技术体系构成

按源码文件归类：

- 算法体系（S10）
- 渲染与图形体系（S09）

---

## 代码量统计

- 代码行（非空、非注释）：6,163 行
- 物理行：7,117 行
- 代码文件：42 个
- 语言构成：C/C++ 5,356 行（86.9%）；Shell/Bat/PS 807 行（13.1%）
- 统计口径：代码行为非空且非注释行，不统计二进制、窗体与工程描述文件。

---

## AI 重生成成本假设估算

> 说明：本仓库代码不一定是全部由 AI 生成，很多可能由人工编写；以下仅为“如果本项目全部代码由 AI 从零重新生成”的假设性估算，不代表实际发生费用。价格按 2026 年 12 月 API 标价（1 美元 ≈ 7.1 元人民币）；假设白天工作（不使用 DeepSeek 夜间空闲折扣），按统计学估算，平均每个项目会失败 3 次以上；这里按 3 次失败保守计算（1 次成功 + 3 次失败重试，共 4 次尝试），每轮尝试按源码 token 的输入 5 倍、输出 2 倍计算，不含缓存与 Batch 折扣。
>
> 所有项目都不是凭空造出来的，而是在反反复复的失败、跌倒与重试中不断尝试做出来的，这也是 AI 智能体开发项目的常态。在智能体与 AI 时代普及之前，作者经常推翻自己的设计与架构；每一次推翻都是一次进步，每一次推翻也都是从头再来。大家可以从 ZServer4D，以及从 ZNet 到 ZNetV2 等项目的演进中看到这种蛛丝马迹。

- 源码规模：约 80,511 tokens（按 3.34 字符/token 抽样换算）
- 假设 token 消耗：输入约 1,610,220 tokens、输出约 644,088 tokens
- DeepSeek（deepseek-v4-pro 白天价）：约 ¥31.88（$4.49）
- Claude（Claude Sonnet 5.5/5.6）：约 ¥68.60（$9.66）
- GPT（GPT-6.2 Sol）：约 ¥68.60（$9.66）

---

## 授权与法律风险自评清单

> 本清单为工程自评，不构成法律意见，也不构成权利无瑕疵担保；使用或分发前请阅读根 `LICENSE`、`THIRD_PARTY_NOTICES.md` 与 `LICENSES/`。

- **根许可**：MIT（见根目录 `LICENSE`）；第三方组件（如有）保留其原许可。
- **源码再分发**：保留根 `LICENSE`、版权声明、源文件头归属与第三方许可提示；修改第三方文件须保留原声明并注明修改。
- **二进制与模型分发**：随包附带本仓库的许可与第三方声明；若 Release 附件包含第三方库/模型，按上游要求附带其许可全文与归属。
- **商业/闭源分发**：可保留版权与许可声明后使用原创部分；如包含 GPL/LGPL/专有第三方文件，须先逐项核对其义务并替换或取得授权。
- **专利与标准**：如涉及编解码、算法、模型或行业标准，仓库许可不授予专利许可，商业分发前自行做 FTO/专利评估。
- **无担保**：软件按“现状”提供，不附带适销性、特定用途适用性或不侵权担保，使用风险自担。
- **结论**：如不能接受上述任一残余风险，请先替换相关组件、取得授权或停止使用/分发。

## 关于作者

**老张（QQ: 600585）** — 独立开发者（PassByYou888），长期维护 Z 系开源项目。项目与反馈：<https://github.com/PassByYou888>。
