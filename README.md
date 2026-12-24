# CudaColorUnmixing

> **Z 系开源项目导航**：本项目属于 Z 系开源生态。项目入口 [zpascal.net/capabilities.html?cat=vision](https://zpascal.net/capabilities.html?cat=vision) · 能力与下载总览 [zpascal.net](https://zpascal.net/) · 桌面工作台 [Z-Studio](https://zpascal.net/zstudio.html) · 开源主页 [GitHub @PassByYou888](https://github.com/PassByYou888) · 问题反馈 [Issues](https://github.com/PassByYou888/CudaColorUnmixing/issues)


> **Development philosophy: human-centered, AI-assisted.** All of Lao Zhang's projects follow this principle: without AI, people can still competently take over and continue the existing development. For example, you can take a repository's code and carry on development completely independently of AI, relying on the source code, documentation and standard engineering workflows; AI is a force that accelerates development, not a barrier to taking over a project.

A CUDA port of the soft color segmentation method presented in:

> Yağiz Aksoy, Tunç Ozan Aydin, Aljoša Smolić, and Marc Pollefeys.
> Unmixing-Based Soft Color Segmentation for Image Manipulation.
> ACM Trans. Graph. 36, 2, Article 19 (March 2017).
> DOI: https://doi.org/10.1145/3002176

The original CPU implementation this port is based on is
[ColorUnmixing](https://github.com/yaksoy/ColorUnmixing) by Yağiz Aksoy.
This project re-implements the same pipeline with a CUDA backend and a
backend-agnostic interface, so the CPU and CUDA paths can be compared
on the same inputs.

---

## What it does

Given a 32-bit BGRA BMP, the pipeline decomposes the image into a set of
soft color segments ("layers") with per-pixel alpha channels. Each layer
contains:

- `layer_XX_color.bmp`   - flat color layer (RGB)
- `layer_XX_alpha.bmp`   - per-pixel alpha
- `layer_XX_overlay.bmp` - Photoshop-style overlay layer
- `refined_XX_*.bmp`     - same as above after matte refinement

Overlaying all layers reproduces the original image (alpha-add
compositing, see the paper for details).

---

## Architecture

```
src/common/    CPU backend, host operations, I/O, solver, pipeline
src/cuda/      CUDA backend, device kernels, warp-level batch solver
tests/         cpu_smoke, cuda_smoke, bmp_smoke, l2_verify, l3_verify, l4_verify
color-unmixing/ Reference CPU implementation from the original authors
```

The `IBackend` interface in `src/common/backend.hpp` dispatches every
stage (luminance, gradient, guided filter, normal distribution,
per-pixel solve) to either the CPU or CUDA implementation. The pipeline
in `src/common/pipeline.cpp` is backend-agnostic.

The batch solver (`src/cuda/batch_solver.cu`) assigns one warp per pixel
and runs L-BFGS + ALM entirely on the GPU. L-BFGS history, gradient
buffers and the augmented Lagrangian state live in shared memory.

---

## Build

```powershell
.\build.ps1
```

The preset `cuda` builds `unmixing_common`, `unmixing_cuda`, all
smoke tests and the verification binaries. Presets `cpu`, `cuda`,
`vulkan`, `all` are defined in `CMakePresets.json`.

CUDA architectures are currently `52;61` in `CMakeLists.txt`. Adjust
`CMAKE_CUDA_ARCHITECTURES` if you target different GPUs.

---

## Usage

Synthetic gradient image (no input file required):

```powershell
.\build\cuda\Release\cuda_smoke.exe 64 64 out_cuda
.\build\cuda\Release\cpu_smoke.exe  64 64 out
```

Real image with backend selection:

```powershell
.\build\cuda\Release\bmp_smoke.exe leaves.bmp out_cuda cuda
.\build\cuda\Release\bmp_smoke.exe leaves.bmp out_cpu  cpu
```

The original reference implementation is available as:

```powershell
.\build\cuda\color-unmixing\Release\color-unmixing.exe leaves.bmp out_ref
```

---

## Verification

Three verification levels are provided:

- Binary — What it checks
- `l2_verify` — Per-pixel CPU solver vs an independent CPU reference
- `l3_verify` — Per-pixel CPU solver vs CUDA batch solver, 1000 random pixels
- `l4_verify` — Full pipeline CPU vs CUDA on a real image

See `docs/VALIDATION.md` for the current results and the reason the
pixel-level checks do not pass with a strict tolerance.

---

## Known limitations

The CPU and CUDA backends produce structurally identical decompositions
(same number of layers, same seed sequence), but differ at the pixel
level for approximately 1-5% of pixels. Root cause: the L-BFGS + ALM
optimization is non-convex, and the floating-point reduction order
differs between Eigen (sequential) and the warp-level CUDA reduction
(butterfly). Once the iterates diverge by ~1e-16, the outer ALM loop
amplifies the difference and some pixels converge to a different local
minimum.

This is not a bug in the CUDA port. The independent CPU reference in
`l2_verify` reproduces the same multi-solution behavior on the CPU side
alone. See `docs/VALIDATION.md` for data.

If bit-exact CPU/CUDA output is required, replace the warp reduction in
`batch_solver.cu` with a sequential reduction and rerun the tests. This
costs roughly 10-30x performance and does not guarantee identical
results because the outer ALM loop can still diverge.

---

## References

- Original paper: https://doi.org/10.1145/3002176
- Original CPU implementation: https://github.com/yaksoy/ColorUnmixing
- Green-screen keying via color unmixing (predecessor formulation):
  https://doi.org/10.1145/2980179.2980235

---

## License

MIT. See `LICENSE`. The reference implementation under
`color-unmixing/` retains its original MIT license from the upstream
repository.

---

## Requirements

- CMake 3.25 or newer
- Visual Studio 2022 with the C++ toolset
- CUDA Toolkit 12.6 (tested)
- Eigen 3 (via vcpkg)
- NLopt (only for the reference `color-unmixing` target)
- vcpkg with `x64-windows-static` triplet

---

## Technology Systems

Classified by source files:

- Algorithms (S10)
- Rendering & Graphics (S09)

---

## Code Statistics

- Code lines (non-empty, non-comment): 6,163
- Physical lines: 7,117
- Code files: 42
- Language breakdown: C/C++ 5,356 (86.9%); Shell/Bat/PS 807 (13.1%)
- Counting rules: code lines are non-empty, non-comment lines; binaries and form/project descriptor files are excluded.

---

## Hypothetical AI Regeneration Cost Estimate

> Note: This repository was not necessarily written entirely by AI; much of the code may be human-written. The figures below are only a hypothetical budget for regenerating the entire codebase with AI from scratch, not actual expenses. Based on December 2026 API list prices (1 USD ≈ 7.1 CNY), assuming daytime work (no DeepSeek off-peak discount) and, based on statistical estimates, an average of 3 or more failed attempts per project; here we conservatively assume 3 failures (1 success + 3 failed retries = 4 attempts in total), with 5x source tokens for input and 2x for output per attempt, excluding caching and Batch discounts.
>
> No project is conjured out of thin air: every project is built through repeated failures, setbacks, and retries, which is the normal way an AI agent develops software. Before agents and the AI era became mainstream, the author also frequently overturned his own designs and architectures; each overturn was a step forward, and each overturn meant starting over from scratch. Traces of this evolution can be seen in projects such as ZServer4D and in the path from ZNet to ZNetV2.

- Source size: about 80,511 tokens (estimated at 3.34 characters/token)
- Estimated token consumption: about 1,610,220 input tokens, about 644,088 output tokens
- DeepSeek (deepseek-v4-pro daytime): about ¥31.88 ($4.49)
- Claude (Claude Sonnet 5.5/5.6): about ¥68.60 ($9.66)
- GPT (GPT-6.2 Sol): about ¥68.60 ($9.66)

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

## About the author

**Lao Zhang (QQ: 600585)** — independent developer (PassByYou888), maintaining the Z-family open-source projects. Projects and feedback: <https://github.com/PassByYou888>.
