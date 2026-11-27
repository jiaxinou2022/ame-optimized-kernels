# AME Optimized Kernels

基于 RISC-V AME Ztt v0.6 草案的 MoE 算子实现，在 AME_gem5 的 RiscvMinorCPU 上运行。
使用 Buddy AME Dialect 编写 MLIR，由 Buddy/LLVM 编译为 RV64 bare-metal ELF。

当前包含 `get_fused_mapping`、`expand_to_fused` 和 `expand_to_fused_with_sf`。
优化覆盖 AME 前缀和、按原始位模式批量搬运、padding 选择性清零、行主序 SF 的
top-k 输入复用，以及消除本配置取指对齐回退的构建布局守卫。

本仓库整理后已重新通过 **78 项差分测试，0 skipped**；基线与候选的可加载段与原工作区一致。
原工作区最终性能记录如下。9 个固定 benchmark 均进行 A/B/A/B
并比较完整输出字节：行主序 SF 的组合 ROI 加速 **1.102×**，列主序 **1.016×**，
非 SF case 在 ±0.5% 内。周期只代表单核 1 GHz、无 L1、4×4 tile、
Matrix 延迟/发射间隔 16 周期的 gem5 配置。
详细数据见 [性能结果](docs/RESULTS.md) 和 [验证证据](evidence/README.md)。

## 目录

| 路径 | 内容 |
| --- | --- |
| `kernels/moe/` | 当前 MLIR、driver、链接脚本、Python 接口和 benchmark |
| `kernels/moe/baseline/` | SF 优化前的 MLIR 与配套 driver |
| `scripts/` | 环境、工具链安装、独立构建、测试和 A/B 测量 |
| `tests/` | 78 项差分测试与报告生成器 |
| `reference/` | TileLang CPU 参考实现及独立校验辅助函数 |
| `docs/` | 版本、结果、源码来源和历史迭代记录 |
| `evidence/` | 历史测量及整理后重新验证的文本证据 |

## 构建与测试

先按照 [依赖说明](docs/DEPENDENCIES.md) 准备固定版本的 AME_gem5、Buddy/LLVM，
以及用于差分测试的 TileLang CPU reference 环境。默认依赖位于仓库 `deps/`。
已有 RISC-V-AI 工作区时，可通过 `AME_DEPS_ROOT` 直接复用其中的工具链与模拟器。

```bash
# 可选：指向已有依赖根目录；默认使用仓库内 deps/
export AME_DEPS_ROOT=/path/to/RISC-V-AI
source scripts/env.sh

bash scripts/build.sh baseline
bash scripts/build.sh candidate

export AME_REFERENCE_PYTHON=/path/to/tilelang-reference/bin/python
export TILELANG_RISCV_LLVM_ROOT=/path/to/reference-llvm
bash scripts/test.sh

# 9 个固定 case，A/B/A/B；输出目录必须尚不存在
bash scripts/bench.sh reproduce
# 只测 SF
bash scripts/bench.sh sf-only --cases sf_row sf_column
```

构建产物分别位于 `build/baseline/` 和 `build/candidate/`，测试报告位于 `build/tests/`，
测量结果位于 `build/benchmarks/<label>/`。产物、依赖、缓存和本地配置均不纳入 Git。
基线与候选的 SF 内部 ABI 不同，构建脚本分别使用配套 driver，不能混合。

## Python 接口

构建候选并执行 `source scripts/env.sh` 后：

```python
import torch
from moe_ame import get_fused_mapping, expand_to_fused

routes = torch.tensor([[2, 0], [-1, 1], [0, 2], [1, 2]], dtype=torch.int64)
mapping = get_fused_mapping(routes, 3, 0, 4)
x = torch.arange(4 * 65, dtype=torch.float32).reshape(4, 65)
expanded = expand_to_fused(x, mapping[3], mapping[0])
assert expanded.shape == (12, 65)
```

每次非空调用启动 gem5；Python 层负责参数检查和二进制传输，计算在 guest 内执行。
支持 FP32、FP16、BF16 和两种 FP8 的原始字节搬运，SF 支持 FP32 与 packed UE8M0。
索引使用 int32，expert 数 1–1024，firmware scratch arena 为 32 MiB。

## 验证范围

mapping 对照原 TileKernels 的单逻辑 block TIR；expand/SF 对照本仓库重写的 TileLang
CPU 内核，并检查原始位模式、padding、所有映射输出和 SF stride。SF 测试覆盖
row/column 布局、k=1/8/9 和全无效路由。
尚未进行原 GPU、多 SM、真实芯片或其他缓存/内存系统的差分验证。
未修改 LLVM/Buddy 或模拟器时序模型。

源码由本地 AME 工作区整理，原始提交及文件摘要见
[source-manifest.json](docs/source-manifest.json)。依赖按各自上游许可证使用。
