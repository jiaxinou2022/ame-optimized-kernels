# 依赖与版本

依赖源码和二进制放在 `deps/` 或通过环境变量指定，不随本仓库上传。

| 依赖 | 固定版本 / commit | 来源 |
| --- | --- | --- |
| AME_gem5 | `6677b2c8f6e76363050427009d47c5481f9e53bf` | https://github.com/OpenXiangShan/AME_gem5 |
| Buddy 发布包 | `release/v0.1.7`，commit `a848378f3fa565e8aeae1f8d9407aa712800f7e3` | https://github.com/buddy-compiler/buddy-mlir |
| LLVM 发布包 | `24.0.0git`，commit `163d6a753b583aa6b216cd54da198e2769d249c6` | 同一 Buddy release |
| TileLang RISC-V CPU reference | `57c548cc8d6b3f581d6687427c44183faaded981` | https://github.com/RuyiAI-Stack/tilelang-riscv |
| TileKernels reference | `36d9e45d38e204ebb87e6f6e833821eee0482fe5` | https://github.com/deepseek-ai/TileKernels |
| AME 规范 | Ztt v0.6 草案，`8d27acdcee7a189aad4e2907412e0c40a9d4b9e2` | https://github.com/riscv/riscv-attached-matrix-extension |

`scripts/install_toolchain.sh` 安装固定的 x86_64 Linux Buddy/LLVM 发布包并校验 SHA256。
AME_gem5 需自行按上游说明构建 `build/RISCV/gem5.opt`，建议并发不超过 2。
参考测试还需使用上述 TileLang fork 的 CPU host adapter、匹配的独立 LLVM/MLIR
工具链、PyTorch 和 pytest；仅安装 PyPI TileLang 不能替代这一参考环境。

```bash
mkdir -p deps
git clone https://github.com/OpenXiangShan/AME_gem5.git deps/AME_gem5
git -C deps/AME_gem5 checkout 6677b2c8f6e76363050427009d47c5481f9e53bf
bash scripts/install_toolchain.sh
```

| 环境变量 | 用途 / 默认值 |
| --- | --- |
| `AME_DEPS_ROOT` | 依赖根目录，默认仓库 `deps/`；也可指向已有 RISC-V-AI 工作区 |
| `AME_GEM5_ROOT` | 模拟器源码目录，默认 `$AME_DEPS_ROOT/AME_gem5` |
| `AME_GEM5` / `AME_GEM5_CONFIG` | 覆盖模拟器可执行文件 / 配置 |
| `BUDDY_AME_ROOT` / `LLVM_AME_ROOT` | 覆盖 AME 编译器目录 |
| `AME_REFERENCE_PYTHON` | 参考测试的 Python，默认 `python3` |
| `TILELANG_RISCV_ROOT` | TileLang 源码路径，默认 `$AME_DEPS_ROOT/tilelang-riscv` |
| `TILELANG_RISCV_LLVM_ROOT` | CPU reference 独立工具链，测试时必须指定 |
| `AME_BUILD_DIR` | 覆盖当前构建的输出目录 |
| `AME_DRIVER_DEFINES` | 受控实验，例如 `-DAME_SF_FAST=0` |
| `AME_LAYOUT_REFERENCE_OFFSET` | `ame_expand_to_fused` 的参考地址 mod 64，默认 `58`（原地址 `0x13fa`） |

更改工具链、链接顺序或模拟器配置后，应重新检查对齐和 A/B 性能。
源码来源与原始摘要记录在 [source-manifest.json](source-manifest.json)；
基础设施脚本为适应独立仓库作了路径调整，MLIR 与 driver 保留原始字节。
