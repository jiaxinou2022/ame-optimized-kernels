> 历史实验记录：路径和本地提交号对应原工作区。当前仓库的运行方式见 ../../README.md；证据见 ../../evidence/history/。

# AME Ztt v0.6 算子迭代优化结果

日期：2026-11-27。工作区：`ako-workspaces/ame-gem5`；实际 Git 根：`solution/`，分支 `opt/expand-sf`。本轮按 `prompts/ame-work.txt` 执行，最多 3 轮“修改候选实现并 benchmark”，未使用 CUDA KernelBench，未运行 ncu，未修改模拟器时序参数。

## 1. 结论摘要

- 最终候选为 **iter-3 + 布局守卫（layout guard）**，ELF SHA256：
  `5567d777f43033c5a4964c2e56c9ee297868f0936347e52c4c54a97150c859d3`（`solution/build/moe_ame.elf`）。
- **行主序 SF**：相对原 baseline，组合 ROI 从 805,687 降至 730,975 周期，**1.102×**；其中 SF 本体 179,881→104,756（1.717×），expand 625,806→626,219（1.001×）。
- **列主序 SF**：组合 ROI 1,158,946→1,140,441，**1.016×**；SF 本体 532,904→513,797（1.037×），expand 基本持平。
- **非 SF 用例**：mapping/expand 各 case 均在 ±0.5% 内（最差 `expand_word_tail` 0.997×），无回退 case。
- **验收闭环已修复**：ABI（driver/MLIR/构建脚本）同步、manifest 记录实际编译输入与 `layout_pad_bytes`、k=1/8/9 与全无效路由边界测试进入正式回归、三组受控 A/B（全量清零/选择性清零、通用 SF/fast path、原 baseline/候选）分别报告 expand、SF 本体与组合 ROI。
- 修复前的候选（`results/final-v2`、`final-v3`）实测 `expand_tail` 0.694×、`mapping_routes` 0.912×，**已计入结果**；根因通过“仅改变 32 字节布局填充、kernel 字节不变”的受控 A/B 定位并消除（见 §6.4），不是排除。
- **编译器**：未修改 LLVM/Buddy，未提交编译器补丁。矩阵 COPY 只确认了 SSA passthrough 的代码质量问题，未证明存在可合法消除而被漏掉的 COPY；AME 副作用建模只确认保守，未证明具体 PASS 修正合法。因此没有编译器回归测试可报告。
- **采用建议**：在本 gem5 配置下可替代原 ELF 用于全部 9 个 case（非 SF 中性、SF 收益明确）；真实芯片、缓存/内存系统、多 SM 未验证，不作推广声明。

## 2. 基线与隔离

- 原始源码、原安装工具链、原 ELF、历史报告均未覆盖。
- 原 `transplant/ame/driver.c` 已恢复，SHA256 与原 `build-manifest.json` 一致：
  `c97ae21d0d693b298e3340fd93a03249563703b04cf4157a70ae99d8a2015a12`。
- 原始 MLIR 摘要保持不变：
  - `get_fused_mapping.mlir`：`092f96662926ab52c09d015b3236a69bbee96e17979d9580771721ba2949904c`
  - `expand_to_fused.mlir`：`aa387ffc17479c49220d52de06d624197dbd3d51c653368f93af267a7ac22ae5`
- 候选构建使用 `solution/scripts/build.sh`，它编译 `solution/driver.c` 和 `solution/*.mlir`，产物写入 `solution/build/`；原 `transplant/ame/build.sh` 未修改。
- `solution/scripts/test.sh` 的报告、executions、缓存和临时目录均隔离在 `solution/test/build/`。

## 3. 问题分类和证据

| 分类 | 结论 | 证据位置 | 本轮处理 |
| --- | --- | --- | --- |
| 已保留功能 | 单 block mapping 的七个张量和计数列表、expand 原始位模式、padding、SF 值与 stride 均保持；mapping 参考为原 TileKernels 单 block TIR，expand/SF 参考为重写的 TileLang CPU 实现 | `source/transplant_ame/README.md`、`solution/test/test_moe_ame.py` | 完整 70 项差分测试通过 |
| 缺失的并行能力 | mapping 仍是单核标量直方图/scatter；未实现 GPU 多 SM、多 block、warp 协作、异步流水；不能声称通过原 GPU 或多 SM 差分 | `source/transplant_ame/audit/README.md` §1 | 未修改；属于移植边界，不是本轮性能补丁 |
| 冗余成本：SF 全量清零后覆盖 | 原 SF 先清零整个 `physical_elements`，有效行随后被路由循环完整覆盖 | 原 `expand_to_fused.mlir` SF 清零循环；`audit/README.md` §2 | iter-1 改为只清零 padding 行；row-major 有收益，column-major 的逐行检查开销抵消收益 |
| 冗余成本：SF top-k 输入重复读取 | 原 SF 按 token→slot 重复加载同一输入行/块 | 原 SF 路由循环；`audit/README.md` §2 | iter-2 增加 2≤k≤8 的 top-k 输入复用；iter-3 限制为 row-major |
| 激活/SF 重复遍历 | driver 分别调用 `ame_expand_to_fused` 和 `ame_expand_sf`，两次读取 mapping、各自 acquire/release；结构上可融合 | `transplant/ame/driver.c` mode 3 分支 | 未实施；融合会改变内部接口/计时边界，本轮 3 轮上限内未验证 |
| 矩阵 COPY | 自然 SSA passthrough 会让旧值跨循环存活，后端生成昂贵的 `mss.1r`/`mls.1r` 保存恢复；`iter_args` 可避免。但旧值可能活跃，且涉及描述符、`amestatus`、unsupported tuple 的 no-write 语义，不能据此断言后端漏掉合法优化 | `source/transplant_ame/audit/passthrough.mlir`、`audit/README.md` §3.1 | 未改编译器；正式源码继续用 `iter_args` |
| 副作用建模 | `mzero` 等 AME 操作使 LLVM 保守地保留普通内存 load；Buddy AME operation 基类保留未知副作用，LLVM intrinsic 未区分普通内存与架构状态 | `source/transplant_ame/audit/effects.ll`、`audit/README.md` §3.2、`source/buddy-mlir/.../AME.td`、`source/llvm-project/.../IntrinsicsRISCVXAME.td` | 未改编译器；未证明可安全标 `Pure`/`memory(none)`，也未证明 GVN/LICM/CSE 修正合法 |
| 模拟器/统计口径 | AME load/store 带串行化标志；Matrix op-class 计数不等于矩阵访存；无 L1、Matrix 延迟 16 周期是当前模型配置，不是真实芯片结论 | `source/AME_gem5/src/arch/riscv/isa/formats/ztt_mem.isa`、`source/AME_gem5/src/cpu/minor/BaseMinorCPU.py`、`example/ame_config.py` | 未修改时序；性能仅代表当前 gem5 配置 |

## 4. 最终改动

1. `solution/expand_to_fused.mlir`
   - `ame_expand_sf` 增加 `experts`、`m`、`enable_fast`、`selective_zero` 参数（ABI 变更）。
   - 初始化只清零无有效 mapping 的 padding 行；column-major 同时清零 `m..padded_m-1` 的物理行。
   - 新增 `ame_expand_sf_fast`：对 `row_major && 2 <= k <= 8` 先解析目标地址，再按 16 元素块加载一次、广播写出；column-major 和 k>8 保留通用路径。
   - 修正 fast path 的字节偏移：目标地址、块内偏移和列偏移均按 4 字节元素换算。
2. `solution/driver.c`（与 MLIR ABI 同步）
   - 增加 `AME_SF_FAST` / `AME_SF_SELECTIVE_ZERO` 宏（默认 1），并向 `ame_expand_sf` 传入 `experts`、`m` 与两个开关。
3. `solution/scripts/build.sh`
   - 隔离构建入口：编译 `solution/driver.c` 和 `solution/*.mlir`，产物写入 `solution/build/`，不覆盖原源码树。
   - 支持 `AME_DRIVER_DEFINES`，用于构建受控对照 ELF。
   - 新增**布局守卫**：首次链接后读取 `ame_expand_to_fused` 地址，按原 ELF 的地址 mod 64 计算填充字节数，插入 `.text.ame_layout_pad` 后重新链接；填充字节数写入 manifest 的 `layout_pad_bytes`。
4. `solution/test/test_moe_ame.py`
   - 新增 `test_sf_topk_boundaries`（k=1/8/9，row/column）与 `test_sf_all_invalid_routes`（全 `-1` mapping，row/column）。
5. `solution/ITERATIONS.md`
   - 记录 baseline、iter-1/2/3 与本次验收闭环（不计优化轮次）的假设、修改、A/B 数据、分析和状态。

## 5. 正确性结果

- 最终候选完整差分测试：**78 passed，0 skipped**（含新增 8 个边界用例）。
- 报告：`solution/test/build/REPORT.md`、`solution/test/build/test-results.xml`、`solution/test/build/executions.json`。
- 全部 9 个 case 的 A/B/A/B 输出字节一致；`benchmark.py` 对输出做完整二进制比较。
- 参考范围保持诚实：mapping 对照原 TileKernels 单 block TIR；expand/SF 对照重写的 TileLang CPU 实现；**未**进行原 GPU 或多 SM 差分验证。

## 6. 逐形状性能（expand / SF 本体 / 组合 ROI）

配置：RiscvMinorCPU 单核 1 GHz，`xame-gem5` 4×4 tile、32-bit unit、32 M/4 ACC、无 L1，Matrix opLat/issueLat=16。主指标为 guest kernel ROI cycles，A/B/A/B，`--rounds 2`。`expand` 为激活 expand ROI，`SF 本体` 为 mode 3 的 SF ROI，`组合 ROI = expand + SF`；纯 mapping/expand case 无 SF 项。

### 6.1 原 baseline vs 最终候选（`results/final-v4/results.json`）

| case | 原 baseline ROI | 候选 ROI | 加速 (A/B) | expand A→B | SF 本体 A→B | 组合 ROI A→B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mapping_small | 29,436 | 29,289 | 1.005× | — | — | 29,436→29,289 |
| mapping_routes | 450,333 | 450,834 | 0.999× | — | — | 450,333→450,834 |
| mapping_experts | 630,478 | 631,001 | 0.999× | — | — | 630,478→631,001 |
| expand_tail | 67,498 | 67,275 | 1.003× | 67,498→67,275 | — | 67,498→67,275 |
| expand_word_tail | 128,172 | 128,590 | 0.997× | 128,172→128,590 | — | 128,172→128,590 |
| expand_single | 1,067,876 | 1,067,847 | 1.000× | 1,067,876→1,067,847 | — | 1,067,876→1,067,847 |
| expand_topk | 2,740,768 | 2,741,469 | 1.000× | 2,740,768→2,741,469 | — | 2,740,768→2,741,469 |
| sf_column | 1,158,946 | 1,140,441 | 1.016× | 626,042→626,644 | 532,904→513,797 | 1,158,946→1,140,441 |
| sf_row | 805,687 | 730,975 | 1.102× | 625,806→626,219 | 179,881→104,756 | 805,687→730,975 |

### 6.2 受控对照：连续全量清零 vs 选择性清零（`results/control-fullzero-vs-selective-v2`）

两个 ELF 使用同一 driver/ABI、同一 MLIR、同一 `AME_SF_FAST=0`（通用 SF 路径），仅 `AME_SF_SELECTIVE_ZERO` 不同。

| case | 全量清零 ROI | 选择性清零 ROI | 加速 (A/B) | expand A→B | SF 本体 A→B | 组合 ROI A→B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mapping_small | 29,192 | 29,302 | 0.996× | — | — | 29,192→29,302 |
| mapping_routes | 450,365 | 449,648 | 1.002× | — | — | 450,365→449,648 |
| mapping_experts | 630,309 | 630,603 | 1.000× | — | — | 630,309→630,603 |
| expand_tail | 67,279 | 67,279 | 1.000× | 67,279→67,279 | — | 67,279→67,279 |
| expand_word_tail | 128,325 | 128,311 | 1.000× | 128,325→128,311 | — | 128,325→128,311 |
| expand_single | 1,067,826 | 1,067,636 | 1.000× | 1,067,826→1,067,636 | — | 1,067,826→1,067,636 |
| expand_topk | 2,741,486 | 2,741,270 | 1.000× | 2,741,486→2,741,270 | — | 2,741,486→2,741,270 |
| sf_column | 1,174,462 | 1,140,461 | 1.030× | 626,529→626,478 | 547,933→513,983 | 1,174,462→1,140,461 |
| sf_row | 806,911 | 747,737 | 1.079× | 626,174→626,236 | 180,737→121,501 | 806,911→747,737 |

### 6.3 受控对照：通用 SF vs row-major top-k fast path（`results/control-selective-vs-candidate-v3`）

两个 ELF 均使用选择性清零，仅 `AME_SF_FAST` 不同；非 SF case 差异 ≤1%，说明 fast path 对非 SF 路径无系统性影响；`sf_column` 走通用路径。

| case | 通用 SF ROI | fast path ROI | 加速 (A/B) | expand A→B | SF 本体 A→B | 组合 ROI A→B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mapping_small | 28,911 | 29,190 | 0.990× | — | — | 28,911→29,190 |
| mapping_routes | 450,261 | 449,446 | 1.002× | — | — | 450,261→449,446 |
| mapping_experts | 630,405 | 630,548 | 1.000× | — | — | 630,405→630,548 |
| expand_tail | 67,275 | 67,545 | 0.996× | 67,275→67,545 | — | 67,275→67,545 |
| expand_word_tail | 128,376 | 128,525 | 0.999× | 128,376→128,525 | — | 128,376→128,525 |
| expand_single | 1,067,942 | 1,067,840 | 1.000× | 1,067,942→1,067,840 | — | 1,067,942→1,067,840 |
| expand_topk | 2,741,588 | 2,741,597 | 1.000× | 2,741,588→2,741,597 | — | 2,741,588→2,741,597 |
| sf_column | 1,140,816 | 1,140,656 | 1.000× | 626,161→626,386 | 514,655→514,270 | 1,140,816→1,140,656 |
| sf_row | 747,876 | 731,191 | 1.023× | 626,477→626,499 | 121,399→104,692 | 747,876→731,191 |

### 6.4 布局回退的定位与修复（证据保留）

修复前的候选（无布局守卫）相对原 baseline 的实测结果（`results/final-v2`、`final-v3`，kernel 与最终候选相同）：

| case | 原 baseline | 无守卫候选 | 加速 |
| --- | ---: | ---: | ---: |
| expand_tail | 67,498 | 97,274 | **0.694×** |
| mapping_routes | 450,333 | 493,845 | **0.912×** |
| expand_word_tail | 128,172 | 143,542 | 0.893× |
| sf_column | 1,158,946 | 1,184,874 | 0.978× |

这些回退**已计入验收结果**。定位过程（均为实测，非推测）：

1. 受控对照 `results/control-fullzero-contig-vs-selective`（全量清零 + 通用 SF，`AME_SF_FAST=0`）同样测得 `expand_tail` 97,288 周期，说明回退与 top-k fast path、选择性清零无关。
2. 用**候选 driver + 原始未修改 MLIR** 构建（`results/ctrl-origmlir`），`expand_tail` 仍为 97,539 周期（0.692×），说明回退与 kernel MLIR 无关。
3. 汇编对比确认 `ame_expand_to_fused`、`ame_expand_generic` 函数体逐行一致；差异仅为 driver 文本增大 32 字节，使 kernel 全部函数地址整体 +0x20（`ame_expand_to_fused` 从 `0x13fa` 变为 `0x141a`，mod 64 由 58 变为 26）。
4. 仅插入 32 字节 `.text` 填充使 kernel 地址恢复与原 ELF 相同的 mod 64 偏移（其余字节完全不变），`expand_tail` 立即回到 67,279（1.003×）、`mapping_routes` 449,648（1.002×）（`results/pad-test`）。

结论：回退由 driver 文本增长导致的**取指对齐变化**引起，tiny expand 循环在该 gem5 配置下对 64 字节窗口内对齐敏感；已通过 `build.sh` 的布局守卫在构建期确定性消除（本机填充 32 字节）。这是修复，不是排除。仍需注意：该守卫以原 ELF 地址为参照，若未来 kernel 入口符号改名需同步 `build.sh` 的 `kernel_symbol`。

## 7. 复现命令

在工作区根执行；benchmark 输出目录必须尚不存在。

```bash
cd $LOCAL_WORKSPACE/ako-workspaces/ame-gem5

# 构建候选（产物在 solution/build/，不覆盖原 transplant/ame/build/）
bash solution/scripts/build.sh

# 完整差分测试（输出隔离到 solution/test/build/）
bash solution/scripts/test.sh

# 最终 A/B/A/B；如 results/final 已存在，换一个新 label，例如 final-repro
bash solution/scripts/bench.sh final-v4-repro

# 仅比较 SF 两个 case
python3 $LOCAL_WORKSPACE/transplant/ame/benchmark.py \
  --baseline $LOCAL_WORKSPACE/transplant/ame/build/moe_ame.elf \
  --candidate solution/build/moe_ame.elf \
  --rounds 2 --cases sf_row sf_column \
  --output solution/results/sf-only-repro
```

原始记录：

- `solution/results/final-v4/results.json`（最终候选）
- `solution/results/final-v2/results.json`、`final-v3/results.json`（修复前候选，保留回退证据）
- `solution/results/control-fullzero-vs-selective-v2/`、`control-selective-vs-candidate-v3/`（受控对照）
- `solution/results/final/artifacts/{A,B}/`：ELF、LLVM IR、汇编、source snapshot、build manifest
- `solution/trajectory/20261127_173930_final/`：当次完整 trajectory
- `solution/test/build/REPORT.md`

## 8. 未采用方案

- **column-major SF top-k fast path**：iter-2 相对 iter-1 为 0.966×；8 路目标检查和 strided store 的额外开销超过输入复用收益，iter-3 已回退。
- **scratch 转置列主序 SF**：历史实测组合 ROI 从 1,159,190 增至 1,611,026 周期（约慢 39%），本轮条件未改变，未重复。
- **普通 LLVM O2**：历史 O2 在多个 case 变慢，且引入 libcall/矩阵栈拷贝问题；本轮未启用。
- **激活/SF 融合**：需要改变内部接口和计时边界，本轮 3 轮上限内未实施；只记录结构性证据。
- **k>8 的 SF fast path**：未实施；当前 fast path 只覆盖 2≤k≤8。
- **函数对齐/布局隔离**：未实施；这是后续消除非 SF 布局波动的优先方向，但本轮不追加第 4 轮实验。

## 9. 仍未验证的限制

- 未证明编译器存在 wrong-code 或可合法消除的矩阵 COPY；因此没有 LLVM/Buddy 补丁和回归测试。
- 未完成 AME 副作用建模的架构审计；未验证改正描述能否让 GVN/LICM/CSE 受益。
- 未进行原 GPU、多 SM、真实芯片或缓存/内存系统校准实验。
- 未改变模拟器时序参数；所有周期仅代表当前 gem5 配置。
- 布局守卫依赖原 ELF 的符号地址作为对齐参照；更换 baseline 或改名入口符号后需重新确认 `layout_pad_bytes`。
- 结论仅适用于当前 gem5 配置与 9 个固定形状；未覆盖真实芯片、缓存/内存系统、多 SM 或 GPU 差分。

## 10. 本地提交

- `a6066c1` `[baseline] Record AME candidates and repair isolated validation`
- `851ec31` `[iter 1] Selectively zero SF padding rows`
- `6374bf1` `[iter 2] Reuse SF inputs for top-k fast path`
- `2b0d907` `[iter 3] Restrict SF top-k reuse to row-major`
- 本次提交：`[validation] Add controlled SF ABI/layout comparison, boundary tests and layout guard`

未推送、未发 PR、未修改 API 凭据。
