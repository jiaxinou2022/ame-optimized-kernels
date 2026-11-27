> 历史实验记录：路径和本地提交号对应原工作区。当前仓库的运行方式见 ../../README.md；证据见 ../../evidence/history/。

# Iteration Log

<!-- 注释块：Per-iteration template（Hypothesis / Changes / Bench{Compiled,Correct,Runtime,Speedup} / Analysis / Next）；
     Append one row per iter to the Summary table；Status values: improved / no-change / regression / failed -->

## Summary

| Iter | Title | Speedup(median) | Runtime(median) | Status |
|------|-------|---------|--------------|--------|
| baseline | A/A 噪声底（原 ELF vs 自身，9 case） | 1.0000 | 逐 case，见 Baseline 表 | no-change |

## Iterations

### Baseline

- Hypothesis: 无（等价代码基准噪声测量）。A 为原 `transplant_ame/build/moe_ame.elf`，B 为复制源码重编的 `solution/build/moe_ame.elf`；独立验收确认运行段地址、长度和内容相同。`--rounds 2`，即 A0/B0/A1/B1 四次仿真；同输入、同 guest 配置、同数据地址与 ROI。
- Changes: 未修改 kernel；复制到 `solution/` 并建立独立 `solution/build/`。
- Bench: Compiled=True（候选已重编）；Correct=9/9 case 四次运行 `output_sha256` 与 A0 完全一致；Runtime/Speedup 见下表（guest kernel ROI cycles / instructions，主指标 cycles）。
- Analysis: A/A 噪声 ≤0.7%（最大 mapping_small 0.69%），其余 ≤0.4%；后续收益门槛取 ≥3%。

| case | A cycles | B cycles | instructions | A/B |
|------|----------|----------|--------------|-----|
| mapping_small | 29,436 | 29,233 | 2,237 | 1.0069 |
| mapping_routes | 450,333 | 450,338 | 40,417 | 1.0000 |
| mapping_experts | 630,478 | 631,197 | 49,108 | 0.9989 |
| expand_tail | 67,498 | 67,233 | 3,311 | 1.0039 |
| expand_word_tail | 128,172 | 128,428 | 4,546 | 0.9980 |
| expand_single | 1,067,876 | 1,067,830 | 15,725 | 1.0000 |
| expand_topk | 2,740,768 | 2,741,834 | 65,515 | 0.9996 |
| sf_column | 1,158,946 | 1,159,948 | 40,108 | 0.9991 |
| sf_row | 805,687 | 806,157 | 17,263 | 0.9994 |

- Next: baseline 正确性已通过；下一轮可验证 SF 清零冗余假设，尚未进行真实候选修改。

## Preparation status

2026-11-27: baseline benchmark complete（等价运行段，9/9 输出一致）；修复缓存路径后原测试入口 70 passed，71 次 gem5 执行，0 failed/errors/skipped。

### 执行入口修复（不计优化轮次）

- test.sh 在 pytest 导入前固定可写 TileLang/cache/tmp 路径；CPU reference 与校验保持不变。
- solution/.codex/config.toml 禁用本地 AME 任务不需要的 Apps 工具目录，避免工具 schema 超过 32k 窗口。
- 此次仅修复运行和记录问题；kernel 未修改，没有新增性能收益。

### iter-1

- Hypothesis: SF 输出中只有无有效 mapping 的 padding 行需要清零；有效行会被路由循环完整覆盖。将全量 `physical_elements` 清零改为按 `experts`/逻辑行范围选择性清零，可减少 SF 初始化写流量。
- Changes: `ame_expand_sf` 增加 `experts`、`m` 参数；row-major 仅清零 `experts[p] < 0` 的行，column-major 同时清零逻辑 padding 行和 `m..padded_m-1` 物理行；有效行不再预清零。driver 调用同步更新。
- Bench: Compiled=True；SF 相关 13 项差分测试通过（`13 passed, 57 deselected`）；9 case A/B/A/B 输出字节一致。guest ROI cycles：`sf_row` 805,668→778,366（1.035×，instructions 17,263→17,084）；`sf_column` 1,159,359→1,170,375（0.991×，instructions 40,108→40,895）。其余 case 的 MLIR 未改，但因 driver/代码布局变化出现明显波动：`mapping_small` 0.937×、`mapping_routes` 0.910×、`expand_tail` 0.692×、`expand_single` 1.116×。
- Analysis: 选择性清零对 row-major SF 有约 3.5% 收益，但 column-major SF 的逐行 `experts` 检查和分支开销抵消了减少的清零写；其他 case 的变化主要来自代码布局/取指状态，不能归因于 SF 机制。本轮还暴露了构建隔离问题：driver 原型改动写入了原始 `transplant/ame/driver.c`，需要恢复原源码并把候选 driver/build 脚本隔离到 `solution/`。
- Next: 先恢复原始 driver，并建立 `solution/` 内的候选 driver 与构建入口；iter-2 验证 SF top-k 输入复用。
- Status: mixed / layout-confounded（不计为最终候选）。

### iter-2

- Hypothesis: SF 路径按 token→slot 重复读取同一输入行；对 2≤k≤8 先解析目标地址，再按列/块加载一次并广播到所有目标，可减少 SF 输入读取和 mapping 重复读取。
- Changes: 新增 `ame_expand_sf_fast`，在 `ame_expand_sf` 的 owned 分支内对 `k>1 && k<=8` 分派；row-major 复用完整 16 元素块的 `mls.rm`/`mss.rm`，column-major 每列只加载一次再标量 scatter。修正了 fast path 的字节偏移（目标地址和列偏移均乘 4）。同时把候选 driver 和构建脚本隔离到 `solution/`（`solution/driver.c`、`solution/scripts/build.sh`），原 `transplant/ame/driver.c` 已恢复。
- Bench: Compiled=True；SF 相关 13 项差分测试通过；9 case A/B/A/B 输出字节一致。相对原 baseline：`sf_row` 805,668→754,935（1.067×，instructions 17,263→17,611）；`sf_column` 1,159,359→1,212,018（0.957×，instructions 40,108→41,424）。相对 iter-1 增量 A/B：`sf_row` 778,577→755,639（1.030×）；`sf_column` 1,170,621→1,211,493（0.966×）。
- Analysis: top-k 输入复用对 row-major SF 有稳定收益（相对原 baseline 约 6.7%，相对 iter-1 约 3.0%）；column-major 因 8 路目标检查和 strided store 的额外分支/代码布局开销而变慢（相对 iter-1 约 -3.4%），未证明其在列主序上净收益。其他 case 的变化仍主要来自代码布局，不能归因于 SF 机制。
- Next: iter-3 将 fast path 限制为 row-major，column-major 保留通用路径，避免列主序回退；再做完整 70 项测试和最终 A/B/A/B。
- Status: mixed（row-major improved / column-major regression）。

### iter-3

- Hypothesis: iter-2 的 column-major 分支因 8 路目标检查和 strided scatter 额外开销而回退；将 top-k 输入复用限制在 row-major，column-major 保留原通用路径，可保留行主序收益并避免列主序回退。
- Changes: `ame_expand_sf` 的 fast 分派条件从 `k>1 && k<=8` 收紧为 `row_major && k>1 && k<=8`；fast path 代码保留，但 column-major 不再进入。
- Bench: Compiled=True；完整差分测试 `70 passed, 0 skipped`（71 次 gem5）；9 case A/B/A/B 输出字节一致。相对原 baseline：`sf_row` 805,668→754,471（1.068×，instructions 17,263→17,614）；`sf_column` 1,159,359→1,170,752（0.990×，instructions 40,108→40,910）。相对 iter-2：`sf_row` 754,935→754,471（基本持平，1.001×）；`sf_column` 1,212,018→1,170,752（1.035×，回退已收回）。
- Analysis: row-major SF 的 top-k 输入复用收益约 6.8%，且完整 70 项测试通过；column-major 仍比原 baseline 慢约 1.0%，主要是新增 fast path 造成的代码布局/取指变化，而非列主序执行路径改变（column-major 仍走通用路径）。其他未修改 case 的周期变化同样归因于 driver/代码布局，不能记作算法收益。最终候选保留 iter-3。
- Status: improved for sf_row / neutral-to-slight-regression for sf_column; layout-confounded for non-SF cases.

### validation closure（不计优化轮次）

- 触发：验收指出 `expand_tail` 回退约 45%，必须计入结果，且需分别报告 expand / SF 本体 / 组合 ROI、同步 ABI、把新边界测试纳入正式回归。
- Changes（仅在 `solution/` 内）：
  - `expand_to_fused.mlir` 的 `ame_expand_sf` 增加 `enable_fast`、`selective_zero`；`driver.c` 同步宏与调用；`scripts/build.sh` 支持 `AME_DRIVER_DEFINES` 构建受控对照，manifest 记录实际编译文件摘要、`driver_defines` 与 `layout_pad_bytes`。
  - `test/test_moe_ame.py` 新增 `test_sf_topk_boundaries`（k=1/8/9，row/column）与 `test_sf_all_invalid_routes`（全 `-1`，row/column）。
  - `scripts/build.sh` 新增布局守卫：按原 ELF `ame_expand_to_fused` 地址 mod 64 计算并插入 `.text` 填充后重新链接。
- Bench（A/B/A/B，`--rounds 2`，输出字节全部一致）：
  - 修复前候选 `final-v2`：`expand_tail` 0.694×、`mapping_routes` 0.912×、`expand_word_tail` 0.893×、`sf_column` 0.978×、`sf_row` 1.068×（回退计入）。
  - 受控 `control-fullzero-contig-vs-selective`：非 SF 差异 ≤0.4%，`sf_row` 1.062×、`sf_column` 1.007×。
  - 受控 `control-selective-vs-candidate-v2`：非 SF 差异 ≤0.3%，`sf_row` 1.026×、`sf_column` 1.0005×。
  - 根因定位：候选 driver + 原 MLIR 仍 97,539 周期（`ctrl-origmlir`）；仅插入 32 字节填充、kernel 字节不变后 `expand_tail` 回到 1.003×（`pad-test`）。归因于取指对齐，已由布局守卫消除（假设已转为实测结论）。
  - 布局守卫后（`final-v4`）：`sf_row` 1.102×、`sf_column` 1.016×，非 SF 全部在 0.997×–1.005×；受控重跑 `control-fullzero-vs-selective-v2`（`sf_row` 1.079×、`sf_column` 1.030×）与 `control-selective-vs-candidate-v3`（`sf_row` 1.023×、`sf_column` 1.000×）。
- Correct: `78 passed, 0 skipped`（新增 8 个边界用例）。
- Analysis: 回退不是算法问题也不是“代码布局不可控”，而是可测、可复现、可在构建期消除的对齐敏感性；消除后候选在非 SF 形状中性，SF 收益成立。
- Status: validation closed；最终候选 `5567d777f43033c5a4964c2e56c9ee297868f0936347e52c4c54a97150c859d3` 可用于本配置全部 9 个 case；跨配置/真实芯片未验证。
