# 性能与验证结果

记录日期：2026-11-27。历史测量来自原工作区最终候选 iter-3 + 布局守卫。

配置：RiscvMinorCPU 单核 1 GHz，无 L1，xame-gem5 4×4 tile、32-bit unit、32 M / 4 ACC；Matrix opLat/issueLat=16。
主指标为 guest kernel ROI cycles，包含调用与写缓冲排空，排除启动和文件传输。SF case 的总 ROI 为 expand + SF。

| case | SF 优化前 cycles | 最终候选 cycles | 加速 A/B |
| --- | ---: | ---: | ---: | ---: |
| mapping_small | 29,436 | 29,289 | 1.005× |
| mapping_routes | 450,333 | 450,834 | 0.999× |
| mapping_experts | 630,478 | 631,001 | 0.999× |
| expand_tail | 67,498 | 67,275 | 1.003× |
| expand_word_tail | 128,172 | 128,590 | 0.997× |
| expand_single | 1,067,876 | 1,067,847 | 1.000× |
| expand_topk | 2,740,768 | 2,741,469 | 1.000× |
| sf_column | 1,158,946 | 1,140,441 | 1.016× |
| sf_row | 805,687 | 730,975 | 1.102× |

行主序 SF 本体 179,881→104,756 cycles（1.717×），列主序 SF 本体 532,904→513,797（1.037×）。
受控清零实验与 fast path 实验分别固定 ABI 和其他开关；见 [evidence/history](../evidence/history/)。

布局守卫把 `ame_expand_to_fused` 入口地址恢复为原 ELF 的 mod 64 偏移 58，当前填充 32 字节。
修复前 expand_tail 曾降至 0.694×；历史回退和定位数据保留，未从报告中删除。
独立仓库将参考偏移写为默认值，可通过 `AME_LAYOUT_REFERENCE_OFFSET` 覆盖，不依赖未上传的原 ELF。

历史 correctness：78 passed，0 skipped，79 次 gem5 执行。
源文件与 driver 的原始摘要见 [source-manifest.json](source-manifest.json)。
源码整理后重编会因 C 调试路径及脚本 manifest 路径变化产生不同 ELF 文件摘要；应比较可加载段与实际输出。

## 当前仓库复验

整理后重新执行了 9 个 case 的 A/B/A/B（36 次仿真），所有输出逐字节一致。
行主序 SF 1.103×、列主序 SF 1.017×，非 SF case 在 0.999×–1.007×。
完整回归 78 passed，0 skipped（79 次 gem5 执行）。
实际构建、回归和测量记录保存在 [evidence/current](../evidence/current/)。

## 边界

数据仅代表上述 gem5 配置与固定输入；mapping 参考为单逻辑 block，expand/SF 为重写的 TileLang CPU reference。
未验证原 GPU、多 SM、真实芯片或其他内存系统；没有编译器补丁或编译器缺陷已修复的结论。

历史迭代的完整上下文见 [history/RESULTS.md](history/RESULTS.md) 和 [history/ITERATIONS.md](history/ITERATIONS.md)。
