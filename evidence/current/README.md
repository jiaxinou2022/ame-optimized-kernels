# 独立仓库复验

日期：2026-11-27。使用当前仓库的构建、测试和 benchmark 入口，复用已固定版本的本地依赖。

构建通过 AME codegen 和 semihosting 检查；基线与候选的全部 PT_LOAD 段均与整理前相同。
文件级 ELF SHA256 因 debug 路径而改变，可加载段比较详见 [build-verification.json](build-verification.json)。

## A/B/A/B

9 个 case 共 36 次仿真，所有用例每次输出字节与 A0 完全一致。

| case | A cycles | B cycles | 加速 |
| --- | ---: | ---: | ---: |
| mapping_small | 29,438 | 29,247 | 1.007× |
| mapping_routes | 450,287 | 450,516 | 0.999× |
| mapping_experts | 631,403 | 630,768 | 1.001× |
| expand_tail | 67,498 | 67,544 | 0.999× |
| expand_word_tail | 128,377 | 128,474 | 0.999× |
| expand_single | 1,067,613 | 1,067,839 | 1.000× |
| expand_topk | 2,741,208 | 2,741,296 | 1.000× |
| sf_column | 1,160,066 | 1,140,292 | 1.017× |
| sf_row | 805,782 | 730,822 | 1.103× |

原始逐次 ROI、指令数和输出摘要见 [benchmark-results.json](benchmark-results.json)。
性能口径与限制见 [docs/RESULTS.md](../../docs/RESULTS.md)。

## 完整差分测试

78 passed，0 failures，0 errors，0 skipped；79 次 gem5 执行，耗时 212.29 秒。
全部执行摘要的 firmware SHA256 与本次候选一致。
依赖 PyTorch 产生 14 条弃用提醒。

- [JUnit 测试记录](test-results.xml)
- [逐次执行摘要](executions.json)

绝对路径以 `$REPO` / `$LOCAL_WORKSPACE` 替代；完整日志和 ELF 留在本机 `build/`。
