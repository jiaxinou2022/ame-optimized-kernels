> 历史实验记录：路径和本地提交号对应原工作区。当前仓库的运行方式见 ../../README.md；证据见 ../../evidence/history/。

# AME MoE 优化与验证记录

2026-11-23。已优化两个手写 AME Dialect 算子，保持现有 TileLang 单 block
参考实现的输入、输出、排列顺序和原始位模式。完整差分验证为 **70 passed，
0 skipped**，实际执行 71 次 AME_gem5。详见 [验收报告](build/REPORT.md)。

## 已解决的问题

| 问题及 IR/汇编证据 | 实现修改 | 验证 |
| --- | --- | --- |
| mapping 按 expert 重扫路由，工作量随 `E*N*K` 增长 | 一次标量直方图、AME 行前缀和与 carry；保留原 warp 分块反向 scatter，复杂度 `O(N*K+E+M)` | 七个输出张量和计数列表逐项相同；覆盖 1024 expert |
| 不变的矩阵 passthrough 跨循环存活，后端用 `mss.1r` / `mls.1r` 保存、恢复矩阵 | 用 SCF `iter_args` 传递可破坏的矩阵状态；函数各自管理 AME 所有权 | 最终两个汇编均无这两条矩阵复制指令，构建自动检查 |
| expand 对每个 top-k 目标重复加载同一输入块 | K=2–8、行至少 64 字节时缓存目标地址，单次加载后多次写出；短行和其他 K 独立分派 | K=1/2/3/4/8/9、无效路由、hidden=4096/7168、原始浮点位模式 |
| 尾部逐字节拷贝，行主序 SF 完全标量 | 对齐允许时用 i64/i32 拷贝尾部；行主序 SF 每 16 个元素用 AME 搬运 | 奇数 hidden、未对齐行、SF 大块和尾部、packed SF |
| LLVM IR 未明确目标 data layout | 在两份 MLIR 中声明 RISC-V triple 与 data layout；明确 i64 路由加载对齐 | 构建检查目标属性，机器指令验证与 gem5 差分测试 |
| 无用 runtime 缓冲区约 2 MiB BSS，每次启动均清零 | 默认启用函数/数据 section 与链接 GC，BSS 降至约 2 KiB | 相同冻结内核单独 A/B 测启动开销，完整输出相同 |
| 代码布局变化时，semihosting 三指令跨页会被识别为普通断点并陷入异常循环 | driver 和本地生成的 runtime 对该序列按 16 字节对齐 | 扫描最终 ELF 的所有 ebreak，检查三指令同页；不修改上游 runtime |
| 仅用 Python 总耗时无法判断 kernel 收益，代码大小还会改变缓冲区地址 | 增加 guest cycle/instret ROI；arena 固定在 `0x81000000`，栈地址固定 | A/B 共用 driver、数据地址、链接配置；保存源快照、ELF、IR、汇编、摘要 |

代码：[mapping](get_fused_mapping.mlir)、[expand/SF](expand_to_fused.mlir)、
[驱动](driver.c)、[构建](build.sh)、[代码生成检查](check_codegen.py)。
前缀和使用真实的 `mprefixadd.row`，批量数据传输使用 AME load/store；不规则
全局直方图和 scatter 仍使用标量访存。并非把所有逻辑都强行改为矩阵指令。

## 最终性能对照

比较冻结的[优化前 MLIR](benchmarks/baseline/README.md)与优化后版本。两边使用
相同的当前 driver、链接 GC、固定 arena/stack 和输入，每组依次运行 A/B/A/B，
比较完整输出字节。九组共 36 次运行，均相同；每个变体两次的 guest 周期相同。

配置：RiscvMinorCPU 单核 1 GHz，`xame-gem5` 4×4 tile、32-bit unit，Matrix
延迟与发射间隔均为 16 周期，无 L1。ROI 排除启动、传输、参数验证及输出预填，
包含调用、计数和写缓冲排空的固定开销。SF 两行的 ROI 为 expand 与 SF 两段之和。

| 用例 / 形状 | 优化前周期 | 优化后周期 | ROI 加速 | 指令数（前→后） | host 调用加速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mapping N17 K3 E5 A4 | 189,369 | 29,436 | 6.43× | 7,808→2,237 | 1.04× |
| mapping N256 K4 E64 A16 | 34,071,794 | 450,333 | 75.66× | 1,183,791→40,417 | 6.54× |
| mapping N256 K4 E256 A16 | 134,808,619 | 630,478 | 213.82× | 4,609,416→49,108 | 15.98× |
| expand N3 K2 H63，1 字节/元素 | 68,046 | 67,498 | 1.01× | 3,293→3,311 | 1.00× |
| expand N16 K2 H62，4 字节/元素 | 353,434 | 128,172 | 2.76× | 14,390→4,546 | 1.07× |
| expand N8 K1 H4096，4 字节/元素 | 2,721,293 | 1,067,876 | 2.55× | 44,375→15,725 | 1.09× |
| expand N16 K8 H4096，2 字节/元素 | 20,480,274 | 2,740,768 | 7.47× | 332,495→65,515 | 1.18× |
| expand + 行主序 SF，N16 K4 H2048，SF64 列 | 3,133,145 | 805,687 | 3.89× | 69,866→17,263 | 1.13× |
| expand + 列主序 SF，同上 | 3,148,883 | 1,158,946 | 2.72× | 69,882→40,108 | 1.11× |

SF 两组激活均为 1 字节/元素，SF 为 4 字节/元素。行主序 SF 阶段自身为
518,944→179,881 周期，约 2.88×；列主序 SF 自身为 535,258→532,904 周期，
基本持平，其组合收益主要来自激活 expand。短行 FP8 用例也基本持平。

原始记录：[final-benchmark/results.json](build/optimization/final-benchmark/results.json)。
同目录保留每次请求、输出、gem5 日志、stats 和 A/B 编译产物。

优化版 ELF SHA256：
`3480ce418e9d26d53a0fe750ebdeac607dc5a2b67a31c92631d3cede380ed1a3`。
性能对照与 70 项差分测试使用同一个 ELF。

这些是当前仿真模型中所列形状的周期收益，不代表真实芯片或 GPU 加速比。
host 调用包含模拟器启动、传输及驱动开销，因而 expand 的调用加速远小于 ROI。

## 启动开销单独对照

通过 `benchmark.sh --startup`，两边使用同一份冻结内核，唯一构建选项差异为
是否启用 section GC。固定数据地址，分别 A/B/A/B，完整输出一致：

| 用例 | 未裁剪 host 中位耗时 | 裁剪后 | 调用加速 |
| --- | ---: | ---: | ---: |
| mapping_small | 3.855 秒 | 0.617 秒 | 6.24× |
| expand_tail | 3.806 秒 | 0.617 秒 | 6.17× |

两边 ROI 指令数相同；代码布局与取指状态仍会改变 ROI 周期，不将其记作算法收益。
启动收益与前表内核收益分别测量，不能把两者的比值直接相乘。
记录：[startup-final/results.json](build/optimization/startup-final/results.json)。

## 未采用的方案和仍存边界

- 对每个尾部字节内循环广播全部 K 个目标，会重复读取映射并增加循环开销。
  早期同输入实验中，FP8 H63 从 66,678 增至 117,487 周期，已撤回。
  最终快路径仅用于完整块，短行独立走通用函数。
- 尝试用有限 4×4 scratch 打包后转置写列主序 SF，组合 ROI 从 1,159,190 增至
  1,611,026 周期，约慢 39%，已撤回。该方案在所测形状上的打包和临时访存
  成本超过收益；最终列主序 SF 保持通用标量实现。实验保存在
  `build/optimization/column-benchmark-v2/`，不包含在正式源码中。
- mapping 的不规则直方图及 scatter 仍是单核标量路径；未增加 GPU 多 SM、多
  block、异步流水或并行调度。它保持当前 transplant 单逻辑 block 的确切排列，
  不能据此宣称具备 TileLang GPU 的所有并行能力。
- 当前无 L1 且 AME 延迟参数未经真实硬件校准。若要评估目标芯片，需要另做
  缓存、内存系统和 AME 参数校准；本次未调整模拟器参数来制造加速。
- 每次 Python 有效调用仍启动一个 gem5 进程，保留文件协议以便审计。短算子的
  端到端时间仍被固定开销主导。expert 上限 1024、32 MiB arena、int32 索引边界
  与已有接口限制保持一致。

上述早期实验用于解释方案选择，不与最终固定布局的性能表混算。

## 复现

从项目根目录执行；输出目录必须尚不存在：

```bash
./transplant/ame/build.sh
./transplant/ame/test.sh
./transplant/ame/benchmark.sh \
  --output "$PWD/transplant/ame/build/benchmarks/kernel-comparison"
./transplant/ame/benchmark.sh --startup \
  --output "$PWD/transplant/ame/build/benchmarks/startup-comparison" \
  --cases mapping_small expand_tail
```

`benchmark.sh` 从持久保存的 baseline MLIR 重建基线，无需依赖历史 build 快照。
`build-manifest.json` 记录内核、driver、链接脚本及生成 runtime 的源摘要、目标
配置和 ELF 摘要；benchmark 另存两边的 IR/汇编/源快照，便于确认比较对象。
