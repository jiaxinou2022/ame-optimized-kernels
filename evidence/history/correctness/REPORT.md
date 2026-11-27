# Buddy AME MoE 验收报告

平台：AME_gem5 / RiscvMinorCPU / bare-metal / xame-gem5。

pytest：**78 passed，0 failed，0 errors，0 skipped**；耗时 195.93 秒。

实际启动 gem5 **79** 次，累计提交 **362** 条 Matrix op-class 指令。
AME load/store 归入 MemRead/MemWrite，不计入上述 Matrix 分类计数。

| 仿真入口 | 次数 |
| --- | ---: |
| get_fused_mapping | 17 |
| expand_to_fused | 41 |
| expand_to_fused_with_sf | 21 |

非空输入的结果与实际执行的 pinned TileLang CPU 内核逐字节比较；
mapping 检查全部七个张量和计数列表，SF 额外检查 stride。

参考实现为 `transplant/moe_cpu.py`：mapping 提取原 TileKernels TIR，固定单逻辑 block；
expand/SF 为 transplant 重写的 TileLang CPU 内核。空输入对照的是 CPU 包装层行为。
这验证了现有 transplant 的接口契约，不等于直接对照原 GPU 内核或验证多 SM。

每次仿真额外记录 kernel ROI 的周期及指令数，排除启动、文件传输和输出预填；
包含函数调用及写缓冲排空的固定计数开销。测试集汇总时间不作为性能比较。

ELF SHA256：

`5567d777f43033c5a4964c2e56c9ee297868f0936347e52c4c54a97150c859d3`

完整测试结果：[test-results.xml](test-results.xml)、[test.log](test.log)。

逐次输入/输出摘要、Matrix 指令数和运行目录：[executions.json](executions.json)。

源程序：[get_fused_mapping.mlir](../get_fused_mapping.mlir)、
[expand_to_fused.mlir](../expand_to_fused.mlir)。

编译产物：[moe_ame.elf](moe_ame.elf)、[moe_ame.dis](moe_ame.dis)。
