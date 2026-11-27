"""Write an evidence-based summary from pytest and actual gem5 run artifacts."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parent
build = Path(os.environ["AME_TEST_BUILD"])
suites = ET.parse(build / "test-results.xml").getroot().findall("testsuite")
totals = {key: sum(int(s.get(key, "0")) for s in suites)
          for key in ("tests", "failures", "errors", "skipped")}
if not totals["tests"] or any(totals[k] for k in ("failures", "errors", "skipped")):
    raise SystemExit(f"The test suite has not passed without skips: {totals}")
records = json.loads((build / "executions.json").read_text())
if not records or any(r.get("kernel_status") != 0 or r.get("exit_code") != 0
                      or r.get("matrix_instructions", 0) <= 0 for r in records):
    raise SystemExit("Missing successful gem5/AME execution evidence")
counts = Counter(r["mode"] for r in records)
matrix_count = sum(r["matrix_instructions"] for r in records)
elapsed = sum(float(s.get("time", "0")) for s in suites)
elf_digest = hashlib.sha256((build / "moe_ame.elf").read_bytes()).hexdigest()
if any(r.get("firmware_sha256") != elf_digest for r in records):
    raise SystemExit("Test records belong to a different firmware build")
lines = [
    "# Buddy AME MoE 验收报告", "",
    "平台：AME_gem5 / RiscvMinorCPU / bare-metal / xame-gem5。", "",
    f"pytest：**{totals['tests']} passed，0 failed，0 errors，0 skipped**；耗时 {elapsed:.2f} 秒。", "",
    f"实际启动 gem5 **{len(records)}** 次，累计提交 **{matrix_count}** 条 Matrix op-class 指令。",
    "AME load/store 归入 MemRead/MemWrite，不计入上述 Matrix 分类计数。", "",
    "| 仿真入口 | 次数 |", "| --- | ---: |",
    f"| get_fused_mapping | {counts[1]} |",
    f"| expand_to_fused | {counts[2]} |",
    f"| expand_to_fused_with_sf | {counts[3]} |", "",
    "非空输入的结果与实际执行的 pinned TileLang CPU 内核逐字节比较；",
    "mapping 检查全部七个张量和计数列表，SF 额外检查 stride。", "",
    "参考实现为 `reference/moe_cpu.py`：mapping 提取原 TileKernels TIR，固定单逻辑 block；",
    "expand/SF 为 transplant 重写的 TileLang CPU 内核。空输入对照的是 CPU 包装层行为。",
    "这验证了现有 transplant 的接口契约，不等于直接对照原 GPU 内核或验证多 SM。", "",
    "每次仿真额外记录 kernel ROI 的周期及指令数，排除启动、文件传输和输出预填；",
    "包含函数调用及写缓冲排空的固定计数开销。测试集汇总时间不作为性能比较。", "",
    "ELF SHA256：", "", f"`{elf_digest}`", "",
    "完整测试结果：[test-results.xml](test-results.xml)、[test.log](test.log)。", "",
    "逐次输入/输出摘要、Matrix 指令数和运行目录：[executions.json](executions.json)。", "",
    "源程序：[get_fused_mapping.mlir](../../kernels/moe/get_fused_mapping.mlir)、",
    "[expand_to_fused.mlir](../../kernels/moe/expand_to_fused.mlir)。", "",
    "编译产物：[moe_ame.elf](moe_ame.elf)、[moe_ame.dis](moe_ame.dis)。", "",
]
(build / "REPORT.md").write_text("\n".join(lines))
print(f"Report: {build / 'REPORT.md'}")
