"""Reject scalar replacements and missing AME code-generation stages."""
from pathlib import Path
import sys
import re

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "build"
sources = Path(sys.argv[2]) if len(sys.argv) > 2 else root.parent
required = {
    "get_fused_mapping": (
        "mbcast.m.x", "mls.rm", "mcmpge.ew", "mand.ew",
        "mreduceadd.row", "mreduceadd.col", "mmove32.x.m",
    ),
    "expand_to_fused": ("mzero.2d.m", "mls.rm", "mss.rm"),
}
for name, operations in required.items():
    source = (sources / f"{name}.mlir").read_text()
    if name == "get_fused_mapping" and "ame.mprefixadd.row" in source:
        operations = ("mornot.ew", "mzero.2d.m", "mls.rm", "mss.rm", "mprefixadd.row")
    lowered = (root / f"{name}.llvm.mlir").read_text()
    assembly = (root / f"{name}.s").read_text()
    assert "ame." in source
    assert " = ame." not in lowered
    for operation in ("ame.acquire", "ame.release", "msettyp", *operations):
        assert operation in assembly, (name, operation)
        intrinsic = "llvm.riscv.ztt." + operation
        assert intrinsic in lowered, (name, intrinsic)
    if "mprefixadd.row" in source or "%token_state" in source:
        assert "mss.1r" not in assembly and "mls.1r" not in assembly, name
        assert "target datalayout" in (root / f"{name}.ll").read_text(), name
        print(f"PASS optimized codegen: {name}: no matrix stack-copy round trips")
    print(f"PASS codegen: {name}: AME dialect -> LLVM intrinsics -> AME instructions")
disassembly = (root / "moe_ame.dis").read_text()
breakpoints = re.findall(r"^([0-9a-f]+):\s+00100073\s+ebreak", disassembly, re.MULTILINE)
assert breakpoints, "missing semihosting calls"
for address in breakpoints:
    assert 4 <= int(address, 16) % 4096 <= 4096 - 8, address
print(f"PASS semihosting: {len(breakpoints)} call sites stay within a guest page")
