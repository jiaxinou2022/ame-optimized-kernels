#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$repo_root/scripts/env.sh"
ame_dir="$repo_root/kernels/moe"
solution=$ame_dir
variant=${1:-candidate}
case "$variant" in
  candidate) default_sources=$ame_dir ;;
  baseline) default_sources=$ame_dir/baseline ;;
  *) echo "Usage: bash scripts/build.sh [candidate|baseline]" >&2; exit 2 ;;
esac
ame_out=${AME_BUILD_DIR:-"$repo_root/build/$variant"}
ame_sources=${AME_KERNEL_SOURCE_DIR:-"$default_sources"}
ame_driver=${AME_DRIVER_SOURCE:-"$default_sources/driver.c"}
ame_common="$AME_GEM5_ROOT/example/common"
[[ -f "$ame_common/runtime.c" ]] || { echo "Missing AME_gem5 runtime: $ame_common" >&2; exit 1; }
mkdir -p "$ame_out"
exec > >(tee "$ame_out/build.log") 2>&1

for tool in buddy-opt buddy-translate buddy-llc clang ld.lld llvm-objdump; do
  command -v "$tool" >/dev/null || { echo "Missing tool: $tool"; exit 1; }
done
features=+m,+a,+f,+d,+c,+xame,+xame-gem5
for kernel in get_fused_mapping expand_to_fused; do
  buddy-opt "$ame_sources/$kernel.mlir" --lower-ame \
    -o "$ame_out/$kernel.ame-lowered.mlir"
  buddy-opt "$ame_out/$kernel.ame-lowered.mlir" \
    --convert-scf-to-cf --convert-cf-to-llvm --convert-arith-to-llvm \
    --convert-func-to-llvm --reconcile-unrealized-casts \
    -o "$ame_out/$kernel.llvm.mlir"
  buddy-translate --buddy-to-llvmir "$ame_out/$kernel.llvm.mlir" \
    -o "$ame_out/$kernel.ll"
  for kind in asm obj; do
    suffix=s
    [[ $kind != obj ]] || suffix=o
    buddy-llc "$ame_out/$kernel.ll" -mtriple=riscv64 \
      -mattr="$features" -target-abi=lp64d -code-model=medium \
      -verify-machineinstrs -filetype="$kind" -o "$ame_out/$kernel.$suffix"
  done
done
clang_flags=(--target=riscv64-unknown-elf -march=rv64imafdc -mabi=lp64d
  -O2 -g -Wall -Wextra -Werror -ffreestanding -fno-builtin
  -fno-stack-protector -fno-pic -fno-pie -mcmodel=medany
  -fno-vectorize -fno-slp-vectorize -I"$ame_common/include")
driver_defines=(${AME_DRIVER_DEFINES:-})
link_flags=()
if [[ ${AME_GC_SECTIONS:-1} == 1 ]]; then
  clang_flags+=(-ffunction-sections -fdata-sections)
  link_flags+=(--gc-sections)
fi
clang "${clang_flags[@]}" "${driver_defines[@]}" -c "$ame_driver" -o "$ame_out/driver.o"
python3 - "$ame_common/runtime.c" "$ame_out/runtime.c" <<'PY'
from pathlib import Path
import sys
source = Path(sys.argv[1]).read_text()
# gem5 requires the full semihosting magic sequence in the same guest page.
source = source.replace('".option norvc\\n"', '".option norvc\\n"\n        ".balign 16\\n"')
Path(sys.argv[2]).write_text(source)
PY
clang "${clang_flags[@]}" -c "$ame_out/runtime.c" -o "$ame_out/runtime.o"
clang "${clang_flags[@]}" -c "$ame_common/crt0.S" -o "$ame_out/crt0.o"

# Layout guard: the tiny expand loops are sensitive to instruction alignment
# in this gem5 configuration. Restoring the kernel entry offset modulo 64 to
# the value of the original ELF keeps driver/ABI changes from showing up as
# kernel regressions. A/B with identical kernel bytes and only this padding
# confirmed the effect (see RESULTS.md).
kernel_symbol=ame_expand_to_fused
link_elf() {
  ld.lld -m elf64lriscv -static --no-relax "${link_flags[@]}" -T "$ame_dir/link.ld" \
    "$ame_out/crt0.o" "$ame_out/runtime.o" "$ame_out/driver.o" "$@" \
    "$ame_out/get_fused_mapping.o" "$ame_out/expand_to_fused.o" \
    -o "$ame_out/moe_ame.elf"
}
link_elf
ame_layout_pad=0
# Original entry 0x13fa has offset 58 in its 64-byte fetch window.
# Store the offset so a clean checkout does not require an original binary.
reference_offset=${AME_LAYOUT_REFERENCE_OFFSET:-58}
current_addr=$(llvm-nm --defined-only "$ame_out/moe_ame.elf" |
  awk -v s="$kernel_symbol" '$3==s{print $1}')
[[ -n "$current_addr" ]] || { echo "Missing layout symbol: $kernel_symbol" >&2; exit 1; }
ame_layout_pad=$(( (reference_offset - 16#$current_addr % 64 + 64) % 64 ))
if (( ame_layout_pad > 0 )); then
  printf '.section .text.ame_layout_pad,"ax",@progbits\n.globl ame_layout_pad\name_layout_pad:\n\t.space %d\n' \
    "$ame_layout_pad" > "$ame_out/layout-pad.s"
  clang --target=riscv64-unknown-elf -march=rv64imafdc -mabi=lp64d \
    -c "$ame_out/layout-pad.s" -o "$ame_out/layout-pad.o"
  link_elf "$ame_out/layout-pad.o" --undefined=ame_layout_pad
fi
export AME_LAYOUT_PAD="$ame_layout_pad"
llvm-objdump -d --mattr="$features" "$ame_out/moe_ame.elf" > "$ame_out/moe_ame.dis"
python3 "$ame_dir/check_codegen.py" "$ame_out" "$ame_sources"
python3 - "$ame_dir" "$ame_sources" "$ame_out" "${AME_GC_SECTIONS:-1}" "$solution" "${AME_DRIVER_DEFINES:-}" "${AME_LAYOUT_PAD:-0}" "$ame_driver" "$repo_root/scripts/build.sh" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
root, sources, output = map(Path, sys.argv[1:4])
solution = Path(sys.argv[5])
driver_defines = sys.argv[6]
layout_pad = int(sys.argv[7])
driver, build_script = map(Path, sys.argv[8:10])
files = [sources / 'get_fused_mapping.mlir', sources / 'expand_to_fused.mlir',
         driver, root / 'link.ld', output / 'runtime.c',
         build_script]
manifest = {'target': 'riscv64-unknown-elf', 'abi': 'lp64d',
            'features': '+m,+a,+f,+d,+c,+xame,+xame-gem5',
            'gc_sections': sys.argv[4] == '1',
            'source_dir': str(sources),
            'driver_defines': driver_defines,
            'layout_pad_bytes': layout_pad,
            'build_script': str(build_script),
            'elf_sha256': hashlib.sha256((output / 'moe_ame.elf').read_bytes()).hexdigest(),
            'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
for name in ['get_fused_mapping', 'expand_to_fused']:
    shutil.copyfile(sources / f'{name}.mlir', output / f'{name}.source.mlir')
(output / 'build-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
PY
echo "Built: $ame_out/moe_ame.elf"
