#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$repo_root/scripts/env.sh"
ame_python=${AME_REFERENCE_PYTHON:-python3}
: "${TILELANG_RISCV_LLVM_ROOT:?Set TILELANG_RISCV_LLVM_ROOT to the TileLang CPU reference toolchain}"
tilelang_root=${TILELANG_RISCV_ROOT:-"$AME_DEPS_ROOT/tilelang-riscv"}
export TILELANG_RISCV_MLIR_MODE=ON
export TILELANG_DISABLE_CACHE=1
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export PYTHONPATH="$repo_root/tests:$tilelang_root:$tilelang_root/3rdparty/TileKernels:$PYTHONPATH"
testbuild="$repo_root/build/tests"
mkdir -p "$testbuild"
export TILELANG_CACHE_DIR="$testbuild/cache/tilelang"
export TILELANG_TMP_DIR="$testbuild/cache/tilelang-tmp"
export XDG_CACHE_HOME="$testbuild/cache/xdg"
export TORCHINDUCTOR_CACHE_DIR="$testbuild/cache/torchinductor"
mkdir -p "$TILELANG_CACHE_DIR" "$TILELANG_TMP_DIR" "$XDG_CACHE_HOME" "$TORCHINDUCTOR_CACHE_DIR"
cp "$repo_root/build/candidate/moe_ame.elf" "$repo_root/build/candidate/moe_ame.dis" "$testbuild/"
export AME_TEST_BUILD="$testbuild"
export AME_FIRMWARE="$testbuild/moe_ame.elf"
export AME_RUN_ROOT="$testbuild/runs"
"$ame_python" -m pytest -v -ra -o "cache_dir=$testbuild/cache/pytest" \
  "$repo_root/tests/test_moe_ame.py" --junitxml="$testbuild/test-results.xml" "$@" \
  2>&1 | tee "$testbuild/test.log"
"$ame_python" "$repo_root/tests/report.py"
