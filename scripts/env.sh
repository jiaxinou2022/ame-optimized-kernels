#!/usr/bin/env bash
# Source this file before Python API calls, builds, or benchmarks.
AME_REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export AME_DEPS_ROOT=${AME_DEPS_ROOT:-"$AME_REPO_ROOT/deps"}
export AME_GEM5_ROOT=${AME_GEM5_ROOT:-"$AME_DEPS_ROOT/AME_gem5"}
export BUDDY_AME_ROOT=${BUDDY_AME_ROOT:-"$AME_DEPS_ROOT/toolchains/buddy-0.1.7"}
export LLVM_AME_ROOT=${LLVM_AME_ROOT:-"$AME_DEPS_ROOT/toolchains/llvm-24.0.0git-v0.1.7"}
export AME_GEM5=${AME_GEM5:-"$AME_GEM5_ROOT/build/RISCV/gem5.opt"}
export AME_GEM5_CONFIG=${AME_GEM5_CONFIG:-"$AME_GEM5_ROOT/example/ame_config.py"}
export PATH="$BUDDY_AME_ROOT/bin:$LLVM_AME_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$BUDDY_AME_ROOT/lib64:$LLVM_AME_ROOT/lib64:$BUDDY_AME_ROOT/lib:$LLVM_AME_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$AME_REPO_ROOT/kernels/moe:$AME_REPO_ROOT/reference${PYTHONPATH:+:$PYTHONPATH}"
