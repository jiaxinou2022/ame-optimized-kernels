"""CPU entry points for the pinned TileKernels MoE kernels.

Requires tilelang-riscv and its LLVM/MLIR host adapter. Add
tilelang-riscv/3rdparty/TileKernels to PYTHONPATH. No CUDA device is needed.
"""

from functools import lru_cache

import torch
import tilelang
from tilelang import language as T
from tile_kernels.moe.get_fused_mapping_kernel import get_get_fused_mapping_kernel


_compiled = []


def _compile(tir):
    kernel = tilelang.compile(tir, out_idx=[], target="riscv")
    _compiled.append(kernel)
    return kernel


def close_kernels():
    """Release cached native libraries after all calls have finished."""
    for kernel in _compiled:
        kernel.close()
    _compiled.clear()
    _expand_kernel.cache_clear()
    _mapping_kernel.cache_clear()


@lru_cache(maxsize=None)
def _expand_kernel(hidden, topk, channels, packed, dtype, sf_dtype):
    # CPU specialization of the upstream scatter: exact bounds, no per-thread
    # return or fragment replay. Always write continuous row-major SF.
    hsf = (hidden + channels - 1) // channels if channels else 1
    if packed:
        hsf = (hsf + 3) // 4
    n, m = T.dynamic("n"), T.dynamic("m")
    data_type, scale_type = T.dtype(dtype), T.dtype(sf_dtype)

    @T.prim_func
    def expand_cpu(
        x: T.Tensor[(n, hidden), data_type],
        sf: T.Tensor[(n, hsf), scale_type],
        out: T.Tensor[(m, hidden), data_type],
        out_sf: T.Tensor[(m, hsf), scale_type],
        mapping: T.Tensor[(n, topk), T.int32],
        experts: T.Tensor[(m,), T.int32],
    ):
        with T.Kernel(T.max(n, m), threads=64) as t:
            if t < m:
                if experts[t] < 0:
                    for h in T.Parallel(hidden):
                        out[t, h] = 0
                    if channels is not None:
                        for h in T.Parallel(hsf):
                            out_sf[t, h] = 0
            if t < n:
                for k in T.serial(topk):
                    if mapping[t, k] >= 0:
                        for h in T.Parallel(hidden):
                            out[mapping[t, k], h] = x[t, h]
                        if channels is not None:
                            for h in T.Parallel(hsf):
                                out_sf[mapping[t, k], h] = sf[t, h]

    return _compile(expand_cpu)


@lru_cache(maxsize=None)
def _mapping_kernel(experts, topk, alignment):
    # The current backend supports sync_grid only with one logical block.
    return _compile(get_get_fused_mapping_kernel.get_tir(experts, topk, alignment, 1))


def _tensor(x, name, ndim, dtype=None):
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor")
    if x.device.type != "cpu" or x.ndim != ndim or not x.is_contiguous():
        raise ValueError(f"{name} must be a contiguous {ndim}-D CPU tensor")
    if dtype is not None and x.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")


def _validate_expand(x, mapping, experts):
    _tensor(x, "x", 2)
    _tensor(mapping, "token_topk_to_pos", 2, torch.int32)
    _tensor(experts, "pos_to_expert", 1, torch.int32)
    if x.shape[0] != mapping.shape[0] or x.shape[1] <= 0 or mapping.shape[1] <= 0:
        raise ValueError("incompatible token shapes or empty hidden/top-k dimension")
    valid = mapping[mapping >= 0].to(torch.int64)
    if torch.any(mapping < -1) or torch.any(valid >= experts.numel()):
        raise ValueError("mapping positions must be -1 or within output capacity")
    if valid.unique().numel() != valid.numel():
        raise ValueError("mapping positions must be unique")
    occupied = torch.zeros(experts.numel(), dtype=torch.bool)
    occupied[valid] = True
    if not torch.equal(occupied, experts >= 0):
        raise ValueError("mapping positions and pos_to_expert padding disagree")


def _storage(x):
    # This operator only copies bits, including FP8 NaNs and packed encodings.
    if x.dtype == torch.float32:
        return x
    if x.dtype in (torch.float16, torch.bfloat16):
        return x.view(torch.int16)
    if x.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return x.view(torch.int8)
    raise TypeError("supported activation dtypes: float32, float16, bfloat16, float8_e4m3fn, float8_e5m2")


def expand_to_fused(x, token_topk_to_pos, pos_to_expert):
    """Copy tokens to expert-major CPU storage, zeroing all padding rows."""
    _validate_expand(x, token_topk_to_pos, pos_to_expert)
    data = _storage(x)
    n, hidden = x.shape
    m = pos_to_expert.numel()
    out = torch.zeros((m, hidden), dtype=data.dtype)
    if n and m:
        sf = torch.empty((n, 1), dtype=data.dtype)
        out_sf = torch.empty((m, 1), dtype=data.dtype)
        _expand_kernel(hidden, token_topk_to_pos.shape[1], None, None, data.dtype, data.dtype)(
            data, sf, out, out_sf, token_topk_to_pos, pos_to_expert)
    return out.view(x.dtype)


def expand_to_fused_with_sf(x, num_per_channels, token_topk_to_pos, pos_to_expert,
                            use_tma_aligned_col_major_sf=False):
    """Expand (data, SF), preserving upstream packed-SF and stride contracts."""
    data, sf = x
    _validate_expand(data, token_topk_to_pos, pos_to_expert)
    _tensor(sf, "x_sf", 2)
    if num_per_channels not in (32, 128) or sf.dtype not in (torch.float32, torch.int32):
        raise ValueError("SF requires channels=32/128 and float32/int32 storage")
    packed = sf.dtype == torch.int32
    if packed and not use_tma_aligned_col_major_sf:
        raise ValueError("packed UE8M0 requires column-major SF")
    n, hidden = data.shape
    hsf = (hidden + num_per_channels - 1) // num_per_channels
    if packed:
        hsf = (hsf + 3) // 4
    if sf.shape != (n, hsf):
        raise ValueError("SF shape does not match activation shape and packing")
    storage = _storage(data)
    m = pos_to_expert.numel()
    out = torch.zeros((m, hidden), dtype=storage.dtype)
    out_sf = torch.zeros((m, hsf), dtype=sf.dtype)
    if n and m:
        _expand_kernel(hidden, token_topk_to_pos.shape[1], num_per_channels, packed,
                       storage.dtype, sf.dtype)(
            storage, sf, out, out_sf, token_topk_to_pos, pos_to_expert)
    if use_tma_aligned_col_major_sf:
        physical = torch.zeros((hsf, (m + 3) // 4 * 4), dtype=sf.dtype)
        physical[:, :m].copy_(out_sf.T)
        out_sf = physical[:, :m].T
    return out.view(data.dtype), out_sf


def get_fused_mapping(topk_idx, num_experts, num_expanded_tokens, alignment, force_no_sync=False):
    """Build the upstream eight-result routing tuple on CPU using one block.

    A zero capacity is inferred unless force_no_sync=True. Explicit capacity
    is checked before entering native code. Counts are aligned capacities.
    """
    _tensor(topk_idx, "topk_idx", 2, torch.int64)
    n, k = topk_idx.shape
    if not 1 <= num_experts <= 1024 or k <= 0 or alignment <= 0 or num_expanded_tokens < 0:
        raise ValueError("require 1<=experts<=1024, top-k>0, alignment>0, capacity>=0")
    if torch.any(topk_idx < -1) or torch.any(topk_idx >= num_experts):
        raise ValueError("expert indices must be -1 or within num_experts")
    counts = torch.bincount(topk_idx[topk_idx >= 0], minlength=num_experts)
    aligned = (counts + alignment - 1) // alignment * alignment
    required = int(aligned.sum())
    infer = num_expanded_tokens == 0 and not force_no_sync
    m = required if infer else num_expanded_tokens
    if m < required:
        raise ValueError(f"output capacity {m} is smaller than required {required}")
    if max(m, n * k) > torch.iinfo(torch.int32).max:
        raise ValueError("mapping exceeds int32 index capacity")
    positions = [torch.full((m,), -1, dtype=torch.int32) for _ in range(3)]
    inverse = torch.full((n, k), -1, dtype=torch.int32)
    start, end, sizes = [torch.zeros(num_experts, dtype=torch.int32) for _ in range(3)]
    if n and required:
        workspace = torch.empty((1, num_experts), dtype=torch.int32)
        _mapping_kernel(num_experts, k, alignment)(
            topk_idx, *positions, inverse, start, end, sizes, workspace)
    return (*positions, inverse, start, end, sizes, sizes.tolist() if infer else [])
