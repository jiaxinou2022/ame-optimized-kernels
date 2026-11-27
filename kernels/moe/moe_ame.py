"""The transplant CPU tensor API, executed by AME MLIR kernels in AME_gem5.

The Python layer validates and transports tensors. It never computes a mapping
or expanded output. As in moe_cpu.py, a bincount preflight checks capacity.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import tempfile
import time

import torch

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
MAGIC = 0x414D454D4F453031
HEADER = struct.Struct("<12Q")
RESULT = struct.Struct("<4Q")
_records: list[dict] = []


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
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16,
                       torch.float8_e4m3fn, torch.float8_e5m2):
        raise TypeError("unsupported activation dtype")
    valid = mapping[mapping >= 0].to(torch.int64)
    if torch.any(mapping < -1) or torch.any(valid >= experts.numel()):
        raise ValueError("mapping positions must be -1 or within output capacity")
    if valid.unique().numel() != valid.numel():
        raise ValueError("mapping positions must be unique")
    occupied = torch.zeros(experts.numel(), dtype=torch.bool)
    occupied[valid] = True
    if not torch.equal(occupied, experts >= 0):
        raise ValueError("mapping positions and pos_to_expert padding disagree")


def _bytes(tensor):
    return tensor.detach().view(torch.uint8).numpy().tobytes()


def _from_bytes(data, dtype, shape):
    if not data:
        return torch.empty(shape, dtype=dtype)
    return torch.frombuffer(bytearray(data), dtype=dtype).clone().reshape(shape)


def _run(header, payload, expected_bytes):
    firmware = Path(os.environ.get("AME_FIRMWARE", PROJECT / "build/candidate/moe_ame.elf"))
    if not firmware.is_file():
        raise RuntimeError("Build the AME kernels first: bash scripts/build.sh")
    # The firmware uses one bounded scratch arena, with aligned allocations.
    if len(payload) + expected_bytes + 2048 > 32 * 1024 * 1024:
        raise ValueError("request exceeds the firmware's 32 MiB scratch arena")
    runs = Path(os.environ.get("AME_RUN_ROOT", PROJECT / "build/api-runs"))
    runs.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"mode{header[1]}-", dir=runs))
    request, response = run / "input.bin", run / "output.bin"
    request.write_bytes(HEADER.pack(*header) + payload)
    gem5 = Path(os.environ.get("AME_GEM5", Path(os.environ.get("AME_DEPS_ROOT", PROJECT / "deps")) / "AME_gem5/build/RISCV/gem5.opt"))
    config = Path(os.environ.get("AME_GEM5_CONFIG", Path(os.environ.get("AME_DEPS_ROOT", PROJECT / "deps")) / "AME_gem5/example/ame_config.py"))
    # shlex quotes are interpreted by the existing bare-metal config.
    command = [str(gem5), "-d", str(run / "m5out"), str(config),
               "--cmd", shlex.join(map(str, (firmware, request, response)))]
    started = time.monotonic()
    with (run / "gem5.log").open("w") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=int(os.environ.get("AME_GEM5_TIMEOUT", "300")))
    record = {"mode": header[1], "header": header, "run_dir": str(run),
              "input_sha256": hashlib.sha256(request.read_bytes()).hexdigest(),
              "seconds": time.monotonic() - started, "exit_code": completed.returncode}
    _records.append(record)
    (run / "request.json").write_text(json.dumps(record, indent=2) + "\n")
    log_text = (run / "gem5.log").read_text()
    if completed.returncode or not response.is_file():
        raise RuntimeError(f"gem5 execution failed; inspect {run / 'gem5.log'}\n{log_text[-3000:]}")
    result = response.read_bytes()
    if len(result) < RESULT.size:
        raise RuntimeError(f"truncated firmware response: {run}")
    magic, status, mode, size = RESULT.unpack_from(result)
    stats = (run / "m5out/stats.txt").read_text()
    matrix_count = re.search(
        r"^system\.cpu\.commitStats0\.committedInstType::Matrix\s+(\d+)",
        stats, re.MULTILINE)
    record.update(kernel_status=status, output_bytes=size,
                  output_sha256=hashlib.sha256(result).hexdigest(),
                  matrix_instructions=int(matrix_count[1]) if matrix_count else 0)
    record["roi"] = {
        name: {"cycles": int(cycles), "instructions": int(instructions)}
        for name, cycles, instructions in re.findall(
            r"AME_ROI name=(\w+) cycles=(\d+) instructions=(\d+)", log_text)
    }
    record["firmware_sha256"] = hashlib.sha256(firmware.read_bytes()).hexdigest()
    (run / "request.json").write_text(json.dumps(record, indent=2) + "\n")
    if magic != MAGIC or mode != header[1] or size != len(result) - RESULT.size:
        raise RuntimeError(f"invalid firmware response: {run}")
    if status:
        raise RuntimeError(f"AME kernel returned {status}; inspect {run / 'gem5.log'}")
    if size != expected_bytes or "AME_MOE status=0" not in log_text:
        raise RuntimeError(f"missing complete successful AME execution: {run}")
    if not record["matrix_instructions"]:
        raise RuntimeError(f"no committed AME matrix instructions: {run}")
    return result[RESULT.size:]


def get_fused_mapping(topk_idx, num_experts, num_expanded_tokens, alignment,
                      force_no_sync=False):
    """Return all eight results, exactly matching moe_cpu's single-block order."""
    _tensor(topk_idx, "topk_idx", 2, torch.int64)
    n, k = topk_idx.shape
    if not 1 <= num_experts <= 1024 or k <= 0 or alignment <= 0 or num_expanded_tokens < 0:
        raise ValueError("require 1<=experts<=1024, top-k>0, alignment>0, capacity>=0")
    if torch.any(topk_idx < -1) or torch.any(topk_idx >= num_experts):
        raise ValueError("expert indices must be -1 or within num_experts")
    raw = torch.bincount(topk_idx[topk_idx >= 0], minlength=num_experts)
    aligned = (raw + alignment - 1) // alignment * alignment
    required = int(aligned.sum())
    infer = num_expanded_tokens == 0 and not force_no_sync
    m = required if infer else num_expanded_tokens
    if m < required:
        raise ValueError(f"output capacity {m} is smaller than required {required}")
    if max(m, n * k, alignment) > torch.iinfo(torch.int32).max:
        raise ValueError("mapping exceeds int32 index capacity")
    shapes = [(m,), (m,), (m,), (n, k), (num_experts,), (num_experts,), (num_experts,)]
    lengths = [m, m, m, n * k, num_experts, num_experts, num_experts]
    header = [MAGIC, 1, n, k, num_experts, m, alignment, 0, 0, 0, 0, 0]
    data = _run(header, _bytes(topk_idx), sum(lengths) * 4)
    outputs = []
    offset = 0
    for shape, length in zip(shapes, lengths):
        end = offset + length * 4
        outputs.append(_from_bytes(data[offset:end], torch.int32, shape))
        offset = end
    return (*outputs, outputs[-1].tolist() if infer else [])


def _expand(x, mapping, experts, sf=None, col_major=False):
    _validate_expand(x, mapping, experts)
    n, hidden = x.shape
    m, k = experts.numel(), mapping.shape[1]
    columns = sf.shape[1] if sf is not None else 0
    mode = 3 if sf is not None else 2
    header = [MAGIC, mode, n, k, 0, m, 0, hidden, x.element_size(),
              columns, int(col_major), 0]
    payload = _bytes(x) + _bytes(mapping) + _bytes(experts)
    if sf is not None:
        payload += _bytes(sf)
    x_bytes = m * hidden * x.element_size()
    padded_m = (m + 3) // 4 * 4
    sf_elements = columns * (padded_m if col_major else m)
    result = _run(header, payload, x_bytes + sf_elements * 4)
    out = _from_bytes(result[:x_bytes], x.dtype, (m, hidden))
    if sf is None:
        return out
    physical = _from_bytes(result[x_bytes:], sf.dtype, (sf_elements,))
    if col_major:
        # torch.zeros((columns, 0)).T has stride (1, 1), including the
        # otherwise-unused second stride of the zero-length result.
        out_sf = physical.as_strided((m, columns), (1, max(1, padded_m)))
    else:
        out_sf = physical.reshape(m, columns)
    return out, out_sf


def expand_to_fused(x, token_topk_to_pos, pos_to_expert):
    """Expand activation bytes in gem5, preserving dtype and zero padding."""
    return _expand(x, token_topk_to_pos, pos_to_expert)


def expand_to_fused_with_sf(x, num_per_channels, token_topk_to_pos, pos_to_expert,
                            use_tma_aligned_col_major_sf=False):
    """Preserve FP32/packed SF bits and upstream physical stride conventions."""
    data, sf = x
    _validate_expand(data, token_topk_to_pos, pos_to_expert)
    _tensor(sf, "x_sf", 2)
    if num_per_channels not in (32, 128) or sf.dtype not in (torch.float32, torch.int32):
        raise ValueError("SF requires channels=32/128 and float32/int32 storage")
    packed = sf.dtype == torch.int32
    if packed and not use_tma_aligned_col_major_sf:
        raise ValueError("packed UE8M0 requires column-major SF")
    columns = (data.shape[1] + num_per_channels - 1) // num_per_channels
    if packed:
        columns = (columns + 3) // 4
    if sf.shape != (data.shape[0], columns):
        raise ValueError("SF shape does not match activation shape and packing")
    return _expand(data, token_topk_to_pos, pos_to_expert, sf,
                   use_tma_aligned_col_major_sf)


def run_records():
    """Execution artifacts for reproducibility and test reports."""
    return list(_records)
