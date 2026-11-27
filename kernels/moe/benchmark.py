"""Alternate identical gem5 inputs A/B/A/B and compare complete output bytes.

ROI cycles are guest cycles around the kernel, including a final store drain.
Wall seconds additionally include startup, validation, transport and simulation.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import statistics
import struct
import subprocess
import time

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
MAGIC = 0x414D454D4F453031


def mapping(n, k, experts, alignment):
    rng = random.Random(42)
    routes = [rng.randrange(-1, experts) for _ in range(n * k)]
    capacity = n * k + (alignment - 1) * experts
    h = [MAGIC, 1, n, k, experts, capacity, alignment, 0, 0, 0, 0, 0]
    return h, struct.pack(f"<{len(routes)}q", *routes)


def expand(n, k, hidden, width, columns=0, col_major=False):
    capacity = n * k + 3
    x = bytes((i * 73 + 19) % 256 for i in range(n * hidden * width))
    positions = list(range(n * k))
    experts = [i % 3 for i in range(n * k)] + [-1] * 3
    payload = x + struct.pack(f"<{len(positions)}i", *positions)
    payload += struct.pack(f"<{len(experts)}i", *experts)
    if columns:
        payload += bytes((i * 37 + 11) % 256 for i in range(n * columns * 4))
    h = [MAGIC, 3 if columns else 2, n, k, 0, capacity, 0, hidden, width,
         columns, int(col_major), 0]
    return h, payload


CASES = {
    "mapping_small": lambda: mapping(17, 3, 5, 4),
    "mapping_routes": lambda: mapping(256, 4, 64, 16),
    "mapping_experts": lambda: mapping(256, 4, 256, 16),
    "expand_tail": lambda: expand(3, 2, 63, 1),
    "expand_word_tail": lambda: expand(16, 2, 62, 4),
    "expand_single": lambda: expand(8, 1, 4096, 4),
    "expand_topk": lambda: expand(16, 8, 4096, 2),
    "sf_column": lambda: expand(16, 4, 2048, 1, 64, True),
    "sf_row": lambda: expand(16, 4, 2048, 1, 64, False),
}


def run(elf, request, output, run_dir, timeout):
    run_dir.mkdir(parents=True)
    cmd = [os.environ.get("AME_GEM5", str(Path(os.environ.get("AME_DEPS_ROOT", PROJECT / "deps")) / "AME_gem5/build/RISCV/gem5.opt")),
           "-d", str(run_dir / "m5out"),
           os.environ.get("AME_GEM5_CONFIG", str(Path(os.environ.get("AME_DEPS_ROOT", PROJECT / "deps")) / "AME_gem5/example/ame_config.py")),
           "--cmd", shlex.join(map(str, (elf, request, output)))]
    started = time.monotonic()
    with (run_dir / "gem5.log").open("w") as log:
        completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=timeout)
    wall = time.monotonic() - started
    text = (run_dir / "gem5.log").read_text()
    if completed.returncode or not output.exists():
        raise RuntimeError(f"failed benchmark: {run_dir}\n{text[-2000:]}")
    result = output.read_bytes()
    magic, status, mode, size = struct.unpack_from("<4Q", result)
    assert magic == MAGIC and status == 0 and size == len(result) - 32, run_dir
    roi = {name: {"cycles": int(cycles), "instructions": int(instructions)}
           for name, cycles, instructions in re.findall(
               r"AME_ROI name=(\w+) cycles=(\d+) instructions=(\d+)", text)}
    assert roi and all(r["cycles"] > 0 for r in roi.values()), run_dir
    stats = (run_dir / "m5out/stats.txt").read_text()
    matrix = re.search(r"^system\.cpu\.commitStats0\.committedInstType::Matrix\s+(\d+)",
                       stats, re.MULTILINE)
    record = {"wall_seconds": wall, "roi": roi, "run_dir": str(run_dir),
              "cycles": sum(r["cycles"] for r in roi.values()),
              "instructions": sum(r["instructions"] for r in roi.values()),
              "matrix_instructions": int(matrix[1]) if matrix else 0,
              "output_sha256": hashlib.sha256(result).hexdigest()}
    (run_dir / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    return record, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    assert args.rounds >= 2, "Use at least A/B/A/B"
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=False)
    elves = {"A": args.baseline.resolve(), "B": args.candidate.resolve()}
    manifest = {"elf_sha256": {k: hashlib.sha256(p.read_bytes()).hexdigest()
                                for k, p in elves.items()},
                "cpu": "RiscvMinorCPU", "clock": "1GHz", "matrix_latency": 16,
                "rounds": args.rounds, "records": [], "summary": []}
    for variant, elf in elves.items():
        artifacts = target / "artifacts" / variant
        artifacts.mkdir(parents=True)
        shutil.copy2(elf, artifacts / elf.name)
        for pattern in ("*.ll", "*.s", "*.source.mlir", "build-manifest.json"):
            for path in elf.parent.glob(pattern):
                shutil.copy2(path, artifacts / path.name)
    for case in args.cases:
        h, payload = CASES[case]()
        case_dir = target / case
        case_dir.mkdir()
        request = case_dir / "input.bin"
        request.write_bytes(struct.pack("<12Q", *h) + payload)
        reference = None
        groups = defaultdict(list)
        for iteration in range(args.rounds):
            for variant in ("A", "B"):
                run_dir = case_dir / f"{variant}{iteration}"
                record, result = run(elves[variant], request, run_dir / "output.bin",
                                     run_dir, args.timeout)
                if reference is None:
                    reference = result
                assert result == reference, f"byte mismatch: {run_dir}"
                record.update(case=case, variant=variant, iteration=iteration,
                              header=h, input_sha256=hashlib.sha256(request.read_bytes()).hexdigest())
                groups[variant].append(record)
                manifest["records"].append(record)
                (target / "results.json").write_text(json.dumps(manifest, indent=2) + "\n")
                print(case, variant, iteration, "cycles", record["cycles"],
                      "instructions", record["instructions"], flush=True)
        summary = {"case": case}
        for variant in ("A", "B"):
            values = groups[variant]
            summary[variant] = {key: statistics.median(r[key] for r in values)
                                for key in ("cycles", "instructions", "wall_seconds")}
            summary[variant]["cycle_range"] = [min(r["cycles"] for r in values),
                                                 max(r["cycles"] for r in values)]
        summary["cycle_speedup"] = summary["A"]["cycles"] / summary["B"]["cycles"]
        summary["wall_speedup"] = summary["A"]["wall_seconds"] / summary["B"]["wall_seconds"]
        manifest["summary"].append(summary)
        (target / "results.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
