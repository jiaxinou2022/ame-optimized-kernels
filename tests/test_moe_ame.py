"""Differential tests against the actual pinned TileLang CPU kernels.

No skips, synthetic substitutes for TileLang, or tolerance-based comparisons.
Every accepted AME call launches the compiled ELF in AME_gem5.
"""
import json
import os
from pathlib import Path

import pytest
import torch

import moe_ame as ame
import moe_cpu as tile
from test_moe_cpu import check_mapping, expand_reference


def same_bits(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.stride() == expected.stride()
    assert torch.equal(actual.contiguous().view(torch.uint8),
                       expected.contiguous().view(torch.uint8))


@pytest.fixture(scope="session", autouse=True)
def write_execution_report():
    yield
    tile.close_kernels()
    records = ame.run_records()
    assert all(r.get("roi") and all(v["cycles"] > 0 and v["instructions"] > 0
                                   for v in r["roi"].values()) for r in records)
    output = Path(os.environ["AME_TEST_BUILD"]) / "executions.json"
    output.write_text(json.dumps(records, indent=2) + "\n")


@pytest.mark.parametrize("n,k,e,a,skew", [
    (1, 1, 1, 64, False),
    (31, 1, 5, 4, False), (32, 1, 5, 4, False), (33, 1, 5, 4, False),
    (17, 3, 5, 4, False), (129, 4, 9, 16, False),
    (600, 2, 3, 7, False), (600, 2, 3, 4, True),
    (3, 2, 257, 8, False), (3, 2, 513, 8, False),
    (129, 4, 1024, 16, False), (1024, 8, 64, 16, False),
    (0, 2, 5, 4, False),
])
def test_mapping_exact_tilelang(n, k, e, a, skew):
    generator = torch.Generator().manual_seed(42)
    idx = torch.zeros((n, k), dtype=torch.int64) if skew else torch.randint(
        -1, e, (n, k), generator=generator)
    original = idx.clone()
    expected = tile.get_fused_mapping(idx, e, 0, a)
    actual = ame.get_fused_mapping(idx, e, 0, a)
    for got, want in zip(actual[:7], expected[:7]):
        same_bits(got, want)
    assert actual[7] == expected[7]
    assert torch.equal(idx, original)
    check_mapping(idx, e, a, actual)


@pytest.mark.parametrize("all_invalid", [False, True])
def test_explicit_capacity(all_invalid):
    idx = torch.full((9, 2), -1, dtype=torch.int64) if all_invalid else torch.tensor(
        [[0, -1], [1, 0]], dtype=torch.int64)
    expected = tile.get_fused_mapping(idx, 3, 19, 4, True)
    actual = ame.get_fused_mapping(idx, 3, 19, 4, True)
    for got, want in zip(actual[:7], expected[:7]):
        same_bits(got, want)
    assert actual[7] == expected[7] == []
    check_mapping(idx, 3, 4, actual)


DTYPES = [torch.float32, torch.float16, torch.bfloat16,
          torch.float8_e4m3fn, torch.float8_e5m2]


@pytest.mark.parametrize("hidden", [1, 63, 64, 65, 129])
@pytest.mark.parametrize("dtype", DTYPES)
def test_expand_exact_tilelang(hidden, dtype):
    x = (torch.arange(3 * hidden).reshape(3, hidden) % 17 - 8).to(dtype)
    original = x.view(torch.uint8).clone()
    mapping = torch.tensor([[4, 1], [-1, 5], [0, -1]], dtype=torch.int32)
    pe = torch.tensor([0, 0, -1, -1, 1, 1, -1], dtype=torch.int32)
    actual = ame.expand_to_fused(x, mapping, pe)
    expected = tile.expand_to_fused(x, mapping, pe)
    same_bits(actual, expected)
    same_bits(actual, expand_reference(x, mapping, 7))
    assert torch.equal(x.view(torch.uint8), original)


@pytest.mark.parametrize("dtype", DTYPES)
def test_expand_raw_bit_patterns(dtype):
    width = torch.empty((), dtype=dtype).element_size()
    raw = torch.tensor([(i * 73 + 19) % 256 for i in range(3 * 65 * width)],
                       dtype=torch.uint8)
    x = raw.view(dtype).reshape(3, 65)
    mapping = torch.tensor([[4, 1], [-1, 5], [0, -1]], dtype=torch.int32)
    pe = torch.tensor([0, 0, -1, -1, 1, 1, -1], dtype=torch.int32)
    actual = ame.expand_to_fused(x, mapping, pe)
    same_bits(actual, tile.expand_to_fused(x, mapping, pe))
    same_bits(actual, expand_reference(x, mapping, 7))


@pytest.mark.parametrize("k,hidden,dtype", [
    (1, 62, torch.float32), (2, 60, torch.float32),
    (3, 66, torch.float16), (4, 65, torch.float8_e4m3fn),
    (8, 4096, torch.float16), (8, 7168, torch.bfloat16),
    (9, 129, torch.float32),
])
def test_expand_bulk_and_fallback(k, hidden, dtype):
    n = 5
    x = (torch.arange(n * hidden).reshape(n, hidden) % 17 - 8).to(dtype)
    mapping = torch.arange(n * k, dtype=torch.int32).reshape(n, k)
    mapping = (n * k - 1 - mapping).contiguous()
    mapping[0, :] = -1
    mapping[2, ::2] = -1
    pe = torch.full((n * k + 3,), -1, dtype=torch.int32)
    pe[mapping[mapping >= 0].long()] = 0
    actual = ame.expand_to_fused(x, mapping, pe)
    same_bits(actual, tile.expand_to_fused(x, mapping, pe))
    same_bits(actual, expand_reference(x, mapping, len(pe)))


@pytest.mark.parametrize("packed,col_major", [(False, False), (False, True), (True, True)])
def test_sf_bulk_and_tail(packed, col_major):
    hidden, channels, n, k = 2049, 32, 3, 3
    x = (torch.arange(n * hidden).reshape(n, hidden) % 16).to(torch.float8_e4m3fn)
    columns = (hidden + channels - 1) // channels
    if packed:
        columns = (columns + 3) // 4
    sf = torch.arange(n * columns, dtype=torch.int32 if packed else torch.float32).reshape(n, columns)
    mapping = torch.tensor([[5, 1, -1], [3, -1, 6], [-1, 0, 2]], dtype=torch.int32)
    pe = torch.tensor([0, 0, 0, 0, -1, 0, 0, -1, -1], dtype=torch.int32)
    actual = ame.expand_to_fused_with_sf((x, sf), channels, mapping, pe, col_major)
    expected = tile.expand_to_fused_with_sf((x, sf), channels, mapping, pe, col_major)
    for got, want in zip(actual, expected):
        same_bits(got, want)


@pytest.mark.parametrize("channels", [32, 128])
@pytest.mark.parametrize("packed,col_major", [(False, False), (False, True), (True, True)])
def test_sf_exact_tilelang(channels, packed, col_major):
    hidden = 545
    x = (torch.arange(3 * hidden).reshape(3, hidden) % 16).to(torch.float8_e4m3fn)
    columns = (hidden + channels - 1) // channels
    if packed:
        columns = (columns + 3) // 4
    sf = torch.arange(3 * columns, dtype=torch.int32 if packed else torch.float32).reshape(3, columns)
    mapping = torch.tensor([[4, 1], [-1, 5], [0, -1]], dtype=torch.int32)
    pe = torch.tensor([0, 0, -1, -1, 1, 1, -1], dtype=torch.int32)
    actual = ame.expand_to_fused_with_sf((x, sf), channels, mapping, pe, col_major)
    expected = tile.expand_to_fused_with_sf((x, sf), channels, mapping, pe, col_major)
    for got, want in zip(actual, expected):
        same_bits(got, want)
    assert actual[1].stride() == ((1, 8) if col_major else (columns, 1))


@pytest.mark.parametrize("k", [1, 8, 9])
@pytest.mark.parametrize("col_major", [False, True])
def test_sf_topk_boundaries(k, col_major):
    hidden, channels, n = 128, 32, 4
    columns = (hidden + channels - 1) // channels
    x = (torch.arange(n * hidden).reshape(n, hidden) % 16 - 8).to(torch.float8_e4m3fn)
    sf = torch.arange(n * columns, dtype=torch.float32).reshape(n, columns)
    mapping = torch.arange(n * k, dtype=torch.int32).reshape(n, k)
    pe = torch.full((n * k + 3,), -1, dtype=torch.int32)
    pe[mapping[mapping >= 0].long()] = 0
    actual = ame.expand_to_fused_with_sf((x, sf), channels, mapping, pe, col_major)
    expected = tile.expand_to_fused_with_sf((x, sf), channels, mapping, pe, col_major)
    for got, want in zip(actual, expected):
        same_bits(got, want)


@pytest.mark.parametrize("col_major", [False, True])
def test_sf_all_invalid_routes(col_major):
    hidden, channels, n = 65, 32, 3
    columns = (hidden + channels - 1) // channels
    x = (torch.arange(n * hidden).reshape(n, hidden) % 16 - 8).to(torch.float8_e4m3fn)
    sf = torch.arange(n * columns, dtype=torch.float32).reshape(n, columns)
    mapping = torch.full((n, 2), -1, dtype=torch.int32)
    pe = torch.full((n * 2 + 3,), -1, dtype=torch.int32)
    actual = ame.expand_to_fused_with_sf((x, sf), channels, mapping, pe, col_major)
    expected = tile.expand_to_fused_with_sf((x, sf), channels, mapping, pe, col_major)
    for got, want in zip(actual, expected):
        same_bits(got, want)


@pytest.mark.parametrize("hidden", [65, 129])
def test_mapping_expand_chain(hidden):
    idx = torch.tensor([[2, 0], [-1, 1], [0, 2], [1, 2]])
    actual_map = ame.get_fused_mapping(idx, 3, 0, 4)
    expected_map = tile.get_fused_mapping(idx, 3, 0, 4)
    x = torch.arange(4 * hidden, dtype=torch.float32).reshape(4, hidden)
    actual = ame.expand_to_fused(x, actual_map[3], actual_map[0])
    expected = tile.expand_to_fused(x, expected_map[3], expected_map[0])
    same_bits(actual, expected)
    same_bits(actual, expand_reference(x, actual_map[3], len(actual_map[0])))


@pytest.mark.parametrize("n,m", [(0, 7), (3, 0)])
def test_empty_expand(n, m):
    x = torch.zeros((n, 65), dtype=torch.float32)
    mapping = torch.full((n, 2), -1, dtype=torch.int32)
    pe = torch.full((m,), -1, dtype=torch.int32)
    same_bits(ame.expand_to_fused(x, mapping, pe), tile.expand_to_fused(x, mapping, pe))


@pytest.mark.parametrize("n,m", [(0, 7), (3, 0)])
@pytest.mark.parametrize("col_major", [False, True])
def test_empty_sf(n, m, col_major):
    x = torch.zeros((n, 65), dtype=torch.float32)
    sf = torch.zeros((n, 3), dtype=torch.float32)
    mapping = torch.full((n, 2), -1, dtype=torch.int32)
    pe = torch.full((m,), -1, dtype=torch.int32)
    actual = ame.expand_to_fused_with_sf((x, sf), 32, mapping, pe, col_major)
    expected = tile.expand_to_fused_with_sf((x, sf), 32, mapping, pe, col_major)
    for got, want in zip(actual, expected):
        same_bits(got, want)


def test_validation_and_capacity():
    idx = torch.tensor([[0, -1], [1, 0]], dtype=torch.int64)
    for implementation in (tile, ame):
        with pytest.raises(ValueError, match="capacity"):
            implementation.get_fused_mapping(idx, 3, 7, 4)
        with pytest.raises(ValueError, match="capacity"):
            implementation.get_fused_mapping(idx, 3, 0, 4, True)
        with pytest.raises(ValueError, match="expert indices"):
            implementation.get_fused_mapping(torch.tensor([[3]]), 3, 4, 4)
        with pytest.raises(ValueError, match="unique"):
            implementation.expand_to_fused(
                torch.ones((1, 3)), torch.tensor([[0, 0]], dtype=torch.int32),
                torch.tensor([0], dtype=torch.int32))
