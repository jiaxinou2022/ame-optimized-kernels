"""Numerical contract tests; missing build dependencies are errors, not skips."""
import pytest
import torch

from moe_cpu import close_kernels, expand_to_fused, expand_to_fused_with_sf, get_fused_mapping


@pytest.fixture(scope="session", autouse=True)
def release_libraries():
    yield
    close_kernels()


def check_mapping(idx, experts, alignment, result):
    pe, pt, pr, inverse, start, end, sizes, host_sizes = result
    raw = torch.bincount(idx[idx >= 0], minlength=experts)
    expected = ((raw + alignment - 1) // alignment * alignment).int()
    torch.testing.assert_close(sizes, expected)
    torch.testing.assert_close(end, expected.cumsum(0).int())
    torch.testing.assert_close(start, end - expected)
    if host_sizes:
        assert host_sizes == expected.tolist()
    valid = idx.flatten() >= 0
    routes = torch.arange(idx.numel())[valid]
    pos = inverse.flatten()[valid].long()
    assert pos.unique().numel() == routes.numel()
    assert torch.all((pos >= 0) & (pos < pe.numel()))
    torch.testing.assert_close(pe[pos].long(), idx.flatten()[valid])
    torch.testing.assert_close(pt[pos].long(), routes // idx.shape[1])
    torch.testing.assert_close(pr[pos].long(), routes)
    assert torch.all(inverse.flatten()[~valid] == -1)
    assigned = torch.zeros(pe.numel(), dtype=torch.bool)
    assigned[pos] = True
    for array in (pe, pt, pr):
        assert torch.all(array[~assigned] == -1)
    for e in range(experts):
        ep = pos[pe[pos] == e]
        assert torch.all((ep >= start[e]) & (ep < end[e]))


@pytest.mark.parametrize("n,k,e,a", [(1, 1, 1, 64), (17, 3, 5, 4), (129, 4, 9, 16),
                                         (600, 2, 3, 7), (3, 2, 257, 8), (0, 2, 5, 4)])
def test_mapping(n, k, e, a):
    rng = torch.Generator().manual_seed(42)
    idx = torch.randint(-1, e, (n, k), generator=rng)
    result = get_fused_mapping(idx, e, 0, a)
    check_mapping(idx, e, a, result)
    assert result[0].numel() == sum(result[-1])


def test_mapping_capacity_and_invalid_routes():
    idx = torch.tensor([[0, -1], [1, 0]], dtype=torch.int64)
    result = get_fused_mapping(idx, 3, 19, 4, True)
    check_mapping(idx, 3, 4, result)
    assert result[-1] == []
    with pytest.raises(ValueError, match="capacity"):
        get_fused_mapping(idx, 3, 7, 4)
    with pytest.raises(ValueError, match="capacity"):
        get_fused_mapping(idx, 3, 0, 4, True)
    with pytest.raises(ValueError, match="expert indices"):
        get_fused_mapping(torch.tensor([[3]]), 3, 4, 4)
    invalid = torch.full((9, 2), -1, dtype=torch.int64)
    check_mapping(invalid, 3, 4, get_fused_mapping(invalid, 3, 11, 4))
    # Reuse the same compiled signature with a new dynamic shape. All lanes
    # match, including lane 31, and each warp processes several batches.
    skewed = torch.zeros((600, 2), dtype=torch.int64)
    check_mapping(skewed, 3, 4, get_fused_mapping(skewed, 3, 0, 4))


def expand_reference(x, mapping, m):
    # Bytewise reference also handles FP8, whose CPU indexing support is limited.
    src = x.view(torch.uint8).reshape(x.shape[0], -1)
    result = torch.zeros((m, src.shape[1]), dtype=torch.uint8)
    for t in range(x.shape[0]):
        for p in mapping[t].tolist():
            if p >= 0:
                result[p] = src[t]
    return result.view(x.dtype)


@pytest.mark.parametrize("hidden", [1, 63, 64, 65, 129])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16,
                                   torch.float8_e4m3fn, torch.float8_e5m2])
def test_expand(hidden, dtype):
    x = (torch.arange(3 * hidden).reshape(3, hidden) % 17 - 8).to(dtype)
    mapping = torch.tensor([[4, 1], [-1, 5], [0, -1]], dtype=torch.int32)
    pe = torch.tensor([0, 0, -1, -1, 1, 1, -1], dtype=torch.int32)
    out = expand_to_fused(x, mapping, pe)
    assert torch.equal(out.view(torch.uint8), expand_reference(x, mapping, 7).view(torch.uint8))


@pytest.mark.parametrize("packed,col_major", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize("channels", [32, 128])
def test_expand_sf(packed, col_major, channels):
    hidden = 545  # non-aligned data and SF tails; packed SF has >1 column
    x = (torch.arange(3 * hidden).reshape(3, hidden) % 16).to(torch.float8_e4m3fn)
    hsf = (hidden + channels - 1) // channels
    hsf = (hsf + 3) // 4 if packed else hsf
    sf = torch.arange(3 * hsf, dtype=torch.int32 if packed else torch.float32).reshape(3, hsf)
    mapping = torch.tensor([[4, 1], [-1, 5], [0, -1]], dtype=torch.int32)
    pe = torch.tensor([0, 0, -1, -1, 1, 1, -1], dtype=torch.int32)
    out, out_sf = expand_to_fused_with_sf((x, sf), channels, mapping, pe, col_major)
    assert torch.equal(out.view(torch.uint8), expand_reference(x, mapping, 7).view(torch.uint8))
    torch.testing.assert_close(out_sf, expand_reference(sf, mapping, 7))
    assert out_sf.stride() == ((1, 8) if col_major else (hsf, 1))


def test_end_to_end():
    idx = torch.tensor([[2, 0], [-1, 1], [0, 2], [1, 2]])
    result = get_fused_mapping(idx, 3, 0, 4)
    x = torch.arange(4 * 65, dtype=torch.float32).reshape(4, 65)
    out = expand_to_fused(x, result[3], result[0])
    torch.testing.assert_close(out, expand_reference(x, result[3], len(result[0])))


def test_empty_and_bad_expand():
    out = expand_to_fused(torch.empty((0, 65)), torch.empty((0, 2), dtype=torch.int32),
                          torch.full((7,), -1, dtype=torch.int32))
    assert out.shape == (7, 65) and torch.count_nonzero(out) == 0
    x = torch.arange(3 * 65, dtype=torch.float32).reshape(3, 65)
    mapping = torch.tensor([[-1, -1], [0, -1], [-1, -1]], dtype=torch.int32)
    out = expand_to_fused(x, mapping, torch.tensor([0], dtype=torch.int32))
    torch.testing.assert_close(out, x[1:2])
    empty = expand_to_fused(x, torch.full((3, 2), -1, dtype=torch.int32),
                            torch.empty(0, dtype=torch.int32))
    assert empty.shape == (0, 65)
    with pytest.raises(ValueError, match="unique"):
        expand_to_fused(torch.ones((1, 3)), torch.tensor([[0, 0]], dtype=torch.int32),
                        torch.tensor([0], dtype=torch.int32))
