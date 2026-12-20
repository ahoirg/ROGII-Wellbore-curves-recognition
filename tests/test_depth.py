"""Verify overlapping depth slabs, resampling, clipping and assignment."""

import itertools

import numpy as np

from rogii_tracing.tracing import depth as dl
from rogii_tracing.tracing import skeleton as tr

CORE, HALO = 6400, 256
P = {"threshold": 0.5, "CORE": CORE, "HALO": HALO, "STITCH_F": 0.65, "guard": True, "guard_sep": 12}


def draw(prob, pts, w=3, v=255):
    for (x0, y0), (x1, y1) in itertools.pairwise(pts):
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for t in np.linspace(0, 1, n):
            x, y = round(x0 + t * (x1 - x0)), round(y0 + t * (y1 - y0))
            prob[max(0, y - w // 2) : y + w // 2 + 1, max(0, x - w // 2) : x + w // 2 + 1] = v


def parts(c):
    return dl.split_parts(c)


def yspan(c):
    ys = np.concatenate([a[:, 1] for a in parts(c)])
    return ys.min(), ys.max()


def test_helpers():
    pts = np.array([[0.0, 0.0], [10.0, 100.0]])
    cl = dl.clip_part_depth(pts, 20, 60)
    assert (
        len(cl) == 1 and np.allclose(cl[0][0], [2.0, 20.0]) and np.allclose(cl[0][-1], [6.0, 60.0])
    ), cl
    assert dl.clip_part_depth(pts, 200, 300) == []
    zig = np.array(
        [[0.0, 0.0], [0.0, 50.0], [0.0, 200.0], [0.0, 60.0], [0.0, 0.0]]
    )  # leaves and re-enters
    assert len(dl.clip_part_depth(zig, 20, 100)) == 2
    a = dl.resample(np.array([[0.0, 0.0], [0.0, 10.0]]))
    assert len(a) == 11
    b = np.column_stack([np.full(100, 3.0), np.arange(100.0)])
    c = np.column_stack([np.full(100, 20.0), np.arange(100.0)])
    assert dl.pair_f(b, b.copy()) == 1.0 and dl.pair_f(b, c) == 0.0
    shifted = np.column_stack([np.full(100, 3.0), np.arange(100.0) + 50])
    assert abs(dl.pair_f(b, shifted) - 0.54) < 1e-9  # 54 of 100 points within 4 px on each side
    f = dl.pair_f(b, b[50:])
    assert abs(f - 2 * 0.54 / 1.54) < 1e-9, f  # precision 0.54, recall 1.0
    assert dl.core_bounds(4000, CORE) == [0, 4000]
    assert dl.core_bounds(3 * CORE, CORE) == [0, CORE, 2 * CORE, 3 * CORE]
    assert dl.core_bounds(3 * CORE + 100, CORE) == [0, CORE, 2 * CORE, 3 * CORE + 100]
    print("helpers ok")


def test_straight_line_three_cores():
    H, W = 3 * CORE, 300
    prob = np.zeros((H, W), np.uint8)
    draw(prob, [(100, 50), (160, H - 50)])
    out = dl.trace(prob, None, dict(P))
    assert len(out) == 1, len(out)
    lo, hi = yspan(out[0])
    assert lo <= 60 and hi >= H - 60, (lo, hi)
    assert all(p is None or (isinstance(p[0], int) and isinstance(p[1], int)) for p in out[0])
    assert not any(p is None for p in out[0]), (
        "a straight line should be one part"
    )  # the pieces join at the borders
    ref = tr.trace(
        prob,
        np.zeros((*prob.shape, 3), np.uint8),
        {k: v for k, v in P.items() if k not in dl.DL_PARAMS},
    )
    assert len(ref) == 1
    print("straight line across three cores: 1 curve (plain decoder also 1) ok")


def test_two_parallel_lines():
    H, W = 2 * CORE + 3000, 300
    prob = np.zeros((H, W), np.uint8)
    draw(prob, [(100, 0), (100, H - 1)])
    draw(prob, [(130, 0), (130, H - 1)])
    out = dl.trace(prob, None, dict(P))
    assert len(out) == 2, len(out)
    for c in out:
        lo, hi = yspan(c)
        assert lo <= 10 and hi >= H - 10, (lo, hi)
        xs = np.concatenate([a[:, 0] for a in parts(c)])
        assert xs.max() - xs.min() <= 4, "a stitched line must not jump to the neighbour"
    print("two parallel lines: 2 curves ok")


def test_end_inside_overlap_not_joined():
    H, W = 2 * CORE, 300
    prob = np.zeros((H, W), np.uint8)
    B = CORE
    draw(prob, [(50, 0), (50, B + 100)])  # ends inside the overlap band [B - 256, B + 256]
    draw(prob, [(80, B - 200), (80, H - 1)])  # unrelated curve 30 px away that continues
    out = dl.trace(prob, None, dict(P))
    assert len(out) == 2, len(out)
    spans = sorted(yspan(c) for c in out)
    assert spans[0][1] <= B + 110 and spans[1][0] >= B - 210, spans
    for c in out:
        xs = np.concatenate([a[:, 0] for a in parts(c)])
        assert xs.max() - xs.min() <= 4, "no curve may contain both x = 50 and x = 80"
    print("curve ending inside the overlap is not joined to an unrelated one ok")


def test_short_well_single_slab():
    H, W = 4000, 200
    prob = np.zeros((H, W), np.uint8)
    rng = np.random.default_rng(1)
    x = 60 + np.cumsum(rng.normal(0, 0.3, H))
    draw(prob, list(zip(x.astype(int), range(H))))
    draw(prob, [(150, 100), (150, 2000)])
    a = dl.trace(prob, None, dict(P))
    b = tr.trace(
        prob,
        np.zeros((*prob.shape, 3), np.uint8),
        {k: v for k, v in P.items() if k not in dl.DL_PARAMS},
    )
    assert a == b and len(a) == 2, (len(a), len(b))
    print("short well: single slab identical to the plain decoder ok")


def test_gap_is_preserved():
    """A `null` gap inside a piece survives the assembly."""
    H, W = 2 * CORE, 200
    prob = np.zeros((H, W), np.uint8)
    draw(prob, [(100, 0), (100, 3000)])
    draw(
        prob, [(100, 3100), (100, H - 1)]
    )  # 100-row gap bridged by the decoder's gap link (GAP_MAX 300)
    out = dl.trace(prob, params=P)
    assert len(out) == 1
    assert None in out[0], "the gap must stay a null separator"
