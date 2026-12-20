"""Crossings, hairpins, gaps, wrap-around and the parallel-trace guard."""

import itertools
import math

import numpy as np

from rogii_tracing.tracing import skeleton

P = {"min_track": 30, "min_component": 10}


def npts(c):
    return sum(1 for p in c if p is not None)


def nparts(c):
    return 1 + sum(1 for p in c if p is None)


def yrange(c):
    ys = [p[1] for p in c if p is not None]
    return min(ys), max(ys)


def draw_line(m, pts, w=3):
    for (x0, y0), (x1, y1) in itertools.pairwise(pts):
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for t in np.linspace(0, 1, n):
            x, y = round(x0 + t * (x1 - x0)), round(y0 + t * (y1 - y0))
            m[max(0, y - w // 2) : y + w // 2 + 1, max(0, x - w // 2) : x + w // 2 + 1] = True


def run(mask, params=None):
    img = np.zeros(mask.shape + (3,), np.uint8)
    q = dict(P)
    q.update(params or {})
    return skeleton.trace(mask, img, q)


def test_cross():
    m = np.zeros((300, 300), bool)
    draw_line(m, [(150, 10), (150, 290)])
    draw_line(m, [(10, 150), (290, 150)])
    cur = run(m)
    assert len(cur) == 2, len(cur)
    spans = sorted(yrange(c)[1] - yrange(c)[0] for c in cur)
    assert spans[0] < 10 and spans[1] > 250, spans


def test_x_crossing_diagonals():
    m = np.zeros((300, 300), bool)
    draw_line(m, [(60, 10), (240, 290)])
    draw_line(m, [(240, 10), (60, 290)])
    cur = run(m)
    assert len(cur) == 2, len(cur)
    for c in cur:
        assert yrange(c)[0] < 20 and yrange(c)[1] > 280, yrange(c)


def test_thick_wavy():
    m = np.zeros((400, 300), bool)
    pts = [(int(150 + 40 * math.sin(y / 20)), y) for y in range(10, 390)]
    draw_line(m, pts, w=6)
    cur = run(m)
    assert len(cur) == 1, len(cur)
    assert nparts(cur[0]) == 1


def test_hairpin():
    m = np.zeros((300, 400), bool)
    draw_line(m, [(60, 10), (60, 120), (350, 140), (60, 160), (60, 290)], w=4)
    cur = run(m)
    assert len(cur) == 1, [(npts(c), yrange(c)) for c in cur]
    assert yrange(cur[0]) == (10, 290) or (yrange(cur[0])[0] <= 12 and yrange(cur[0])[1] >= 288), (
        yrange(cur[0])
    )


def test_hairpin_crossed():
    """A hairpin whose tip crosses a vertical curve: two curves, both whole."""
    m = np.zeros((300, 400), bool)
    draw_line(m, [(60, 10), (60, 100), (350, 150), (60, 200), (60, 290)], w=4)
    draw_line(m, [(300, 10), (300, 290)], w=3)
    cur = run(m)
    assert len(cur) == 2, [(npts(c), yrange(c)) for c in cur]
    for c in cur:
        assert yrange(c)[0] <= 12 and yrange(c)[1] >= 288, yrange(c)


def test_jump_without_segment():
    m = np.zeros((400, 500), bool)
    draw_line(m, [(420, 10), (430, 200)])  # ends at row 200 on the right
    draw_line(m, [(60, 201), (70, 390)])  # continues at row 201 on the left
    cur = run(m, {"jump_join": False})
    assert len(cur) == 2, len(cur)
    cur = run(m)
    assert len(cur) == 1, [(npts(c), yrange(c)) for c in cur]
    assert nparts(cur[0]) == 2 and yrange(cur[0])[0] <= 12 and yrange(cur[0])[1] >= 388, (
        nparts(cur[0]),
        yrange(cur[0]),
    )


def test_jump_with_segment_and_crossing():
    """The mask contains the horizontal jump segment, which crosses another vertical curve."""
    m = np.zeros((400, 500), bool)
    draw_line(m, [(420, 10), (430, 200), (60, 200), (70, 390)])
    draw_line(m, [(250, 10), (250, 390)])
    cur = run(m)
    assert len(cur) == 2, [(npts(c), yrange(c), nparts(c)) for c in cur]
    for c in cur:
        assert yrange(c)[0] <= 12 and yrange(c)[1] >= 388, yrange(c)


def test_branch_absorbed_or_separate():
    """A short side branch is absorbed into the main curve; a long one is a curve of its own."""
    m = np.zeros((400, 300), bool)
    draw_line(m, [(100, 10), (100, 390)])
    draw_line(m, [(100, 200), (180, 230)])  # about 85 px
    cur = run(m, {"absorb_len": 300})
    assert len(cur) == 1 and nparts(cur[0]) == 2, [(npts(c), nparts(c)) for c in cur]
    cur = run(m, {"absorb_len": 50})
    assert len(cur) == 2, len(cur)


def test_parallel_lines_bridge_guard():
    """Two parallel curves 24 px apart joined by a short bridge (an H). Without the guard the bridge is absorbed into
    one line at its first junction and then drags that whole line into the other at the second junction (one curve).
    With the merge guard the absorption of a trace that runs side by side with its host is vetoed: two curves."""
    m = np.zeros((500, 200), bool)
    draw_line(m, [(60, 10), (60, 490)])
    draw_line(m, [(84, 10), (84, 490)])
    draw_line(m, [(60, 250), (84, 250)])
    cur = run(m, {"absorb_len": 100000})
    assert len(cur) == 1, len(cur)
    cur = run(m, {"absorb_len": 100000, "guard": True})
    assert len(cur) == 2, [(npts(c), nparts(c)) for c in cur]
    assert all(yrange(c)[1] - yrange(c)[0] > 400 for c in cur), [yrange(c) for c in cur]
    # the guard does not touch a crossing (X) or a hairpin: the other tests run with the guard on as well
    for name in (
        "test_cross",
        "test_x_crossing_diagonals",
        "test_thick_wavy",
        "test_hairpin",
        "test_hairpin_crossed",
        "test_jump_without_segment",
        "test_jump_with_segment_and_crossing",
    ):
        base = globals()["P"]
        try:
            globals()["P"] = dict(base, guard=True)
            globals()[name]()
        finally:
            globals()["P"] = base
