"""Check the geometric objective and gradients on synthetic curves."""

import numpy as np
import torch

from rogii_tracing.detection import geometry as G
from rogii_tracing.detection import whole
from rogii_tracing.tracing.depth import pair_f, resample


def parts(x, ok, y0, dy):
    """Visible runs of a grid line as polylines."""
    k = np.flatnonzero(ok)
    return [
        np.c_[x[a], y0 + dy * a].astype(float)
        for a in np.split(k, np.flatnonzero(np.diff(k) > 1) + 1)
        if len(a) >= 2
    ]


def metric_f(xp, okp, xg, okg):
    # Independent reference, sampled at one-pixel arc length with a KD tree.
    def points(*args):
        return np.concatenate([resample(seg) for seg in parts(*args)])

    return pair_f(points(xp, okp, 1, 4), points(xg, okg, 0, 2))


def line(kind):
    y = np.arange(800) * 2.0
    a = 300 + 40 * np.sin(y / 170)
    if kind == "steep":
        a = 300 + 150 * np.sin(y / 35)
    if kind == "jump":
        a = a + 200 * ((y // 300) % 2)
    return a


def test_f():
    r = np.random.default_rng(0)
    worst = 0
    for kind in ("smooth", "steep", "jump"):
        for j in range(12):
            g = line(kind)
            ok = np.ones(800, bool)
            ok[: r.integers(0, 300)] = False
            ok[r.integers(500, 800) :] = False
            q = (
                np.interp(np.arange(400) * 4 + 1, np.arange(800) * 2, g)
                + r.uniform(-5, 5)
                + r.normal(0, r.uniform(0, 3), 400)
            )
            v = np.ones(400, bool)
            v[: r.integers(0, 150)] = False
            v[r.integers(250, 400) :] = False
            t = lambda a: torch.tensor(np.asarray(a)[None])
            f = float(G.pair_f(t(q).float(), t(v).float(), t(g).float(), t(ok), temp=0)[0])
            worst = max(worst, abs(f - metric_f(q, v, g, ok)))
    print(
        "hard F against sampled geometry, 36 synthetic pairs: largest difference", round(worst, 4)
    )
    assert worst < 0.015


def outputs(x, vis, w=512):
    """Network outputs of a net that draws the lines x [n, 400] (native px, width 512 -> 1 px per column)."""
    heat = torch.full((1, 24, 400, w), -8.0)
    c = torch.arange(w)
    for i, l in enumerate(x):
        heat[0, i] = -0.5 * ((c - torch.tensor(l)[:, None]) / 1.2) ** 2
    v = torch.full((1, 24, 400), -6.0)
    o = torch.full((1, 24), -4.0)
    for i, l in enumerate(vis):
        v[0, i] = torch.tensor(np.where(l, 6.0, -6.0))
        o[0, i] = 4
    return [
        heat.requires_grad_(),
        v.requires_grad_(),
        o.requires_grad_(),
        torch.zeros(1, 25, requires_grad=True),
        torch.zeros(1, 24, 50, 64),
        torch.zeros(1, 24, 100, 128),
        torch.zeros(1, 400, 512),
        torch.zeros(1, 800, 1024),
    ]


def test_loss():
    y4 = np.arange(400) * 4 + 1
    y2 = np.arange(800) * 2
    W = torch.tensor([512])
    z = torch.ones(1, 800, 1024, dtype=torch.bool)
    all_on = np.ones(400, bool)

    def label(*ls):
        t = torch.full((1, 24, 800), -1.0)
        for i, (g, ok) in enumerate(ls):
            t[0, i] = torch.tensor(np.where(ok, (g + 0.5) * 2 - 0.5, -1))
        return t

    on = np.ones(800, bool)
    smooth, steep = line("smooth") - 100, (line("steep") - 300) + 250
    for g in (smooth, steep):  # a vertical offset of 3 px stays inside the metric's tolerance
        o = outputs([np.interp(y4 - 3, y2, g)], [all_on])
        l, p = G.objective(o, label((g, on)), z, W)
        l.backward()
        l, p = l.detach(), {k: v.detach() for k, v in p.items()}
        assert all(torch.isfinite(v.grad).all() for v in o[:4])
        print(
            "offset of 3 rows: geo",
            round(float(p["geo"]), 3),
            "position",
            round(float(p["position"]), 2),
            "| old objective",
            round(float(whole.objective(o, label((g, on)), z).detach()), 2),
            "new",
            round(float(l), 2),
        )
        t = lambda a: torch.tensor(np.asarray(a)[None])
        hard = float(
            G.pair_f(
                t(np.interp(y4 - 3, y2, g)).float(), torch.ones(1, 400), t(g).float(), t(on), temp=0
            )[0]
        )
        assert hard > 0.98 and p["geo"] < 0.3, (hard, p["geo"])
    short = np.zeros(800, bool)
    short[300:400] = True
    vs = np.zeros(400, bool)
    vs[150:200] = True
    same = np.interp(y4, y2, smooth)
    o = outputs([same, same], [all_on, vs])
    l, p = G.objective(o, label((smooth, short)), z, W)
    l.backward()
    p = {k: v.detach() for k, v in p.items()}
    assert p["geo"] < 0.05, p["geo"]
    print("short label: matched to the short query, geo", round(float(p["geo"]), 3))
    o = outputs([same], [all_on])
    l, p = G.objective(o, label(), z, W)
    l.backward()
    l = l.detach()
    assert torch.isfinite(l) and p["geo"] == 0
    print("window without labels: loss", round(float(l), 3))
    x = torch.tensor((same + 5.0)[None], dtype=torch.float32, requires_grad=True)
    G.pair_f(
        x,
        torch.ones(1, 400),
        torch.tensor(smooth[None]).float(),
        torch.ones(1, 800, dtype=torch.bool),
    )[0].sum().backward()
    assert (x.grad[0, 5:-5] < 0).float().mean() > 0.95
    print("gradient pulls a line 5 px to the right back to the label")


def test_scores():
    g = line("smooth")
    q = np.interp(np.arange(400) * 4 + 1, np.arange(800) * 2, g)
    t = np.stack([(g + 0.5) * 1024 / 700 - 0.5, (g + 60.5) * 1024 / 700 - 0.5])
    x = np.zeros((24, 400), np.float32)
    x[0] = (q + 0.5) / 700
    v = np.zeros((24, 400), np.float32)
    v[0] = 1
    o = np.zeros(24, np.float32)
    o[0] = 1
    s = G.window_scores(x, v, o, t, np.ones((800, 1024), bool), 700, "cpu")
    print("window scores", np.round(s, 3))
    assert abs(s[0] - 2 / 3) < 0.01 and s[1:5] == [2, 1, 1, 0]
