# Parts of the matching and loss code are adapted from the public ROGII detector package of Matvey Varfolomeev (Kaggle, Apache License 2.0), file 05_detectors/trajectory.py.
# Changes: two-dimensional matching cost and position weights, a soft F term and the evaluation code are new.
# See NOTICE and THIRD_PARTY.md.
"""Geometric Curve-PQ loss and evaluation for the whole-chart detector. Same network, inputs and decoding as whole.py.

All distances are in native scan pixels and two-dimensional, as in metric.py: a point of one line is hit when it lies within TAU = 4 px of the
other polyline, points are spread evenly along the arc length. Differences from whole.objective (everything else is identical):
  matching    the row-wise likelihood becomes the probability mass inside the 2-D tolerance tube of the label, and the cost gets
              GAMMA * (1 - soft F). Soft F counts the predicted visible length, so a long query no longer matches a short label for free.
  position    a row weighs (tube width of a vertical line) / (tube width of this row): steep rows do not demand the exact column.
  band        -log(mass inside the tube) instead of -log(mass within one heat column).
  new term    LAMBDA * (1 - soft F) of the matched pairs: differentiable precision and recall.
Grids: label vertices every 2 px (y = 2 i), predicted vertices every 4 px (y = 4 r + 1)."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from rogii_tracing.detection import whole

TAU, TEMP, GAMMA, LAMBDA = (
    4.0,
    1.0,
    2.0,
    3.0,
)  # LAMBDA: on 48 fit windows the new term then has about 0.4 x the heat gradient of the position term
LABEL_WIDTH = 1024  # labels are stored on a 1,024-column grid


def local_position(p):
    """Decoded position in [0, 1] (the two-sided 5-column mean around the peak, as whole.decode), differentiable in the heat."""
    w = p.shape[-1]
    k = p.argmax(-1, keepdim=True) + torch.arange(-2, 3, device=p.device)
    ok = (k >= 0) & (k < w)
    m = p.gather(-1, k.clamp(0, w - 1)) * ok
    return ((m * k).sum(-1) / m.sum(-1).clamp_min(1e-8) + 0.5) / w


def near(px, py, X, on, y0, dy, temp):
    """Hit of every sample (px [M, S], common rows py [S]) by the polylines X [M, N] with vertices at rows y0 + dy i. `on` [M, N - 1]: weight of every
    segment (0 = gap). temp 0 gives the metric's yes / no."""
    n = X.shape[1]
    r = 2 if dy == 2 else 1
    i = torch.floor((py - y0) / dy).long()[:, None] + torch.arange(-r, r + 1, device=py.device)
    inside = (i >= 0) & (i < n - 1)
    i = i.clamp(0, n - 2)
    ax, bx = X[:, i], X[:, i + 1]
    ex = bx - ax
    qx = px[:, :, None] - ax
    qy = (py[:, None] - (y0 + dy * i).float())[None]
    t = ((qx * ex + qy * dy) / (ex * ex + dy * dy)).clamp(0, 1)
    d = ((qx - t * ex).square() + (qy - t * dy).square() + 1e-6).sqrt()
    hit = (d <= TAU + 1e-3).float() if temp == 0 else torch.sigmoid((TAU - d) / temp)
    return (hit * on[:, i] * inside).amax(-1)


def samples(X, on, y0, dy, m):
    """m points per segment: x [M, (N - 1) m], rows [(N - 1) m], weight = arc length x segment weight."""
    f = (torch.arange(m, device=X.device) + 0.5) / m
    a, b = X[:, :-1, None], X[:, 1:, None]
    y = y0 + dy * (torch.arange(X.shape[1] - 1, device=X.device)[:, None] + f)
    return (
        (a + (b - a) * f).flatten(1),
        y.flatten(),
        ((b - a).detach().square() + dy * dy)
        .sqrt()
        .div(m)
        .mul(on[:, :, None])
        .expand(-1, -1, m)
        .flatten(1),
    )


def pair_f(xp, vp, xg, okg, temp=TEMP, mp=4, mg=2):
    """F, precision, recall of line pairs. xp [M, 400] predicted x, vp [M, 400] visibility in [0, 1] (0 outside the zone), xg [M, 800], okg [M, 800] bool."""
    on_p = torch.minimum(vp[:, :-1], vp[:, 1:])
    on_g = (okg[:, :-1] & okg[:, 1:]).float()
    sx, sy, sw = samples(xp, on_p, 1, 4, mp)
    P = (near(sx, sy, xg, on_g, 0, 2, temp) * sw).sum(1) / sw.sum(1).clamp_min(1e-3)
    sx, sy, sw = samples(xg, on_g, 0, 2, mg)
    R = (near(sx, sy, xp, on_p, 1, 4, temp) * sw).sum(1) / sw.sum(1).clamp_min(1e-3)
    return 2 * P * R / (P + R).clamp_min(1e-6), P, R


def tube(xg, okg):
    """Native x interval [lo, hi] within TAU of the label on every predicted row (y = 4 r + 1); present [.., 400]."""
    s = xg.shape[:-1]
    h = xg.shape[-1] // 2
    x = F.pad(xg.reshape(-1, 2 * h), (2, 2))
    ok = F.pad(okg.reshape(-1, 2 * h), (2, 2))
    i = 2 * torch.arange(h, device=xg.device)[:, None] + torch.arange(6, device=xg.device)
    v, k = x[:, i], ok[:, i]  # rows y - 5, -3, -1, 1, 3, 5
    k = torch.stack(
        (
            k[..., 0] & k[..., 1] & k[..., 2],
            k[..., 1] & k[..., 2],
            k[..., 2],
            k[..., 3],
            k[..., 3] & k[..., 4],
            k[..., 3] & k[..., 4] & k[..., 5],
        ),
        -1,
    )
    v = torch.stack(
        (
            (v[..., 0] + v[..., 1]) / 2,
            v[..., 1],
            v[..., 2],
            v[..., 3],
            v[..., 4],
            (v[..., 4] + v[..., 5]) / 2,
        ),
        -1,
    )  # the disc ends at 4 px
    half = v.new_tensor([0.0, 7**0.5, 15**0.5, 15**0.5, 7**0.5, 0.0])
    lo = torch.where(k, v - half, 1e9).amin(-1)
    hi = torch.where(k, v + half, -1e9).amax(-1)
    present = k.any(-1)
    return (
        torch.where(present, lo, 0.0).reshape(*s, h),
        torch.where(present, hi, 1.0).reshape(*s, h),
        present.reshape(*s, h),
    )


def tube_mass(p, lo, hi, width):
    """Probability inside [lo, hi] (native px, [.., rows, K]) of p [.., rows, w]; a heat column counts by its covered part."""
    w = p.shape[-1]
    c = F.pad(p.cumsum(-1), (1, 0))
    e = lambda x: ((x + 0.5) / width * w).clamp(0, w)
    a, b = e(lo), e(hi)
    m = (a + b) / 2
    a, b = (
        torch.minimum(a, m - 0.5).clamp(0, w),
        torch.maximum(b, m + 0.5).clamp(0, w),
    )  # at least one column

    def at(x):
        i = x.long().clamp(0, w - 1)
        u = c.gather(-1, i)
        return u + (c.gather(-1, i + 1) - u) * (x - i)

    return (at(b) - at(a)).clamp(1e-6, 1)


def native(raw, width):
    return (raw + 0.5) * width / LABEL_WIDTH - 0.5


def objective(outputs, targets, zones, width):
    """whole.objective with the four geometric changes; width [b]: native scan widths. Returns (loss, dict of parts)."""
    heat, vis, obj, count, coarse, medium, density, semantic = outputs
    b, n, h, w = heat.shape
    full = semantic.shape[2]
    raw = targets.float()
    valid = raw >= 0
    W = width.to(heat.device).float()
    loc, mask = whole.smooth_target(raw.flatten(0, 1), h, w, full)
    xy = loc.view(b, n, h)
    present = mask.view(b, n, h)
    k = present.any(2).sum(1)
    logp = heat.float().log_softmax(-1)
    p = logp.exp()
    xg = native(raw, W[:, None, None])
    lo, hi, _ = tube(xg, valid)
    active = F.max_pool2d(zones[:, None].float(), 2)[:, 0]
    pos = local_position(p)
    xp = pos * W[:, None, None] - 0.5
    inz = (
        active[:, None]
        .expand(-1, n, -1, -1)
        .gather(3, (pos.detach() * w).long().clamp(0, w - 1)[..., None])[..., 0]
    )
    vp = vis.float().sigmoid() * inz
    with torch.no_grad():
        K = max(1, int(k.max()))
        like = -tube_mass(
            p,
            lo[:, None, :K].expand(-1, n, -1, -1).transpose(2, 3),
            hi[:, None, :K].expand(-1, n, -1, -1).transpose(2, 3),
            W[:, None, None, None],
        ).log()
        pr = present[:, :K].transpose(1, 2)[:, None]
        cnt = pr.sum(2).clamp_min(1)
        like = (like * pr).sum(2) / cnt
        average = (p * torch.arange(w, device=heat.device)).sum(-1)
        dx = (average[..., None] - xy[:, None, :K].transpose(2, 3)).abs() / w
        cost = like + 3.5 * (dx * pr).sum(2) / cnt - 0.60 * obj.float().sigmoid()[..., None]
        bi, gi = torch.nonzero(
            torch.arange(K, device=heat.device)[None] < k[:, None], as_tuple=True
        )
        bi, gi = bi.repeat_interleave(n), gi.repeat_interleave(n)
        qi = torch.arange(n, device=heat.device).repeat(len(bi) // n)
        for s in range(0, len(bi), 512):
            i, g, q = bi[s : s + 512], gi[s : s + 512], qi[s : s + 512]
            cost[i, q, g] += GAMMA * (
                1 - pair_f(xp[i, q], vp[i, q], xg[i, g], valid[i, g], mp=2, mg=1)[0]
            )
        cost = torch.nan_to_num(cost, nan=1e4, posinf=1e4)
        sb, sq, st = [], [], []
        for i, (matrix, num) in enumerate(zip(cost.cpu().numpy(), k.cpu().tolist())):
            if num:
                q, g = linear_sum_assignment(matrix[:, :num])
                sb += [i] * len(q)
                sq += q.tolist()
                st += g.tolist()
        sb, sq, st = (
            torch.as_tensor(a, device=heat.device, dtype=torch.long) for a in (sb, sq, st)
        )
        exposure = (
            active[:, None]
            .expand(-1, n, -1, -1)
            .gather(3, logp.argmax(-1, keepdim=True))[..., 0]
            .mean(-1)
        )
    matched = torch.zeros_like(obj, dtype=torch.float32)
    matched[sb, sq] = 1
    weights = torch.where(matched > 0.5, 3.0, 0.20 + 0.80 * exposure)
    objectness = (
        F.binary_cross_entropy_with_logits(obj.float(), matched, reduction="none") * weights
    ).sum() / weights.sum()
    count_loss = F.cross_entropy(count.float(), k)
    sup = present[sb, st]
    rows = active.amax(-1)[sb]
    visibility = F.binary_cross_entropy_with_logits(
        vis[sb, sq].float(), sup.float(), reduction="none"
    )
    visibility = (rows * visibility).sum() / rows.sum().clamp_min(1)
    L, H = lo[sb, st], hi[sb, st]
    flat = (2 * 15**0.5 / (H - L).clamp_min(1e-3)).clamp(max=1) * sup
    fine = logp[sb, sq]
    xt = xy[sb, st].clamp(0, w - 1)
    i0 = xt.long()
    i1 = (i0 + 1).clamp_max(w - 1)
    fr = xt - i0
    ce = -(
        fine.gather(2, i0[..., None])[..., 0] * (1 - fr)
        + fine.gather(2, i1[..., None])[..., 0] * fr
    )
    position = ((ce * flat).sum(-1) / sup.sum(-1).clamp_min(1)).sum() / max(1, len(sb))
    Wm = W[sb]
    band = (
        -tube_mass(p[sb, sq], L[..., None], H[..., None], Wm[:, None, None])[..., 0].log() * sup
    ).sum() / sup.sum().clamp_min(1)
    f = pair_f(xp[sb, sq], vp[sb, sq], xg[sb, st], valid[sb, st])[0]
    geo = (1 - f).sum() / max(1, len(sb))
    auxiliary = heat.new_zeros((), dtype=torch.float32)
    for level in (coarse, medium):
        if len(sb):
            lt, lm = whole.smooth_target(raw[sb, st], level.shape[2], level.shape[3], full)
            auxiliary = auxiliary + whole._position_loss(
                level[sb, sq].float().log_softmax(-1), lt, lm
            )
    ink = ink_terms(density, semantic, raw, valid, active, zones, full)
    parts = {
        "position": position,
        "band": band,
        "visibility": visibility,
        "objectness": objectness,
        "count": count_loss,
        "auxiliary": auxiliary,
        "ink": ink,
        "geo": geo,
    }
    return (
        position
        + 0.30 * band
        + 0.6 * visibility
        + objectness
        + 0.32 * count_loss
        + 0.15 * auxiliary
        + 0.25 * ink
        + LAMBDA * geo,
        parts,
    )


def ink_terms(density, semantic, raw, valid, active, zones, full):
    """The ink losses of whole.objective, unchanged."""
    point = torch.zeros_like(semantic, dtype=torch.float32)
    point.scatter_add_(
        2, raw.clamp(0, full - 1).round().long().transpose(1, 2), valid.transpose(1, 2).float()
    )
    target = F.max_pool2d(point[:, None].clamp_max(1), (1, 3), 1, (0, 1))[:, 0]

    def one(values, truth, region):
        s = values.float()
        bce = F.binary_cross_entropy_with_logits(
            s, truth, reduction="none", pos_weight=s.new_tensor(15)
        )
        q = s.sigmoid() * region
        return (
            (bce * region).sum() / region.sum().clamp_min(1)
            + 1
            - ((2 * (q * truth).sum((1, 2)) + 1) / ((q + region * truth).sum((1, 2)) + 1)).mean()
        )

    return one(density, F.max_pool2d(target[:, None], 2)[:, 0], active) + one(
        semantic, target, zones
    )


@torch.no_grad()
def window_scores(x, vis, obj, t, zone, width, dev, thr=0.5):
    """Curve-PQ of one window with the metric's 2-D distances. x, vis [24, 400] decoded (x in [0, 1]), obj [24], t [k, 800] labels (1024 px, -1 = none),
    zone [800, 1024] bool. Returns [pq, labels, predictions, missed, spurious, merged, fragmented, covered, best F]; None when there is nothing to score.
    merged: a missed label of which a prediction paired with another label covers at least half; fragmented: unpaired predictions cover at least half."""
    g = torch.as_tensor(t[(t >= 0).sum(1) >= 25], device=dev).float()
    okg = g >= 0
    xg = native(g, width)
    xq = torch.as_tensor(x, device=dev).float() * width - 0.5
    z = torch.as_tensor(zone[::2], device=dev)
    c = (torch.as_tensor(x, device=dev) * 1024 - 0.5).round().long().clamp(0, 1023)
    on = (torch.as_tensor(vis, device=dev) >= 0.45) & z[torch.arange(400, device=dev), c]
    on = on & (on.sum(1) >= 13)[:, None]
    keep = on.any(1)
    s = (torch.as_tensor(obj, device=dev) > thr) & keep
    K, n = len(g), int(s.sum())
    if not K:
        return None if not n else [0.0, 0, n, 0, n, 0, 0, 0, 0.0]
    Q = len(xq)
    f, _, r = pair_f(
        xq.repeat_interleave(K, 0),
        on.float().repeat_interleave(K, 0),
        xg.repeat(Q, 1),
        okg.repeat(Q, 1),
        temp=0,
    )
    f, r, s = f.reshape(Q, K).cpu().numpy(), r.reshape(Q, K).cpu().numpy(), s.cpu().numpy()
    f = np.where(f >= 0.5, f, 0.0)
    a, c = linear_sum_assignment(-f)
    cov, best = int((f[a, c] > 0).sum()), float(f[a, c].sum())
    fs, rs = f[s], r[s]
    a, c = linear_sum_assignment(-fs) if n else (np.zeros(0, int), np.zeros(0, int))
    m = fs[a, c] > 0
    a, c = a[m], c[m]
    miss = np.setdiff1d(np.arange(K), c)
    free = np.setdiff1d(np.arange(n), a)
    me = int((rs[a][:, miss] >= 0.5).any(0).sum()) if len(a) else 0
    fr = int((rs[free][:, miss].sum(0) >= 0.5).sum()) if len(free) else 0
    return [2 * float(fs[a, c].sum()) / (K + n), K, n, len(miss), len(free), me, fr, cov, best]
