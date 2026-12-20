"""Stitch curves across overlapping depth intervals using one-to-one matching.

The original 6,400-row cores and 256-row halos limit how far a mistaken join
can propagate. This release uses the included skeleton tracer inside each slab.
The competition used an external embedding run graph for that step.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from rogii_tracing.tracing import skeleton

DL_PARAMS = {"CORE": 6400, "HALO": 256, "STITCH_F": 0.65}
TAU = 4.0  # the metric's distance tolerance, px
STEP = 1.0  # the metric's resampling step, px
JOIN_DX = 8.0  # two matched pieces are joined without a `null` when their ends at the core border are this close
MAX_PART_LEN = 1.5e6  # the run-graph decoder's limit for one part (the metric allows 2,000,000 px)
MAX_POINTS = 4_500_000


# ----------------------------------------------------------------------------------------------------------------------
# polyline helpers
def split_parts(curve):
    """[[x, y], ..., None, [x, y], ...] -> list of float arrays (n x 2), empty parts dropped."""
    parts, cur = [], []
    for p in curve:
        if p is None:
            if cur:
                parts.append(np.asarray(cur, float))
            cur = []
        else:
            cur.append(p)
    if cur:
        parts.append(np.asarray(cur, float))
    return parts


def clip_part_depth(pts, ya, yb):
    """Pieces of the polyline `pts` (n x 2, columns x, y) with ya <= y <= yb, crossing points interpolated at the borders.
    Returns a list of arrays (the polyline may leave and re-enter the band)."""
    if len(pts) == 0:
        return []
    if len(pts) == 1:
        return [pts] if ya <= pts[0, 1] <= yb else []
    out, cur = [], []
    y = pts[:, 1]
    inside = (y >= ya) & (y <= yb)
    if inside.all():
        return [pts]
    for k in range(len(pts) - 1):
        p, q = pts[k], pts[k + 1]
        if inside[k]:
            if not cur:
                cur.append(p)
            if inside[k + 1]:
                cur.append(q)
            else:
                cur.append(_cross(p, q, ya if q[1] < ya else yb))
                out.append(np.asarray(cur))
                cur = []
        else:
            if inside[k + 1]:
                cur = [_cross(p, q, ya if p[1] < ya else yb), q]
            elif (p[1] < ya and q[1] > yb) or (
                p[1] > yb and q[1] < ya
            ):  # jumps over the whole band
                a, b = (_cross(p, q, ya), _cross(p, q, yb))
                out.append(np.asarray([a, b] if p[1] < ya else [b, a]))
    if cur:
        out.append(np.asarray(cur))
    return [c for c in out if len(c) >= 1]


def _cross(p, q, yv):
    t = (yv - p[1]) / (q[1] - p[1])
    return np.array([p[0] + t * (q[0] - p[0]), yv])


def resample(pts):
    """Same points as the metric's `_sample`: every STEP px along the polyline plus the end point."""
    if len(pts) < 2:
        return pts.astype(float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] == 0:
        return pts[:1].astype(float)
    t = np.append(np.arange(0.0, s[-1], STEP), s[-1])
    return np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])


def band_points(parts, ya, yb):
    """1-px resampled points of all parts inside the depth band [ya, yb] (resampling before clipping, as the metric)."""
    chunks = []
    for a in parts:
        s = resample(a)
        m = (s[:, 1] >= ya) & (s[:, 1] <= yb)
        if m.any():
            chunks.append(s[m])
    return np.concatenate(chunks) if chunks else np.zeros((0, 2))


def pair_f(a, b):
    """The metric's pair F between two point sets: precision = share of a within TAU of b, recall = share of b within TAU
    of a, F = harmonic mean (0 when either set is empty)."""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    ta, tb = cKDTree(a), cKDTree(b)
    da, _ = tb.query(a, distance_upper_bound=TAU + 1e-9)
    db, _ = ta.query(b, distance_upper_bound=TAU + 1e-9)
    prec = float(np.isfinite(da).mean())
    rec = float(np.isfinite(db).mean())
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def parts_length(parts):
    return float(sum(np.hypot(*np.diff(a, axis=0).T).sum() for a in parts if len(a) > 1))


# ----------------------------------------------------------------------------------------------------------------------
def core_bounds(height, core):
    """Row borders of the cores: [0, b1, b2, ..., height]. The number of cores is round(height / core) (at least 1), so
    the last core is between 0.5 and 1.5 cores long instead of leaving a sliver."""
    n = max(1, round(height / float(core)))
    return [c * core for c in range(n)] + [height]


def stitch(prev, cur, ya, yb, stitch_f):
    """Hungarian matching of the unclipped pieces of two neighbouring cores on the overlap band [ya, yb].
    `prev`, `cur`: lists of dicts with key `full` (parts of the unclipped curve). Returns {index in cur: index in prev}."""
    if not prev or not cur:
        return {}
    pa = [band_points(p["full"], ya, yb) for p in prev]
    pb = [band_points(c["full"], ya, yb) for c in cur]
    ia = [i for i, a in enumerate(pa) if len(a)]
    ib = [j for j, b in enumerate(pb) if len(b)]
    if not ia or not ib:
        return {}
    # bounding boxes in x on the band prune pairs that cannot reach TAU
    F = np.zeros((len(ia), len(ib)))
    for r, i in enumerate(ia):
        ax0, ax1 = pa[i][:, 0].min(), pa[i][:, 0].max()
        for c, j in enumerate(ib):
            bx0, bx1 = pb[j][:, 0].min(), pb[j][:, 0].max()
            if bx0 > ax1 + TAU or ax0 > bx1 + TAU:
                continue
            F[r, c] = pair_f(pa[i], pb[j])
    rows, cols = linear_sum_assignment(-F)
    return {ib[c]: ia[r] for r, c in zip(rows, cols) if F[r, c] >= stitch_f}


def assemble(chain_parts):
    """Concatenates the clipped pieces of one identity (in core order) into one curve: consecutive pieces are joined
    directly when their ends at the shared border are within JOIN_DX px, else separated by `null`; parts are also split
    at MAX_PART_LEN px as in the run-graph decoder."""
    pts, run_len, last = [], 0.0, None
    for k, parts in enumerate(chain_parts):
        for a in parts:
            # only the first part of a piece can continue the previous core's piece, and only across the shared border
            join = (
                last is not None
                and a is parts[0]
                and k > 0
                and np.hypot(a[0, 0] - last[0], a[0, 1] - last[1]) <= JOIN_DX
            )
            seg = float(np.hypot(*np.diff(a, axis=0).T).sum()) if len(a) > 1 else 0.0
            if join:
                seg += float(np.hypot(a[0, 0] - last[0], a[0, 1] - last[1]))
                if run_len + seg > MAX_PART_LEN:
                    pts.append(None)
                    run_len = 0.0
            else:
                if pts:
                    pts.append(None)
                run_len = 0.0
            run_len += seg
            q = np.rint(a).astype(int).tolist()
            if join and q and pts and pts[-1] is not None and q[0] == pts[-1]:
                q = q[1:]  # the border point is shared by both pieces
            pts.extend(q)
            last = a[-1]
    return pts


def trace(prob, image=None, params=None):
    """Trace a 2-D mask or uint8 confidence map, optionally with a uint8 RGB scan."""
    if image is None:
        image = np.broadcast_to(np.uint8(0), (*prob.shape, 3))
    if image.shape != (*prob.shape, 3):
        raise ValueError("Expected RGB data aligned with the probability map.")
    params = dict(params or {})
    core = int(params.pop("CORE", DL_PARAMS["CORE"]))
    halo = int(params.pop("HALO", DL_PARAMS["HALO"]))
    stitch_f = float(params.pop("STITCH_F", DL_PARAMS["STITCH_F"]))
    if core <= 0 or halo < 0 or not 0 < stitch_f <= 1:
        raise ValueError("Check CORE, HALO and STITCH_F.")
    H = prob.shape[0]
    bounds = core_bounds(H, core)
    if len(bounds) == 2:  # one core: the plain decoder on the whole well
        return skeleton.trace(prob, image, params)
    max_curves = int(params.get("max_curves", skeleton.DEFAULTS["max_curves"]))
    chains = {}  # identity -> list of clipped part lists, in core order
    prev = []
    next_id = 0
    for c in range(len(bounds) - 1):
        y0, y1 = bounds[c], bounds[c + 1]
        s0, s1 = max(0, y0 - halo), min(H, y1 + halo)
        curves = skeleton.trace(prob[s0:s1], image[s0:s1], params)
        pieces = []
        for cv in curves:
            full = [a + np.array([0.0, s0]) for a in split_parts(cv)]
            clipped = []
            for a in full:
                clipped.extend(clip_part_depth(a, y0, y1))
            if not clipped or parts_length(clipped) == 0:
                continue
            pieces.append({"full": full, "clip": clipped})
        match = stitch(prev, pieces, y0 - halo, y0 + halo, stitch_f) if c > 0 else {}
        for j, pc in enumerate(pieces):
            if j in match:
                pc["id"] = prev[match[j]]["id"]
            else:
                pc["id"] = next_id
                next_id += 1
            chains.setdefault(pc["id"], []).append(pc["clip"])
        prev = pieces
    out = []
    for chain_parts in chains.values():
        length = sum(parts_length(p) for p in chain_parts)
        out.append((length, assemble(chain_parts)))
    out.sort(key=lambda t: -t[0])
    keep, tot = [], 0
    for _, cv in out[:max_curves]:
        n = sum(1 for p in cv if p is not None)
        if tot + n > MAX_POINTS:
            continue
        tot += n
        keep.append(cv)
    return keep
