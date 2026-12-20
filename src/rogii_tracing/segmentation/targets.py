"""Turn instance IDs in a crop into direction, proximity and offset targets."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.morphology import skeletonize

KMAX = 64


def orientation_targets(
    inst: np.ndarray, sigma_grad: float = 1.5, sigma_tensor: float = 3.0
) -> np.ndarray:
    """(2, H, W) float32 doubled-angle tangent per instance pixel: (cos 2t, sin 2t), zero where inst == 0.

    Per instance the structure tensor of the smoothed binary mask gives the normal direction n; the tangent is n + 90
    degrees, which in doubled angles is a sign flip of both components. Computed on the instance's bounding box."""
    H, W = inst.shape
    out = np.zeros((2, H, W), np.float32)
    ids = np.unique(inst)
    for k in ids:
        if k == 0:
            continue
        ys, xs = np.nonzero(inst == k)
        pad = int(3 * sigma_tensor) + 2
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
        m = (inst[y0:y1, x0:x1] == k).astype(np.float32)
        if m.shape[0] < 3 or m.shape[1] < 3:
            continue
        g = gaussian_filter(m, sigma_grad)
        gy, gx = np.gradient(g)
        jxx = gaussian_filter(gx * gx, sigma_tensor)
        jyy = gaussian_filter(gy * gy, sigma_tensor)
        jxy = gaussian_filter(gx * gy, sigma_tensor)
        # doubled normal angle: (jxx - jyy, 2 jxy) normalised; the tangent is its negative
        c = jxx - jyy
        s = 2.0 * jxy
        n = np.sqrt(c * c + s * s) + 1e-8
        sel = m > 0
        out[0, y0:y1, x0:x1][sel] = (-c / n)[sel]
        out[1, y0:y1, x0:x1][sel] = (-s / n)[sel]
    return out


def flip_tangent_sign(tang: np.ndarray) -> np.ndarray:
    """A horizontal or vertical flip maps t -> -t, so (cos 2t, sin 2t) -> (cos 2t, -sin 2t)."""
    tang = tang.copy()
    tang[1] = -tang[1]
    return tang


def instance_targets(
    inst: np.ndarray,
    near_px: float = 8.0,
    adj_px: float = 24.0,
    overlap_px: float = 1.5,
    off_radius: float = 12.0,
    offset: bool = True,
    kmax: int = KMAX,
) -> dict:
    """Per-crop targets of the embedding and offset losses from the instance-id raster (H, W) uint8.

    One Euclidean distance transform per instance on its bounding box dilated by max(adj_px, off_radius): the distance of
    every pixel of the box to instance k. From these: `adj` (instance pairs whose pixels come within adj_px), the nearest
    other instance per pixel (`near`, within near_px, instance pixels only), `overlap` (another instance within
    overlap_px: the overwritten crossing pixels) and the count
    of instances within off_radius (offset weight 1.5 where >= 2). The offset target is the vector to the nearest pixel of
    the union of the 1-px skeletons of the instances (scikit-image `skeletonize` on each instance's tight box), for pixels
    within off_radius of it."""
    H, W = inst.shape
    ids = np.unique(inst)
    ids = ids[ids > 0]
    K = len(ids)
    adj_ids = np.zeros(kmax, np.int16)
    adj = np.zeros((kmax, kmax), np.uint8)
    near = np.zeros((H, W), np.uint8)
    overlap = np.zeros((H, W), np.uint8)
    off = np.zeros((2, H, W), np.float32)
    off_w = np.zeros((H, W), np.float32)
    if K == 0:
        return {
            "adj_ids": adj_ids,
            "adj": adj,
            "near": near,
            "overlap": overlap,
            "off": off,
            "off_w": off_w,
        }
    adj_ids[: min(K, kmax)] = ids[:kmax]
    pos = {int(k): i for i, k in enumerate(ids[:kmax])}
    R = int(np.ceil(max(adj_px, off_radius if offset else 0.0))) + 1
    d_other = np.full((H, W), np.inf, np.float32)
    cnt_r = np.zeros((H, W), np.uint8)
    fg = inst > 0
    skel = np.zeros((H, W), bool)
    if offset:
        assert skeletonize is not None, "scikit-image is required for the offset targets"
    for k in ids:
        ys, xs = np.nonzero(inst == k)
        if offset:  # 1-px centreline of this instance on its tight box
            ty0, ty1, tx0, tx1 = (
                max(0, ys.min() - 1),
                min(H, ys.max() + 2),
                max(0, xs.min() - 1),
                min(W, xs.max() + 2),
            )
            skel[ty0:ty1, tx0:tx1] |= skeletonize(inst[ty0:ty1, tx0:tx1] == k)
        y0, y1 = max(0, ys.min() - R), min(H, ys.max() + R + 1)
        x0, x1 = max(0, xs.min() - R), min(W, xs.max() + R + 1)
        sub = inst[y0:y1, x0:x1]
        dk = distance_transform_edt(sub != k).astype(np.float32)
        others = sub != k
        # adjacency: other instances with a pixel within adj_px of k
        close = others & (dk <= adj_px) & (sub > 0)
        if close.any() and int(k) in pos:
            for j in np.unique(sub[close]):
                if int(j) in pos:
                    adj[pos[int(k)], pos[int(j)]] = 1
                    adj[pos[int(j)], pos[int(k)]] = 1
        # nearest other instance per pixel (any pixel; filtered to instance pixels below)
        do = d_other[y0:y1, x0:x1]
        upd = others & (dk < do)
        do[upd] = dk[upd]
        nr = near[y0:y1, x0:x1]
        nr[upd] = k
        if offset:
            cr = cnt_r[y0:y1, x0:x1]
            cr[dk <= off_radius] += 1
    near[~fg | (d_other > near_px)] = 0
    overlap[fg & (d_other <= overlap_px)] = 1
    if offset and skel.any():
        ds, idx = distance_transform_edt(~skel, return_indices=True)
        on = ds <= off_radius
        yy, xx = np.nonzero(on)
        off[0, yy, xx] = idx[0, yy, xx] - yy
        off[1, yy, xx] = idx[1, yy, xx] - xx
        off_w[on] = 1.0
        off_w[on & (cnt_r >= 2)] = 1.5
    return {
        "adj_ids": adj_ids,
        "adj": adj,
        "near": near,
        "overlap": overlap,
        "off": off,
        "off_w": off_w,
    }


def flip_targets(t: dict, axis: int) -> dict:
    """Flip the instance-target planes along `axis` (1 = left-right, 0 = up-down) and fix the offset sign of that axis."""
    out = dict(t)
    sl = (slice(None), slice(None, None, -1)) if axis == 1 else (slice(None, None, -1), slice(None))
    for k in ("near", "overlap", "off_w"):
        out[k] = out[k][sl]
    off = out["off"][(slice(None),) + sl].copy()
    off[axis] = -off[axis]
    out["off"] = off
    return out


def paste_instance(
    im, inst, inz, sim, sinst, sinz, rng, near_lo=3.0, near_hi=24.0, p_near=0.7, min_px=32
):
    """Paste one annotated curve of the source crop (sim, sinst, sinz) into the target crop in place. Returns True if pasted."""
    _H, W = inst.shape
    ids = np.unique(sinst[sinz > 0])
    ids = ids[ids > 0]
    new = int(inst.max()) + 1
    if len(ids) == 0 or new > 250:
        return False
    k = ids[int(rng.integers(len(ids)))]
    ys, xs = np.nonzero((sinst == k) & (sinz > 0))
    if len(ys) < min_px:
        return False
    xpos = (W - 1 - xs) if rng.random() < 0.5 else xs  # mirrored copy half of the time
    tids = np.unique(inst[inz > 0])
    tids = tids[tids > 0]
    if (
        len(tids) and rng.random() < p_near
    ):  # beside an existing curve: near-parallel strand / crossing
        _ty, tx = np.nonzero(inst == tids[int(rng.integers(len(tids)))])
        dx = round(
            np.median(tx)
            - np.median(xpos)
            + rng.choice((-1.0, 1.0)) * rng.uniform(near_lo, near_hi)
        )
    else:
        dx = int(rng.integers(-W // 2, W // 2 + 1))
    nx = xpos + dx
    keep = (nx >= 0) & (nx < W)
    ys, xs, nx = ys[keep], xs[keep], nx[keep]
    keep = inz[ys, nx] > 0
    ys, xs, nx = ys[keep], xs[keep], nx[keep]
    if len(ys) < min_px:
        return False
    im[ys, nx] = sim[ys, xs]
    inst[ys, nx] = new
    return True
