"""Section joints: rows where one log section ends and the next one starts (repeat section, total depth, scale change). Annotators start new curves there.
candidates(image) returns the candidate rows of a scan and their features. Uses the pixels only."""

import numpy as np

NAMES = [
    "rel_y",
    "line",
    "line_z",
    "white",
    "blank",
    "col_diff",
    "col_corr",
    "col_diff_s",
    "near_corr",
    "phase_a",
    "phase_b",
    "phase_gap",
    "phase_drop",
    "period_ok",
    "edge_step",
    "dens_step",
    "rank_line",
    "rank_col",
    "rank_mix",
    "line_len",
    "width",
    "height",
    "band_diff_med",
    "band_diff_max",
    "margin_line",
]


def _smooth(v, k):
    return np.convolve(v, np.ones(k) / k, "same")


def ink_map(img):
    """0..1 darkness/colour distance from the paper, averaged across blocks of four columns (H x W/4)."""
    a = np.asarray(img)
    if a.ndim == 2:
        a = a[..., None]
    H, W = a.shape[:2]
    w = W // 4
    out = np.empty((H, w), np.float32)
    for y in range(0, H, 2048):
        b = a[y : y + 2048, : w * 4].astype(np.float32)
        d = (255 - b).max(2) / 255
        out[y : y + 2048] = d.reshape(len(d), w, 4).mean(2)
    return out


def _phase(r, y, n=420):
    """Agreement of the periodic horizontal grid across row y: best lag inside the upper part, then the same lag grid continued into the lower part."""
    u, v = r[max(0, y - n - 8) : y - 8], r[y + 8 : y + 8 + n]
    if len(u) < 200 or len(v) < 200:
        return 0, 0, 0, 0, 0

    def per(a):
        a = a - a.mean()
        c = np.correlate(a, a, "full")[len(a) - 1 :]
        c = c / max(c[0], 1e-6) * len(a) / np.arange(len(a), 0, -1)
        lo, hi = 8, min(170, len(a) // 2)
        k = lo + int(np.argmax(c[lo:hi]))
        return k, float(c[k])

    ku, cu = per(u)
    kv, cv = per(v)
    m = min(len(u), len(v))
    a, b = u[-m:] - u[-m:].mean(), v[:m] - v[:m].mean()
    k = ku if cu >= cv else kv
    # distance between aligned samples is m + 16 rows; allow only multiples of the period
    s = (-(m + 16)) % k
    best = -1
    for t in (s - 1, s, s + 1, s - k):
        if abs(t) >= m - 100:
            continue
        p, q = (a[: m - t], b[t:]) if t >= 0 else (a[-t:], b[: m + t])
        best = max(best, float((p * q).sum() / max(np.sqrt((p * p).sum() * (q * q).sum()), 1e-6)))
    return cu, cv, best, (cu + cv) / 2 - best, float(abs(ku - kv) <= 1)


def candidates(img, top=40):
    D = ink_map(img)
    H, w = D.shape
    if H < 400:
        return np.zeros(0, int), np.zeros((0, len(NAMES)), np.float32)
    r = D.mean(1)
    on = D > 0.35
    line = on.mean(1)
    white = (D < 0.04).mean(1)
    C = np.vstack([np.zeros((1, w), np.float64), np.cumsum(D, 0, dtype=np.float64)])

    def blk(a, b):
        a, b = np.clip(a, 0, H), np.clip(b, 0, H)
        return ((C[b] - C[a]) / np.maximum(1, b - a)[:, None]).astype(np.float32)

    ys = np.arange(60, H - 60)
    cd = np.empty(len(ys), np.float32)
    cs = np.empty(len(ys), np.float32)
    cc = np.empty(len(ys), np.float32)
    for s in range(0, len(ys), 4096):
        y = ys[s : s + 4096]
        A, B = blk(y - 60, y - 5), blk(y + 5, y + 60)
        cd[s : s + 4096] = np.abs(A - B).mean(1)
        a, b = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
        cc[s : s + 4096] = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1)).clip(1e-6)
        A, B = blk(y - 14, y - 3), blk(y + 3, y + 14)
        cs[s : s + 4096] = np.abs(A - B).mean(1)
    L = line[ys]
    med = np.array([np.median(line[max(0, y - 800) : y + 800 : 3]) for y in ys[::200]])
    top_l = np.array([np.quantile(line[max(0, y - 800) : y + 800], 0.99) for y in ys[::200]])
    i = np.minimum(np.arange(len(ys)) // 200, len(med) - 1)
    lz = L - top_l[i]
    wb = _smooth((white > 0.97).astype(np.float32), 9)[ys]
    rk = lambda v: np.argsort(np.argsort(-v)) / len(v)
    nz = lambda v: (v - np.median(v)) / max(np.quantile(v, 0.99) - np.median(v), 1e-6)
    mix = nz(cd) + 0.7 * nz(-cc) + 0.5 * np.clip(nz(lz), -1, 3) + 0.7 * wb
    picks = []
    for score, k in ((mix, top // 2), (lz, top // 4), (cd, top // 4), (-cc, top // 4)):
        v = score.copy()
        n = 0
        while n < k and np.isfinite(v.max()):
            j = int(v.argmax())
            n += 1
            v[max(0, j - 40) : j + 41] = -np.inf
            if not any(abs(j - q) < 12 for q in picks):
                picks.append(j)
    # snap every pick to the strongest line or blank row nearby
    out = []
    for j in picks:
        a, b = max(0, j - 14), min(len(ys), j + 15)
        j = a + int(np.argmax(np.clip(lz[a:b], -0.2, 1) * 2 + wb[a:b] + nz(cs)[a:b] * 0.15))
        if j not in out:
            out.append(j)
    rl, rc, rm = rk(lz), rk(cd), rk(mix)
    F = []
    for j in out:
        y = int(ys[j])
        pa = _phase(r, y)
        U, V = D[max(0, y - 300) : y - 5].mean(0), D[y + 5 : y + 300].mean(0)
        run = on[y]
        e = np.flatnonzero(np.diff(np.r_[0, run, 0]))
        ll = (e[1::2] - e[::2]).max() / w if len(e) else 0
        bd = [
            np.abs(D[max(0, y - h) : y - 4].mean(0) - D[y + 4 : y + h].mean(0)).mean()
            for h in (20, 60, 150, 400)
        ]
        F.append(
            [
                y / H,
                L[j],
                lz[j],
                white[y],
                wb[j],
                cd[j],
                cc[j],
                cs[j],
                np.corrcoef(U, V)[0, 1] if U.std() > 0 and V.std() > 0 else 0,
                *pa[:4],
                pa[4],
                abs(U[1:] - U[:-1] - V[1:] + V[:-1]).mean(),
                abs(U.mean() - V.mean()),
                rl[j],
                rc[j],
                rm[j],
                ll,
                w * 4,
                H,
                np.median(bd),
                np.max(bd),
                on[y, : w // 30 + 1].mean(),
            ]
        )
    return ys[out], np.nan_to_num(np.array(F, np.float32))
