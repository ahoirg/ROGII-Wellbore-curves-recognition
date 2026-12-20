# Parts of the skeleton graph construction and the gap search are adapted from the competition organisers' baseline notebook
# (asimandia/rogii-baseline-unet-2gpu-local, Kaggle, Apache License 2.0).
# Changes: junction pairing, branch absorption, wrap-around jumps and the parallel-trace guard are new.
# See THIRD_PARTY.md.
"""Trace a probability map through junctions, short gaps and wrap-around jumps.

The skeleton tracer was the first custom decoder in the competition.
- The skeleton is cut into chains at junction clusters, but a connected skeleton component is NOT one curve. At every
  junction the incident chain ends are paired by direction continuity (smallest turning angle first, below
  `max_turn`), so two crossing curves stay two curves and one curve crossing another stays whole.
- Short spurs at junctions (skeleton artefacts) are pruned (`spur_len`).
- Gap linking extrapolates the end direction of a strand over the gap before measuring the x distance.
- Wrap-around jumps: a horizontal chain of a few rows and >= `jump_min_dx` columns is a jump
  chain and is paired at its junctions with the vertical chain that arrives from above / leaves downward; strands
  that end and start on the same rows (|dy| <= `jump_dy`) and >= `jump_min_dx` columns apart are joined with a gap
  (`null`), because the annotation treats the curve as one.
- The 300-curve budget keeps the longest strands.

Output format is the baseline's: a list of curves, each a list of [x, y] integer points with `None` between parts.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import approximate_polygon
from skimage.morphology import remove_small_holes, skeletonize

DEFAULTS = {
    "threshold": 0.15,  # probability threshold on the 0..255 map
    "fill_holes": 64,  # pixels; holes in the mask up to this size are filled before skeletonising (0 = off)
    "min_component": 20,  # skeleton pixels; smaller connected components are dropped (baseline MIN_LINK)
    "spur_len": 10,  # chains shorter than this with one free end at a junction are pruned
    "merge_junction_len": 8,  # chains between two junctions up to this length merge the junctions (an X drawn as an H)
    "tangent_len": 15,  # pixels used for the end direction of a chain / strand
    "max_turn": 180.0,  # degrees; largest turning angle for a pairing at a junction (hairpins turn 150-170, so keep it open)
    "pair_rest": True,  # when exactly two ends are left at a junction, pair them whatever the angle (hairpins)
    "stub_len": 40,  # pixels; a chain shorter than this with a free other end is a stub at a junction
    "absorb_len": 100000,  # pixels; a strand left unpaired at a junction and shorter than this is absorbed as a part of the
    # strand that passes through the junction (the baseline absorbs every branch); 0 = never
    "stub_penalty": 180.0,  # degrees added to the pairing cost of a stub, so that real continuations win first
    "jump_dy": 3,  # rows; a jump chain spans at most this many rows, and jump joins tolerate this |dy|
    "jump_min_dx": 100,  # columns; smallest horizontal extent of a jump chain / jump join
    "jump_pair_turn": 40.0,  # degrees; cost assigned to pairing a jump-chain end with a vertical end at a junction
    "gap_max": 1500,  # rows; largest vertical gap bridged by linking (baseline GAP_MAX)
    "gap_overlap": 15,  # rows; a successor may start this many rows above the predecessor's end
    "gap_dx0": 12.0,  # x tolerance of a gap link = gap_dx0 + gap_dx_slope * gap (baseline 12 + 0.06 gap)
    "gap_dx_slope": 0.06,
    "extrapolate": True,  # extrapolate the end direction over the gap before measuring dx
    "col_max": 110.0,  # largest mean-colour distance for a link (baseline COL_MAX)
    "jump_join": True,  # wrap-around joins between strands
    "jump_cost": 3.0,  # base cost of a jump join (gap links cost dx + 0.05 gap + 0.3 colour)
    "min_track": 100,  # skeleton pixels; smaller strands are dropped (baseline MIN_TRACK)
    "max_curves": 300,
    "simplify": 1.0,  # Douglas-Peucker tolerance per chain
    "guard": False,  # merge guard: never union two traces that run side by side (parallel strands are two curves)
    "guard_rows": 16,  # rows per extent sample (row buckets)
    "guard_sep": 8.0,  # pixels; horizontal separation above which a shared sample is "separate"
    "guard_k": 3,  # consecutive separate samples that veto a union
}


def _params(p):
    q = dict(DEFAULTS)
    if p:
        unknown = set(p) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown tracer parameters: {sorted(unknown)}")
        q.update(p)
    return q


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb
        return ra != rb


def _extents(pts, rows):
    """{row bucket: (left, right)} of a point array (x, y): the horizontal extent of the trace per `rows` rows."""
    if len(pts) == 0:
        return {}
    b = (pts[:, 1] // rows).astype(np.int64)
    order = np.argsort(b, kind="stable")
    bs, xs_ = b[order], pts[order, 0]
    cuts = np.flatnonzero(np.diff(bs)) + 1
    out = {}
    for key, grp in zip(bs[np.r_[0, cuts]], np.split(xs_, cuts)):
        out[int(key)] = (float(grp.min()), float(grp.max()))
    return out


def _merge_ext(a, b):
    out = dict(a)
    for k, (l, r) in b.items():
        if k in out:
            out[k] = (min(out[k][0], l), max(out[k][1], r))
        else:
            out[k] = (l, r)
    return out


def _conflict(a, b, sep, k):
    """True when the two traces run side by side: in `k` consecutive shared row buckets their extents are more than
    `sep` pixels apart horizontally (the ParallelTraceGuard rule of Aeterna Data AI ML Research)."""
    if k <= 0 or not a or not b:
        return False
    shared = sorted(set(a) & set(b))
    run, prev = 0, None
    for key in shared:
        al, ar = a[key]
        bl, br = b[key]
        separate = max(bl - ar, al - br) > sep
        run = (
            run + 1
            if (separate and prev is not None and key == prev + 1)
            else (1 if separate else 0)
        )
        prev = key
        if run >= k:
            return True
    return False


def _unit(v):
    n = math.hypot(v[0], v[1])
    return (v[0] / n, v[1] / n) if n > 0 else (0.0, 1.0)


def _turn_deg(d_out_a, d_out_b):
    """Turning angle (degrees) when a curve leaves chain a along d_out_a and continues into chain b (whose end
    direction d_out_b points towards a): 0 for a straight continuation, 180 for a U-turn."""
    c = -(d_out_a[0] * d_out_b[0] + d_out_a[1] * d_out_b[1])
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _two_slots(n, u, v, take_v, label_v):
    """For every node u, the labels of up to two distinct neighbours v (where take_v[v]) as two arrays (-1 = none)."""
    m = take_v[v]
    u, lab = u[m], label_v[v[m]]
    if len(u) == 0:
        return np.full(n, -1), np.full(n, -1)
    o = np.lexsort((lab, u))
    u, lab = u[o], lab[o]
    first = np.r_[True, (u[1:] != u[:-1]) | (lab[1:] != lab[:-1])]  # distinct (u, label) pairs
    u, lab = u[first], lab[first]
    start = np.r_[True, u[1:] != u[:-1]]
    slot = np.arange(len(u)) - np.maximum.accumulate(np.where(start, np.arange(len(u)), 0))
    s1 = np.full(n, -1)
    s2 = np.full(n, -1)
    s1[u[slot == 0]] = lab[slot == 0]
    s2[u[slot == 1]] = lab[slot == 1]
    return s1, s2


def skeleton_graph(mask):
    """Skeleton pixels (ys, xs), undirected 8-neighbour edges (a, b) as index arrays, degrees."""
    ys, xs = np.nonzero(skeletonize(mask))
    n = len(ys)
    if n == 0:
        return ys, xs, np.zeros(0, int), np.zeros(0, int), np.zeros(0, int)
    H, W = mask.shape
    key = ys.astype(np.int64) * W + xs
    ea, eb = [], []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ok = (xs + dx >= 0) & (xs + dx < W) & (ys + dy < H)
        nk = key[ok] + dy * W + dx
        pos = np.searchsorted(key, nk)
        pos[pos >= n] = n - 1
        hit = key[pos] == nk
        ea.append(np.flatnonzero(ok)[hit])
        eb.append(pos[hit])
    a = np.concatenate(ea)
    b = np.concatenate(eb)
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    return ys, xs, a, b, deg


class _Graph(NamedTuple):
    """Filtered skeleton edges and junction clusters in the original pixel index space."""

    ys: np.ndarray
    xs: np.ndarray
    a: np.ndarray
    b: np.ndarray
    keep: np.ndarray
    is_junction: np.ndarray
    junction_ids: np.ndarray
    centres: np.ndarray
    sizes: np.ndarray
    component_sizes: np.ndarray


def _build_graph(prob, P):
    """Threshold the map, remove small components and label junction clusters."""
    mask = prob if prob.dtype == bool else prob >= round(P["threshold"] * 255)
    if P["fill_holes"]:
        mask = remove_small_holes(mask, max_size=int(P["fill_holes"]) - 1)
    ys, xs, a, b, deg = skeleton_graph(mask)
    n = len(ys)
    if n < P["min_component"]:
        return None
    # connected components of the skeleton; drop the small ones
    ncomp, comp = connected_components(
        coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False
    )
    csize = np.bincount(comp, minlength=ncomp)
    keep_px = csize[comp] >= P["min_component"]
    ekeep = keep_px[a] & keep_px[b]
    a, b = a[ekeep], b[ekeep]
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    isj = deg >= 3
    # junction clusters
    jj = isj[a] & isj[b]
    njunc, jlab = connected_components(
        coo_matrix((np.ones(jj.sum(), np.int8), (a[jj], b[jj])), shape=(n, n)), directed=False
    )
    jid = np.where(isj, jlab, -1)
    # relabel junction ids densely
    if isj.any():
        uniq, jid_d = np.unique(jid[isj], return_inverse=True)
        jid = np.full(n, -1)
        jid[isj] = jid_d
        njunc = len(uniq)
        jsum_x = np.bincount(jid[isj], weights=xs[isj], minlength=njunc)
        jsum_y = np.bincount(jid[isj], weights=ys[isj], minlength=njunc)
        jcnt = np.bincount(jid[isj], minlength=njunc)
        jcentre = np.column_stack([jsum_x / jcnt, jsum_y / jcnt])
    else:
        njunc = 0
        jcentre = np.zeros((0, 2))
        jcnt = np.zeros(0)

    return _Graph(ys, xs, a, b, keep_px, isj, jid, jcentre, jcnt, csize)


def _build_chains(graph, image, P):
    """Walk non-junction pixels in order and record the two attachments of each chain."""
    ys, xs, a, b = graph.ys, graph.xs, graph.a, graph.b
    n = len(ys)
    keep_px, isj, jid = graph.keep, graph.is_junction, graph.junction_ids
    nj = ~isj[a] & ~isj[b]
    chain_graph = csr_matrix((np.ones(nj.sum(), np.int8), (a[nj], b[nj])), shape=(n, n))
    chain_graph = chain_graph + chain_graph.T
    cdeg = np.asarray(chain_graph.sum(1)).ravel()
    _, clab = connected_components(chain_graph, directed=False)
    clab = np.where(isj | ~keep_px, -1, clab)
    # attachments of non-junction pixels to junction clusters (an endpoint pixel may touch two junctions)
    att1, att2 = _two_slots(n, np.concatenate([a, b]), np.concatenate([b, a]), isj, jid)
    # neighbours inside the chain graph (at most two per pixel) and the pixel order along every chain, found by
    # walking all chains at once from their start pixel (vectorised; a BFS per chain costs O(n) each)
    ca, cb = a[nj], b[nj]
    nb1, nb2 = _two_slots(
        n, np.concatenate([ca, cb]), np.concatenate([cb, ca]), np.ones(n, bool), np.arange(n)
    )
    valid = clab >= 0
    order = np.argsort(clab[valid], kind="stable")
    idx_valid = np.flatnonzero(valid)[order]
    labs = clab[idx_valid]
    cuts = np.flatnonzero(np.diff(labs)) + 1
    groups = np.split(idx_valid, cuts)
    starts = np.array([g[cdeg[g] <= 1][0] if (cdeg[g] <= 1).any() else g[0] for g in groups])
    pos = np.full(n, -1, np.int64)
    cur = starts
    prev = np.full(len(cur), -1)
    t = 0
    while len(cur):
        pos[cur] = t
        n1, n2 = nb1[cur], nb2[cur]
        nxt = np.where(n1 != prev, n1, n2)
        nxt = np.where((nxt >= 0) & (pos[np.maximum(nxt, 0)] == -1), nxt, -1)
        keep = nxt >= 0
        prev, cur = cur[keep], nxt[keep]
        t += 1
    img = image
    chains = []  # dict: pts (k,2) float [x,y] ordered, j0, j1 (junction at start/end or -1), colour, is_jump
    for g in groups:
        seq = g[np.argsort(pos[g], kind="stable")] if len(g) > 1 else g
        pts = np.column_stack([xs[seq], ys[seq]]).astype(float)
        p0, p1 = int(seq[0]), int(seq[-1])
        if len(seq) == 1:
            j0, j1 = att1[p0], att2[p0]
        else:
            j0, j1 = att1[p0], att1[p1]
        col = img[ys[seq], xs[seq]].astype(float).mean(0)
        yr = pts[:, 1].max() - pts[:, 1].min()
        xr = pts[:, 0].max() - pts[:, 0].min()
        chains.append(
            {
                "pts": pts,
                "j0": int(j0),
                "j1": int(j1),
                "colour": col,
                "is_jump": (yr <= P["jump_dy"] and xr >= P["jump_min_dx"]),
                "n": len(seq),
                "alive": True,
            }
        )

    return chains


def _merge_junctions(chains, graph, P):
    """Collapse short connectors into junctions and remap the attached chain ends."""
    jcentre, jcnt = graph.centres, graph.sizes
    njunc = len(jcnt)
    # merge junction clusters connected by a short chain (a crossing of thick lines skeletonises as an H, not an X)
    if njunc:
        juf = _UF(njunc)
        for c in chains:
            if c["j0"] >= 0 and c["j1"] >= 0 and c["n"] <= P["merge_junction_len"]:
                if c["j0"] != c["j1"]:
                    juf.union(c["j0"], c["j1"])
                c["alive"] = False  # the connector (or a tiny loop) becomes part of the junction
        roots = {}
        jmap = np.zeros(njunc, int)
        for j in range(njunc):
            jmap[j] = roots.setdefault(juf.find(j), len(roots))
        nj_new = len(roots)
        jsx = np.bincount(jmap, weights=jcentre[:, 0] * jcnt, minlength=nj_new)
        jsy = np.bincount(jmap, weights=jcentre[:, 1] * jcnt, minlength=nj_new)
        jw = np.bincount(jmap, weights=jcnt, minlength=nj_new)
        jcentre = np.column_stack([jsx / jw, jsy / jw])
        for c in chains:
            if c["j0"] >= 0:
                c["j0"] = int(jmap[c["j0"]])
            if c["j1"] >= 0:
                c["j1"] = int(jmap[c["j1"]])

    return jcentre


def _prune_spurs(chains, P):
    """Deactivate short, free-ended branches except wrap-around jumps."""
    for c in chains:
        if c["n"] < P["spur_len"] and ((c["j0"] >= 0) != (c["j1"] >= 0)) and not c["is_jump"]:
            c["alive"] = False


def _end_direction(pts, side, tangent_len):
    """Estimate an outward tangent from the first or last points of a chain."""
    k = min(len(pts) - 1, tangent_len)
    if k < 1:
        return None
    if side == 0:
        v = pts[0] - pts[k]
    else:
        v = pts[-1] - pts[-1 - k]
    return _unit((float(v[0]), float(v[1])))


def _junction_ends(chains, jcentre, tangent_len):
    """Collect live endpoints and directions for each junction."""
    njunc = len(jcentre)
    ends_at = [[] for _ in range(njunc)]
    for ci, c in enumerate(chains):
        if not c["alive"]:
            continue
        for side, j in ((0, c["j0"]), (1, c["j1"])):
            if j >= 0:
                d = _end_direction(c["pts"], side, tangent_len)
                if d is None:  # single pixel: direction from the junction centre through the pixel
                    p = c["pts"][0]
                    other = c["j1"] if side == 0 else c["j0"]
                    if other >= 0 and other != j:
                        d = _unit(
                            (jcentre[j][0] - jcentre[other][0], jcentre[j][1] - jcentre[other][1])
                        )
                    else:
                        d = _unit((jcentre[j][0] - p[0], jcentre[j][1] - p[1]))
                ends_at[j].append((ci, side, d))

    return ends_at


def _pair_junctions(chains, ends_at, P, guard_on, cext, vetoes):
    """Pair compatible ends by increasing turn cost, preserving ties in scan order."""
    njunc = len(ends_at)
    pair_of = {}  # (ci, side) -> (cj, side_j, junction)
    ends_hist = {}
    turn2 = []
    for j in range(njunc):
        E = ends_at[j]
        ends_hist[len(E)] = ends_hist.get(len(E), 0) + 1
        if len(E) < 2:
            continue
        if len(E) == 2 and not (chains[E[0][0]]["is_jump"] or chains[E[1][0]]["is_jump"]):
            turn2.append(_turn_deg(E[0][2], E[1][2]))
        cand = []

        def is_stub(ci, si):
            """A short chain whose other end is free: a skeleton artefact at a thick tip, not a continuation."""
            c = chains[ci]
            other = c["j1"] if si == 0 else c["j0"]
            return other < 0 and c["n"] < P["stub_len"]

        for x in range(len(E)):
            for y in range(x + 1, len(E)):
                ci, si, di = E[x]
                cj, sj, dj = E[y]
                if ci == cj:
                    continue
                ji, jj_ = chains[ci]["is_jump"], chains[cj]["is_jump"]
                if ji and jj_:  # two pieces of one jump segment cut by a crossing curve
                    cost = _turn_deg(di, dj)
                    if cost > P["max_turn"]:
                        continue
                elif ji or jj_:
                    dv = dj if ji else di  # direction of the vertical (non-jump) end
                    if abs(dv[1]) < 0.5:
                        continue
                    cost = P["jump_pair_turn"]
                else:
                    cost = _turn_deg(di, dj)
                    if cost > P["max_turn"]:
                        continue
                if is_stub(ci, si) or is_stub(cj, sj):
                    cost += P["stub_penalty"]
                if (
                    guard_on
                    and len(E) >= 3
                    and _conflict(cext(ci), cext(cj), P["guard_sep"], P["guard_k"])
                ):
                    vetoes["pair"] += (
                        1  # the two chains run side by side: a touch, not a continuation
                    )
                    continue
                cand.append((cost, x, y))
        cand.sort()
        used = set()
        for cost, x, y in cand:
            if x in used or y in used:
                continue
            ci, si, _ = E[x]
            cj, sj, _ = E[y]
            used.add(x)
            used.add(y)
            pair_of[(ci, si)] = (cj, sj, j)
            pair_of[(cj, sj)] = (ci, si, j)
        # exactly two ends left (a hairpin, or a junction that only a pruned spur made): they continue each other
        # whatever the angle, as in the baseline where a component is one curve
        rest = [x for x in range(len(E)) if x not in used]
        if len(rest) == 2 and P["pair_rest"]:
            ci, si, _ = E[rest[0]]
            cj, sj, _ = E[rest[1]]
            if ci != cj:
                pair_of[(ci, si)] = (cj, sj, j)
                pair_of[(cj, sj)] = (ci, si, j)

    return pair_of, ends_hist, turn2


def _build_strands(chains, pair_of, jcentre, tangent_len, guard_on, cext):
    """Follow paired chains from a free end or loop break to build each strand."""
    nch = len(chains)
    visited = [False] * nch
    strands = []  # list of dict: parts [list of (pts, insert_junction_point_before)], pixel count, colour, first/last pts and dirs
    for ci in range(nch):
        if visited[ci] or not chains[ci]["alive"]:
            continue
        # find a chain in this strand with a free end by walking backwards from ci's start
        cur, side = ci, 0
        seen = {ci}
        while (cur, side) in pair_of:
            nxt, sn, _ = pair_of[(cur, side)]
            if nxt in seen:
                break  # loop
            seen.add(nxt)
            cur, side = nxt, 1 - sn  # enter nxt at sn, continue to its other end
        # now (cur, side) is a free end (or a loop break): walk forward from the other side of cur
        seq = []
        c, enter = cur, side  # start at 'cur' leaving from the end opposite to 'enter'
        total = 0
        colw = np.zeros(3)
        while True:
            visited[c] = True
            pts = chains[c]["pts"] if enter == 0 else chains[c]["pts"][::-1]
            seq.append((c, pts))
            total += chains[c]["n"]
            colw += chains[c]["colour"] * chains[c]["n"]
            out_side = 1 - enter
            if (c, out_side) not in pair_of:
                break
            nxt, sn, j = pair_of[(c, out_side)]
            if visited[nxt]:
                break
            seq.append(("J", jcentre[j]))
            c, enter = nxt, sn
        poly_pts = []
        for item in seq:
            if item[0] == "J":
                poly_pts.append(("J", item[1]))
            else:
                poly_pts.append(("C", item[1]))
        first = seq[0][1][0]
        last = seq[-1][1][-1]
        # end directions of the strand (pointing out), from the first / last chains
        d_first = _end_direction(seq[0][1], 0, tangent_len) or (0.0, -1.0)
        d_last = _end_direction(seq[-1][1], 1, tangent_len) or (0.0, 1.0)
        ext = {}
        if guard_on:
            for item in seq:
                if item[0] != "J":
                    ext = _merge_ext(ext, cext(item[0]))
        strands.append(
            {
                "parts": poly_pts,
                "n": total,
                "colour": colw / max(total, 1),
                "first": first,
                "last": last,
                "d_first": d_first,
                "d_last": d_last,
                "chains": [item[0] for item in seq if item[0] != "J"],
                "ext": ext,
            }
        )

    return strands


def _absorb_branches(strands, ends_at, pair_of, P, guard_on, vetoes):
    """Attach short unpaired branches to a strand passing through their junction."""
    ns = len(strands)
    njunc = len(ends_at)
    host = list(range(ns))

    def find_host(x):
        while host[x] != x:
            host[x] = host[host[x]]
            x = host[x]
        return x

    if P["absorb_len"] > 0:
        chain_strand = {}
        for si_, s in enumerate(strands):
            for cid in s["chains"]:
                chain_strand[cid] = si_
        for j in range(njunc):
            E = ends_at[j]
            through = [
                chain_strand[ci]
                for ci, side, _ in E
                if (ci, side) in pair_of and ci in chain_strand
            ]
            if not through:
                continue
            for ci, side, _ in E:
                if (ci, side) in pair_of or ci not in chain_strand:
                    continue
                sf = find_host(chain_strand[ci])
                st_ = find_host(through[0])
                if sf != st_ and strands[sf]["n"] < P["absorb_len"]:
                    if guard_on and _conflict(
                        strands[sf]["ext"], strands[st_]["ext"], P["guard_sep"], P["guard_k"]
                    ):
                        vetoes["absorb"] += 1
                        continue
                    host[sf] = st_
                    if guard_on:
                        strands[st_]["ext"] = _merge_ext(strands[st_]["ext"], strands[sf]["ext"])
        absorbed = {}
        for si_ in range(ns):
            h = find_host(si_)
            if h != si_:
                absorbed.setdefault(h, []).append(si_)
        for h, lst in absorbed.items():
            for si_ in lst:
                strands[h]["extra"] = strands[h].get("extra", []) + [strands[si_]["parts"]]
                strands[h]["n"] += strands[si_]["n"]
        active = [si_ for si_ in range(ns) if find_host(si_) == si_]
        strands = [strands[si_] for si_ in active]

    return strands


def _link_candidates(strands, P):
    """Orient strands by depth and rank possible gap and wrap-around links."""
    ns = len(strands)
    # orient every strand top -> bottom
    for s in strands:
        if s["first"][1] > s["last"][1]:
            s["parts"] = [(k, (v[::-1] if k == "C" else v)) for k, v in s["parts"][::-1]]
            s["first"], s["last"] = s["last"], s["first"]
            s["d_first"], s["d_last"] = s["d_last"], s["d_first"]
    ty = np.array([s["first"][1] for s in strands])
    tx = np.array([s["first"][0] for s in strands])
    by = np.array([s["last"][1] for s in strands])
    bx = np.array([s["last"][0] for s in strands])
    colour = np.array([s["colour"] for s in strands])
    dl = np.array([s["d_last"] for s in strands])
    cand = []
    by_top = np.argsort(ty)
    tys = ty[by_top]
    for i in range(ns):
        lo = np.searchsorted(tys, by[i] - P["gap_overlap"])
        hi = np.searchsorted(tys, by[i] + P["gap_max"], side="right")
        js = by_top[lo:hi]
        js = js[js != i]
        if len(js) == 0:
            continue
        gap = np.maximum(ty[js] - by[i], 0)
        if P["extrapolate"] and abs(dl[i][1]) > 0.3:
            slope = dl[i][0] / dl[i][1]
            slope = max(-3.0, min(3.0, slope))
            x_pred = bx[i] + slope * np.minimum(gap, 200)  # extrapolate at most 200 rows
        else:
            x_pred = np.full(len(js), bx[i])
        dx = np.abs(tx[js] - x_pred)
        dx_raw = np.abs(tx[js] - bx[i])
        cd = np.linalg.norm(colour[js] - colour[i], axis=1)
        tol = P["gap_dx0"] + P["gap_dx_slope"] * gap
        m = (np.minimum(dx, dx_raw) <= tol) & (cd <= P["col_max"])
        for j, g_, d, c in zip(js[m], gap[m], np.minimum(dx, dx_raw)[m], cd[m]):
            cand.append((d + 0.05 * g_ + 0.3 * c, i, int(j)))
        if P["jump_join"]:
            dy = ty[js] - by[i]
            mj = (np.abs(dy) <= P["jump_dy"]) & (dx_raw >= P["jump_min_dx"]) & (cd <= P["col_max"])
            for j, dyy, c in zip(js[mj], dy[mj], cd[mj]):
                cand.append((P["jump_cost"] + abs(float(dyy)) + 0.3 * c, i, int(j)))
    cand.sort()

    return cand


def _link_strands(strands, cand, P, guard_on, vetoes):
    """Accept at most one predecessor and successor while preventing cycles."""
    uf = _UF(len(strands))
    has_next, has_prev = set(), set()
    succ = {}
    for _, i, j in cand:
        if i in has_next or j in has_prev:
            continue
        ri, rj = uf.find(i), uf.find(j)
        if ri == rj:
            continue
        if guard_on and _conflict(
            strands[ri]["ext"], strands[rj]["ext"], P["guard_sep"], P["guard_k"]
        ):
            vetoes["link"] += 1
            continue
        uf.union(i, j)
        if guard_on:
            strands[uf.find(i)]["ext"] = _merge_ext(strands[ri]["ext"], strands[rj]["ext"])
        has_next.add(i)
        has_prev.add(j)
        succ[i] = j

    return has_prev, succ


def _assemble_tracks(strands, has_prev, succ):
    """Order strands by following links from the start of each track."""
    ns = len(strands)
    tracks = []
    for i in range(ns):
        if i in has_prev:
            continue
        chain_ids = [i]
        while chain_ids[-1] in succ:
            chain_ids.append(succ[chain_ids[-1]])
        tracks.append((sum(strands[k]["n"] for k in chain_ids), chain_ids))

    return tracks


def _polylines(tracks, strands, P):
    """Simplify and join the longest tracks, preserving gaps between parts."""
    tracks = [t for t in tracks if t[0] >= P["min_track"]]
    tracks.sort(key=lambda t: -t[0])
    out = []
    tol = P["simplify"]
    for _, ids in tracks[: P["max_curves"]]:
        cur = []
        first_strand = True
        for k in ids:
            if not first_strand:
                cur.append(None)
            first_strand = False
            part_lists = [strands[k]["parts"]] + strands[k].get("extra", [])
            for q, plist in enumerate(part_lists):
                if q:
                    cur.append(None)
                for kind, v in plist:
                    if kind == "J":
                        cur.append([round(v[0]), round(v[1])])
                    else:
                        pts = approximate_polygon(v, tol) if len(v) > 2 else v
                        cur += np.rint(pts).astype(int).tolist()
        # drop consecutive duplicates
        cleaned = []
        for p in cur:
            if p is not None and cleaned and cleaned[-1] is not None and cleaned[-1] == p:
                continue
            cleaned.append(p)
        # a part needs two points: remove parts of one point
        parts, part = [], []
        for p in cleaned + [None]:
            if p is None:
                if len(part) >= 2:
                    parts.append(part)
                part = []
            else:
                part.append(p)
        if not parts:
            continue
        curve = []
        for q, part in enumerate(parts):
            if q:
                curve.append(None)
            curve += part
        out.append(curve)
    return out


def trace(prob, image, params=None, stats=None):
    """prob: uint8 (H, W) probability map 0..255 (or bool mask); image: (H, W, 3) uint8. Returns the curves.
    stats: optional dict filled with counts for debugging."""
    P = _params(params)
    st = stats if stats is not None else {}

    graph = _build_graph(prob, P)
    if graph is None:
        return []
    chains = _build_chains(graph, image, P)
    if not chains:
        return []
    jcentre = _merge_junctions(chains, graph, P)
    _prune_spurs(chains, P)
    tangent_len = int(P["tangent_len"])
    ends_at = _junction_ends(chains, jcentre, tangent_len)
    guard_on = bool(P["guard"]) and P["guard_k"] > 0
    chain_ext = {}
    vetoes = {"pair": 0, "absorb": 0, "link": 0}

    def cext(ci):
        if ci not in chain_ext:
            chain_ext[ci] = _extents(chains[ci]["pts"], P["guard_rows"])
        return chain_ext[ci]

    pair_of, ends_hist, turn2 = _pair_junctions(chains, ends_at, P, guard_on, cext, vetoes)
    strands = _build_strands(chains, pair_of, jcentre, tangent_len, guard_on, cext)
    if not strands:
        return []
    strands = _absorb_branches(strands, ends_at, pair_of, P, guard_on, vetoes)
    cand = _link_candidates(strands, P)
    has_prev, succ = _link_strands(strands, cand, P, guard_on, vetoes)
    tracks = _assemble_tracks(strands, has_prev, succ)
    st.update(
        skeleton_px=len(graph.ys),
        components=len(graph.component_sizes),
        kept_components=int((graph.component_sizes >= P["min_component"]).sum()),
        junctions=len(jcentre),
        chains=len(chains),
        alive_chains=int(sum(c["alive"] for c in chains)),
        jump_chains=int(sum(c["is_jump"] for c in chains)),
        ends_at_junctions=int(sum(len(e) for e in ends_at)),
        pairs=len(pair_of) // 2,
        strands=len(strands),
        link_candidates=len(cand),
        ends_hist=dict(sorted(ends_hist.items())),
        turn2_quantiles=[round(float(q), 1) for q in np.percentile(turn2, [50, 75, 90, 95])]
        if turn2
        else [],
        turn2_over_max=int(sum(t > P["max_turn"] for t in turn2)),
        links=len(succ),
        guard_vetoes=vetoes,
        tracks_all=len(tracks),
        tracks_small=int(sum(t[0] < P["min_track"] for t in tracks)),
    )

    return _polylines(tracks, strands, P)


def curves_from_prob(prob, image, params=None):
    return trace(prob, image, params)
