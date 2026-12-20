"""Build per-window features and apply a learned add, remove or replace policy.

Each training target is the change in one-to-one assignment quality times
half the original count denominator. For inference, pass edit() a callable
that predicts gains by action type. No model files are needed to build tables.
"""

import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment as lsa

from rogii_tracing.tracing.depth import resample, split_parts

WIN, STEPS, KINDS = 1600, 12, ("rem", "add", "rep")


def overlap(positions):
    """Return pairwise four-pixel overlap and mean horizontal distance on shared rows."""
    num_curves = len(positions)
    visible = ~np.isnan(positions)
    filled = np.where(visible, positions, -1e6).astype(np.float32)
    visible_counts = visible.sum(1)
    overlaps = np.zeros((num_curves, num_curves), np.float32)
    distances = np.full((num_curves, num_curves), 999.0, np.float32)
    for row in range(num_curves):
        shared = visible & visible[row]
        deltas = np.abs(filled - filled[row])
        shared_counts = shared.sum(1)
        overlaps[row] = (
            2
            * (shared & (deltas <= 4)).sum(1)
            / np.maximum(1, visible_counts + visible_counts[row])
        )
        distances[row] = np.where(
            shared_counts > 5,
            (np.where(shared, np.minimum(deltas, 999), 0).sum(1) / np.maximum(shared_counts, 1)),
            999,
        )
    return overlaps, distances


NS = 12
NCH = 5 + NS  # Detector channels 0 to 3, base traces in 4, extra detectors from 5.


def join_shift(shift, top):
    """Read extra detector proposals and offset their channel IDs by five."""
    rasters, metadata = shift["win"].get(
        top, (np.zeros((0, 400), np.int16), np.zeros((0, 9), np.float32))
    )[:2]
    metadata = metadata.copy()
    metadata[:, 0] += 5
    return rasters, metadata


def continuity(windows, rasters, height):
    """Insert features from adjacent windows and append well-level counts."""
    ends = {}
    for window, positions in zip(windows, rasters):
        visible = ~np.isnan(positions)
        ends[window["b"]] = (
            [
                np.array(
                    [
                        line[indices[side]]
                        if len(indices := np.flatnonzero(valid))
                        and (indices[0] <= 10 if side == 0 else indices[-1] >= 389)
                        else np.nan
                        for line, valid in zip(positions, visible)
                    ],
                    np.float32,
                )
                for side in (0, -1)
            ],
            window["nb"],
            np.nan_to_num(window["A"][:, 0]),
        )
    for window in windows:
        features = np.full((len(window["A"]), 6), np.nan, np.float32)
        current = ends[window["b"]][0]
        for side, (offset, other) in enumerate(((-1, 1), (1, 0))):
            if window["b"] + offset not in ends:
                continue
            neighbour_ends, base_count, confidence = ends[window["b"] + offset]
            distances = np.abs(current[side][:, None] - neighbour_ends[other][None])
            distances = np.where(np.isnan(distances), 99.0, np.minimum(distances, 99))
            has_endpoint = ~np.isnan(current[side])
            if base_count:
                features[has_endpoint, 3 * side] = distances[has_endpoint, :base_count].min(1)
            if distances.shape[1] > base_count:
                detector_distances = distances[:, base_count:]
                nearest = detector_distances.argmin(1)
                minimum = detector_distances.min(1)
                features[has_endpoint, 3 * side + 1] = minimum[has_endpoint]
                features[has_endpoint, 3 * side + 2] = np.where(
                    minimum <= 8, confidence[base_count:][nearest], 0
                )[has_endpoint]
        window["A"] = np.concatenate(
            (window["A"][:, : CONT.start], features, window["A"][:, CONT.start :]), 1
        )
    base_counts = np.array([window["nb"] for window in windows], float)
    mean_counts = np.array([window["ctx"][[0, 4, 8, 12]].mean() for window in windows])
    for window, count in zip(windows, mean_counts):
        window["ctx"] = np.r_[
            window["ctx"],
            np.median(base_counts),
            np.median(mean_counts),
            count - np.median(mean_counts),
            len(windows),
        ].astype(np.float32)
    return windows


def tables(curves, det, shift=None):
    """Build ordered candidate features for each nonempty 1,600-row window.

    Base polylines use None for gaps. The detector record contains size,
    mode and a win mapping from top row to rasters, metadata and counts.
    """
    if shift is None:
        shift = {"win": {}}
    width, height = det["size"]
    mode = det["mode"]
    pieces = {}
    windows = []
    rasters = []
    for curve_id, curve in enumerate(curves):
        for part in split_parts(curve):
            points = resample(np.asarray(part, float))
            window_ids = (points[:, 1] // WIN).astype(int)
            for window_id in np.unique(window_ids):
                pieces.setdefault(int(window_id), {}).setdefault(curve_id, []).append(
                    points[window_ids == window_id]
                )
    for window_id in range(-(-height // WIN)):
        by_curve = pieces.get(window_id, {})
        ids = sorted(by_curve)
        base_count = len(ids)
        top = window_id * WIN
        detector_x, metadata, counts = det["win"].get(
            top,
            (
                np.zeros((0, 400), np.int16),
                np.zeros((0, 9), np.float32),
                np.zeros((2, 4), np.float32),
            ),
        )
        extra_x, extra_metadata = join_shift(shift, top)
        detector_x, metadata = (
            np.concatenate((detector_x, extra_x)),
            np.concatenate((metadata, extra_metadata)),
        )
        detector_count = len(detector_x)
        num_curves = base_count + detector_count
        if not num_curves:
            continue
        fine = np.full((base_count, WIN), np.nan, np.float32)
        base_x = np.full((base_count, 400), np.nan, np.float32)
        for row, curve_id in enumerate(ids):
            points = np.concatenate(by_curve[curve_id])
            depth = np.clip((points[:, 1] - top).astype(int), 0, WIN - 1)
            for grid, bins in ((fine, depth), (base_x, np.minimum(depth // 4, 399))):
                bin_counts = np.bincount(bins, minlength=grid.shape[1])
                totals = np.bincount(bins, points[:, 0], grid.shape[1])
                grid[row, bin_counts > 0] = totals[bin_counts > 0] / bin_counts[bin_counts > 0]
        visible = ~np.isnan(fine)
        same = np.zeros(base_count)
        for row in range(base_count):
            same[row] = (
                (visible & visible[row] & (np.abs(fine - fine[row]) <= 1)).sum(1)
                / max(1, visible[row].sum())
                >= 0.95
            )[:row].sum()
        positions = np.concatenate(
            (base_x, np.where(detector_x >= 0, detector_x, np.nan).astype(np.float32))
        )
        overlaps, distances = overlap(positions)
        visible = ~np.isnan(positions)
        rows = visible.sum(1)
        sources = np.r_[np.full(base_count, 4), metadata[:, 0]].astype(int)
        features = np.full((num_curves, 14), np.nan, np.float32)
        features[base_count:, :8] = metadata[:, 1:]
        features[:base_count, 13] = same
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            features[:, 8] = rows / 400
            features[:, 9] = np.nanmedian(positions, 1) / width
            features[:, 10] = (np.nanmax(positions, 1) - np.nanmin(positions, 1)) / width
            features[:, 11] = np.nanmean(np.abs(np.diff(positions, axis=1)), 1)
        ends = np.array(
            [
                (indices[0] / 400, 1 - indices[-1] / 400)
                if len(indices := np.flatnonzero(visibility))
                else (1, 1)
                for visibility in visible
            ],
            np.float32,
        )
        support = np.zeros((num_curves, 3 * NCH - 1), np.float32)
        confidence = np.nan_to_num(features[:, 0])
        features[:, 12] = ends[:, 0]
        for channel in range(NCH):
            members = np.flatnonzero(sources == channel)
            if len(members):
                matches = overlaps[:, members].copy()
                matches[np.equal.outer(np.arange(num_curves), members)] = 0
                support[:, channel] = matches.max(1)
                support[:, 2 * NCH - 1 + channel] = (matches >= 0.6).sum(1)
                if channel != 4:
                    support[:, NCH + channel - (channel > 4)] = confidence[members][
                        matches.argmax(1)
                    ]
        keep = np.ones(
            num_curves, bool
        )  # one representative per near-identical group of detector candidates
        for candidate in sorted(
            range(base_count, num_curves), key=lambda candidate: -confidence[candidate]
        ):
            if keep[candidate]:
                indices = np.arange(base_count, num_curves)
                keep[
                    indices[
                        (overlaps[candidate, indices] >= 0.97)
                        & (indices != candidate)
                        & (confidence[indices] <= confidence[candidate])
                    ]
                ] = False
        keep[rows < 10] = False
        keep[:base_count] = True
        ctx = np.r_[
            counts.ravel(),
            width,
            height,
            [mode == scan_mode for scan_mode in ("RGB", "RGBA", "P", "1")],
            base_count,
        ].astype(np.float32)
        rasters.append(positions)
        windows.append(
            {
                "b": window_id,
                "ids": ids,
                "cx": detector_x,
                "A": np.concatenate(
                    (features, ends[:, 1:], support, sources[:, None].astype(np.float32)), 1
                ),
                "O": overlaps.astype(np.float16),
                "D": np.minimum(distances, 999).astype(np.float16),
                "nb": base_count,
                "keep": keep,
                "ctx": ctx,
            }
        )
    return continuity(windows, rasters, height)


CONT = slice(15, 21)
MULT = [
    21 + 2 * NCH - 1 + channel for channel in range(NCH) if channel != 4
]  # number of similar candidates per detector channel


def rel(window, selected):
    """Measure each curve against the selected set, excluding its own match."""
    overlaps, distances = window["O"], window["D"]
    num_curves = len(overlaps)
    relations = np.zeros((num_curves, 7), np.float32)
    if len(selected):
        shared = overlaps[:, selected].astype(np.float32)
        distance = distances[:, selected].astype(np.float32)
        self_match = np.equal.outer(np.arange(num_curves), selected)
        shared = np.where(self_match, 0, shared)
        distance = np.where(self_match, 999, distance)
        ranked = -np.sort(-shared, 1)
        relations[:, 0] = ranked[:, 0]
        relations[:, 1] = ranked[:, 1] if shared.shape[1] > 1 else 0
        relations[:, 2] = (shared >= 0.6).sum(1)
        relations[:, 3] = distance.min(1)
        relations[:, 4] = (distance < 12).sum(1)
        relations[:, 5] = self_match.sum(1)
    relations[:, 6] = len(selected)
    return relations


def q_of(pair_scores, fixed_scores, selected, label_count):
    """Return the optimal assignment score and number of visible predictions."""
    scores = pair_scores[selected]
    scores = scores[~np.isnan(scores[:, 0])] if len(selected) else scores
    scores = np.vstack((fixed_scores, scores))
    prediction_count = len(scores)
    if not prediction_count:
        return 0.0, 0
    rows, cols = lsa(-scores)
    return 2 * float(scores[rows, cols].sum()) / (label_count + prediction_count), prediction_count


def actions(window, selected, label):
    """Build features, index pairs and optional gain targets for each edit type."""
    selected = np.asarray(selected, int)
    features, overlaps, context = window["A"], window["O"], window["ctx"]
    relations = rel(window, selected)
    result = {}
    item_features = np.concatenate((features, relations), 1)
    candidates = np.flatnonzero(window["keep"] & (features[:, -1] != 4))
    confidence = np.nan_to_num(features[:, 0])
    multiplicity = features[:, MULT].max(1)
    removals = [(int(removed), -1) for removed in np.unique(selected)]
    additions = [
        (-1, int(added))
        for added in candidates
        if (relations[added, 0] < 0.9 and relations[added, 5] == 0)
        or multiplicity[added] + 1 > relations[added, 2] + relations[added, 5]
    ]
    replacements = []
    for removed in np.unique(selected):
        shared = overlaps[removed, candidates].astype(float)
        eligible = np.flatnonzero((shared >= 0.2) & (shared < 0.985))
        eligible = eligible[np.argsort(-(confidence[candidates[eligible]] + shared[eligible]))[:6]]
        replacements += [(int(removed), int(added)) for added in candidates[eligible]]
    if label:
        visible = ~np.isnan(window["F"][:, 0])
        removals, additions, replacements = (
            [pair for pair in removals if visible[pair[0]]],
            [pair for pair in additions if visible[pair[1]]],
            [pair for pair in replacements if visible[pair[0]] and visible[pair[1]]],
        )
    for kind, pairs in zip(KINDS, (removals, additions, replacements)):
        if not pairs:
            continue
        removed, added = np.array(pairs).T
        inputs = (
            item_features[removed]
            if kind == "rem"
            else item_features[added]
            if kind == "add"
            else np.concatenate(
                (
                    item_features[removed],
                    item_features[added],
                    item_features[added] - item_features[removed],
                    overlaps[removed, added][:, None],
                    window["D"][removed, added][:, None],
                ),
                1,
            )
        )
        inputs = np.concatenate((inputs, np.repeat(context[None], len(pairs), 0)), 1).astype(
            np.float32
        )
        targets = None
        if label:
            pair_scores, fixed_scores, label_count = window["F"], window["XF"], window["g"]
            score_before, count_before = q_of(pair_scores, fixed_scores, selected, label_count)
            targets = np.zeros(len(pairs), np.float32)
            for row, (remove_id, add_id) in enumerate(pairs):
                updated = list(selected)
                if remove_id >= 0:
                    updated.remove(remove_id)
                if add_id >= 0:
                    updated.append(add_id)
                targets[row] = (
                    (
                        q_of(pair_scores, fixed_scores, np.array(updated, int), label_count)[0]
                        - score_before
                    )
                    * (count_before + label_count)
                    / 2
                )
        result[kind] = (inputs, pairs, targets)
    return result


def edit(windows, predict, tau, pool=None, steps=()):
    """Apply the highest predicted gain above tau and record the requested steps.

    predict(kind, window_indices, features) returns one gain per action.
    """
    selections = [list(range(window["nb"])) for window in windows]
    live = set(range(len(windows)))
    seen = []
    counts = dict.fromkeys(KINDS, 0)
    run = pool.imap_unordered if pool else lambda fn, active, chunksize: map(fn, active)
    for step in range(STEPS):
        if not live:
            break
        active = sorted(live)
        options = dict(
            run(
                _sim, [(index, windows[index], selections[index]) for index in active], chunksize=32
            )
        )
        best = {index: (tau, None, None) for index in active}
        for kind in KINDS:
            eligible = [index for index in active if kind in options[index]]
            if not eligible:
                continue
            gains = predict(
                kind,
                np.repeat(eligible, [len(options[index][kind][1]) for index in eligible]),
                np.concatenate([options[index][kind][0] for index in eligible]),
            )
            offset = 0
            for index in eligible:
                scores = gains[offset : offset + len(options[index][kind][1])]
                offset += len(scores)
                best_index = int(scores.argmax())
                if scores[best_index] > best[index][0]:
                    best[index] = (
                        float(scores[best_index]),
                        kind,
                        options[index][kind][1][best_index],
                    )
        for index in active:
            _, kind, pair = best[index]
            if kind is None:
                live.discard(index)
                continue
            if pair[0] >= 0:
                selections[index].remove(pair[0])
            if pair[1] >= 0:
                selections[index].append(pair[1])
            counts[kind] += 1
            if step in steps:
                seen.append((index, np.array(selections[index], int)))
    return selections, seen, counts


def _sim(job):
    """Collect unlabelled action features and indices for one window."""
    index, window, selected = job
    return index, {
        kind: (values[0], values[1]) for kind, values in actions(window, selected, False).items()
    }
