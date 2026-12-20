"""Refine selected detector trajectories without filling their gaps."""

import numpy as np

from rogii_tracing.postprocessing.consensus import overlap


def fuse(curves, sources, selected, threshold=0.8):
    """Median of the best agreeing line per detector source.

    curves is a (candidates, samples) array in native x coordinates.
    The indices in selected refer to the detector pool only. Native traces
    are left outside this operation. Use the original lines for all votes
    so that updating one line cannot influence the next.
    """
    lines = np.asarray(curves)
    sources = np.asarray(sources)
    if lines.ndim != 2 or sources.shape != (len(lines),):
        raise ValueError("Expected one source per candidate.")
    result = lines.copy()
    positions = np.where(lines >= 0, lines, np.nan).astype(np.float32)
    for i in set(selected):
        if not 0 <= i < len(lines):
            raise IndexError("Index outside the detector pool.")
        scores = overlap(lines[i : i + 1], lines)[0]
        group = [i]
        for source in np.unique(sources):
            if source == sources[i]:
                continue
            candidates = np.flatnonzero(sources == source)
            best = candidates[scores[candidates].argmax()]
            if scores[best] >= threshold:
                group.append(best)
        if len(group) > 1:
            visible = lines[i] >= 0
            result[i, visible] = np.rint(np.nanmedian(positions[group][:, visible], axis=0))
    return result
