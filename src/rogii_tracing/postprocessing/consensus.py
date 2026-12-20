"""Choose a complete curve set by agreement among editor variants.

A row contains the predicted x positions of a curve at 4-pixel depth
intervals. Negative values mark gaps. This fast same-row approximation
is used for selection only. It is not the official 2-D Curve-PQ score.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def overlap(left, right):
    """Pairwise F at a four-pixel horizontal tolerance, ignoring gaps."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    a, b = left >= 0, right >= 0
    hit = a[:, None] & b[None] & (np.abs(left[:, None] - right[None]) <= 4)
    count = a.sum(1)[:, None] + b.sum(1)[None]
    return 2 * hit.sum(2) / np.maximum(1, count)


def set_agreement(scores):
    """One-to-one matching of curves with F >= 0.5. Empty sets agree."""
    total = sum(scores.shape)
    if total == 0:
        return 1.0
    accepted = np.where(scores >= 0.5, scores, 0)
    i, j = linear_sum_assignment(-accepted)
    return 2 * accepted[i, j].sum() / total


def agreement_matrix(members):
    """Compute each distinct pair once while retaining duplicate instances."""
    if len(members) == 0:
        raise ValueError("Provide at least one editor set.")
    members = [np.asarray(x) for x in members]
    if any(x.ndim != 2 or x.shape[1] != members[0].shape[1] for x in members):
        raise ValueError("Use arrays of shape (curves, samples) on the same depth grid.")
    offsets = np.cumsum([0] + [len(x) for x in members])
    unique, inverse = np.unique(np.concatenate(members), axis=0, return_inverse=True)
    ids = np.split(inverse.ravel(), offsets[1:-1])
    scores = overlap(unique, unique)
    matrix = np.eye(len(members))
    for i, a in enumerate(ids):
        for j, b in enumerate(ids[:i]):
            if np.array_equal(np.sort(a), np.sort(b)):
                score = 1.0
            else:
                score = set_agreement(scores[np.ix_(a, b)])
            matrix[i, j] = matrix[j, i] = score
    return matrix


def select(members):
    """Index of the member with highest mean agreement. Ties favour the first."""
    return int(agreement_matrix(members).mean(axis=1).argmax())
