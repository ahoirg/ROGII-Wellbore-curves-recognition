"""Regression tests for the actions, agreement rule and per-source fusion."""

import numpy as np

from rogii_tracing.postprocessing import consensus, editor, fusion, sections


def test_one_pair_per_label_and_empty_sets():
    a = np.full((1, 400), 36)
    doubled = np.vstack([a, a])
    empty = a[:0]
    scores = consensus.agreement_matrix([a, doubled, empty, empty])
    assert scores[0, 1] == 2 / 3
    assert scores[1, 2] == 0
    assert scores[2, 3] == 1
    assert consensus.select([a, doubled]) == 0
    assert consensus.select([empty] * 6) == 0


def test_consensus_and_fusion_preserve_gaps():
    a = np.array([[10, 10, 10, 10, -1], [70, 70, 70, 70, 70]])
    b = a[::-1].copy()
    assert consensus.select([a[:1], a, b, b, a, a[1:]]) == 1
    pool = np.array([a[0], [11] * 5, [14] * 5, [13] * 5, [30] * 5])
    result = fusion.fuse(pool, [0, 1, 1, 2, 3], [0])
    # Source 1 contributes one line even though two proposals qualify.
    assert result[0].tolist() == [11, 11, 11, 11, -1]
    assert np.array_equal(result[1:], pool[1:])
    assert pool[0, 0] == 10


def test_editor_learns_the_sign_of_an_addition():
    native = [[[20, 0], [20, 1599]]]
    detector = {
        "size": (160, 1600),
        "mode": "RGB",
        "win": {0: (np.full((1, 400), 80), np.zeros((1, 9)), np.zeros((2, 4)))},
    }
    (w,) = editor.tables(native, detector)
    w.update(F=np.eye(2), XF=np.empty((0, 2)), g=2)
    labels = editor.actions(w, [0], label=True)
    assert labels["add"][2][0] > 0 and labels["rem"][2][0] < 0

    # A fixed policy exercises the same inference interface as a fitted regressor.
    def predict(kind, indices, features):
        return np.full(len(indices), 0.1 if kind == "add" else -0.2)

    selected, _, counts = editor.edit([w], predict, tau=0.03)
    assert selected == [[0, 1]]
    assert counts == {"add": 1, "rem": 0, "rep": 0}


def test_section_boundary_is_among_proposals():
    image = np.full((1200, 320), 255, np.uint8)
    image[::28] = 197
    image[:600, 40:44] = 40
    image[600:, 260:264] = 40
    image[600] = 0
    rows, features = sections.candidates(image)
    assert 600 in rows and features.shape == (len(rows), len(sections.NAMES))
    assert np.isfinite(features).all()
