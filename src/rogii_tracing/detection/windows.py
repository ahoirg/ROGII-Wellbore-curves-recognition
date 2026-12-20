# Adapted from the public ROGII detector package of Matvey Varfolomeev (Kaggle, Apache License 2.0), file 05_detectors/prepare.py.
# Changes: files merged, package imports removed; only the window features and the target builder are kept. Reformatted for this release. No external weights included.
# Notices of the package: Simon Makumi, ROGII U-Net + Pixel Embeddings (encoder layout); Aeterna Data AI ML Research / Moran Zavdi
# (frozen network loader, Apache 2.0).
"""Features and targets of 1,600-row chart windows (1024 x 800)."""

import numpy as np
from PIL import Image

DEPTH = 1600
HEIGHT = 800
WIDTH = 1024
CAPACITY = 24


def image_features(scan, y):
    source = scan.crop((0, y, scan.width, min(scan.height, y + DEPTH))).convert("RGB")
    if source.height < DEPTH:
        padded = Image.new("RGB", (source.width, DEPTH), "white")
        padded.paste(source)
        source = padded
    rgb = np.asarray(source)
    if source.width < WIDTH:
        fine = rgb[
            :,
            np.minimum((np.arange(WIDTH) + 0.5) * source.width / WIDTH, source.width - 1).astype(
                int
            ),
        ]
    else:
        # Select the strongest foreground pixel instead of averaging a colored dash with a white grid.
        score = 255 - rgb.min(2).astype(np.int16) + np.ptp(rgb, axis=2).astype(np.int16)
        edge = np.linspace(0, source.width, WIDTH + 1).astype(int)
        x = edge[:-1]
        best = score[:, x]
        fine = rgb[:, x].copy()
        for offset in range(1, int(np.max(np.diff(edge)))):
            ix = np.minimum(x + offset, edge[1:] - 1)
            better = score[:, ix] > best
            fine[better] = rgb[:, ix][better]
            best = np.maximum(best, score[:, ix])
    a = fine[::2]
    b = fine[1::2]
    score_a = np.ptp(a, axis=2).astype(np.int16) - a.min(2)
    score_b = np.ptp(b, axis=2).astype(np.int16) - b.min(2)
    sharp = np.where((score_a >= score_b)[:, :, None], a, b)
    average = np.asarray(source.resize((WIDTH, HEIGHT), Image.Resampling.BOX))
    return np.concatenate((average, sharp), axis=2)


def paths(annotations):
    output = []
    for curve in annotations:
        segments = []
        begin = 0
        for stop in [i for i, p in enumerate(curve) if p is None] + [len(curve)]:
            if stop - begin >= 2:
                a = np.asarray(curve[begin:stop], np.float32)
                if np.any(np.diff(a[:, 1]) < 0):
                    a = a[np.argsort(a[:, 1], kind="stable")]
                segments.append(a)
            begin = stop + 1
        output.append(segments)
    return output


def targets(instances, zone, y, width, height):
    yy = y + 2 * np.arange(HEIGHT)
    lines = []
    regions = []
    for x0, a, x1, b in zone:
        if a >= y + DEPTH or b <= y:
            continue
        regions.append(
            [
                max(0, (x0 + 0.5) * WIDTH / width - 0.5),
                max(0, (a - y) / 2),
                min(WIDTH - 1, (x1 + 0.5) * WIDTH / width - 0.5),
                min(HEIGHT - 1, (b - y) / 2),
            ]
        )
    if not regions:
        return None
    for segments in instances:
        xx = np.full(HEIGHT, -1, np.float32)
        for p in segments:
            if p[0, 1] > yy[-1] or p[-1, 1] < y:
                continue
            hit = (yy >= p[0, 1]) & (yy <= p[-1, 1])
            if hit.any():
                xx[hit] = np.interp(yy[hit], p[:, 1], p[:, 0])
        known = np.zeros(HEIGHT, bool)
        for x0, a, x1, b in zone:
            known |= (xx >= x0) & (xx <= x1) & (yy >= a) & (yy <= b)
        valid = known & (xx >= 0) & (xx < width) & (yy < height)
        if valid.sum() < 6:
            continue
        xx[valid] = np.clip((xx[valid] + 0.5) * WIDTH / width - 0.5, 0, WIDTH - 1)
        xx[~valid] = -1
        lines.append(xx)
    if not lines or len(lines) > CAPACITY:
        return None
    return np.stack(lines).astype(np.float16), np.asarray(regions, np.float32)
