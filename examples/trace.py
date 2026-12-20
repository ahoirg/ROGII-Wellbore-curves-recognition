"""Run the early skeleton decoder on three synthetic tracks and draw the result."""

import argparse
from pathlib import Path

import numpy as np

from rogii_tracing.tracing import skeleton
from rogii_tracing.tracing.depth import split_parts


def example():
    """Return a synthetic RGB log, its known mask and the decoded polylines."""
    y, x = np.arange(320), np.arange(300)
    positions = [
        50 + 0.52 * y + 14 * np.sin(y / 36),
        202 - 0.46 * y + 12 * np.cos(y / 29),
        252 + 15 * np.sin(y / 22),
    ]
    strokes = np.stack([np.abs(x - p[:, None]) < 2 for p in positions])
    strokes[2, 128:151] = False
    mask = strokes.any(axis=0)
    image = np.full((*mask.shape, 3), (252, 249, 239), dtype=np.uint8)
    image[::10] = image[:, ::10] = (226, 221, 201)
    image[::50] = image[:, ::50] = (186, 183, 166)
    image[mask] = (38, 42, 48)
    curves = skeleton.trace(mask, image, params={"guard": True, "min_track": 30})
    return image, mask, curves


def plot(image, mask, curves):
    """Compare the synthetic scan and the input to the decoder with its output."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.85))
    fig.subplots_adjust(left=0.027, right=0.973, bottom=0.08, top=0.84, wspace=0.075)
    fig.patch.set_facecolor("#f4f6fa")
    for ax, title in zip(axes, ["Synthetic well log", "Supplied mask", "Traced polylines"]):
        ax.set_title(title, fontsize=14, fontweight="bold", color="#122742", loc="left", pad=13)
        ax.set(xticks=[], yticks=[], xlim=(-0.5, 299.5), ylim=(319.5, -0.5))
        ax.set_aspect("equal")
        for spine in ax.spines.values():
            spine.set_color("#ced7e1")
    axes[0].imshow(image)
    axes[1].imshow(mask, cmap="gray", interpolation="nearest")
    for curve, colour in zip(
        sorted(curves, key=lambda c: c[0][0]), ["#1164ce", "#c65118", "#00816d"]
    ):
        for part in split_parts(curve):
            axes[2].plot(*part.T, color=colour, lw=2.8, solid_capstyle="round")
            axes[2].scatter(*part[[0, -1]].T, color=colour, s=22, zorder=3)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional PNG plot")
    args = parser.parse_args()
    image, mask, curves = example()
    gaps = sum(curve.count(None) for curve in curves)
    print(f"Recovered {len(curves)} curves with {gaps} gap.")
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        plot(image, mask, curves).savefig(args.output, dpi=140)
        print(f"Saved {args.output}")
