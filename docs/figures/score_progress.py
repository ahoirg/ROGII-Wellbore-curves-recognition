"""Public and private score of every submission, read from the table in docs/experiments.md -> score_all.png, score_last_days.png
python docs/figures/score_progress.py"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROW = re.compile(
    r"^\| \**(\d+)\** \| \d\d-\d\d \| \**`\d+`\** \|.*\| \**([\d.]+)\** \| \**([\d.]+)\** \|$",
    re.MULTILINE,
)
rows = ROW.findall((HERE.parent / "experiments.md").read_text(encoding="utf8"))
score = {int(n): float(s) for n, s, _ in rows}  # public, 300 wells
private = {int(n): float(s) for n, _, s in rows}  # private, the other 700 wells
assert sorted(private) == list(range(1, 28))
assert sorted(score) == list(range(1, 28))
BROKEN, PACKAGE, FINAL = (
    5,
    (15, 16),
    (25, 27),
)  # incomplete file; someone else's package; my two finals
own = [n for n in score if n != BROKEN and n not in PACKAGE]
prev = {n: own[i - 1] for i, n in enumerate(own) if i}
prev[25] = 23  # the file each submission was built on; 25 was built on 23
BLUE, GREEN, ORANGE, INK, MUTED, GRID, BG = (
    "#257de0",
    "#1b9e5a",
    "#f47230",
    "#191919",
    "#666666",
    "#e1e1e1",
    "#ffffff",
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def base(lo, hi, first, last, title, subtitle):
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=150)
    fig.patch.set_facecolor(BG)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.84, bottom=0.1)
    fig.text(0.02, 0.965, title, fontsize=15.5, fontweight="bold", va="top")
    fig.text(0.02, 0.908, subtitle, fontsize=11, color=MUTED, va="top")
    ax.set_facecolor(BG)
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.set_ylim(lo, hi)
    ax.set_xlim(first - 0.7, last + (0.9 if first == 1 else 1.5))
    ax.set_xticks(range(first, last + 1))
    ax.set_xlabel("Submission number")
    ax.set_ylabel("Score (Curve-PQ)")
    x = [n for n in own if first <= n <= last]
    ax.plot(x, [private[n] for n in x], color=GREEN, lw=1.8, zorder=3)
    ax.scatter(x, [private[n] for n in x], s=26, color=GREEN, edgecolor=BG, lw=1.1, zorder=4)
    ax.plot(x, [score[n] for n in x], color=BLUE, lw=2.2, zorder=3)
    f = [n for n in x if n in FINAL]
    o = [n for n in x if n not in FINAL]
    ax.scatter(o, [score[n] for n in o], s=48, color=BLUE, edgecolor=BG, lw=1.4, zorder=4)
    ax.scatter(
        f + f, [score[n] for n in f] + [private[n] for n in f], s=230, marker="*", color=ORANGE, edgecolor=BG, lw=1.2, zorder=5
    )
    ax.legend(
        handles=[
            Line2D([], [], color=BLUE, marker="o", ms=7, lw=2.2, label="Public, 300 wells"),
            Line2D([], [], color=GREEN, marker="o", ms=5, lw=1.8, label="Private, 700 wells (final)"),
            Line2D([], [], color=ORANGE, marker="*", ms=14, lw=0, label="Selected as final"),
        ],
        loc="lower right",
        bbox_to_anchor=(1, 0.03),
        framealpha=1,
        edgecolor="none",
        facecolor=BG,
        fontsize=11,
    )
    return fig, ax


def jump(ax, n, text, at, ha="left"):
    """Arrow from the score of the file it was built on to submission n, with the gain and what caused it."""
    a, b = score[prev[n]], score[n]
    x = n + 0.0
    ax.plot([prev[n], n], [a, a], color=MUTED, lw=0.9, ls=(0, (3, 3)), zorder=2)
    ax.annotate(
        "",
        (x, b),
        (x, a),
        arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.2, "shrinkA": 0, "shrinkB": 5},
        zorder=6,
    )
    ax.annotate(
        f"{b - a:+.{3 if b - a > 0.02 else 4}f}\n{text}",
        (x, (a + b) / 2),
        at,
        ha=ha,
        va="center",
        fontsize=10,
        linespacing=1.35,
        zorder=7,
        bbox={"fc": BG, "ec": "none", "pad": 1.5},
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8, "shrinkA": 2, "shrinkB": 3},
    )


fig, A = base(
    0.36,
    0.95,
    1,
    27,
    "The two biggest jumps: a new tracer, then retrained detectors",
    "All 27 submissions in order. Arrows: public gain over the file each one was built on.",
)
A.scatter(
    PACKAGE, [score[n] for n in PACKAGE], s=46, facecolor=BG, edgecolor=MUTED, lw=1.6, zorder=4
)
A.scatter([BROKEN], [score[BROKEN]], s=52, marker="x", color=MUTED, lw=1.8, zorder=4)
jump(A, 4, "identity embedding,\nrun-graph tracer, pruning", (4.8, 0.555))
jump(A, 7, "merge guard,\npiece pruning", (8.2, 0.655))
jump(A, 8, "tracing in sections", (5.0, 0.80), "center")
jump(A, 17, "retrained detectors +\nlearned editor", (18.3, 0.80))
A.annotate(
    "incomplete file",
    (BROKEN, score[BROKEN]),
    (5.5, score[BROKEN]),
    va="center",
    fontsize=10,
    color=MUTED,
)
A.annotate(
    "public package\n(reference only)",
    (15, 0.862),
    (13.6, 0.905),
    ha="center",
    va="center",
    fontsize=10,
    color=MUTED,
    bbox={"fc": BG, "ec": "none", "pad": 1.5},
)
A.annotate(
    f"{private[27]:.4f}", (27, private[27]), (27.4, 0.915), ha="right", fontsize=11, fontweight="bold",
    color=GREEN,
)
A.annotate(
    f"{score[27]:.4f}", (27, score[27]), (27.4, 0.855), ha="right", va="top", fontsize=11,
    fontweight="bold", color=BLUE,
)
fig.savefig(HERE / "score_all.png", facecolor=BG)

fig, B = base(
    0.869,
    0.8985,
    17,
    27,
    "After the detectors, every gain was small",
    "Submissions 17 to 27, enlarged scale. Arrows: public gain over the file each one was built on.",
)
jump(B, 18, "ConvNeXt detector", (18.6, 0.8765))
jump(B, 21, "depth selector", (20.0, 0.8885), "center")
jump(B, 25, "median shape,\njoint cuts", (25.1, 0.8812))
jump(B, 26, "consensus of\nfive editors", (26.35, 0.8858))
for n, dx in ((25, -0.2), (27, 0)):
    for val, colour, dy in ((score[n], BLUE, -0.0012 if n == 27 else 0.0006), (private[n], GREEN, 0.0006)):
        B.annotate(
            f"{val:.4f}",
            (n, val),
            (n + dx, val + dy),
            ha="center" if n == 27 else "right",
            fontsize=10.5,
            fontweight="bold",
            color=colour,
        )
fig.savefig(HERE / "score_last_days.png", facecolor=BG)
