"""Render the README example or a local comparison of a scan and its predictions.

The default mode creates every pixel from a fixed seed and calls the skeleton
tracer. File inputs always render under outputs/, away from public figures.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

from rogii_tracing.tracing import skeleton
from rogii_tracing.tracing.depth import clip_part_depth, split_parts

ROOT = Path(__file__).resolve().parents[1]
HEIGHT = 1000
WIDTH = 1696
# Distinct lightness and a white separation stroke help at intersections.
PALETTE = ("#00836B", "#0066BC", "#D84D00", "#8150AF", "#B62E6B", "#008BB4", "#936000")
INK = "#102941"
FRAME = "#FFB832"
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def font(size, bold=True):
    """Use a bundled typeface so the lettering is independent of system fonts."""
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), size)


def synthetic_log():
    """Simulate paper, a depth ruler, printed grid, shaded bands and seven signals."""
    rng = np.random.default_rng(8143)
    y = np.arange(HEIGHT)

    def noise(sigma):
        v = gaussian_filter1d(rng.standard_normal(HEIGHT), sigma)
        return v / v.std()

    def wiggles():
        return 17 * noise(17) + 6 * noise(5) + 1.7 * noise(1.7)

    # Keep two long sloping runs around the primary crossing.
    offset = y - 463
    fade = 1 - np.exp(-((offset / 92) ** 2))
    cross = 134 * np.tanh(offset / 83)
    step = 104 * np.tanh((y - 643) / 64)
    paths = [
        154 + 30 * np.sin(y / 57) + wiggles(),
        460 + cross + 1.5 * fade * wiggles() + 3.5 * np.sin(y / 9) + 2 * np.sin(y / 4),
        460 - cross + 1.5 * fade * wiggles() + 3.5 * np.cos(y / 11) - 2 * np.sin(y / 4),
        1021 + 20 * np.sin(y / 60) + wiggles(),
        1304 + step + wiggles(),
        1304 - step + wiggles(),
        1572 + 19 * np.cos(y / 43) + wiggles(),
    ]
    paper = Image.new("RGB", (WIDTH, HEIGHT), "#FAF9F2")
    draw = ImageDraw.Draw(paper)
    for left, right in ((20, 760), (936, 1676)):
        for idx, x in enumerate(range(left, right + 1, 37)):
            if x < right:
                draw.line((x + 18, 0, x + 18, HEIGHT), fill="#C1C1B8", width=1)
            draw.line(
                (x, 0, x, HEIGHT),
                fill="#555652" if idx % 5 == 0 else "#92958F",
                width=3 if idx % 5 == 0 else 1,
            )
        for row in range(0, HEIGHT, 20):
            draw.line(
                (left, row, right, row),
                fill="#545552" if row % 100 == 0 else "#91958F",
                width=3 if row % 100 == 0 else 1,
            )
        for edge in (left, right):
            draw.line((edge, 0, edge, HEIGHT), fill="#242F33", width=5)
    for row in range(0, HEIGHT, 20):
        tick = 29 if row % 100 == 0 else 12
        for edge, sign in ((760, 1), (936, -1)):
            draw.line((edge, row, edge + tick * sign, row), fill="#323737", width=3)
    for row in range(100, HEIGHT, 200):
        draw.text((848, row), str(7530 + row // 10), font=font(39), fill="#20323B", anchor="mm")
    page = np.array(paper, dtype=float)
    xx = np.arange(WIDTH)[None, :]
    yy = y[:, None]
    shade = ((xx > 20) & (xx < paths[0][:, None])) | (
        (xx > paths[3][:, None]) & (xx < paths[4][:, None])
    )
    page[shade] *= 0.86
    page[shade & ((xx + 2 * yy) % 9 < 2)] *= 0.78
    paper = Image.fromarray(page.astype(np.uint8))
    mask = Image.new("L", paper.size)
    draw, truth = ImageDraw.Draw(paper), ImageDraw.Draw(mask)
    inks = ("#24313C", "#1D3143", "#222933", "#794887", "#1A4597", "#AE282B", "#343833")
    for idx, (path, ink) in enumerate(zip(paths, inks)):
        visible = np.ones(HEIGHT, bool)
        if idx == 0:
            visible[594:635] = False
        if idx in (3, 6):
            visible = (y % 42) < 30
        for start, end in np.flatnonzero(np.diff(np.r_[False, visible, False])).reshape(-1, 2):
            points = list(zip(np.rint(path[start:end]).astype(int).tolist(), range(start, end)))
            draw.line(points, fill=ink, width=5)
            truth.line(points, fill=255, width=5)
    grain = rng.normal(0, 4.2, (HEIGHT, WIDTH, 1)) + rng.normal(0, 1.3, (HEIGHT, 1, 1))
    scan = Image.fromarray(np.clip(np.asarray(paper) + grain, 0, 255).astype(np.uint8))
    return scan, np.asarray(mask) > 0


def trace_synthetic():
    """Use only the supplied foreground mask and synthetic scan to recover geometry."""
    scan, mask = synthetic_log()
    curves = skeleton.trace(
        mask,
        np.asarray(scan),
        {"min_track": 20, "guard": True, "gap_max": 52, "gap_dx0": 44, "jump_join": False},
    )
    return scan, [split_parts(c) for c in curves]


def read_local(scan_path, curves_path, top):
    """Crop a full-width interval and retain all predictions, including explicit gaps."""
    with Image.open(scan_path) as source:
        if top < 0 or top + HEIGHT > source.height:
            raise ValueError("The scan must cover the selected depth interval.")
        scan = source.crop((0, top, source.width, top + HEIGHT)).convert("RGB")
    curves = []
    for curve in json.loads(curves_path.read_text(encoding="utf-8")):
        pieces = [
            fragment - [0, top]
            for segment in split_parts(curve)
            for fragment in clip_part_depth(segment, top, top + HEIGHT - 1)
            if len(fragment) > 1
        ]
        if pieces:
            curves.append(pieces)
    return scan, curves


def plot_panel(scan, curves, region, size, detail=False):
    """Render a scan region with optional high-contrast, identity-coloured predictions."""
    left, top, right, bottom = region
    if not curves:
        return scan.resize(size, Image.Resampling.LANCZOS, box=region)
    factor = 2
    width, height = [s * factor for s in size]
    image = scan.resize((width, height), Image.Resampling.LANCZOS, box=region)
    image = Image.blend(image, Image.new("RGB", image.size, "white"), 0.85)
    draw = ImageDraw.Draw(image)
    scale = np.array([width / (right - left), height / (bottom - top)])
    stroke = factor * (15 if detail else 8)
    for colour, parts in curves:
        for part in parts:
            points = (part - [left, top] + 0.5) * scale
            coords = list(map(tuple, points))
            draw.line(coords, fill="white", width=stroke + factor * 4, joint="curve")
            draw.line(coords, fill=colour, width=stroke, joint="curve")
    return image.resize(size, Image.Resampling.LANCZOS)


def arrow(draw, x, y):
    """Point from the printed paper to the vector reconstruction."""
    draw.polygon(
        [
            (x - 54, y - 10),
            (x + 9, y - 10),
            (x + 9, y - 37),
            (x + 58, y),
            (x + 9, y + 37),
            (x + 9, y + 10),
            (x - 54, y + 10),
        ],
        fill="#69E5CB",
    )


def compose(scan, curves, local=False):
    """Use one full-width view and one aligned crossing detail on each side."""
    curves = sorted(curves, key=lambda parts: parts[0][0, 0])
    palette = (PALETTE[2], PALETTE[1], PALETTE[0], *PALETTE[3:]) if local else PALETTE
    coloured = [(palette[i % len(palette)], parts) for i, parts in enumerate(curves)]
    canvas = Image.new("RGB", (2400, 1200), INK)
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (1200, 57), "From well logs to individual curves", font=font(62), fill="white", anchor="mm"
    )
    width = 1040
    height = round(width * scan.height / scan.width)
    row = 170
    detail_y = 858
    detail_h = 304
    region = (0, 0, *scan.size)
    # The local example highlights the crossing near the left edge.
    cx, cy, span = (0.065 * scan.width, 472, 112) if local else (460, 463, 224)
    rise = span * detail_h / width
    detail = (cx - span / 2, cy - rise / 2, cx + span / 2, cy + rise / 2)
    for side, x in enumerate((64, 1296)):
        label = (
            "Scanned log" if local else "Synthetic log",
            "Out-of-fold predictions" if local else "Traced curves",
        )[side]
        zoom_label = ("Crossing detail", "Separate identities")[side]
        draw.text((x + width / 2, 132), label, font=font(43), fill="#C2D5E4", anchor="mm")
        lines = coloured if side else None
        canvas.paste(plot_panel(scan, lines, region, (width, height)), (x, row))
        bounds = [
            x + detail[0] * width / scan.width,
            row + detail[1] * height / scan.height,
            x + detail[2] * width / scan.width,
            row + detail[3] * height / scan.height,
        ]
        for extra, colour, stroke in ((11, INK, 12), (8, FRAME, 7)):
            draw.rectangle(
                (bounds[0] - extra, bounds[1] - extra, bounds[2] + extra, bounds[3] + extra),
                outline=colour,
                width=stroke,
            )
        draw.text((x + width / 2, 820), zoom_label, font=font(40), fill=FRAME, anchor="mm")
        canvas.paste(plot_panel(scan, lines, detail, (width, detail_h), True), (x, detail_y))
        draw.rectangle(
            (x - 4, detail_y - 4, x + width + 3, detail_y + detail_h + 3), outline=FRAME, width=5
        )
    arrow(draw, 1200, row + height // 2)
    arrow(draw, 1200, detail_y + detail_h // 2)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", type=Path, help="Local full-length scan")
    parser.add_argument("--curves", type=Path, help="Local JSON polylines in scan coordinates")
    parser.add_argument("--top", type=int, help="First row of the 1,000-row section")
    args = parser.parse_args()
    local = any(v is not None for v in vars(args).values())
    if local:
        if any(v is None for v in vars(args).values()):
            parser.error("Provide --scan, --curves and --top together.")
        scan, curves = read_local(args.scan, args.curves, args.top)
        output = ROOT / "outputs" / "hero_real.png"
    else:
        scan, curves = trace_synthetic()
        output = ROOT / "docs" / "figures" / "hero.png"
    output.parent.mkdir(exist_ok=True, parents=True)
    compose(scan, curves, local).save(output)
    print(
        f"Curves: {len(curves)}. Gaps: {sum(len(c) - 1 for c in curves)}. Saved {output.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
