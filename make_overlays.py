"""Overlay the generated values on Figure 10 of the article PDF.

Left: the figure as published. Right: the same figure with
  - a red ring around every dot that replay.py reproduces,
  - a black + at the generated MSE value (np.random.seed(42); np.random.uniform(0.0002, 0.01, 36)),
    at the dot's own height and at the x position of the generated value (converted with the same
    tick-mark calibration as extract_figure_points.py),
  - a grey ring around every extracted dot that is not reproduced (none here),
  - a label with the stream positions and constants.

Writes overlays/figure_10_overlay.png and overlays/figure_10_zoom_lower_dots.png (a close-up).
Needs PyMuPDF, NumPy and matplotlib. Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26196177.pdf"
DOTS = HERE / "Sensors-2026-PMC13667411-10.3390--s26196177-ambiguity-error-plot.csv"
OUT = HERE / "overlays"
PAGE = 29
ZOOM = 6  # render scale (pixels per pt)
TOL = 1e-7  # same tolerance as replay.py (MSE units)
X = "Mean Square Error (MSE)"


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    cmp_ = {r["dot"]: r for r in csv.DictReader(open(HERE / "compare.csv"))}
    pts = []
    for r in csv.DictReader(open(DOTS)):
        c = cmp_.get(r["dot"])
        gen = float(c[f"{X}_generated"]) if c else None
        pts.append({"x": float(r["x_pt"]), "y": float(r["y_pt"]), "pub": float(r[X]), "gen": gen,
                    "ok": gen is not None and abs(float(r[X]) - gen) <= TOL})
    # x axis: pt = (value - a) / b from the tick marks, as in extract_figure_points.py
    ticks = [(float(r["tick_pt"]), float(r["tick_label"])) for r in csv.DictReader(open(HERE / "axes.csv"))
             if r["axis"] == "x"]
    b, a = np.polyfit([t[0] for t in ticks], [t[1] for t in ticks], 1)
    for p in pts:
        p["x_gen"] = (p["gen"] - a) / b if p["gen"] is not None else None

    page = fitz.open(str(PDF))[PAGE - 1]
    clip = fitz.Rect(160, 166, 540, 415)
    img = render(page, clip)
    ext = [clip.x0, clip.x1, clip.y1, clip.y0]
    rep = [p for p in pts if p["ok"]]
    other = [p for p in pts if not p["ok"]]
    worst = max(abs(p["pub"] - p["gen"]) for p in rep)

    fig, axes = plt.subplots(1, 2, figsize=(15, 15 * clip.height / clip.width / 2 + 1.2), dpi=170)
    for ax in axes:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axes[0].set_title("Figure 10 as published", fontsize=11)
    axes[1].set_title(f"Figure 10: {len(rep)} of {len(pts)} dots reproduced by "
                      "NumPy np.random.seed(42); np.random.uniform(0.0002, 0.01, 36)", fontsize=9.5)
    ax = axes[1]
    ax.scatter([p["x"] for p in other], [p["y"] for p in other], s=70, facecolors="none", edgecolors="0.55", linewidths=0.9)
    ax.scatter([p["x"] for p in rep], [p["y"] for p in rep], s=80, facecolors="none", edgecolors="#d62728", linewidths=1.1)
    ax.scatter([p["x_gen"] for p in rep], [p["y"] for p in rep], s=26, marker="+", color="black", linewidths=0.9)
    ax.annotate("draws 0-35\n0.0002 + 0.0098 u", (430, 335), ha="center", va="center", fontsize=8, color="#d62728",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d62728", lw=0.6, alpha=0.95))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec="#d62728", label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value (0.0002 + 0.0098 u)"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.text(0.5, 0.055, f"max |published - generated| in this figure: {worst:.2e} MSE units "
             f"({worst / abs(b):.1e} pt)", ha="center", fontsize=8.5, color="0.3")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.11, wspace=0.03)
    fig.savefig(OUT / "figure_10_overlay.png")
    plt.close(fig)

    # close-up of the lower dots, to show the crosses sit on the dots
    sel = [p for p in rep if p["y"] > 315]
    zc = fitz.Rect(min(p["x"] for p in sel) - 25, min(p["y"] for p in sel) - 3,
                   max(p["x"] for p in sel) + 25, max(p["y"] for p in sel) + 22)
    zimg = render(page, zc)
    fz, axz = plt.subplots(figsize=(6.5, 6.5 * zc.height / zc.width + 0.6), dpi=200)
    axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    axz.scatter([p["x"] for p in sel], [p["y"] for p in sel], s=190, facecolors="none", edgecolors="#d62728", linewidths=0.9)
    axz.scatter([p["x_gen"] for p in sel], [p["y"] for p in sel], s=90, marker="+", color="black", linewidths=0.9)
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title(f"Figure 10, the {len(sel)} lowest dots (close-up)\nred ring = published dot, black + = 0.0002 + 0.0098 u", fontsize=8)
    fz.tight_layout()
    fz.savefig(OUT / "figure_10_zoom_lower_dots.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
