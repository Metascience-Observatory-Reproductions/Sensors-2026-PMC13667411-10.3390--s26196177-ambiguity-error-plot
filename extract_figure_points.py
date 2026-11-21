"""Read the 36 plotted dots of Figure 10 (page 29) out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.3390--s26196177.pdf (open access, not redistributed with this repository).
Writes the two CSV files that the other scripts read:

  axes.csv      the tick marks of the figure (PDF coordinate in pt and tick label) for both axes
  <name>.csv    one row per dot, in the order the PDF draws them: PDF x and y (pt) and the values
                read off the two axes (Mean Square Error, Integer Ambiguity)

How it works: every dot is a filled circle (eight Bezier curves, 4.15 pt wide); its centre is the
centre of its bounding box. Each axis is calibrated by least squares from its tick marks (a short
line next to a numeric label): value = a + b * pt. The largest tick residual is printed.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26196177.pdf"
OUT = HERE / "Sensors-2026-PMC13667411-10.3390--s26196177-ambiguity-error-plot.csv"
AXES = HERE / "axes.csv"
PAGE = 29


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    words = page.get_text("words")
    dots, xticks, yticks = [], [], []
    for order, d in enumerate(page.get_drawings(extended=True)):
        if "rect" not in d:
            continue
        r, ops = d["rect"], "".join(it[0] for it in d["items"])
        if d["type"] == "fs" and ops == "c" * 8 and abs(r.width - r.height) < 0.05:
            dots.append((order, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        elif d["type"] == "fs" and ops == "l" and r.width == 0 and 1 < r.height < 4:
            xticks.append(r.x0)
        elif d["type"] == "fs" and ops == "l" and r.height == 0 and 1 < r.width < 4:
            yticks.append(r.y0)
    # tick labels: x labels sit below the tick, y labels left of it
    xcal = []
    for x in xticks:
        lab = [w[4] for w in words if abs((w[0] + w[2]) / 2 - x) < 3 and w[1] > 393
               and re.fullmatch(r"\d\.\d+", w[4])]
        xcal.append((x, float(lab[0])))
    ycal = []
    for y in yticks:
        lab = [w[4] for w in words if abs((w[1] + w[3]) / 2 - y) < 3 and w[2] < 195 and re.fullmatch(r"\d+", w[4])]
        ycal.append((y, float(lab[0])))
    fits = {}
    axes_rows = []
    for name, cal in (("x", xcal), ("y", ycal)):
        pt = np.array([c[0] for c in cal])
        val = np.array([c[1] for c in cal])
        b, a = np.polyfit(pt, val, 1)
        fits[name] = (a, b)
        print(f"{name} axis: {len(cal)} ticks, value = {a:.8f} + {b:.10f} * pt, "
              f"largest tick residual {np.abs(a + b * pt - val).max():.2e}")
        for p, v in cal:
            axes_rows.append({"axis": name, "tick_pt": f"{p:.4f}", "tick_label": f"{v:g}"})
    rows = []
    for i, (order, x, y) in enumerate(dots, 1):
        rows.append({"dot": i, "draw_order": order, "x_pt": f"{x:.5f}", "y_pt": f"{y:.5f}",
                     "Mean Square Error (MSE)": f"{fits['x'][0] + fits['x'][1] * x:.8f}",
                     "Integer Ambiguity": f"{fits['y'][0] + fits['y'][1] * y:.4f}"})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(axes_rows[0]))
        w.writeheader()
        w.writerows(axes_rows)
    print(f"wrote {OUT.name}: {len(rows)} dots; wrote {AXES.name}")


if __name__ == "__main__":
    main()
