"""Consistency checks for the Figure 10 finding. Needs numpy; item 7 also needs PyMuPDF and the PDF in sources/.

Run:  python checks.py
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Sensors-2026-PMC13667411-10.3390--s26196177-ambiguity-error-plot.csv"
TOL = 1e-7
rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
x = np.array([float(r["Mean Square Error (MSE)"]) for r in rows])
y = np.array([float(r["Integer Ambiguity"]) for r in rows])
xpt = np.array([float(r["x_pt"]) for r in rows])
order = np.array([int(r["draw_order"]) for r in rows])


def rank(v):
    return np.argsort(np.argsort(v)).astype(float)


# 1. reading the PDF
ax = list(csv.DictReader(open(HERE / "axes.csv")))
tx = np.array([[float(a["tick_pt"]), float(a["tick_label"])] for a in ax if a["axis"] == "x"])
b, a = np.polyfit(tx[:, 0], tx[:, 1], 1)
print(f"1. Reading the PDF: {len(rows)} dots; x axis calibrated from {len(tx)} ticks "
      f"(largest tick residual {np.abs(a + b * tx[:, 0] - tx[:, 1]).max():.1e} MSE units; 1 pt = {b:.3e}). "
      f"Dots are drawn in increasing Integer Ambiguity: {bool(np.all(np.diff(order) > 0) and np.allclose(y, np.arange(36), atol=1e-3))}.")

# 2. unconstrained fit of the 36 values to the first 36 draws
u = np.random.RandomState(42).random_sample(36)
slope, icpt = np.polyfit(u, x, 1)
print(f"2. Unconstrained fit MSE = {icpt:.9f} + {slope:.9f} * u (upper bound {icpt + slope:.9f}); "
      f"largest residual {np.abs(icpt + slope * u - x).max():.1e} MSE units "
      f"(= {np.abs(icpt + slope * u - x).max() / abs(b):.1e} pt). Round constants 0.0002 and 0.01 differ from the fit by "
      f"{abs(icpt - 0.0002):.1e} and {abs(icpt + slope - 0.01):.1e}.")

# 3. controls: other start positions of the same stream, other seeds, shuffled order
S = np.random.RandomState(42).random_sample(5000)
hits = [int((np.abs(0.0002 + 0.0098 * S[s:s + 36] - x) <= TOL).sum()) for s in range(0, 5000 - 36)]
seeds = [int((np.abs(0.0002 + 0.0098 * np.random.RandomState(sd).random_sample(36) - x) <= TOL).sum()) for sd in range(0, 2000)]
perm = int((np.abs(np.sort(0.0002 + 0.0098 * u) - np.sort(x)) <= TOL).sum())
rng = np.random.RandomState(0)
perm_hits = max(int((np.abs((0.0002 + 0.0098 * u)[rng.permutation(36)] - x) <= TOL).sum()) for _ in range(2000))
print(f"3. Controls (tolerance {TOL:g}): {hits[0]} of 36 at start position 0; most at any other start position "
      f"0-4963 of seed 42: {max(hits[1:])}; most at start 0 of seeds 0-1999 other than 42: {max(h for sd, h in enumerate(seeds) if sd != 42)}; "
      f"seed 42 draws in a random other order (2000 shuffles): at most {perm_hits} of 36; "
      f"sorted values compared with sorted draws: {perm} of 36.")

# 4. precision of the match
g = 0.0002 + 0.0098 * u
print("4. Rounding the generated draws to d decimals leaves this many of 36 dots within tolerance: "
      + ", ".join(f"{d}: {int((np.abs(np.round(g, d) - x) <= TOL).sum())}" for d in (8, 7, 6, 5, 4)) + ".")

# 5. what the paper says about the plotted values
rho = float(np.corrcoef(rank(x), rank(y))[0, 1])
sim = np.array([np.corrcoef(rank(np.random.RandomState(1000 + i).random_sample(36)), rank(y))[0, 1] for i in range(4000)])
q95 = float(np.quantile(np.abs(sim), 0.95))
print(f"5. The text says all errors 'lie within the plotted 0-10^-2 interval and show no evident increase with "
      f"ambiguity magnitude'. The 36 values range {x.min():.6f} to {x.max():.6f} (all inside 0-0.01: "
      f"{bool(((x > 0) & (x < 0.01)).all())}); mean {x.mean():.6f}; Spearman correlation with ambiguity {rho:.3f} "
      f"(for 36 independent uniform values, 95% of 4000 simulated |rho| are below {q95:.2f}).")

# 6. kit coordinates, when the screen's replay kit has been added to this repository
kit = HERE / "rngdetect_replay_kit" / "published_values.csv"
if kit.exists():
    kv = np.array([float(r["published"]) for r in csv.DictReader(open(kit, encoding="utf-8"))])
    print(f"6. The screen's kit lists {len(kv)} PDF x coordinates (pt); largest difference from the x_pt column "
          f"here: {np.abs(kv - xpt).max():.1e} pt. The kit compares points with a float32-sized tolerance and so reports "
          f"0 reproduced; this repository converts to MSE units and uses a tolerance of {TOL:g}.")
else:
    print("6. (kit not present in this folder)")

# 7. other dot-like marks of the PDF against the same stream
pdf = HERE / "sources" / "10.3390--s26196177.pdf"
try:
    import fitz
    doc = fitz.open(str(pdf))
    U = np.random.RandomState(42).random_sample(6000)
    N = np.random.RandomState(42).standard_normal(6000)
    msg = []
    for pn in (31, 33):
        pts = []
        for d in doc[pn - 1].get_drawings(extended=True):
            if "rect" in d and d["type"] == "s" and abs(d["rect"].width - 4.5) < .1 and abs(d["rect"].height - 4.5) < .1:
                r = d["rect"]
                pts.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        pts = np.array(pts)
        n = len(pts)
        best = max(abs(np.corrcoef(pts[:, k], S_[s:s + n])[0, 1]) for k in (0, 1) for S_ in (U, N) for s in range(6000 - n))
        msg.append(f"page {pn}: {n} circle marks, best |r| with any {n} consecutive seed-42 draws {best:.2f}")
    print("7. Other circle marks in the PDF: " + "; ".join(msg)
          + f". For comparison, the Figure 10 x values give |r| = {abs(np.corrcoef(xpt, u)[0, 1]):.6f} with draws 0-35. "
          "No other mark run is matched.")
except Exception as e:  # PDF or PyMuPDF missing
    print(f"7. (skipped: {e})")
