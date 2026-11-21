"""Regenerate the 36 plotted "Mean Square Error (MSE)" values of Figure 10 from NumPy's legacy generator.

Paper: "Closed-Loop Integration of Neural Ambiguity, Gravity, and Line-of-Sight Estimators for
GNSS/IMU/SAL Rocket GNC", Sensors 2026, 26(19), 6177. https://doi.org/10.3390/s26196177

The values are the x positions of the 36 dots of Figure 10 (page 29), one dot per integer ambiguity
value 0-35, read from the vector graphics of the article PDF by extract_figure_points.py and written
to the CSV next to this script. This script regenerates them with NumPy only:

    np.random.seed(42)
    mse = np.random.uniform(0.0002, 0.01, 36)      # dot k (drawing order) = k-th draw
    ambiguity = np.arange(36)                       # y axis, not random

and compares every dot with the generated value. A dot position in a PDF has no printed digits: the
coordinates are stored to about 0.0001 pt. The comparison therefore uses a tolerance of
TOL = 1e-7 MSE units (0.003 pt, under 0.1% of the 4.15 pt dot diameter) instead of a printed
rounding step. The y values (ambiguity 0-35) are compared with the integers 0-35 with a tolerance of
1e-3.

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Sensors-2026-PMC13667411-10.3390--s26196177-ambiguity-error-plot.csv"
TOL = 1e-7            # MSE units; see the docstring
TOL_Y = 1e-3          # ambiguity units
X, Y = "Mean Square Error (MSE)", "Integer Ambiguity"


def main():
    np.random.seed(42)
    mse = np.random.uniform(0.0002, 0.01, 36)
    rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
    assert len(rows) == 36, len(rows)
    out, ok, ok_y, worst, worst_y = [], 0, 0, 0.0, 0.0
    for k, r in enumerate(rows):
        pub, gen = float(r[X]), float(mse[k])
        d = pub - gen
        ok += abs(d) <= TOL
        worst = max(worst, abs(d))
        py = float(r[Y])
        ok_y += abs(py - k) <= TOL_Y
        worst_y = max(worst_y, abs(py - k))
        out.append({"dot": r["dot"], "x_pt": r["x_pt"], "y_pt": r["y_pt"], "stream_position": k,
                    "Integer Ambiguity": k, f"{X}_published": r[X], f"{X}_generated": repr(gen),
                    f"{X}_diff": "0" if d == 0 else f"{d:.2e}"})
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"Figure 10: {ok_y} of 36 Integer Ambiguity values equal 0..35 (largest difference {worst_y:.1e})")
    print(f"Figure 10: {ok} of 36 MSE values within {TOL:g} of the generated draws "
          f"(largest |published - generated| = {worst:.2e})")
    print(f"\n{ok} of 36 MSE values (Figure 10, page 29) within {TOL:g} of np.random.seed(42); "
          f"np.random.uniform(0.0002, 0.01, 36)")
    sys.exit(0 if ok == 36 and ok_y == 36 else 1)


if __name__ == "__main__":
    main()
