# Reproducing data in "Closed-Loop Integration of Neural Ambiguity, Gravity, and Line-of-Sight Estimators for GNSS/IMU/SAL Rocket GNC" with a random number generator

**Summary**

- The 36 dots of Figure 10 (page 29), plotted as "Mean Square Error (MSE)" against "Integer Ambiguity" 0-35, have x positions equal to `np.random.seed(42); np.random.uniform(0.0002, 0.01, 36)`: dot k (in drawing order) is draw k. `python replay.py` reproduces all 36 (largest difference 7.2e-09 MSE units, 2.2e-04 pt).
- The caption calls the dots the "Squared prediction-error distribution of the neural ambiguity-candidate estimator"; the text reads them as results ("show no evident increase with ambiguity magnitude"). The paper does not say they were generated at random.
- The match is to a dot position in a vector figure, not to printed digits. Rounding the draws to 5 decimals already loses every dot, so the dots are at the unrounded generated values (`checks.py`, item 4).
- No other start position of the stream, and no other seed among 0-1999, matches more than 1 of the 36 dots (item 3).

## Paper

de Celis R, Cadarso L. "Closed-Loop Integration of Neural Ambiguity, Gravity, and Line-of-Sight Estimators for GNSS/IMU/SAL Rocket GNC". *Sensors* 2026; 26(19): 6177.
DOI: [10.3390/s26196177](https://doi.org/10.3390/s26196177) · Europe PMC: [PMC13667411](https://europepmc.org/article/PMC/PMC13667411)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 10 is a scatter plot of 36 dots, one for each integer ambiguity value 0 to 35 (y axis, "Integer Ambiguity"), against "Mean Square Error (MSE)" (x axis, 0.000 to 0.010).

- Caption: "Squared prediction-error distribution of the neural ambiguity-candidate estimator as a function of the corresponding integer ambiguity value."
- Results, 6.3: "Figure 10 shows the squared prediction error associated with different ambiguity values and therefore characterizes the regression stage of the candidate generator." and "show no evident increase with ambiguity magnitude. Thus, the network supplies bounded regression candidates over the sampled cases".
- Results, introduction of Section 6: "All results in this section originate from closed-loop runs."
- Methods, 4.1: "The three networks were implemented and trained in Python 3.10 with TensorFlow 2.13/Keras". The same section says trajectories and sensor noise use seeded "random-number generators", and the training data come from a simulation. It does not say that the plotted errors were drawn from a generator. The Discussion says "These results should nevertheless be interpreted as simulation-domain evidence."
- Data Availability Statement: "Data and simulation models will be made available upon reasonable request, subject to institutional and project restrictions."
- The article has no supplementary file. Figure 10 has no counterpart in the authors' earlier paper cited as reference 50 (Sensors 2025, 25, 7212; its figures are raster images, see "Open checks").

## Finding

```python
import numpy as np

np.random.seed(42)
mse = np.random.uniform(0.0002, 0.01, 36)   # x axis, "Mean Square Error (MSE)": dot k = draw k
ambiguity = np.arange(36)                   # y axis, "Integer Ambiguity" (not random)

for a, m in zip(ambiguity, mse):
    print(a, m)
```

- **Range and distribution:** uniform on [0.0002, 0.01). The fitted constants are 0.000200003 and 0.010000002; the round values 0.0002 and 0.01 differ from them by 3.3e-09 and 2.4e-09 (item 2).
- **Stream positions:** draws 0-35 of the stream, one block. The dots are drawn in the PDF in increasing ambiguity order, and dot k carries draw k.
- **Derived columns:** none. The y values are the integers 0-35 and are not random.
- **Not stated in the paper:** that the plotted errors were simulated or drawn at random.

**Tolerance.** A dot position has no printed digits. `extract_figure_points.py` reads each dot's centre from the PDF and converts it to MSE units with the x-axis tick marks. `replay.py` uses TOL = 1e-7 MSE units (0.003 pt, under 0.1% of the 4.15 pt dot diameter). The largest difference is 7.2e-09; all values are in `compare.csv`.

`python replay.py` (NumPy only) ends with:

```
36 of 36 MSE values (Figure 10, page 29) within 1e-07 of np.random.seed(42); np.random.uniform(0.0002, 0.01, 36)
```

## Published vs generated values

First four and last three dots (`compare.csv` has all 36). `published` is read off the x axis of the PDF; `generated` is `0.0002 + 0.0098 u`.

<table>
<tr><th rowspan="2">Integer Ambiguity (y axis)</th><th rowspan="2">stream position</th><th colspan="3">Mean Square Error (MSE), x axis</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>0</td><td>0</td><td>0.003870</td><td>0.003870</td><td>-3.16e-09</td></tr>
<tr><td>1</td><td>1</td><td>0.009517</td><td>0.009517</td><td>-2.03e-10</td></tr>
<tr><td>2</td><td>2</td><td>0.007374</td><td>0.007374</td><td>-6.30e-10</td></tr>
<tr><td>3</td><td>3</td><td>0.006067</td><td>0.006067</td><td>-3.15e-09</td></tr>
<tr><td>33</td><td>33</td><td>0.009499</td><td>0.009499</td><td>1.73e-09</td></tr>
<tr><td>34</td><td>34</td><td>0.009663</td><td>0.009663</td><td>6.08e-09</td></tr>
<tr><td>35</td><td>35</td><td>0.008122</td><td>0.008122</td><td>5.99e-09</td></tr>
</table>

## Figure overlays

Red ring: a published dot the generator reproduces. Black `+`: the generated value, at the dot's own height. Grey ring: a dot that is not reproduced (none). Made by `python make_overlays.py`.

![Figure 10: 36 of 36 points reproduced](overlays/figure_10_overlay.png)
Figure 10 of de Celis et al. 2026 (CC BY 4.0), with markers added.

![Figure 10, 13 lowest dots, close-up](overlays/figure_10_zoom_lower_dots.png)
Close-up of Figure 10 of de Celis et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. **Reading the PDF.** 36 dots; the x axis is calibrated from 6 tick marks (largest residual 1.2e-09 MSE units). The dots are drawn in increasing ambiguity order and the y values are the integers 0-35 (largest difference 0).
2. **Unconstrained fit** of the 36 dots to draws 0-35: MSE = 0.000200003 + 0.009799999 u, largest residual 6.1e-09 MSE units (1.9e-04 pt).
3. **Controls.** 36 of 36 dots are within 1e-07 at start position 0; the most at any other start position of seed 42 (0-4963) is 1; the most at start 0 of seeds 0-1999 other than 42 is 1; the seed-42 draws in 2000 random other orders give at most 5 of 36.
4. **Precision.** Rounding the generated draws to 8, 7, 6, 5 and 4 decimals leaves 36, 36, 11, 0 and 0 of the 36 dots within tolerance.
5. **The text's description of the plot.** All 36 values lie within 0-0.01 (range 0.000402 to 0.009705, mean 0.004753) and the Spearman correlation with ambiguity is 0.014, consistent with "no evident increase with ambiguity magnitude". For 36 independent uniform values, 95% of 4000 simulated |rho| are below 0.34, so a near-zero correlation is what independent draws give.
6. **Replay kit.** The screen's kit (see "Generator details") compares PDF coordinates in points with a float32-sized tolerance, so it reports 0 of 36 reproduced and 36 within the screen's fit tolerance. Item 6 of `checks.py` compares its coordinates with this repository's.
7. **Other marks in the PDF.** The PDF's only other circle marks of one size and style (4.5 pt) are 21 on page 31 and 9 on page 33. Their best correlation with any consecutive run of seed-42 uniform or normal draws is 0.75 and 0.96, against 1.000000 for Figure 10; no match.

## Not explained

- **How the values reached the figure.** A match does not say. The text presents them as the network's squared prediction errors.
- **The generator call.** Whether `np.random.uniform(0.0002, 0.01, 36)` stands in for network output, a placeholder, or something else is not shown.
- **Other figures.** Boxplot figures (Figures 11 onward) and the tables were not matched by the screen, nor by item 7. This repository does not show that they come from measurements.
- **Residuals up to 7.2e-09.** These are far below the dot size and probably come from the figure export; this was not verified.

## Technical notes

- The detector labelled the stream `numpy_legacy:uniform`, seed 42, stream position 0, 36 values, with an excess of 372 bits (a chance match this close is expected about 10^-112 times across its search).
- `np.random.uniform(low, high, n)` after `np.random.seed(42)` is `low + (high - low) * random_sample(n)`; MATLAB's `rng(42); rand` gives the same doubles, but the paper says the networks were written in Python, so only a Python replay is provided.

## Open checks

- The authors' code or the data behind Figure 10 would show what the 36 values are. Data are "available upon reasonable request" and have not been requested.
- The earlier paper (reference 50, PMC12694010) was downloaded for comparison: its figures are raster images and none shows squared error against integer ambiguity, so no earlier version of Figure 10 was compared. Reference 49 (IEEE TAES 2024) was not checked.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-21).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13667411.1/PMC13667411.1.pdf [page 29], x 'p29-fam0' | `np.random.seed(42)`, then `203.75896341912855 + 298.6778286083752 * np.random.random_sample(36)` | `rng(42)`, then `203.75896341912855 + 298.6778286083752 * rand(36, 1)` | 0–35 | 0 of 36 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `Sensors-2026-PMC13667411-10.3390--s26196177-ambiguity-error-plot.csv` | the 36 dots of Figure 10: PDF coordinates (pt) and values read off the axes |
| `axes.csv` | tick marks of both axes (PDF coordinate and label) |
| `extract_figure_points.py` | reads the dots and ticks from `sources/10.3390--s26196177.pdf` (PyMuPDF) |
| `replay.py` | regenerates the 36 values with NumPy and compares them; writes `compare.csv`; exits non-zero on a mismatch |
| `compare.csv` | published, generated and difference for every dot |
| `checks.py` | the supporting observations above |
| `make_overlays.py`, `overlays/` | the overlay figures |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python extract_figure_points.py   # needs sources/10.3390--s26196177.pdf (open access, not redistributed)
python make_overlays.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding). "This research has been supported by Project Grants 2025/SOLCON-160773 funded by Universidad Rey Juan Carlos, PID2025-168152NB-C31 funded by MCIN/AEI/10.13039/501100011033 and by the European Union, FEDER and NextGenerationEU/PRTR, and by “Cátedra Aviation Group-Universidad Rey Juan Carlos de Transporte Aéreo Sostenible” funded by Aviation Group."
