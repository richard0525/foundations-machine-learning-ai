# Homework 4 — causal estimation and fairness

**Ruochen Wang · Data 37711: Machine Learning & AI Part I · Fall 2026**

Written submission: [HW4_Solutions.pdf](results/HW4_Solutions.pdf).

## Run from a fresh clone

Use Python 3.12 and a separate virtual environment. From the repository root:

```bash
git clone https://github.com/richard0525/foundations-machine-learning-ai.git
cd foundations-machine-learning-ai
python3.12 -m venv .venv-hw4
.venv-hw4/bin/python -m pip install -r homework_4/requirements-lock.txt
.venv-hw4/bin/python homework_4/run.py --jobs 4
.venv-hw4/bin/python homework_4/verify.py
```

On Windows, use `py -3.12 -m venv .venv-hw4` and replace `.venv-hw4/bin/python`
with `.venv-hw4/Scripts/python.exe`. Git and Python are prerequisites. Dependency
installation needs internet access; analysis uses bundled data and needs no
credentials, GPU, or further downloads.

The full run refits 1,000 forests of 500 trees for the bootstrap. Allow roughly
15–30 minutes depending on CPU and competing workloads. `--jobs` controls parallel
bootstrap workers; increasing it increases memory use. The fairness models limit
numerical-library threads to one for reproducible results.

For a quick execution check, use `--bootstrap-reps 20 --output-dir quick_results`.
That smaller bootstrap is **not** the submitted analysis and will give different
interval endpoints. To verify a custom output directory, add
`--output-dir quick_results` to `verify.py`. `--part q2` and `--part q3` run one
analysis; verification needs both parts in the same output directory.

To reproduce the submitted results without overwriting them:

```bash
.venv-hw4/bin/python homework_4/run.py --jobs 4 --output-dir regenerated_hw4
.venv-hw4/bin/python homework_4/verify.py --output-dir regenerated_hw4
```

## Inputs

All data are included and verified against `data_manifest.json` before training.

- `data/assignment-4.pdf`: supplied assignment, unchanged.
- `data/fairness_data.csv.gz`: lossless gzip of the supplied 45,222-row CSV;
  decompression reproduces the original bytes. Pandas reads it directly.
- `data/psid_controls.txt` and `data/nswre74_treated.txt`: exactly the files used
  by the assigned notebook, including 2,490 controls and 185 participants.
- `data/ATE_Estimation_with_Machine_Learning.ipynb`: assigned notebook snapshot,
  preserving its original saved output.
- `data/source_provenance.json`: upstream URLs, Git commit, and blob identifiers.

The notebook source is [vveitch/causality-tutorials](https://github.com/vveitch/causality-tutorials/blob/429db892157610bfb52f9b0a010b59b3e8ac4baa/ATE_Estimation_with_Machine_Learning.ipynb).
The LaLonde raw files originate from its linked
[anishazaveri/austen_plots data directory](https://github.com/anishazaveri/austen_plots/tree/master/data/imbens-raw).
The notebook is a reference snapshot; `run.py` executes the local reproducible
implementation, so notebook/cloud execution is unnecessary.

## Methods

### Q2: ATT

`q2_att.py` uses the notebook's feature preparation and single
`RandomForestRegressor(n_estimators=500, max_depth=None, random_state=42)`.
The plug-in fit uses all observations; its predicted treatment contrast is
averaged only over treated rows. The ordinary pairs bootstrap resamples all
2,675 complete rows with replacement and refits the forest in every draw.
Bootstrap seed is 20261206; independent deterministic streams make results
independent of worker scheduling. The interval is the 2.5th and 97.5th percentiles
of 1,000 replicate estimates using NumPy's linear quantiles. Forest randomness
is fixed to define the same estimation algorithm in every draw.

The augmented comparison reproduces the original notebook's operation order,
including its preliminary fits and consumption of NumPy's global random stream.
It uses 10-fold outcome and stratified propensity cross-fitting and the ATT-specific
score, not the ATE score restricted to treated observations. Saved historical
output and the fresh rerun are reported separately. No propensity trimming is used.

### Q3: fairness

`q3_fairness.py` uses `HistGradientBoostingClassifier`, a gradient-boosted
decision-tree classifier. Train/validation/test proportions are 60/20/20,
stratified jointly on income, synthetic Z, and sex, with seeds 2026 and 2027.
The same test rows are used for every comparison. Each of the four feature sets
has eight validation candidates: 150/300 iterations, 15/31 leaves, and L2
regularization 0/5. Fixed settings: learning rate 0.1, minimum leaf size 20,
255 bins, log loss, no early stopping, random state 2026. Selection maximizes
validation accuracy, then minimizes validation log loss, then uses candidate
order. Included-feature candidates are selected using their final probability-
marginalized predictions. Selected training-only fits are retained. Every choice
is saved before any test metric is computed.

- Synthetic FTU: omit Z, retain other predictors including sex.
- Synthetic included: use all predictors; uniformly average predictions at Z=0/1.
- Sex FTU: omit Z and sex.
- Sex included: omit Z, retain sex; uniformly average predictions at sex=0/1.

The PDF's primary convention averages probabilities, matching Q3(d). A second
set of metrics averages logits then applies sigmoid, matching a literal score
reading of Q3(c). Both use the same included-feature fitted model. Accuracy uses
threshold 0.5; DP/EO/PP use probabilities. PP is the supplied absolute-residual
mean gap, not conventional predictive parity. Every gap is group 1 minus group 0.
Conditional mean-gap standard errors use independent group sample variances and
do not include retraining uncertainty.

The provided measured `income` outcome is used throughout. Dropping synthetic Z
in Q3(e) does not restore an unavailable clean label. Exact duplicate rows are
retained under the stated row-sampling analysis, with duplicate overlap recorded
in the results. The synthetic causal proof does not establish an equivalent graph
for sex and income.

## Outputs and checking

All outputs are in `results/`:

- `q2_summary.json`, plug-in predictions, cross-fitted nuisance predictions,
  and all bootstrap estimates with resampled-index hashes.
- `q3_summary.json`, frozen model selections, all 32 validation scores,
  row-level split assignments, held-out predictions, and group diagnostics.
- Changed-sensitive-input probabilities and raw logits in the prediction CSV
  allow independent checking of both averaging conventions.
- `q2_diagnostics.png`, `q3_fairness.png`, and the written solutions PDF.
- `run_metadata.json` and `verification.json` record runtime versions and checks.

`verify.py` independently recomputes reported metrics, confidence intervals,
all bootstrap index streams, split membership, validation selections, sensitive-
feature exclusions, probability/logit averaging, and required accuracy thresholds.
It checks saved outputs; `run.py` is what refits the models.

## Rebuild the PDF

Numerical reproduction does not require LaTeX. To rebuild the written report,
install a TeX distribution providing `pdflatex`, then run:

```bash
.venv-hw4/bin/python homework_4/build_report.py
```

`build_report.py --values-only` regenerates tables and numerical text without TeX.
The report reads the default `homework_4/results/` directory. It derives numerical
values from the saved JSON/CSV results rather than manually duplicating them.
