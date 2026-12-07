# Foundations of Machine Learning and AI

Reproducible course homework code. Each assignment lives in its own directory.

- [homework_1/](homework_1/): theoretical solutions, ALE residual diagnostics, and custom PyTorch models.
- [homework_2/](homework_2/): taxi uncertainty, retail categorical encodings, and random features versus an MLP.
- [homework_3/](homework_3/): Poisson boosting, hyperparameter selection, and boosting generalization experiments.
- [homework_4/](homework_4/): causal DAGs, job-training ATT estimation with bootstrap uncertainty, and fairness under measurement error.

Course repository: https://github.com/richard0525/foundations-machine-learning-ai

Each homework directory includes its written solution PDF and runnable code.
The solution PDFs contain clickable repository links.

## Run Homework 1

Use Python 3.12 (the tested interpreter version is recorded in the results metadata).
From a fresh clone of this repository:

```bash
git clone https://github.com/richard0525/foundations-machine-learning-ai.git
cd foundations-machine-learning-ai
python3.12 -m venv .venv
.venv/bin/python -m pip install -r homework_1/requirements.txt
.venv/bin/python homework_1/run.py
.venv/bin/python -m unittest discover -s homework_1 -v
.venv/bin/python homework_1/build_report.py
```

On Windows, use `py -3.12 -m venv .venv` and replace `.venv/bin/python` with
`.venv\Scripts\python.exe`. Git and Python 3.12 are prerequisites; no GPU is needed.
Dependency installation requires internet access. The full dependency snapshot
is in `homework_1/requirements-lock.txt`.

`run.py` produces every
empirical result and figure using the included, checksum-verified public ALE data;
if that CSV is absent, it is downloaded automatically. The breast-cancer data ship
with scikit-learn. No credentials or machine-specific data paths are needed.

`build_report.py` updates the report's tables from the current results. If `pdflatex`
is installed, it also rebuilds the PDF. Without LaTeX, the numerical results and
figures are still fully reproducible, and the submitted PDF is already included.
See `homework_1/README.md` for methods and output details.

The test suite contains nine tests, including independent loss/gradient checks
and a regression check for cancellation in correctly classified extreme logits.

## Run Homework 2

See [Homework 2 instructions](homework_2/README.md) and the
[solution PDF](homework_2/results/solution.pdf). From the repository root,
using a Python 3.12 virtual environment:

```bash
.venv/bin/python -m pip install -r homework_2/requirements-lock.txt
.venv/bin/python homework_2/run.py
.venv/bin/python -m unittest discover -s homework_2 -v
.venv/bin/python homework_2/build_report.py
```

All five HW2 datasets are included with checksums. No account, API key, external
data download, or GPU is needed. The required unlabeled test predictions are
[the RKS CSV](homework_2/results/rks_test_predictions.csv) and
[the MLP CSV](homework_2/results/mlp_test_predictions.csv), each with 200 rows
and no header. The experiments, saved results, and report live under `homework_2/`.

## Run Homework 3

See [Homework 3 instructions](homework_3/README.md) and the
[solution PDF](homework_3/results/HW3_Solutions.pdf). Use a separate Python 3.12 environment:

```bash
python3.12 -m venv .venv-hw3
.venv-hw3/bin/python -m pip install -r homework_3/requirements-lock.txt
.venv-hw3/bin/python homework_3/run.py --jobs 4
.venv-hw3/bin/python homework_3/verify.py
```

All input data, 1,040 grid-search scores, boosting results, predictions, and
figures are included. No account, API key, or GPU is needed. The code checks data
hashes and can regenerate every numerical result. To rebuild the written PDF,
install LaTeX and run `.venv-hw3/bin/python homework_3/build_report.py`.

## Run Homework 4

See [Homework 4 instructions](homework_4/README.md) and the
[solution PDF](homework_4/results/HW4_Solutions.pdf). Use a separate Python 3.12 environment:

```bash
python3.12 -m venv .venv-hw4
.venv-hw4/bin/python -m pip install -r homework_4/requirements-lock.txt
.venv-hw4/bin/python homework_4/run.py --jobs 4
.venv-hw4/bin/python homework_4/verify.py
```

All inputs, the assigned reference notebook, 1,000 full-refit bootstrap estimates,
and fairness test predictions are included. Input checksums are verified before
training. No account, API key, or GPU is needed. The full bootstrap takes roughly
15–30 minutes depending on hardware. LaTeX is optional; run
`.venv-hw4/bin/python homework_4/build_report.py` to rebuild the included PDF.
