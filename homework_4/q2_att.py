"""HW4 Q2: LaLonde ATT, outcome plug-in, refitting pairs bootstrap.

The S-learner outcome forest and feature preparation follow the assigned notebook.
The advanced-estimator rerun preserves its ordered random-number consumption.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

MODEL_SEED = 42
BOOTSTRAP_SEED = 20261206
COLUMNS = ['treatment', 'age', 'education', 'black', 'hispanic', 'married',
           'nodegree', 'RE74', 'RE75', 'RE78']
NOTEBOOK_PUBLISHED_ATT = 1300.9807431649592
NOTEBOOK_PUBLISHED_HALF_WIDTH = 1622.6924287596182


def load_data(data_dir: Path) -> pd.DataFrame:
    controls = pd.read_csv(data_dir / 'psid_controls.txt', header=None,
                           sep=r'\s+', names=COLUMNS)
    treated = pd.read_csv(data_dir / 'nswre74_treated.txt', header=None,
                          sep=r'\s+', names=COLUMNS)
    frame = pd.concat([controls, treated], ignore_index=True).drop(columns='nodegree')
    frame['pos74'] = (frame['RE74'] > 0).astype(int)
    frame['pos75'] = (frame['RE75'] > 0).astype(int)
    frame['treatment'] = frame['treatment'].astype(int)
    assert frame.shape == (2675, 11)
    assert frame['treatment'].value_counts().to_dict() == {0: 2490, 1: 185}
    assert not frame.isna().any().any()
    return frame


def make_q_model() -> RandomForestRegressor:
    # n_jobs=1 is computational only. All statistical defaults match the notebook.
    return RandomForestRegressor(random_state=MODEL_SEED, n_estimators=500,
                                 max_depth=None, n_jobs=1)


def plugin_fit(x: np.ndarray, a: np.ndarray, y: np.ndarray):
    """Fit one outcome forest; average its arm contrasts over treated units."""
    model = make_q_model()
    model.fit(np.column_stack([x, a]), y)
    x0 = np.column_stack([x, np.zeros(len(a))])
    x1 = np.column_stack([x, np.ones(len(a))])
    q0, q1 = model.predict(x0), model.predict(x1)
    att = float(np.mean((q1 - q0)[a == 1]))
    return att, q0, q1


def one_bootstrap(rep: int, x: np.ndarray, a: np.ndarray, y: np.ndarray):
    # Independent deterministic stream per replicate makes jobs/order irrelevant.
    rng = np.random.default_rng(np.random.SeedSequence([BOOTSTRAP_SEED, rep]))
    index = rng.integers(0, len(a), size=len(a))
    ab = a[index]
    if ab.sum() == 0 or ab.sum() == len(ab):
        raise RuntimeError('Bootstrap sample lacks a treatment arm.')
    xb, yb = x[index], y[index]
    model = make_q_model().fit(np.column_stack([xb, ab]), yb)
    xt = xb[ab == 1]
    q0 = model.predict(np.column_stack([xt, np.zeros(len(xt))]))
    q1 = model.predict(np.column_stack([xt, np.ones(len(xt))]))
    att = float(np.mean(q1 - q0))
    return {'replicate': rep, 'att': att, 'n_treated': int(ab.sum()),
            'indices_sha256': hashlib.sha256(index.astype('<i8').tobytes()).hexdigest()}


def notebook_rerun(x: np.ndarray, a: np.ndarray, y: np.ndarray):
    """Reproduce notebook calculations, including its preliminary two fits.

    Its propensity forests use random_state=None, hence depend on earlier calls
    to the global NumPy RNG. Reset it and preserve the original operation order.
    Modern sklearn changes can still differ from the historical saved outputs.
    """
    np.random.seed(MODEL_SEED)
    xa = np.column_stack([x, a])
    xtr, xte, ytr, yte = train_test_split(xa, y, test_size=0.2)
    sanity_q = make_q_model().fit(xtr, ytr)
    q_test_mse = mean_squared_error(yte, sanity_q.predict(xte))
    q_baseline_mse = mean_squared_error(yte, np.full_like(yte, ytr.mean()))
    xtr, xte, atr, ate = train_test_split(x, a, test_size=0.2)
    sanity_g = RandomForestClassifier(n_estimators=100, max_depth=5).fit(xtr, atr)
    g_test_ce = log_loss(ate, sanity_g.predict_proba(xte)[:, 1])
    g_baseline_ce = log_loss(ate, np.full(len(ate), atr.mean()))

    g = np.full(len(a), np.nan)
    gfold = np.full(len(a), -1, dtype=int)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=MODEL_SEED)
    for fold, (train, test) in enumerate(skf.split(x, a)):
        model = RandomForestClassifier(n_estimators=100, max_depth=5)
        model.fit(x[train], a[train])
        g[test] = model.predict_proba(x[test])[:, 1]
        gfold[test] = fold

    q0, q1 = np.full(len(a), np.nan), np.full(len(a), np.nan)
    qfold = np.full(len(a), -1, dtype=int)
    kf = KFold(n_splits=10, shuffle=True, random_state=MODEL_SEED)
    x0, x1 = np.column_stack([x, np.zeros(len(a))]), np.column_stack([x, np.ones(len(a))])
    for fold, (train, test) in enumerate(kf.split(xa, y)):
        model = make_q_model().fit(xa[train], y[train])
        q0[test], q1[test] = model.predict(x0[test]), model.predict(x1[test])
        qfold[test] = fold
    assert np.isfinite(np.column_stack([g, q0, q1])).all()
    assert ((g >= 0) & (g < 1)).all()
    p = a.mean()
    raw = a * (y - q0) - (1 - a) * g / (1 - g) * (y - q0)
    att = float(raw.mean() / p)
    score = (raw - att * a) / p
    se = float(np.std(score, ddof=0) / np.sqrt(len(y)))
    out = pd.DataFrame({'row_id': np.arange(len(a)), 'A': a, 'Y': y,
                        'g': g, 'Q0': q0, 'Q1': q1, 'g_fold': gfold,
                        'Q_fold': qfold, 'att_influence_score': score})
    summary = {'att': att, 'standard_error': se,
               'ci95': [att - 1.96 * se, att + 1.96 * se],
               'crossfit_plugin_att': float(np.mean((q1 - q0)[a == 1])),
               'sanity_outcome_test_mse': float(q_test_mse),
               'sanity_outcome_baseline_mse': float(q_baseline_mse),
               'sanity_propensity_test_log_loss': float(g_test_ce),
               'sanity_propensity_baseline_log_loss': float(g_baseline_ce),
               'propensity_min': float(g.min()), 'propensity_max': float(g.max()),
               'treated_propensity_quantiles': np.quantile(g[a == 1], [0, .1, .5, .9, 1]).tolist(),
               'control_propensity_quantiles': np.quantile(g[a == 0], [0, .1, .5, .9, 1]).tolist(),
               'notes': 'Untrimmed ATT; historical notebook outputs may differ under newer library versions.'}
    return summary, out


def make_diagnostic_figure(output_dir: Path, summary: dict) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter, MultipleLocator

    boot = pd.read_csv(output_dir / 'q2_bootstrap_replicates.csv')
    oof = pd.read_csv(output_dir / 'q2_notebook_nuisance_predictions.csv')
    original_rc = plt.rcParams.copy()
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), constrained_layout=True)
    axes[0].hist(boot.att, bins=35, color='#7ba7c7', edgecolor='white', linewidth=.4)
    axes[0].axvline(summary['plugin_att'], color='#173a54', linewidth=1.6,
                   label='Plug-in estimate')
    for i, endpoint in enumerate(summary['bootstrap']['ci95']):
        axes[0].axvline(endpoint, color='#bd5a35', linestyle='--', linewidth=1.2,
                       label='95% percentile endpoints' if i == 0 else None)
    axes[0].set(title='Refitting pairs bootstrap', xlabel='Estimated ATT (dollars)',
                ylabel='Replicates')
    axes[0].xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    axes[0].xaxis.set_major_locator(MultipleLocator(1000))
    axes[0].legend(fontsize=7.5)
    for arm, color, label in [(0, '#173a54', 'Control'), (1, '#bd5a35', 'Treated')]:
        axes[1].hist(oof.loc[oof.A == arm, 'g'], bins=np.linspace(0, 1, 21),
                     density=True, histtype='step', color=color, linewidth=1.6,
                     label=label)
    axes[1].set(title='Out-of-fold propensity estimates', xlabel='Estimated treatment probability',
                ylabel='Density', xlim=(0, 1))
    axes[1].legend(fontsize=8)
    fig.savefig(output_dir / 'q2_diagnostics.png', dpi=200,
                metadata={'Software': 'HW4 q2_att.py'})
    plt.close(fig)
    plt.rcParams.update(original_rc)


def run(data_dir: Path, output_dir: Path, bootstrap_reps: int = 1000, jobs: int = 4):
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(data_dir)
    names = df.drop(columns=['RE78', 'treatment']).columns.tolist()
    x = df[names].to_numpy()
    a = df.treatment.to_numpy()
    y = df.RE78.to_numpy()
    att, q0, q1 = plugin_fit(x, a, y)
    print(f'Q2 full-sample plug-in ATT: {att:.9f}', flush=True)
    pd.DataFrame({'row_id': np.arange(len(a)), 'A': a, 'Y': y,
                  'Q0': q0, 'Q1': q1, 'contrast': q1 - q0}).to_csv(
                      output_dir / 'q2_plugin_predictions.csv', index=False)
    advanced, oof = notebook_rerun(x, a, y)
    oof.to_csv(output_dir / 'q2_notebook_nuisance_predictions.csv', index=False)
    print(f'Q2 notebook ATT rerun: {advanced["att"]:.9f}', flush=True)

    # A complete rerun regenerates every replicate. Per-replicate RNG streams
    # make the results independent of parallel scheduling and worker count.
    boot_path = output_dir / 'q2_bootstrap_replicates.csv'
    boot = Parallel(n_jobs=jobs, verbose=10)(
        delayed(one_bootstrap)(rep, x, a, y) for rep in range(bootstrap_reps))
    boot = pd.DataFrame(boot).sort_values('replicate')
    boot.to_csv(boot_path, index=False)
    values = boot.att.to_numpy()
    ci = np.quantile(values, [.025, .975], method='linear')
    summary = {
        'n': len(a), 'n_treated': int(a.sum()), 'n_control': int((1-a).sum()),
        'outcome': 'RE78 (1978 earnings, dollars)', 'covariates': names,
        'outcome_model': make_q_model().get_params(),
        'plugin_att': att,
        'bootstrap': {'replicates': bootstrap_reps, 'seed': BOOTSTRAP_SEED,
                      'method': 'ordinary nonparametric pairs bootstrap, n rows with replacement; refit the 500-tree forest and re-average over resampled treated rows',
                      'interval': 'percentile, NumPy linear quantiles at .025 and .975',
                      'ci95': ci.tolist(), 'standard_error': float(values.std(ddof=1)),
                      'replicate_mean': float(values.mean()),
                      'replicate_median': float(np.median(values)),
                      'model_random_state': MODEL_SEED},
        'notebook_published': {'att': NOTEBOOK_PUBLISHED_ATT,
                               'ci95': [NOTEBOOK_PUBLISHED_ATT - NOTEBOOK_PUBLISHED_HALF_WIDTH,
                                        NOTEBOOK_PUBLISHED_ATT + NOTEBOOK_PUBLISHED_HALF_WIDTH]},
        'notebook_rerun': advanced,
        'elapsed_seconds': time.perf_counter() - started,
    }
    (output_dir / 'q2_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    make_diagnostic_figure(output_dir, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).parent / 'data')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).parent / 'results')
    parser.add_argument('--bootstrap-reps', type=int, default=1000)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.bootstrap_reps, args.jobs)
