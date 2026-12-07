"""HW4 Q3: held-out gradient-boosting fairness comparisons.

Primary marginalization averages conditional probabilities, as explicitly defined
in Q3(d). The sigmoid of the mean logit is also saved to resolve Q3(a,c)'s
different notation. No test statistic enters model selection.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"ml_hw4_matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import ParameterGrid, train_test_split
from threadpoolctl import threadpool_limits


SEED = 2026
GRID = list(ParameterGrid({
    "max_iter": [150, 300],
    "max_leaf_nodes": [15, 31],
    "l2_regularization": [0.0, 5.0],
}))


def _json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n")


def _model(params: dict) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        loss="log_loss", learning_rate=0.1, min_samples_leaf=20,
        max_bins=255, early_stopping=False, random_state=SEED, **params,
    )


def _predictions(model, frame: pd.DataFrame, sensitive: str | None = None):
    factual = model.predict_proba(frame)[:, 1]
    if sensitive is None:
        return {"ftu": factual}
    x0, x1 = frame.copy(), frame.copy()
    x0[sensitive], x1[sensitive] = 0.0, 1.0
    p0 = model.predict_proba(x0)[:, 1]
    p1 = model.predict_proba(x1)[:, 1]
    logit0 = model.decision_function(x0)
    logit1 = model.decision_function(x1)
    return {
        "marginal_probability": (p0+p1)/2,
        "marginal_logit": expit((logit0+logit1)/2),
        "included_sensitive": factual,
        "sensitive_0_probability": p0,
        "sensitive_1_probability": p1,
        "sensitive_0_logit": logit0,
        "sensitive_1_logit": logit1,
    }


def _mean_gap(values: np.ndarray, sensitive: np.ndarray, mask=None):
    if mask is None:
        mask = np.ones(len(values), dtype=bool)
    v0, v1 = values[mask & (sensitive == 0)], values[mask & (sensitive == 1)]
    gap = float(v1.mean()-v0.mean())
    se = float(np.sqrt(v1.var(ddof=1)/len(v1)+v0.var(ddof=1)/len(v0)))
    return gap, se


def metrics(y: np.ndarray, p: np.ndarray, z: np.ndarray) -> dict:
    out = {
        "accuracy": float(accuracy_score(y, p >= 0.5)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "mean_probability": float(p.mean()),
        "predicted_positive_n": int((p >= .5).sum()),
        "positive_prediction_rate": float((p >= .5).mean()),
        "true_positive_n": int(((p >= .5) & (y == 1)).sum()),
        "false_positive_n": int(((p >= .5) & (y == 0)).sum()),
        "hard_TPR": float((p[y == 1] >= .5).mean()),
        "hard_FPR": float((p[y == 0] >= .5).mean()),
    }
    for name, values, mask in [
        ("DP", p, None),
        ("EO", p, y == 1),
        ("PP", np.abs(y-p), None),
    ]:
        gap, se = _mean_gap(values, z, mask)
        out.update({name: gap, name+"_se": se,
                    name+"_ci_low": gap-1.96*se,
                    name+"_ci_high": gap+1.96*se})
    return out


def run(data_path: str | Path, output_dir: str | Path) -> dict:
    start = time.perf_counter()
    data_path, output = Path(data_path), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(data_path)
    assert not data.isna().any().any()
    assert set(data.income.unique()) == {0, 1}
    assert set(data.Z.unique()) == {0, 1}
    assert set(data.sex.unique()) == {False, True}
    y = data.income.to_numpy(dtype=int)
    strata = (data.income.astype(str)+"/"+data.Z.astype(str)
              +"/"+data.sex.astype(int).astype(str)).to_numpy()
    row_ids = np.arange(len(data))
    train_val, test = train_test_split(
        row_ids, test_size=0.20, stratify=strata, random_state=SEED)
    train, val = train_test_split(
        train_val, test_size=0.25, stratify=strata[train_val], random_state=SEED+1)
    splits = pd.DataFrame({"row_id": row_ids, "split": "train"})
    splits.loc[val, "split"] = "validation"
    splits.loc[test, "split"] = "test"
    splits.to_csv(output/"q3_splits.csv", index=False)
    setups = []
    for experiment, sensitive in [("synthetic", "Z"), ("sex", "sex")]:
        excluded = {"income"}
        if experiment == "sex":
            excluded.add("Z")
        all_features = [c for c in data.columns if c not in excluded]
        for kind in ["ftu", "included"]:
            columns = [c for c in all_features if kind != "ftu" or c != sensitive]
            setups.append((experiment, sensitive, kind, columns))
    selected = {}
    fitted = {}
    validation_records = []
    # Limit OpenMP and BLAS to one thread for stable runtimes and exact reruns.
    with threadpool_limits(limits=1):
        for experiment, sensitive, kind, columns in setups:
            key = experiment+"_"+kind
            x = data[columns].astype(np.float32)
            candidates = []
            for candidate_id, params in enumerate(GRID):
                model = _model(params).fit(x.iloc[train], y[train])
                predictions = _predictions(
                    model, x.iloc[val], sensitive if kind == "included" else None)
                p = predictions["marginal_probability" if kind == "included" else "ftu"]
                acc = float(accuracy_score(y[val], p >= 0.5))
                loss = float(log_loss(y[val], p, labels=[0, 1]))
                record = {"setup": key, "candidate_id": candidate_id,
                          **params, "validation_accuracy": acc,
                          "validation_log_loss": loss}
                validation_records.append(record)
                candidates.append(((-acc, loss, candidate_id), model, record))
            _, model, winner = min(candidates, key=lambda c: c[0])
            selected[key] = {**winner, "features": columns,
                             "n_features": len(columns)}
            fitted[key] = (model, x)
            print(f"Q3 selected {key}: {winner}", flush=True)
        # Freeze every choice before calculating any final test prediction.
        _json(output/"q3_selection.json", selected)
        pd.DataFrame(validation_records).to_csv(output/"q3_validation.csv", index=False)
        predictions_out = data.iloc[test][["income", "Z", "sex"]].copy()
        predictions_out.insert(0, "row_id", test)
        predictions_out.sex = predictions_out.sex.astype(int)
        metric_records, group_records = [], []
        for experiment, sensitive, kind, columns in setups:
            key = experiment+"_"+kind
            model, x = fitted[key]
            predictions = _predictions(
                model, x.iloc[test], sensitive if kind == "included" else None)
            z = data.iloc[test][sensitive].to_numpy(dtype=int)
            for method, p in predictions.items():
                name = experiment+"_"+method
                predictions_out[name] = p
                if method.startswith("sensitive_"):
                    continue
                metric_records.append({"experiment": experiment, "method": method,
                                       **metrics(y[test], p, z)})
                for group in [0, 1]:
                    mask = z == group
                    yy, pp = y[test][mask], p[mask]
                    group_records.append({
                        "experiment": experiment, "method": method, "group": group,
                        "n": int(mask.sum()), "positive_n": int(yy.sum()),
                        "negative_n": int((yy == 0).sum()),
                        "label_rate": float(yy.mean()),
                        "mean_probability": float(pp.mean()),
                        "mean_absolute_residual": float(np.abs(yy-pp).mean()),
                        "soft_TPR": float(pp[yy == 1].mean()),
                        "soft_FPR": float(pp[yy == 0].mean()),
                        "accuracy": float(accuracy_score(yy, pp >= 0.5)),
                        "predicted_positive_n": int((pp >= .5).sum()),
                        "true_positive_n": int(((pp >= .5) & (yy == 1)).sum()),
                        "false_positive_n": int(((pp >= .5) & (yy == 0)).sum()),
                        "hard_TPR": float((pp[yy == 1] >= .5).mean()),
                        "hard_FPR": float((pp[yy == 0] >= .5).mean()),
                    })
    predictions_out.to_csv(output/"q3_predictions.csv", index=False)
    metric_df = pd.DataFrame(metric_records)
    metric_df.to_csv(output/"q3_metrics.csv", index=False)
    pd.DataFrame(group_records).to_csv(output/"q3_group_metrics.csv", index=False)
    # Inspect duplicate overlap, retaining the supplied row-sampling population.
    row_hash = pd.util.hash_pandas_object(data, index=False).to_numpy()
    train_hashes = set(row_hash[train])
    duplicate_info = {
        "extra_exact_duplicate_rows": int(data.duplicated().sum()),
        "validation_rows_identical_to_training_row": int(sum(h in train_hashes for h in row_hash[val])),
        "test_rows_identical_to_training_row": int(sum(h in train_hashes for h in row_hash[test])),
    }
    counts = []
    for name, indices in [("train", train), ("validation", val), ("test", test)]:
        for sensitive in ["Z", "sex"]:
            for group in [0, 1]:
                subset = data.iloc[indices]
                subset = subset[subset[sensitive].astype(int) == group]
                counts.append({"split": name, "sensitive": sensitive, "group": group,
                               "n": len(subset), "positive_n": int(subset.income.sum())})
    summary = {
        "n_rows": len(data), "n_columns": len(data.columns),
        "positive_n": int(y.sum()), "majority_baseline_test_accuracy": float((y[test] == 0).mean()),
        "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
        "split_seeds": [SEED, SEED+1], "stratification": ["income", "Z", "sex"],
        "data_missing_values": 0, "duplicates": duplicate_info,
        "model": "sklearn.ensemble.HistGradientBoostingClassifier",
        "fixed_parameters": {"loss": "log_loss", "learning_rate": .1,
                             "min_samples_leaf": 20, "max_bins": 255,
                             "early_stopping": False, "random_state": SEED},
        "selection": "maximum validation accuracy; ties lower validation log loss then candidate index",
        "final_fit": "retain train-only model; validation is not used for refitting",
        "primary_marginalization": "uniform mean of predicted probabilities at sensitive=0 and sensitive=1",
        "sensitivity": "sigmoid of uniformly averaged decision-function logits",
        "threshold": 0.5, "groups": counts,
        "metrics": metric_records, "selected": selected,
        "uncertainty": "normal mean-gap intervals conditional on fitted predictors; unequal-group independent variance estimates",
        "elapsed_seconds": time.perf_counter()-start,
    }
    for experiment in ["synthetic", "sex"]:
        p = predictions_out[experiment+"_marginal_probability"].to_numpy()
        q = predictions_out[experiment+"_marginal_logit"].to_numpy()
        assert np.array_equal(p >= .5, q >= .5)
    _plot(metric_df, output/"q3_fairness.png")
    _json(output/"q3_summary.json", summary)
    return summary


def _plot(metrics_frame: pd.DataFrame, path: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.2), sharey=True)
    for ax, experiment, title in zip(axs, ["synthetic", "sex"], ["Synthetic sensitive attribute Z", "Real sensitive attribute: sex"]):
        for offset, method, label, color in [
            (-.18, "ftu", "Unawareness", "#315a7d"),
            (.18, "marginal_probability", "Uniform probability average", "#d58837")]:
            row = metrics_frame[(metrics_frame.experiment == experiment) & (metrics_frame.method == method)].iloc[0]
            vals = [row[c] for c in ["DP", "EO", "PP"]]
            err = [1.96*row[c+"_se"] for c in ["DP", "EO", "PP"]]
            ax.bar(np.arange(3)+offset, vals, width=.36, color=color, label=label,
                   yerr=err, capsize=3, error_kw={"linewidth": .8})
        ax.axhline(0, color="#666666", linewidth=.7)
        ax.set_xticks(np.arange(3), ["DP", "EO", "PP"])
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("Signed group 1 minus group 0 gap")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(.5, -.01), fontsize=8)
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(path, dpi=180, metadata={"Software": "HW4 reproducible analysis"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
