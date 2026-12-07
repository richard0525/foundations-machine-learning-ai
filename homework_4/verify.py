"""Independent arithmetic, split, selection, and provenance checks of HW4 outputs.

Run the complete experiment first, or verify the bundled complete results.
This checker never trains on the held-out fairness test data.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from run import ROOT, check_inputs


def verify(out):
    checks = []
    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        checks.append(message)
    def close(actual, expected, message, atol=1e-9):
        check(np.allclose(actual, expected, atol=atol, rtol=1e-10), message)
    check_inputs()
    check(True, 'Every bundled input has its expected checksum')
    q2 = json.loads((out/'q2_summary.json').read_text())
    p = pd.read_csv(out/'q2_plugin_predictions.csv')
    b = pd.read_csv(out/'q2_bootstrap_replicates.csv')
    n = pd.read_csv(out/'q2_notebook_nuisance_predictions.csv')
    check(len(p) == 2675 and int(p.A.sum()) == 185, 'Q2 sample sizes')
    check(np.array_equal(p.row_id, np.arange(2675)), 'Q2 row order')
    close(p.Q1-p.Q0, p.contrast, 'Q2 individual plug-in contrasts')
    close(p.loc[p.A == 1, 'contrast'].mean(), q2['plugin_att'], 'Q2 treated-only average')
    check(len(b) == q2['bootstrap']['replicates'], 'Bootstrap replicate count')
    check(np.array_equal(b.replicate, np.arange(len(b))), 'Bootstrap replicate identifiers')
    check(np.isfinite(b.att).all() and b.indices_sha256.is_unique, 'Finite independent bootstrap draws')
    close(np.quantile(b.att, [.025, .975]), q2['bootstrap']['ci95'], 'Percentile CI from all bootstrap fits')
    close(b.att.std(ddof=1), q2['bootstrap']['standard_error'], 'Bootstrap standard error')
    # Verify every resampling stream against the saved row-index checksum and arm count.
    a = p.A.to_numpy()
    for r in b.itertuples():
        rng = np.random.default_rng(np.random.SeedSequence([q2['bootstrap']['seed'], r.replicate]))
        ids = rng.integers(0, len(a), size=len(a))
        check(hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest() == r.indices_sha256,
              f'Bootstrap {r.replicate}: exact sampling indices')
        check(a[ids].sum() == r.n_treated, f'Bootstrap {r.replicate}: treated count')
    close(n[['A','Y']], p[['A','Y']], 'Notebook and plug-in use identical rows/outcomes')
    check(set(n.g_fold) == set(range(10)) and set(n.Q_fold) == set(range(10)), 'Ten-fold nuisance predictions')
    check(((n.g >= 0) & (n.g < 1)).all(), 'Valid ATT treatment odds')
    raw = n.A*(n.Y-n.Q0) - (1-n.A)*n.g/(1-n.g)*(n.Y-n.Q0)
    att = raw.sum()/n.A.sum()
    phi = (raw-att*n.A)/n.A.mean()
    se = np.std(phi, ddof=0)/np.sqrt(len(n))
    close(att, q2['notebook_rerun']['att'], 'ATT-specific augmented estimate')
    close(phi, n.att_influence_score, 'ATT influence scores')
    close(phi.mean(), 0, 'ATT estimating equation centered at zero')
    close(se, q2['notebook_rerun']['standard_error'], 'Notebook standard error')
    close([att-1.96*se,att+1.96*se], q2['notebook_rerun']['ci95'], 'Notebook confidence interval')

    q3 = json.loads((out/'q3_summary.json').read_text())
    data = pd.read_csv(ROOT/'data/fairness_data.csv.gz')
    splits = pd.read_csv(out/'q3_splits.csv')
    pred = pd.read_csv(out/'q3_predictions.csv')
    met = pd.read_csv(out/'q3_metrics.csv')
    groups = pd.read_csv(out/'q3_group_metrics.csv')
    grid = pd.read_csv(out/'q3_validation.csv')
    selected = json.loads((out/'q3_selection.json').read_text())
    check(len(data) == 45222 and data.shape[1] == 105, 'Fairness input dimensions')
    check(np.array_equal(splits.row_id,np.arange(len(data))), 'Every fairness row has exactly one split')
    for s in ['train','validation','test']:
        check(int((splits.split == s).sum()) == q3['split_sizes'][s], f'{s} sample size')
    testids = set(splits.loc[splits.split == 'test','row_id'])
    check(set(pred.row_id) == testids and pred.row_id.is_unique, 'Predictions exclusively cover test rows')
    close(data.iloc[pred.row_id].income, pred.income, 'Untouched test labels')
    close(data.iloc[pred.row_id].Z, pred.Z, 'Test synthetic groups')
    close(data.iloc[pred.row_id].sex.astype(int), pred.sex, 'Test sex groups')
    for setup, choice in selected.items():
        rows = grid[grid.setup == setup].sort_values(
            ['validation_accuracy','validation_log_loss','candidate_id'],ascending=[False,True,True])
        check(len(rows) == 8, f'{setup}: eight prespecified validation candidates')
        check(int(rows.iloc[0].candidate_id) == choice['candidate_id'], f'{setup}: selected only by validation')
        features = choice['features']
        check('income' not in features, f'{setup}: no outcome leakage')
        if setup.startswith('sex'):
            check('Z' not in features, f'{setup}: synthetic attribute removed')
        sensitive = 'Z' if setup.startswith('synthetic') else 'sex'
        check((sensitive in features) == setup.endswith('included'), f'{setup}: correct sensitive-feature use')
    y = pred.income.to_numpy()
    for row in met.to_dict('records'):
        exp, method = row['experiment'], row['method']
        name = exp+'_'+method
        v = pred[name].to_numpy()
        z = pred['Z' if exp == 'synthetic' else 'sex'].to_numpy()
        check(np.isfinite(v).all() and ((v>=0)&(v<=1)).all(), name+': finite probabilities')
        close(np.mean((v>=.5)==y), row['accuracy'], name+': accuracy')
        check(int((v>=.5).sum()) == row['predicted_positive_n'], name+': predicted positive count')
        check(int(((v>=.5)&(y==1)).sum()) == row['true_positive_n'], name+': true positive count')
        check(int(((v>=.5)&(y==0)).sum()) == row['false_positive_n'], name+': false positive count')
        for metric, vals, mask in [('DP',v,np.ones(len(y),bool)),('EO',v,y==1),('PP',np.abs(y-v),np.ones(len(y),bool))]:
            g0, g1 = vals[mask&(z==0)], vals[mask&(z==1)]
            diff = g1.mean()-g0.mean()
            stderr = np.sqrt(g1.var(ddof=1)/len(g1)+g0.var(ddof=1)/len(g0))
            close(diff,row[metric],name+': '+metric)
            close(stderr,row[metric+'_se'],name+': '+metric+' standard error')
        for group in [0,1]:
            gr = groups[(groups.experiment==exp)&(groups.method==method)&(groups.group==group)].iloc[0]
            check(gr.n == (z==group).sum(), name+f': group {group} size')
            check(gr.positive_n == y[z==group].sum(), name+f': group {group} positive size')
    close(np.mean(y==0),q3['majority_baseline_test_accuracy'],'Majority baseline')
    for exp in ['synthetic','sex']:
        # Column names come from the published counterfactual prediction schema.
        close(pred[exp+'_marginal_probability'],
              (pred[exp+'_sensitive_0_probability']+pred[exp+'_sensitive_1_probability'])/2, exp+': probability marginalization')
        close(pred[exp+'_marginal_logit'],
              expit((pred[exp+'_sensitive_0_logit']+pred[exp+'_sensitive_1_logit'])/2), exp+': logit marginalization')
        close(expit(pred[exp+'_sensitive_0_logit']),pred[exp+'_sensitive_0_probability'],exp+': zero-sensitive inverse link')
        close(expit(pred[exp+'_sensitive_1_logit']),pred[exp+'_sensitive_1_probability'],exp+': one-sensitive inverse link')
        check(np.array_equal(pred[exp+'_marginal_probability']>=.5,pred[exp+'_marginal_logit']>=.5),
              exp+': identical binary decisions for the two averages')
    for method, threshold in [('ftu',.83),('marginal_probability',.81)]:
        accuracy = met[(met.experiment=='synthetic')&(met.method==method)].accuracy.iloc[0]
        check(accuracy >= threshold, f'Synthetic {method} meets requested accuracy')
    result = {'passed': True, 'checks': len(checks), 'bootstrap_replicates': len(b),
              'details': checks}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'PASS: {len(checks)} checks; {len(b)} refitting bootstrap replicates.')
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'results')
    verify(parser.parse_args().output_dir)
