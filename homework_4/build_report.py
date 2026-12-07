"""Generate report values from complete results and compile the LaTeX PDF."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import pandas as pd

ROOT = Path(__file__).resolve().parent


def generate_values():
    out = ROOT/'results'
    q2 = json.loads((out/'q2_summary.json').read_text())
    q3 = json.loads((out/'q3_summary.json').read_text())
    rows = pd.read_csv(out/'q3_metrics.csv')
    pred = pd.read_csv(out/'q3_predictions.csv')
    macros = []
    def macro(name, value):
        macros.append('\\newcommand{\\'+name+'}{'+str(value)+'}')
    def money(x): return f'{x:,.2f}'
    def table_row(label, estimate, ci):
        return f'{label} & {money(estimate)} & $[{money(ci[0])},\\ {money(ci[1])}]$ \\\\'
    macro('QTwoRows','\n'.join([
        table_row('Outcome plug-in (refitting bootstrap)',q2['plugin_att'],q2['bootstrap']['ci95']),
        table_row('Augmented ATT (notebook saved)',q2['notebook_published']['att'],q2['notebook_published']['ci95']),
        table_row('Augmented ATT (fresh rerun)',q2['notebook_rerun']['att'],q2['notebook_rerun']['ci95']),
    ]))
    diff=q2['notebook_published']['att']-q2['plugin_att']
    macro('QTwoComparison',f"The plug-in is \\${money(diff)} below the notebook's saved augmented estimate. The fresh augmented result differs from that saved value by \\${money(abs(q2['notebook_rerun']['att']-q2['notebook_published']['att']))}. An out-of-fold plug-in contrast is \\${money(q2['notebook_rerun']['crossfit_plugin_att'])}, so both cross-fitting and residual correction contribute to the difference.")
    lo,hi=q2['bootstrap']['ci95']
    macro('BootstrapLow',money(lo));macro('BootstrapHigh',money(hi))
    saved=q2['notebook_published']['ci95']; w=hi-lo; nw=saved[1]-saved[0]
    zero='excludes' if lo>0 or hi<0 else 'includes'
    macro('BootstrapComparison',f"The bootstrap standard error is \\${money(q2['bootstrap']['standard_error'])}, and the interval width is \\${money(w)}, versus \\${money(nw)} for the notebook's saved interval. The plug-in interval {zero} zero; the notebook's interval includes zero.")
    d=q3['duplicates']
    macro('QThreeProtocol',f" The split contains {q3['split_sizes']['train']:,}/{q3['split_sizes']['validation']:,}/{q3['split_sizes']['test']:,} rows. The eight candidates combine 150/300 boosting iterations, 15/31 maximum leaves, and L2 penalties 0/5; learning rate is 0.1, minimum leaf size 20, and early stopping is disabled. There are {d['extra_exact_duplicate_rows']} exact duplicate rows beyond the first occurrence, including {d['test_rows_identical_to_training_row']} test rows matching a training row; they are retained under the row-sampling protocol.")
    def lookup(experiment,method):
        return rows[(rows.experiment==experiment)&(rows.method==method)].iloc[0]
    for experiment,mac in [('synthetic','SyntheticRows'),('sex','SexRows')]:
        values=[]
        for method,label in [('ftu','FTU'),('marginal_probability','Uniform probability average'),('marginal_logit','Uniform logit average')]:
            r=lookup(experiment,method)
            values.append(f"{label} & {100*r.accuracy:.2f} & {r.DP:+.5f} & {r.EO:+.5f} & {r.PP:+.5f} \\\\")
        macro(mac,'\n'.join(values))
    baseline=q3['majority_baseline_test_accuracy']
    f=lookup('synthetic','ftu'); a=lookup('synthetic','marginal_probability')
    pos=int((pred.synthetic_marginal_probability>=.5).sum())
    tp=int(((pred.synthetic_marginal_probability>=.5)&(pred.income==1)).sum())
    improvements=', '.join(f"{k}: {abs(f[k]):.5f} to {abs(a[k]):.5f}" for k in ['DP','EO','PP'])
    macro('SyntheticInterpretation',f"FTU reaches {100*f.accuracy:.2f}\\% (above 83\\%), and probability averaging reaches {100*a.accuracy:.2f}\\% (above 81\\%). Absolute gaps shrink ({improvements}), while accuracy drops by {100*(f.accuracy-a.accuracy):.2f} percentage points. The all-zero majority baseline is {100*baseline:.2f}\\%: the averaged classifier predicts positive on only {pos:,} of {len(pred):,} rows, with {tp:,} true positives (recall {100*tp/int(pred.income.sum()):.2f}\\%). Thus the smaller gaps come with a largely majority-class decision rule; the requested accuracy threshold alone does not establish useful positive-class detection.")
    for exp,mac in [('synthetic','SyntheticModels'),('sex','SexModels')]:
        s=q3['selected']
        f,a=s[exp+'_ftu'],s[exp+'_included']
        macro(mac,f"Selected FTU/included models use {f['max_iter']}/{a['max_iter']} iterations, {f['max_leaf_nodes']}/{a['max_leaf_nodes']} maximum leaves, and L2 penalty {f['l2_regularization']:g}/{a['l2_regularization']:g}, respectively.")
    f=lookup('sex','ftu');a=lookup('sex','marginal_probability')
    macro('SexInterpretation',f"With sex as sensitive, accuracy changes from {100*f.accuracy:.2f}\\% to {100*a.accuracy:.2f}\\%. The absolute DP, EO, and PP gaps decrease by only {abs(f.DP)-abs(a.DP):.5f}, {abs(f.EO)-abs(a.EO):.5f}, and {abs(f.PP)-abs(a.PP):.5f}, respectively. These changes are much smaller than in the synthetic experiment, and substantial disparities remain. The logit-average sensitivity yields the same hard classifications and very similar sex-group gaps. Small point-estimate changes on one split should not be interpreted as a universal fairness improvement.")
    (out/'report_values.tex').write_text('\n'.join(macros)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--values-only',action='store_true')
    a=parser.parse_args()
    generate_values()
    if a.values_only: return
    tex=shutil.which('pdflatex')
    if not tex: raise SystemExit('Tables generated. Install pdflatex to rebuild the included PDF.')
    for _ in range(2):
        subprocess.run([tex,'-interaction=nonstopmode','-halt-on-error',
                        '-output-directory=results','-jobname=HW4_Solutions','solution.tex'],cwd=ROOT,check=True)
    print(ROOT/'results/HW4_Solutions.pdf')


if __name__=='__main__':main()
