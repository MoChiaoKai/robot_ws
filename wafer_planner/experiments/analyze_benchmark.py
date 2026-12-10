#!/usr/bin/env python3
"""
Analyze original_libs benchmark/results.csv (produced by run_benchmark.py).

Outputs (next to the CSV):
  summary_per_N.csv      per (alg, map, type, N): success, median [IQR] of times / costs
  summary.xlsx           sheets: overall, per_N, paired_tests, raw_runs
  report.md              key numbers + paired statistical tests
  fig_success.png        success rate vs N (per primitive type)
  fig_time.png           first-feasible-solution time vs N
  fig_cost.png           first / best cost vs N

Only (alg,map,type,N) groups where BOTH algorithms have the same number of
reps are used, so a partially finished run does not bias the comparison.

Usage:
    python3 analyze_benchmark_fair.py [results.csv]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)

import os
import sys

import numpy as np
import pandas as pd

CSV = sys.argv[1] if len(sys.argv) > 1 else \
    f'{_WS}/wafer_planner/results/benchmarks/original_libs/results.csv'
OUT = os.path.dirname(os.path.abspath(CSV))

MAP_ORDER = ['barn0', 'barn4', 'barn5']
TYPE_ORDER = ['long', 'short', 'mixed']
ALG_NAME = {'dbastar': 'DB-A* + Crocoddyl', 'idbastar': 'iDb-A*'}
NUM = ['t_raw_first_s', 't_feas_first_s', 'cost_first', 'cost_best', 'n_sol',
       'length_m', 'tortuosity', 'max_vw', 'wall_s']


def med_iqr(s):
    s = pd.to_numeric(s, errors='coerce').dropna()
    if s.empty:
        return '-'
    q1, q2, q3 = np.percentile(s, [25, 50, 75])
    return f'{q2:.2f} [{q1:.2f}, {q3:.2f}]'


def md(d, index=False):
    try:
        return d.to_markdown(index=index)
    except ImportError:  # tabulate not installed
        return '```\n' + d.to_string(index=index) + '\n```'


def load():
    df = pd.read_csv(CSV)
    for c in ['solved_raw', 'feasible', 'slip_ok']:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype(int)
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    # keep only reps that exist for BOTH algorithms in the same cell
    key = ['map', 'type', 'N', 'rep']
    both = df.groupby(key)['alg'].nunique()
    both = both[both == df['alg'].nunique()].reset_index()[key]
    n_before = len(df)
    df = df.merge(both, on=key)
    return df, n_before - len(df)


def per_group(df, keys):
    rows = []
    for k, g in df.groupby(keys, observed=True):
        ok = g[g['feasible'] == 1]
        r = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        r.update({
            'runs': len(g),
            'success': f'{len(ok)}/{len(g)}',
            'success_rate': round(len(ok) / len(g), 3),
            't_raw_first_s': med_iqr(g.loc[g['solved_raw'] == 1, 't_raw_first_s']),
            't_feas_first_s': med_iqr(ok['t_feas_first_s']),
            'cost_first': med_iqr(ok['cost_first']),
            'cost_best': med_iqr(ok['cost_best']),
            'length_m': med_iqr(ok['length_m']),
            'max_vw': med_iqr(ok['max_vw']),
            'slip_violations': int((ok['slip_ok'] == 0).sum()),
        })
        rows.append(r)
    out = pd.DataFrame(rows)
    if 'map' in out:
        out['map'] = pd.Categorical(out['map'], MAP_ORDER)
    if 'type' in out:
        out['type'] = pd.Categorical(out['type'], TYPE_ORDER)
    return out.sort_values([k for k in keys if k != 'alg'] + ['alg']).reset_index(drop=True)


def paired_tests(df):
    from scipy.stats import wilcoxon, fisher_exact
    rows = []
    key = ['map', 'type', 'N', 'rep']
    # success: 2x2 table
    s = df.pivot_table(index=key, columns='alg', values='feasible')
    tab = [[int(s['dbastar'].sum()), int(len(s) - s['dbastar'].sum())],
           [int(s['idbastar'].sum()), int(len(s) - s['idbastar'].sum())]]
    _, p = fisher_exact(tab)
    rows.append({'metric': 'success rate', 'n': len(s),
                 'dbastar': f'{s["dbastar"].mean():.1%}', 'idbastar': f'{s["idbastar"].mean():.1%}',
                 'note': 'Fisher exact (unpaired)', 'p_value': p})
    ok = df[df['feasible'] == 1]
    for m, better in [('t_feas_first_s', 'lower'), ('cost_first', 'lower'), ('cost_best', 'lower')]:
        p = ok.pivot_table(index=key, columns='alg', values=m).dropna()
        if len(p) < 6:
            continue
        d, i = p['dbastar'], p['idbastar']
        try:
            pv = wilcoxon(d, i).pvalue
        except ValueError:
            pv = float('nan')
        rows.append({'metric': m, 'n': len(p),
                     'dbastar': f'median {d.median():.2f}', 'idbastar': f'median {i.median():.2f}',
                     'note': f'iDb better in {(i < d).mean():.0%} of pairs; median ratio iDb/DB = {(i / d).median():.2f}',
                     'p_value': pv})
    return pd.DataFrame(rows)


def plots(df):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed -> skipping figures')
        return
    colors = {'dbastar': '#2a6fdb', 'idbastar': '#e0672b'}
    Ns = sorted(df['N'].unique())
    ok = df[df['feasible'] == 1]

    def grid(fn, ylabel, fname, logy=False):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
        for ax, t in zip(axes, TYPE_ORDER):
            for a in ['dbastar', 'idbastar']:
                fn(ax, t, a, colors[a])
            ax.set_title(f'{t} primitives')
            ax.set_xscale('log')
            ax.set_xticks(Ns)
            ax.set_xticklabels([str(n) for n in Ns])
            ax.set_xlabel('library size N')
            ax.grid(alpha=.3)
            if logy:
                ax.set_yscale('log')
        axes[0].set_ylabel(ylabel)
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(f'{OUT}/{fname}', dpi=150)
        plt.close(fig)

    def succ(ax, t, a, c):
        g = df[(df['type'] == t) & (df['alg'] == a)].groupby('N')['feasible'].mean() * 100
        ax.plot(g.index.to_numpy(), g.to_numpy(), 'o-', color=c, label=ALG_NAME[a])
        ax.set_ylim(-5, 105)

    def tfeas(ax, t, a, c):
        g = ok[(ok['type'] == t) & (ok['alg'] == a)].groupby('N')['t_feas_first_s']
        med, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
        ax.plot(med.index.to_numpy(), med.to_numpy(), 'o-', color=c, label=ALG_NAME[a])
        ax.fill_between(med.index.to_numpy(), q1.to_numpy(), q3.to_numpy(), color=c, alpha=.15)

    def cost(ax, t, a, c):
        g = ok[(ok['type'] == t) & (ok['alg'] == a)].groupby('N')
        ax.plot(g['cost_first'].median().index.to_numpy(), g['cost_first'].median().to_numpy(), 'o--',
                color=c, label=f'{ALG_NAME[a]} (first)')
        if a == 'idbastar':
            ax.plot(g['cost_best'].median().index.to_numpy(), g['cost_best'].median().to_numpy(), 's-',
                    color=c, label=f'{ALG_NAME[a]} (best in budget)')

    grid(succ, 'success rate (%)', 'fig_success.png')
    grid(tfeas, 'time to first feasible traj. (s)', 'fig_time.png', logy=True)
    grid(cost, 'trajectory duration cost (s)', 'fig_cost.png')


def main():
    df, dropped = load()
    per_n = per_group(df, ['alg', 'map', 'type', 'N'])
    per_type = per_group(df, ['alg', 'map', 'type'])
    per_alg = per_group(df, ['alg'])
    tests = paired_tests(df)

    per_n.to_csv(f'{OUT}/summary_per_N.csv', index=False)
    with pd.ExcelWriter(f'{OUT}/summary.xlsx') as xw:
        per_alg.to_excel(xw, sheet_name='overall', index=False)
        per_type.to_excel(xw, sheet_name='per_map_type', index=False)
        per_n.to_excel(xw, sheet_name='per_N', index=False)
        tests.to_excel(xw, sheet_name='paired_tests', index=False)
        df.to_excel(xw, sheet_name='raw_runs', index=False)
    plots(df)

    status = df.groupby(['alg', 'status']).size().unstack(fill_value=0)
    with open(f'{OUT}/report.md', 'w') as f:
        f.write(f'# benchmark report\n\nruns used: {len(df)} (dropped {dropped} unmatched)\n\n')
        f.write('## Overall\n\n' + md(per_alg) + '\n\n')
        f.write('## Paired tests\n\n' + md(tests) + '\n\n')
        f.write('## Run status\n\n' + md(status, True) + '\n\n')
        f.write('## Per map / type\n\n' + md(per_type) + '\n\n')
        f.write('## Per N\n\n' + md(per_n) + '\n')

    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 500)
    print(f'runs used: {len(df)} (dropped {dropped} unmatched)\n')
    print(per_alg.to_string(index=False), '\n')
    print(tests.to_string(index=False), '\n')
    print(status.to_string(), '\n')
    print(per_type.to_string(index=False))
    print(f'\nwritten to {OUT}: summary_per_N.csv summary.xlsx report.md fig_*.png')


if __name__ == '__main__':
    main()
