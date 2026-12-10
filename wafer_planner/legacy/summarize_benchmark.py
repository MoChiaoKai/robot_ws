#!/usr/bin/env python3
"""
Summarize bench_v2/results.csv into per-(alg, map, type, N) statistics:
success rate, median [IQR] of first-solution time, total time, cost,
path length, plus the number of primitives actually used.

Writes summary.csv and summary.xlsx next to the input CSV.

Usage:
    python3 summarize_benchmark.py [results.csv]
"""
import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)

import os
import sys

import numpy as np
import pandas as pd

CSV = sys.argv[1] if len(sys.argv) > 1 else \
    f'{_WS}/third_party/dynoplan/dynobench/result/bench_v2/results.csv'

MAP_ORDER = ['barn0', 'barn4', 'barn5']
TYPE_ORDER = ['long', 'short', 'mixed']


def med_iqr(s):
    s = pd.to_numeric(s, errors='coerce').dropna()
    if s.empty:
        return '-'
    q1, q2, q3 = np.percentile(s, [25, 50, 75])
    return f'{q2:.2f} [{q1:.2f}, {q3:.2f}]'


def summarize(df):
    rows = []
    for (alg, m, t, n), g in df.groupby(['alg', 'map', 'type', 'N']):
        ok = g[g['feasible'] == 1]
        rows.append({
            'alg': alg, 'map': m, 'type': t, 'N': n,
            'runs': len(g),
            'success': f'{len(ok)}/{len(g)}',
            'success_rate': len(ok) / len(g),
            't_first_s': med_iqr(g.loc[g['solved'] == 1, 't_first_s']),
            't_total_s': med_iqr(ok['t_total_s']),
            'cost_s': med_iqr(ok['cost']),
            'length_m': med_iqr(ok['length_m']),
            'tortuosity': med_iqr(ok['tortuosity']),
            'max_vw': med_iqr(ok['max_vw']),
            'slip_violations': int((ok['slip_ok'] == 0).sum()),
            'prims_used': med_iqr(g['prims_used']),
        })
    out = pd.DataFrame(rows)
    out['map'] = pd.Categorical(out['map'], MAP_ORDER)
    out['type'] = pd.Categorical(out['type'], TYPE_ORDER)
    return out.sort_values(['map', 'type', 'N', 'alg']).reset_index(drop=True)


def overall(df):
    rows = []
    for (alg, m, t), g in df.groupby(['alg', 'map', 'type']):
        ok = g[g['feasible'] == 1]
        rows.append({
            'alg': alg, 'map': m, 'type': t,
            'success': f'{len(ok)}/{len(g)}',
            't_first_s': med_iqr(g.loc[g['solved'] == 1, 't_first_s']),
            'cost_s': med_iqr(ok['cost']),
            'length_m': med_iqr(ok['length_m']),
        })
    out = pd.DataFrame(rows)
    out['map'] = pd.Categorical(out['map'], MAP_ORDER)
    out['type'] = pd.Categorical(out['type'], TYPE_ORDER)
    return out.sort_values(['map', 'type', 'alg']).reset_index(drop=True)


def main():
    df = pd.read_csv(CSV)
    for c in ['solved', 'feasible', 'slip_ok']:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype(int)

    per_n = summarize(df)
    per_type = overall(df)
    raw_dir = os.path.dirname(CSV)
    per_n.to_csv(f'{raw_dir}/summary.csv', index=False)
    with pd.ExcelWriter(f'{raw_dir}/summary.xlsx') as xw:
        per_type.to_excel(xw, sheet_name='overall', index=False)
        per_n.drop(columns='success_rate').to_excel(xw, sheet_name='per_N', index=False)
        df.to_excel(xw, sheet_name='raw_runs', index=False)

    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 500)
    print(per_type.to_string(index=False))
    print()
    print(per_n.drop(columns=['success_rate', 'tortuosity']).to_string(index=False))


if __name__ == '__main__':
    main()
