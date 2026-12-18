"""Compare detectors side by side from their evaluator metrics.

Each results folder must contain seed-*_target-*/metrics.csv written by
acousticpulse.evaluate. Methods without a folder are skipped.

Usage: python scripts/compare_methods.py results --methods mfcc ae panns
"""
import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_metrics import collect  # noqa: E402

LABELS = {'mfcc': 'MFCC/IF', 'ae': 'Autoencoder', 'panns': 'PANNs/kNN'}


def compare(results: Path, methods: list[str]) -> pd.DataFrame:
    frames = []
    for method in methods:
        folder = results / method
        if not any(folder.glob('seed-*_target-*/metrics.csv')):
            print(f'Skipping {method}: no metrics under {folder}', file=sys.stderr)
            continue
        frames.append(collect(folder).assign(method=LABELS.get(method, method)))
    if not frames:
        raise ValueError('No method has metrics')
    return pd.concat(frames, ignore_index=True)


def cell(values: pd.Series) -> str:
    return f'{values.mean():.3f} ± {values.std():.3f}' if values.notna().any() else '–'


def pivot(metrics: pd.DataFrame, domain: str, metric: str) -> pd.DataFrame:
    subset = metrics[metrics['domain'] == domain]
    if metric not in subset.columns:
        return pd.DataFrame()
    return subset.groupby(['machine', 'method', 'target'])[metric].apply(cell).unstack('target')


def markdown(table: pd.DataFrame) -> str:
    header = ['Machine', 'Method'] + [str(c) for c in table.columns]
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for (machine, method), row in table.iterrows():
        lines.append('| ' + ' | '.join([machine, method, *row.astype(str)]) + ' |')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('results', type=Path)
    p.add_argument('--methods', nargs='+', default=['mfcc', 'ae', 'panns'])
    args = p.parse_args()
    metrics = compare(args.results, args.methods)
    metrics.to_csv(args.results / 'comparison_long.csv', index=False)
    for domain, metric in [('target', 'auc'), ('source', 'auc'), ('target', 'auc_dcase'),
                           ('source', 'auc_dcase'), ('pooled', 'pauc'), ('target', 'fpr'), ('target', 'recall')]:
        table = pivot(metrics, domain, metric)
        if not table.empty:
            print(f'\n### {domain} {metric} (mean ± std over seeds; columns = target clips)\n')
            print(markdown(table))
    print(f'\nSaved {args.results / "comparison_long.csv"}')


if __name__ == '__main__':
    main()
