"""Summarise evaluator metrics over seeds per machine, domain and target count.

Usage: python scripts/summarize_metrics.py results/panns
"""
import argparse
import re
from pathlib import Path
import pandas as pd

RUN = re.compile(r'^seed-(\d+)_target-(\d+)$')
METRICS = ['auc', 'auc_dcase', 'pauc', 'recall', 'fpr']


def collect(results: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(results.glob('seed-*_target-*/metrics.csv')):
        match = RUN.match(path.parent.name)
        if not match:
            continue
        seed, target = map(int, match.groups())
        frames.append(pd.read_csv(path, dtype={'section': str}).assign(seed=seed, target=target))
    if not frames:
        raise ValueError(f'No seed-*_target-*/metrics.csv files under {results}')
    return pd.concat(frames, ignore_index=True)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    present = [m for m in METRICS if m in metrics.columns]  # older runs lack auc_dcase
    summary = metrics.groupby(['machine', 'domain', 'target'])[present].agg(['mean', 'std'])
    summary.columns = [f'{metric}_{stat}' for metric, stat in summary.columns]
    seeds = metrics.groupby(['machine', 'domain', 'target'])['seed'].nunique().rename('n_seeds')
    return summary.join(seeds).reset_index()


def table(summary: pd.DataFrame, domain: str, metric: str) -> pd.DataFrame:
    subset = summary[summary['domain'] == domain].set_index(['machine', 'target'])
    cells = subset.apply(lambda r: f"{r[f'{metric}_mean']:.3f} ± {r[f'{metric}_std']:.3f}", axis=1)
    return cells.unstack('target')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('results', type=Path)
    args = p.parse_args()
    summary = summarize(collect(args.results))
    summary.to_csv(args.results / 'summary.csv', index=False)
    for domain in ('target', 'source'):
        for metric in ('auc', 'fpr'):
            print(f'\n{domain} {metric}, mean ± std over seeds, columns = target clips')
            print(table(summary, domain, metric).to_string())
    print(f'\nSaved {args.results / "summary.csv"}')


if __name__ == '__main__':
    main()