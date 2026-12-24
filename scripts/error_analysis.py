"""Break down false alarms and missed anomalies by operating condition.

Reads results/<method>/seed-*_target-*/scores.csv and applies the evaluator's
threshold (95th percentile of the calibration scores, per machine, section and
run). Operating conditions come from the DCASE filenames: bearing velocity
(vel), fan condition (n); gearbox files carry no attribute.

Writes to the output folder:
  error_rates.csv        AUC, FPR and recall per machine, domain, condition, method and target
                         count (AUC compares normal and anomalous clips of that condition only)
  persistent_errors.csv  test clips misclassified in every seed, with the methods that fail on them

Usage: python scripts/error_analysis.py results docs/error_analysis
"""
import argparse
from pathlib import Path
import re

import pandas as pd
from sklearn.metrics import roc_auc_score

LABELS = {'mfcc': 'MFCC/IF', 'ae': 'Autoencoder', 'panns': 'PANNs/kNN'}
RUN = re.compile(r'seed-(\d+)_target-(\d+)$')
CONDITION = {'bearing': re.compile(r'_(vel_\d+)_'), 'fan': re.compile(r'_(n_[A-Z])(?:_|\.)')}


def condition(path: str, machine: str) -> str:
    pattern = CONDITION.get(machine)
    if pattern is None:
        return 'all'
    match = pattern.search(Path(path).name)
    if not match:
        raise ValueError(f'No operating condition in {path}')
    return match.group(1)


def decisions(scores: pd.DataFrame) -> pd.DataFrame:
    """Test rows with the flagged decision, using the calibration rows for the threshold."""
    out = []
    for _, group in scores.groupby(['machine', 'section']):
        limit = group.loc[group['role'] == 'calibration', 'score'].quantile(0.95)
        test = group[group['role'] == 'test'].copy()
        test['flagged'] = test['score'] > limit
        out.append(test)
    test = pd.concat(out, ignore_index=True)
    test['condition'] = [condition(p, m) for p, m in zip(test['path'], test['machine'])]
    return test


def load(results: Path, methods: list[str]) -> pd.DataFrame:
    frames = []
    for method in methods:
        for path in sorted((results / method).glob('seed-*_target-*/scores.csv')):
            seed, target = map(int, RUN.search(path.parent.name).groups())
            frame = decisions(pd.read_csv(path))
            frames.append(frame.assign(method=LABELS[method], seed=seed, target=target))
    if not frames:
        raise ValueError(f'No scores under {results}')
    return pd.concat(frames, ignore_index=True)


def error_rates(test: pd.DataFrame) -> pd.DataFrame:
    keys = ['machine', 'domain', 'condition', 'method', 'target']
    per_seed = test.groupby(keys + ['label', 'seed'])['flagged'].agg(['mean', 'size']).reset_index()
    stats = per_seed.groupby(keys + ['label']).agg(rate=('mean', 'mean'), std=('mean', 'std'), n=('size', 'first'))
    wide = stats.unstack('label')
    auc = test.groupby(keys + ['seed'])[['label', 'score']].apply(
        lambda g: roc_auc_score(g['label'] == 'anomaly', g['score'])).groupby(level=keys).mean()
    return pd.DataFrame({'auc': auc, 'n_normal': wide['n', 'normal'], 'fpr': wide['rate', 'normal'], 'fpr_std': wide['std', 'normal'],
                         'n_anomaly': wide['n', 'anomaly'], 'recall': wide['rate', 'anomaly'],
                         'recall_std': wide['std', 'anomaly']}).round(3).reset_index()


def persistent_errors(test: pd.DataFrame, target: int) -> pd.DataFrame:
    """Clips a method gets wrong in every seed at the given target count."""
    test = test[test['target'] == target].copy()
    test['wrong'] = test['flagged'] != (test['label'] == 'anomaly')
    keys = ['machine', 'domain', 'condition', 'label', 'path']
    always = test.groupby(keys + ['method'])['wrong'].all().reset_index()
    always = always[always['wrong']]
    out = always.groupby(keys)['method'].agg(n_methods='size', methods='; '.join).reset_index()
    out.insert(0, 'error', out['label'].map({'normal': 'false alarm', 'anomaly': 'missed anomaly'}))
    return out.sort_values(['machine', 'error', 'n_methods', 'path'], ascending=[True, True, False, True])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('results', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--methods', nargs='+', default=['mfcc', 'ae', 'panns'], choices=LABELS)
    p.add_argument('--target', type=int, default=10, help='target count for the persistent errors')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    test = load(args.results, args.methods)
    rates = error_rates(test)
    rates.to_csv(args.output / 'error_rates.csv', index=False)
    errors = persistent_errors(test, args.target)
    errors.to_csv(args.output / 'persistent_errors.csv', index=False)
    shown = rates[rates['target'].isin([0, args.target])]
    print(shown.to_string(index=False))
    print(f'\nClips wrong in every seed with {args.target} target clips, by number of methods that fail:')
    print(errors.groupby(['machine', 'domain', 'condition', 'error', 'n_methods']).size().unstack(fill_value=0).to_string())


if __name__ == '__main__':
    main()
