"""Evaluate clip scores. Higher scores must indicate more anomalous audio.

Two AUC definitions are reported per domain:

* ``auc``: normal and anomalous clips of that domain only (domain-restricted
  analysis used in the README tables so far).
* ``auc_dcase``: normal clips of that domain against the anomalous clips of
  *both* domains, as in the official DCASE 2024 Task 2 evaluator
  (``(y_domain == d) | (y_true != 0)``). For ``pooled`` both are identical.

``pauc`` uses scikit-learn's McClish-standardised partial AUC at FPR <= 0.1,
the same call as the DCASE evaluator; DCASE only uses the pooled value.
``official_score`` is the harmonic mean of source/target ``auc_dcase`` and the
pooled ``pauc`` over all sections, with the evaluator's epsilon clamp.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import hmean
from sklearn.metrics import roc_auc_score

MAX_FPR = 0.1


def evaluate(rows, quantile=0.95):
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r['machine'], r['section'])].append(r)
    output = []
    for (machine, section), group in sorted(grouped.items()):
        calibration = [float(r['score']) for r in group if r['role'] == 'calibration']
        if not calibration or not np.isfinite(calibration).all():
            raise ValueError(f"Missing or invalid calibration scores for {machine}/{section}")
        threshold = float(np.quantile(calibration, quantile))
        test = [r for r in group if r['role'] == 'test']
        all_anomalies = [r for r in test if r['label'] == 'anomaly']
        for domain in ('source', 'target', 'pooled'):
            subset = [r for r in test if domain == 'pooled' or r['domain'] == domain]
            labels = [int(r['label'] == 'anomaly') for r in subset]
            scores = np.asarray([float(r['score']) for r in subset])
            if set(labels) != {0, 1} or not np.isfinite(scores).all():
                raise ValueError(f"Missing classes or invalid scores for {machine}/{section}/{domain}")
            normals = [r for r in subset if r['label'] != 'anomaly']
            dcase_rows = normals + all_anomalies
            dcase_auc = roc_auc_score([int(r['label'] == 'anomaly') for r in dcase_rows],
                                      [float(r['score']) for r in dcase_rows])
            predicted = scores > threshold
            labels = np.asarray(labels)
            output.append(dict(machine=machine, section=section, domain=domain,
                n_normal=int((labels == 0).sum()), n_anomaly=int((labels == 1).sum()),
                threshold=threshold, auc=roc_auc_score(labels, scores),
                pauc=roc_auc_score(labels, scores, max_fpr=MAX_FPR),
                recall=float(predicted[labels == 1].mean()), fpr=float(predicted[labels == 0].mean()),
                auc_dcase=dcase_auc))
    return output


def official_score(results):
    """Harmonic mean as in the DCASE 2024 Task 2 evaluator (selected subset only)."""
    values = [float(r['auc_dcase']) for r in results if r['domain'] in ('source', 'target')]
    values += [float(r['pauc']) for r in results if r['domain'] == 'pooled']
    if not values:
        raise ValueError('No metrics to aggregate')
    return float(hmean(np.maximum(values, sys.float_info.epsilon)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('scores', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    with args.scores.open(newline='') as f: rows = list(csv.DictReader(f))
    if not rows: raise ValueError('No scores')
    results = evaluate(rows)
    with args.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys()); w.writeheader(); w.writerows(results)
    print(f'DCASE-style official score (selected subset): {official_score(results):.4f}')

if __name__ == '__main__': main()
