"""Evaluate clip scores. Higher scores must indicate more anomalous audio."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score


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
        for domain in ('source', 'target', 'pooled'):
            subset = [r for r in test if domain == 'pooled' or r['domain'] == domain]
            labels = [int(r['label'] == 'anomaly') for r in subset]
            scores = np.asarray([float(r['score']) for r in subset])
            if set(labels) != {0, 1} or not np.isfinite(scores).all():
                raise ValueError(f"Missing classes or invalid scores for {machine}/{section}/{domain}")
            predicted = scores > threshold
            labels = np.asarray(labels)
            output.append(dict(machine=machine, section=section, domain=domain,
                n_normal=int((labels == 0).sum()), n_anomaly=int((labels == 1).sum()),
                threshold=threshold, auc=roc_auc_score(labels, scores),
                pauc=roc_auc_score(labels, scores, max_fpr=0.1),
                recall=float(predicted[labels == 1].mean()), fpr=float(predicted[labels == 0].mean())))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scores', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    with args.scores.open(newline='') as f: rows = list(csv.DictReader(f))
    if not rows: raise ValueError('No scores')
    results = evaluate(rows)
    with args.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys()); w.writeheader(); w.writerows(results)

if __name__ == '__main__': main()
