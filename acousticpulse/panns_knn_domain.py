"""Domain-wise kNN on cached PANNs embeddings: source and target fit clips are searched separately and the closer one sets the score."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from acousticpulse import panns_knn, panns_knn_16k
from acousticpulse.panns_knn import knn_scores
from acousticpulse.protocol import verify_recordings

NETWORKS = {'32k': panns_knn, '16k': panns_knn_16k}


def domain_knn_scores(fit_source, fit_target, held_out, k):
    distances = [knn_scores(fit_source, held_out, k)]
    if len(fit_target):
        distances.append(knn_scores(fit_target, held_out, k))
    return np.min(distances, axis=0)


def score_partition_by_domain(rows, vectors, k):
    scores = []
    for machine, section in sorted({(r['machine'], r['section']) for r in rows}):
        group = [r for r in rows if (r['machine'], r['section']) == (machine, section)]
        fit = [r for r in group if r['role'] == 'fit']
        fit_source = np.array([vectors[r['path']] for r in fit if r['domain'] == 'source'])
        fit_target = np.array([vectors[r['path']] for r in fit if r['domain'] == 'target'])
        if not len(fit_source):
            raise ValueError(f'No source fit data for {machine}/{section}')
        held_out = [r for r in group if r['role'] in ('calibration', 'test')]
        distances = domain_knn_scores(fit_source, fit_target, np.array([vectors[r['path']] for r in held_out]), k)
        scores += [{**r, 'score': float(d)} for r, d in zip(held_out, distances)]
    if not scores:
        raise ValueError('No held-out scores')
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('partition', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--network', choices=NETWORKS, required=True)
    p.add_argument('--k', type=int, default=5)
    args = p.parse_args()
    network = NETWORKS[args.network]
    with args.partition.open(newline='') as f: rows = list(csv.DictReader(f))
    verify_recordings(args.data, rows)
    vectors = {}
    for machine, split in sorted({(r['machine'], r['split']) for r in rows}):
        by_name = network.cached_embeddings(None, args.data, machine, split)
        vectors.update({f'{machine}/{split}/{name}': v for name, v in by_name.items()})
    scores = score_partition_by_domain(rows, vectors, args.k)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'scores.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=scores[0].keys()); w.writeheader(); w.writerows(scores)
    (args.output / 'config.json').write_text(json.dumps({'method': 'panns_cnn14_domain_knn', 'network': args.network, 'checkpoint': network.CHECKPOINT.name, 'k': args.k, 'metric': 'cosine', 'threshold_quantile': 0.95}, indent=2) + '\n')

if __name__ == '__main__': main()