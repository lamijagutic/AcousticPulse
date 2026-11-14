"""Fit an MFCC/Isolation Forest baseline and export held-out clip scores."""
import argparse
import csv
import json
import time
from pathlib import Path
import joblib
import librosa
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from acousticpulse.protocol import verify_recordings


def features(path):
    audio, sr = librosa.load(path, sr=16000, mono=True)
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError(f'Invalid audio: {path}')
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20, n_fft=1024, hop_length=512)
    return np.concatenate((mfcc.mean(axis=1), mfcc.std(axis=1)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('partition', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--seed', type=int, required=True)
    args = p.parse_args()
    with args.partition.open(newline='') as f: rows = list(csv.DictReader(f))
    verify_recordings(args.data, rows)
    args.output.mkdir(parents=True, exist_ok=True)
    scores = []
    # Load audio and compute MFCCs once, untimed, so one-off library initialisation
    # is not attributed to the first recording's feature_seconds.
    features(args.data / next(r['path'] for r in rows if r['role'] != 'excluded'))
    for machine, section in sorted({(r['machine'], r['section']) for r in rows}):
        group = [r for r in rows if (r['machine'], r['section']) == (machine, section) and r['role'] != 'excluded']
        vectors = []
        for row in group:
            start = time.perf_counter()
            v = features(args.data / row['path'])
            vectors.append(v)
            row['feature_seconds'] = time.perf_counter() - start
        fit = np.array([v for r, v in zip(group, vectors) if r['role'] == 'fit'])
        if not len(fit): raise ValueError(f'No fit data for {machine}/{section}')
        model = make_pipeline(StandardScaler(), IsolationForest(n_estimators=100, random_state=args.seed, n_jobs=1))
        model.fit(fit)
        joblib.dump(model, args.output / f'{machine}-{section}.joblib')
        for row, vector in zip(group, vectors):
            if row['role'] not in ('calibration', 'test'): continue
            start = time.perf_counter()
            row['score'] = float(-model.score_samples(vector.reshape(1, -1))[0])
            row['score_seconds'] = time.perf_counter() - start
            scores.append(row)
    if not scores: raise ValueError('No held-out scores')
    with (args.output / 'scores.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=scores[0].keys()); w.writeheader(); w.writerows(scores)
    (args.output / 'config.json').write_text(json.dumps({'method': 'mfcc_isolation_forest', 'seed': args.seed, 'sample_rate': 16000, 'n_mfcc': 20, 'threshold_quantile': 0.95}, indent=2) + '\n')

if __name__ == '__main__': main()
