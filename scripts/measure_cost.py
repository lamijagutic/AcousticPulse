"""Measure peak memory, time per clip and model size of the three detectors on this machine.

Every measurement runs in its own process and reports that process's peak
resident memory, which includes Python and the imported libraries.

- inference: load one fan model and score WAV files one at a time, audio loading
  included. The first clip is an untimed warm-up. As in acousticpulse.panns_knn,
  PANNs embeds all clips before the neighbour search; time per clip is the sum of
  both. Alternating them clip by clip made the embedding about three times slower.
- fit: run the method's own command on one partition (all three machines). The
  autoencoder and PANNs reuse the cached log-mel frames and embeddings if present.

The autoencoder script does not save its weights, so its inference is measured
with untrained weights of the same architecture; memory and time do not depend
on the weight values. Runs on CPU, macOS or Linux.

Usage: python scripts/measure_cost.py data results docs/error_analysis/cost.csv
"""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = 'seed-11_target-10'
METHODS = {'mfcc': 'MFCC/IF', 'ae': 'Autoencoder', 'panns': 'PANNs/kNN'}
MB = 1e6


def scorer(method, results, workdir):
    """Return (stages, model size in bytes); each stage maps the previous stage's output, starting from a WAV path."""
    import numpy as np
    if method == 'mfcc':
        import joblib
        from acousticpulse.classical import features
        path = results / 'mfcc' / RUN / 'fan-00.joblib'
        model = joblib.load(path)
        return [lambda wav: float(-model.score_samples(features(wav).reshape(1, -1))[0])], path.stat().st_size
    if method == 'ae':
        import torch
        from scripts.autoencoder.autoencoder import DCASEAutoencoder, extract_context_windows, score_windows
        path = Path(workdir) / 'autoencoder.pt'
        model = DCASEAutoencoder(input_dim=640)
        torch.save(model.state_dict(), path)
        mean, std = np.zeros((1, 640), np.float32), np.ones((1, 640), np.float32)
        device = torch.device('cpu')
        return [lambda wav: score_windows(model, (extract_context_windows(wav) - mean) / std, device)], path.stat().st_size
    import csv
    from sklearn.neighbors import NearestNeighbors
    from acousticpulse.panns_knn import CHECKPOINT, embedding, load_model
    stored = np.load(results / 'panns' / 'embeddings' / 'panns_train_embeddings_fan.npz')
    by_name = dict(zip(stored['names'], stored['vectors']))
    with (results / 'partitions' / f'{RUN}.csv').open(newline='') as f:
        fit = np.array([by_name[Path(r['path']).name] for r in csv.DictReader(f)
                        if r['machine'] == 'fan' and r['role'] == 'fit'])
    network = load_model()
    neighbours = NearestNeighbors(n_neighbors=1, metric='cosine').fit(fit)
    size = CHECKPOINT.stat().st_size + fit.nbytes
    return [lambda wav: embedding(network, wav), lambda v: float(neighbours.kneighbors(v[None, :])[0][0, 0])], size


def worker(method, data, results, clips):
    items = sorted((data / 'fan' / 'test').glob('*.wav'))[:clips + 1]
    total = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        stages, size = scorer(method, results, tmp)
        for stage in stages:
            outputs, seconds = [stage(items[0])], []
            for item in items[1:]:
                start = time.perf_counter()
                outputs.append(stage(item))
                seconds.append(time.perf_counter() - start)
            total += sorted(seconds)[len(seconds) // 2]
            items = outputs
    print('RESULT ' + json.dumps(dict(seconds=total, size=size)))


def run(command):
    """Run a command; return its output, wall time and peak resident memory in bytes."""
    start = time.perf_counter()
    with tempfile.TemporaryFile('w+') as log:
        process = subprocess.Popen([sys.executable, *command], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        log.seek(0)
        output = log.read()
    if process.returncode:
        raise RuntimeError(f'{command} failed:\n{output[-2000:]}')
    unit = 1 if platform.system() == 'Darwin' else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
    return output, time.perf_counter() - start, usage.ru_maxrss * unit


def fit_command(method, data, results, out):
    partition = str(results / 'partitions' / f'{RUN}.csv')
    if method == 'mfcc':
        return ['-m', 'acousticpulse.classical', str(data), partition, out, '--seed', '11']
    if method == 'ae':
        return ['-m', 'scripts.autoencoder.autoencoder', str(data), partition, out, '--seed', '11', '--epochs', '10']
    return ['-m', 'acousticpulse.panns_knn', str(data), partition, out]


def main():
    import pandas as pd
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data', type=Path)
    p.add_argument('results', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--clips', type=int, default=50)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--skip-fit', action='store_true')
    p.add_argument('--worker', choices=METHODS, help=argparse.SUPPRESS)
    args = p.parse_args()
    data, results = args.data.resolve(), args.results.resolve()
    if args.worker:
        sys.path.insert(0, str(ROOT))
        worker(args.worker, data, results, args.clips)
        return
    rows = []
    for method, label in METHODS.items():
        runs = []
        for _ in range(args.repeats):
            output, _, peak = run([str(Path(__file__).resolve()), str(data), str(results), str(args.output),
                                   '--worker', method, '--clips', str(args.clips)])
            found = json.loads(next(line for line in output.splitlines() if line.startswith('RESULT '))[7:])
            runs.append((peak, found['seconds'], found['size']))
        peaks, seconds, sizes = zip(*runs)
        row = dict(method=label, inference_peak_mb=round(max(peaks) / MB), inference_peak_min_mb=round(min(peaks) / MB),
                   ms_per_clip=round(1000 * sorted(seconds)[len(seconds) // 2], 1), model_mb=round(sizes[0] / MB, 2))
        if not args.skip_fit:
            with tempfile.TemporaryDirectory() as tmp:
                _, elapsed, peak = run(fit_command(method, data, results, tmp))
            row.update(fit_peak_mb=round(peak / MB), fit_seconds=round(elapsed, 1))
        rows.append(row)
        print(row, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
