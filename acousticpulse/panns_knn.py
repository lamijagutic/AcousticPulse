"""Score held-out clips with a kNN detector on frozen PANNs CNN14 32 kHz embeddings; 16 kHz recordings are resampled to 32 kHz."""
import argparse
import csv
import json
from pathlib import Path
import librosa
import numpy as np
from sklearn.neighbors import NearestNeighbors
from acousticpulse.protocol import verify_recordings

SAMPLE_RATE = 32000
CHECKPOINT = Path.home() / 'panns_data' / 'Cnn14_mAP=0.431.pth'
CACHE = Path('results') / 'panns' / 'embeddings'


def load_model(checkpoint=CHECKPOINT):
    from panns_inference import AudioTagging
    return AudioTagging(checkpoint_path=str(checkpoint), device='cpu')


def embedding(model, path):
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError(f'Invalid audio: {path}')
    _, output = model.inference(audio[None, :])
    return output[0]


def cached_embeddings(model, data_root, machine, split, cache_dir=CACHE):
    cache = Path(cache_dir) / f'panns_{split}_embeddings_{machine}.npz'
    if cache.exists():
        stored = np.load(cache)
        return dict(zip(stored['names'], stored['vectors']))
    paths = sorted((Path(data_root) / machine / split).glob('*.wav'))
    if not paths:
        raise FileNotFoundError(f'No WAV files for {machine}/{split} in {data_root}')
    vectors = []
    for i, path in enumerate(paths, 1):
        vectors.append(embedding(model, path))
        if i % 100 == 0 or i == len(paths):
            print(f'{machine}/{split}: embedded {i}/{len(paths)}')
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, names=[p.name for p in paths], vectors=np.array(vectors))
    return dict(zip((p.name for p in paths), vectors))


def knn_scores(fit, held_out, k):
    model = NearestNeighbors(n_neighbors=min(k, len(fit)), metric='cosine').fit(fit)
    distances, _ = model.kneighbors(held_out)
    return distances.mean(axis=1)


def score_partition(rows, vectors, k):
    scores = []
    for machine, section in sorted({(r['machine'], r['section']) for r in rows}):
        group = [r for r in rows if (r['machine'], r['section']) == (machine, section)]
        fit = np.array([vectors[r['path']] for r in group if r['role'] == 'fit'])
        if not len(fit):
            raise ValueError(f'No fit data for {machine}/{section}')
        held_out = [r for r in group if r['role'] in ('calibration', 'test')]
        distances = knn_scores(fit, np.array([vectors[r['path']] for r in held_out]), k)
        scores += [{**r, 'score': float(d)} for r, d in zip(held_out, distances)]
    if not scores:
        raise ValueError('No held-out scores')
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('partition', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--k', type=int, default=1)
    p.add_argument('--cache', type=Path, default=CACHE)
    args = p.parse_args()
    with args.partition.open(newline='') as f: rows = list(csv.DictReader(f))
    verify_recordings(args.data, rows)
    model = load_model()
    vectors = {}
    for machine, split in sorted({(r['machine'], r['split']) for r in rows}):
        by_name = cached_embeddings(model, args.data, machine, split, args.cache)
        vectors.update({f'{machine}/{split}/{name}': v for name, v in by_name.items()})
    scores = score_partition(rows, vectors, args.k)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'scores.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=scores[0].keys()); w.writeheader(); w.writerows(scores)
    (args.output / 'config.json').write_text(json.dumps({'method': 'panns_cnn14_knn', 'checkpoint': CHECKPOINT.name, 'sample_rate': SAMPLE_RATE, 'k': args.k, 'metric': 'cosine', 'threshold_quantile': 0.95}, indent=2) + '\n')

if __name__ == '__main__': main()