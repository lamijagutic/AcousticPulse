"""Score held-out clips with a kNN detector on frozen PANNs CNN14 16 kHz embeddings; 16 kHz recordings are used without resampling."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import librosa
import numpy as np
from acousticpulse.panns_knn import score_partition
from acousticpulse.protocol import verify_recordings

SAMPLE_RATE = 16000
CHECKPOINT = Path.home() / 'panns_data' / 'Cnn14_16k_mAP=0.438.pth'
CHECKPOINT_SHA256 = 'e2ee543a27919542c2ea03eabaa70b24dcd4e6c8e05621de6b67a94e4c5058e6'
CACHE = Path('results') / 'panns_16k' / 'embeddings'


def load_model(checkpoint=CHECKPOINT):
    import torch
    from panns_inference.models import Cnn14
    if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError(f'Unexpected checkpoint contents: {checkpoint}')
    network = Cnn14(sample_rate=SAMPLE_RATE, window_size=512, hop_size=160, mel_bins=64, fmin=50, fmax=8000, classes_num=527)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    network.load_state_dict(state['model'])
    return network.eval()


def embedding(model, path):
    import torch
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError(f'Invalid audio: {path}')
    with torch.no_grad():
        output = model(torch.from_numpy(audio[None, :]))
    return output['embedding'][0].numpy()


def cached_embeddings(model, data_root, machine, split, cache_dir=CACHE):
    cache = Path(cache_dir) / f'panns_16k_{split}_embeddings_{machine}.npz'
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
    (args.output / 'config.json').write_text(json.dumps({'method': 'panns_cnn14_16k_knn', 'checkpoint': CHECKPOINT.name, 'checkpoint_sha256': CHECKPOINT_SHA256, 'sample_rate': SAMPLE_RATE, 'k': args.k, 'metric': 'cosine', 'threshold_quantile': 0.95}, indent=2) + '\n')

if __name__ == '__main__': main()