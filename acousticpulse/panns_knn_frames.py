"""Frame-level kNN on PANNs CNN14 32 kHz embeddings: each held-out frame is matched to the nearest fit frame and the clip score is its most distant frame."""
import argparse
import csv
import json
from pathlib import Path
import librosa
import numpy as np
from acousticpulse import panns_knn
from acousticpulse.panns_knn import knn_scores
from acousticpulse.protocol import verify_recordings

CACHE = Path('results') / 'panns_frames' / 'embeddings'


def frame_embeddings(network, path):
    import torch
    audio, _ = librosa.load(path, sr=panns_knn.SAMPLE_RATE, mono=True)
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError(f'Invalid audio: {path}')
    blocks = [network.conv_block1, network.conv_block2, network.conv_block3,
              network.conv_block4, network.conv_block5, network.conv_block6]
    with torch.no_grad():
        x = network.logmel_extractor(network.spectrogram_extractor(torch.from_numpy(audio[None, :])))
        x = network.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i, block in enumerate(blocks):
            x = block(x, pool_size=(2, 2) if i < 5 else (1, 1), pool_type='avg')
        x = torch.mean(x, dim=3).transpose(1, 2)
        return torch.relu(network.fc1(x))[0].numpy()


def cached_frame_embeddings(network, data_root, machine, split, cache_dir=CACHE):
    cache = Path(cache_dir) / f'panns_frames_{split}_embeddings_{machine}.npz'
    if cache.exists():
        stored = np.load(cache)
        return dict(zip(stored['names'], stored['frames']))
    paths = sorted((Path(data_root) / machine / split).glob('*.wav'))
    if not paths:
        raise FileNotFoundError(f'No WAV files for {machine}/{split} in {data_root}')
    frames = []
    for i, path in enumerate(paths, 1):
        frames.append(frame_embeddings(network, path).astype(np.float16))
        if i % 100 == 0 or i == len(paths):
            print(f'{machine}/{split}: embedded {i}/{len(paths)}')
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, names=[p.name for p in paths], frames=np.array(frames))
    return dict(zip((p.name for p in paths), frames))


def max_frame_scores(fit_frames, held_out_frames):
    fit = np.concatenate(fit_frames).astype(np.float32)
    flat = np.concatenate(held_out_frames).astype(np.float32)
    distances = knn_scores(fit, flat, k=1)
    bounds = np.cumsum([len(f) for f in held_out_frames])[:-1]
    return np.array([part.max() for part in np.split(distances, bounds)])


def score_partition_frames(rows, frames, k=1):
    scores = []
    for machine, section in sorted({(r['machine'], r['section']) for r in rows}):
        group = [r for r in rows if (r['machine'], r['section']) == (machine, section)]
        fit = [frames[r['path']] for r in group if r['role'] == 'fit']
        if not fit:
            raise ValueError(f'No fit data for {machine}/{section}')
        held_out = [r for r in group if r['role'] in ('calibration', 'test')]
        distances = max_frame_scores(fit, [frames[r['path']] for r in held_out])
        scores += [{**r, 'score': float(d)} for r, d in zip(held_out, distances)]
    if not scores:
        raise ValueError('No held-out scores')
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('partition', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--cache', type=Path, default=CACHE)
    args = p.parse_args()
    with args.partition.open(newline='') as f: rows = list(csv.DictReader(f))
    verify_recordings(args.data, rows)
    network = panns_knn.load_model().model
    frames = {}
    for machine, split in sorted({(r['machine'], r['split']) for r in rows}):
        by_name = cached_frame_embeddings(network, args.data, machine, split, args.cache)
        frames.update({f'{machine}/{split}/{name}': v for name, v in by_name.items()})
    scores = score_partition_frames(rows, frames)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'scores.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=scores[0].keys()); w.writeheader(); w.writerows(scores)
    (args.output / 'config.json').write_text(json.dumps({'method': 'panns_cnn14_frame_knn', 'checkpoint': panns_knn.CHECKPOINT.name, 'sample_rate': panns_knn.SAMPLE_RATE, 'k': 1, 'metric': 'cosine', 'frame_score': 'max', 'threshold_quantile': 0.95}, indent=2) + '\n')

if __name__ == '__main__': main()