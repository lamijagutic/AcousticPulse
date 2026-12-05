"""Score held-out clips with frozen PANNs CNN14 embeddings and a kNN detector."""
from pathlib import Path
import librosa
import numpy as np
from panns_inference import AudioTagging

SAMPLE_RATE = 32000
CHECKPOINT = Path.home() / 'panns_data' / 'Cnn14_mAP=0.431.pth'


def load_model(checkpoint=CHECKPOINT):
    return AudioTagging(checkpoint_path=str(checkpoint), device='cpu')


def embedding(model, path):
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError(f'Invalid audio: {path}')
    _, output = model.inference(audio[None, :])
    return output[0]