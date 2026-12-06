import argparse
from pathlib import Path
import random
import time

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

FILE_PATTERN = (
    r"^(?P<machine>[^/]+)/(?P<split>[^/]+)/section_(?P<section>\d+)_"
    r"(?P<domain>source|target)_(?P<subsplit>train|test)_"
    r"(?P<label>normal|anomaly)_(?P<idx>\d+)_.+\.wav$"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_attributes_csv(data_dir: Path, explicit_csv: Path | None) -> Path:
    if explicit_csv is not None:
        if not explicit_csv.exists():
            raise FileNotFoundError(f"Navedeni CSV ne postoji: {explicit_csv}")
        return explicit_csv

    candidates = [
        data_dir / "attributes_00.csv",
        Path("attributes_00.csv"),
        *sorted(data_dir.rglob("attributes*.csv")),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Nisam pronašla attributes CSV. Proslijedi tačnu putanju preko --csv."
    )


def resolve_wav_path(data_dir: Path, rel_file_name: str) -> Path:
    rel_clean = str(rel_file_name).strip().lstrip("/")
    candidates = [
        data_dir / rel_clean,
        Path(rel_clean),
    ]
    # Ako rel_clean već počinje sa 'data/', provjeri i bez duplog 'data/data/'
    if rel_clean.startswith("data/"):
        candidates.append(data_dir.parent / rel_clean)

    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"WAV fajl nije pronađen za '{rel_file_name}' (traženo u {[str(c) for c in candidates]})."
    )


def load_metadata(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "file_name" not in df.columns:
        raise ValueError(f"Nedostaje kolona 'file_name'. Kolone: {df.columns.tolist()}")

    cleaned_names = df["file_name"].astype(str).str.strip()
    parsed = cleaned_names.str.extract(FILE_PATTERN)
    if parsed["machine"].isna().any():
        bad = cleaned_names[parsed["machine"].isna()].head(5).tolist()
        raise ValueError(f"Neki redovi ne odgovaraju očekivanom uzorku naziva: {bad}")

    out = pd.concat([df.assign(file_name=cleaned_names), parsed], axis=1)
    out["is_normal"] = (out["label"] == "normal").astype(int)
    return out


def extract_context_frames(
    wav_path: Path,
    sr: int = 16000,
    n_mels: int = 128,
    n_fft: int = 1024,
    hop_length: int = 512,
    context_frames: int = 5,
) -> np.ndarray:
    y, _ = librosa.load(wav_path, sr=sr, mono=True)
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    log_mel = librosa.power_to_db(mel + 1e-10).T  # (time_steps, n_mels)

    if log_mel.shape[0] < context_frames:
        pad = np.zeros((context_frames - log_mel.shape[0], n_mels), dtype=np.float32)
        log_mel = np.vstack([log_mel, pad])

    windows = np.lib.stride_tricks.sliding_window_view(
        log_mel, window_shape=(context_frames, n_mels)
    ).reshape(-1, context_frames * n_mels)
    return windows.astype(np.float32)


class DenseAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, latent_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def score_clip(model: nn.Module, feats: np.ndarray, device: torch.device) -> float:
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(feats).to(device)
        recon = model(x)
        per_frame_mse = torch.mean((x - recon) ** 2, dim=1)
        return float(torch.mean(per_frame_mse).item())


def select_training_files(
    df: pd.DataFrame, machine: str, n_target: int, seed: int
) -> list[str]:
    source_norm = df[
        (df["machine"] == machine)
        & (df["split"] == "train")
        & (df["domain"] == "source")
        & (df["is_normal"] == 1)
    ]["file_name"].tolist()

    if len(source_norm) == 0:
        avail_machines = sorted(df["machine"].dropna().unique().tolist())
        avail_splits = sorted(df["split"].dropna().unique().tolist())
        avail_domains = sorted(df["domain"].dropna().unique().tolist())
        raise ValueError(
            f"Nema source-normal trening snimaka za machine='{machine}'. "
            f"Dostupno u CSV-u -> machines={avail_machines}, splits={avail_splits}, domains={avail_domains}"
        )

    target_norm = df[
        (df["machine"] == machine)
        & (df["split"] == "train")
        & (df["domain"] == "target")
        & (df["is_normal"] == 1)
    ]["file_name"].tolist()

    if n_target > len(target_norm):
        raise ValueError(
            f"Traženo {n_target} target-normal snimaka, a dostupno je {len(target_norm)}."
        )

    rng = np.random.default_rng(seed)
    chosen_target = (
        rng.choice(target_norm, size=n_target, replace=False).tolist()
        if n_target > 0
        else []
    )
    return source_norm + chosen_target


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU smoke-test za DCASE autoenkoder")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=Path("results/ae_bearing_seed11_t0/scores.csv"))
    parser.add_argument("--machine", type=str, default="bearing")
    parser.add_argument("--n-target", type=int, default=0, choices=[0, 1, 5, 10])
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cpu")
    torch.set_num_threads(max(1, torch.get_num_threads()))

    csv_path = find_attributes_csv(args.data_dir, args.csv)
    df = load_metadata(csv_path)
    print(f"Učitan CSV: {csv_path} (ukupno redova: {len(df)})")

    train_files = select_training_files(df, args.machine, args.n_target, args.seed)
    print(
        f"Trening snimaka ({args.machine}, seed={args.seed}, n_target={args.n_target}): "
        f"{len(train_files)}"
    )

    t0 = time.perf_counter()
    X_train = np.vstack(
        [extract_context_frames(resolve_wav_path(args.data_dir, f)) for f in train_files]
    )
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + 1e-6
    X_train_norm = (X_train - mean) / std

    dataset = TensorDataset(torch.from_numpy(X_train_norm))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = DenseAutoencoder(input_dim=X_train_norm.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for (bx,) in loader:
            bx = bx.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(bx), bx)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bx.size(0)
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | train_mse={total_loss / len(dataset):.6f}")

    test_df = df[(df["machine"] == args.machine) & (df["split"] == "test")].copy()
    test_scores = []
    for f in test_df["file_name"]:
        feats = (extract_context_frames(resolve_wav_path(args.data_dir, f)) - mean) / std
        test_scores.append(score_clip(model, feats, device))

    test_df["anomaly_score"] = test_scores
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    test_df[["file_name", "section", "domain", "label", "is_normal", "anomaly_score"]].to_csv(
        args.out_csv, index=False
    )
    elapsed = time.perf_counter() - t0
    print(f"Gotovo za {elapsed:.1f} s -> {args.out_csv}")


if __name__ == "__main__":
    main()