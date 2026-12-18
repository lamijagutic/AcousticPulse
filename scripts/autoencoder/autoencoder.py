import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import librosa
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_audio_path(data_dir: Path, rel_path: str) -> Path:
    clean = str(rel_path).strip().lstrip("/")
    candidates = [data_dir / clean, Path(clean)]
    if clean.startswith("data/"):
        candidates.append(data_dir.parent / clean)
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Audio fajl nije pronađen: {rel_path}")


def extract_context_windows(
    wav_path: Path,
    cache_dir: Path | None = None,
    cache_key_extra: str = "",
    sr: int = 16000,
    n_mels: int = 128,
    n_fft: int = 1024,
    hop_length: int = 512,
    context_frames: int = 5,
) -> np.ndarray:
    """Pretvara WAV u niz spojenih log-mel okvira oblika (N_windows, context_frames * n_mels)."""
    cache_file: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        raw_key = f"{cache_key_extra}|{wav_path.resolve()}|{sr}|{n_mels}|{n_fft}|{hop_length}|{context_frames}"
        digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        cache_file = cache_dir / f"{digest}.npy"
        if cache_file.exists():
            return np.load(cache_file)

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
    ).reshape(-1, context_frames * n_mels).astype(np.float32)

    if cache_file is not None:
        np.save(cache_file, windows)
    return windows


class DCASEAutoencoder(nn.Module):
    """Dense autoenkoder za rekonstrukciju log-mel vremenskih okvira."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        bottleneck_dim: int = 8,
        num_hidden_layers: int = 4,
    ) -> None:
        super().__init__()
        enc: list[nn.Module] = []
        in_d = input_dim
        for _ in range(num_hidden_layers):
            enc.extend([nn.Linear(in_d, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU()])
            in_d = hidden_dim
        enc.extend([nn.Linear(in_d, bottleneck_dim), nn.ReLU()])
        self.encoder = nn.Sequential(*enc)

        dec: list[nn.Module] = []
        in_d = bottleneck_dim
        for _ in range(num_hidden_layers):
            dec.extend([nn.Linear(in_d, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU()])
            in_d = hidden_dim
        dec.append(nn.Linear(in_d, input_dim))
        self.decoder = nn.Sequential(*dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def score_windows(model: nn.Module, windows: np.ndarray, device: torch.device) -> float:
    """Srednja MSE greška rekonstrukcije po snimku (veći skor = veća anomalija)."""
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(windows).to(device)
        recon = model(x)
        per_frame_mse = torch.mean((x - recon) ** 2, dim=1)
        return float(torch.mean(per_frame_mse).item())


def compute_paUC_max_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.1) -> float:
    """Standardizovani pAUC za FPR <= max_fpr (u rasponu [0, 1])."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true, scores, max_fpr=max_fpr))
    except ValueError:
        return float("nan")


def train_and_score_group(
    group_df: pd.DataFrame,
    data_dir: Path,
    cache_dir: Path | None,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    hidden_dim: int,
    bottleneck_dim: int,
    num_hidden_layers: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    fit_df = group_df[group_df["role"] == "fit"]
    calib_df = group_df[group_df["role"] == "calibration"]
    test_df = group_df[group_df["role"] == "test"].copy()

    if fit_df.empty:
        raise ValueError("Nema redova sa role == 'fit' u odabranoj grupi.")
    if test_df.empty:
        raise ValueError("Nema redova sa role == 'test' u odabranoj grupi.")

    # Sigurnosna provjera: autoenkoder se uči samo na normalnim snimcima
    if "label" in fit_df.columns:
        non_norm = fit_df[fit_df["label"] != "normal"]
        if not non_norm.empty:
            raise ValueError(f"Pronađeni ne-normalni snimci u 'fit': {len(non_norm)}")

    fit_windows_list = [
        extract_context_windows(
            resolve_audio_path(data_dir, row["path"]),
            cache_dir=cache_dir,
            cache_key_extra=str(row["sha256"]) if "sha256" in row and pd.notna(row["sha256"]) else "",
        )
        for _, row in fit_df.iterrows()
    ]
    X_fit = np.vstack(fit_windows_list)

    mean = X_fit.mean(axis=0, keepdims=True)
    std = X_fit.std(axis=0, keepdims=True) + 1e-6
    X_fit_norm = (X_fit - mean) / std

    dataset = TensorDataset(torch.from_numpy(X_fit_norm))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=len(dataset) > batch_size)

    model = DCASEAutoencoder(
        input_dim=X_fit_norm.shape[1],
        hidden_dim=hidden_dim,
        bottleneck_dim=bottleneck_dim,
        num_hidden_layers=num_hidden_layers,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for _ in range(epochs):
        model.train()
        for (bx,) in loader:
            bx = bx.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), bx)
            loss.backward()
            optimizer.step()

    # Prag na 95. percentilu kalibracionih (source-normal) snimaka
    if not calib_df.empty:
        calib_scores = [
            score_windows(
                model,
                (
                    extract_context_windows(
                        resolve_audio_path(data_dir, row["path"]),
                        cache_dir=cache_dir,
                        cache_key_extra=str(row["sha256"]) if "sha256" in row and pd.notna(row["sha256"]) else "",
                    )
                    - mean
                )
                / std,
                device,
            )
            for _, row in calib_df.iterrows()
        ]
        threshold_95 = float(np.percentile(calib_scores, 95))
        calib_out = calib_df.copy()
        calib_out["anomaly_score"] = calib_scores
    else:
        calib_out = calib_df.iloc[0:0].copy()
        threshold_95 = float("nan")

    # Bodovanje testnog skupa
    test_scores = [
        score_windows(
            model,
            (
                extract_context_windows(
                    resolve_audio_path(data_dir, row["path"]),
                    cache_dir=cache_dir,
                    cache_key_extra=str(row["sha256"]) if "sha256" in row and pd.notna(row["sha256"]) else "",
                )
                - mean
            )
            / std,
            device,
        )
        for _, row in test_df.iterrows()
    ]

    test_df["anomaly_score"] = test_scores
    test_df["threshold_95"] = threshold_95
    test_df["pred_anomaly"] = (test_df["anomaly_score"] > threshold_95).astype(int)

    # Metrike (source, target, pooled)
    y_all = (test_df["label"] == "anomaly").astype(int).to_numpy()
    s_all = test_df["anomaly_score"].to_numpy()
    summary: dict[str, float] = {
        "n_fit": int(len(fit_df)),
        "n_calib": int(len(calib_df)),
        "n_test": int(len(test_df)),
        "threshold_95": threshold_95,
        "pooled_auc": float(roc_auc_score(y_all, s_all)),
        "pooled_pauc_01": compute_paUC_max_fpr(y_all, s_all, max_fpr=0.1),
    }

    for dom in ["source", "target"]:
        sub = test_df[test_df["domain"] == dom]
        if not sub.empty:
            y_d = (sub["label"] == "anomaly").astype(int).to_numpy()
            s_d = sub["anomaly_score"].to_numpy()
            p_d = sub["pred_anomaly"].to_numpy()
            summary[f"{dom}_auc"] = float(roc_auc_score(y_d, s_d))
            summary[f"{dom}_pauc_01"] = compute_paUC_max_fpr(y_d, s_d, max_fpr=0.1)
            norm_m = y_d == 0
            anom_m = y_d == 1
            summary[f"{dom}_fpr"] = float(p_d[norm_m].mean()) if norm_m.any() else float("nan")
            summary[f"{dom}_recall"] = float(p_d[anom_m].mean()) if anom_m.any() else float("nan")

    # Izlaz sadrži i kalibracione redove te kolonu "score", kako bi ga
    # acousticpulse.evaluate mogao direktno koristiti (isto kao MFCC i PANNs).
    scored = pd.concat([calib_out, test_df], ignore_index=True)
    scored["score"] = scored["anomaly_score"]
    return scored, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DCASE Autoencoder modul za particije sa kolonom 'role'")
    parser.add_argument("data_dir", type=Path, help="Folder sa podacima (npr. data)")
    parser.add_argument("partition_csv", type=Path, help="Particioni CSV (npr. results/partitions/seed-11_target-0.csv)")
    parser.add_argument("out_dir", type=Path, help="Izlazni folder za scores.csv i sažetak")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--machines", type=str, nargs="*", default=None, help="Opcionalno ograniči na npr. bearing fan gearbox")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--bottleneck-dim", type=int, default=8)
    parser.add_argument("--num-hidden-layers", type=int, default=4)
    parser.add_argument("--cache-dir", type=Path, default=Path("results/cache_frames"))
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, torch.get_num_threads()))

    part_df = pd.read_csv(args.partition_csv)
    required_cols = {"path", "machine", "role"}
    if not required_cols.issubset(part_df.columns):
        raise ValueError(f"Nedostaju obavezne kolone u particiji: {required_cols - set(part_df.columns)}")

    if "section" not in part_df.columns:
        part_df["section"] = 0

    if args.machines:
        part_df = part_df[part_df["machine"].isin(args.machines)].copy()

    t0 = time.perf_counter()
    all_scores: list[pd.DataFrame] = []
    summaries: list[dict[str, object]] = []

    for (machine, section), gdf in part_df.groupby(["machine", "section"], sort=True):
        scored_df, m = train_and_score_group(
            group_df=gdf,
            data_dir=args.data_dir,
            cache_dir=args.cache_dir,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            bottleneck_dim=args.bottleneck_dim,
            num_hidden_layers=args.num_hidden_layers,
        )
        all_scores.append(scored_df)
        summaries.append({"machine": machine, "section": section, "seed": args.seed, **m})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scores_out = pd.concat(all_scores, ignore_index=True)
    scores_path = args.out_dir / "scores.csv"
    scores_out.to_csv(scores_path, index=False)

    summary_df = pd.DataFrame(summaries)
    summary_path = args.out_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_path, index=False)

    elapsed = time.perf_counter() - t0
    meta = {
        "partition_csv": str(args.partition_csv),
        "seed": args.seed,
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "hidden_dim": args.hidden_dim,
        "bottleneck_dim": args.bottleneck_dim,
        "num_hidden_layers": args.num_hidden_layers,
        "elapsed_seconds": round(elapsed, 2),
    }
    (args.out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Završeno za {elapsed:.2f} s ({device}) -> {scores_path}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()