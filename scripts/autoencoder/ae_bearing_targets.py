import argparse
import hashlib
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
    for cand in [data_dir / "bearing" / "attributes_00.csv", data_dir / "attributes_00.csv", Path("attributes_00.csv")]:
        if cand.exists():
            return cand
    found = sorted(data_dir.rglob("attributes*.csv"))
    if found:
        return found[0]
    raise FileNotFoundError("Nisam pronašla attributes CSV. Proslijedi putanju preko --csv.")


def resolve_wav_path(data_dir: Path, rel_file_name: str) -> Path:
    rel_clean = str(rel_file_name).strip().lstrip("/")
    for cand in [data_dir / rel_clean, Path(rel_clean)]:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"WAV fajl nije pronađen: {rel_file_name}")


def load_metadata(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    names = df["file_name"].astype(str).str.strip()
    parsed = names.str.extract(FILE_PATTERN)
    if parsed["machine"].isna().any():
        bad = names[parsed["machine"].isna()].head(5).tolist()
        raise ValueError(f"Neprepoznati nazivi fajlova: {bad}")
    out = pd.concat([df.assign(file_name=names), parsed], axis=1)
    out["is_normal"] = (out["label"] == "normal").astype(int)
    return out


def extract_context_frames_cached(
    wav_path: Path,
    cache_dir: Path,
    sr: int = 16000,
    n_mels: int = 128,
    n_fft: int = 1024,
    hop_length: int = 512,
    context_frames: int = 5,
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_str = f"{wav_path.resolve()}|{sr}|{n_mels}|{n_fft}|{hop_length}|{context_frames}"
    key_hash = hashlib.md5(key_str.encode("utf-8")).hexdigest()
    cache_file = cache_dir / f"{key_hash}.npy"

    if cache_file.exists():
        return np.load(cache_file)

    y, _ = librosa.load(wav_path, sr=sr, mono=True)
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    log_mel = librosa.power_to_db(mel + 1e-10).T

    if log_mel.shape[0] < context_frames:
        pad = np.zeros((context_frames - log_mel.shape[0], n_mels), dtype=np.float32)
        log_mel = np.vstack([log_mel, pad])

    windows = np.lib.stride_tricks.sliding_window_view(
        log_mel, window_shape=(context_frames, n_mels)
    ).reshape(-1, context_frames * n_mels).astype(np.float32)

    np.save(cache_file, windows)
    return windows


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


def compute_domain_metrics(sub_df: pd.DataFrame, threshold: float) -> dict[str, float]:
    y_true = (sub_df["label"] == "anomaly").astype(int).to_numpy()
    scores = sub_df["anomaly_score"].to_numpy()
    preds = (scores > threshold).astype(int)

    auc = float(roc_auc_score(y_true, scores))
    norm_mask = y_true == 0
    anom_mask = y_true == 1
    fpr = float(preds[norm_mask].mean()) if norm_mask.any() else float("nan")
    recall = float(preds[anom_mask].mean()) if anom_mask.any() else float("nan")
    return {"auc": auc, "fpr": fpr, "recall": recall}


def run_for_n_target(
    df: pd.DataFrame,
    data_dir: Path,
    cache_dir: Path,
    out_dir: Path,
    machine: str,
    n_target: int,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    calib_ratio: float = 0.10,
) -> dict[str, float]:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cpu")

    src_norm_all = df[
        (df["machine"] == machine)
        & (df["split"] == "train")
        & (df["domain"] == "source")
        & (df["is_normal"] == 1)
    ]["file_name"].tolist()

    tgt_norm_all = df[
        (df["machine"] == machine)
        & (df["split"] == "train")
        & (df["domain"] == "target")
        & (df["is_normal"] == 1)
    ]["file_name"].tolist()

    if n_target > len(tgt_norm_all):
        raise ValueError(f"Traženo {n_target} target snimaka, dostupno {len(tgt_norm_all)}.")

    # Rezerviši 10% source-normal snimaka za kalibraciju praga (isti podskup za dati seed)
    perm_src = rng.permutation(src_norm_all).tolist()
    n_calib = max(1, int(round(len(perm_src) * calib_ratio)))
    calib_files = perm_src[:n_calib]
    train_src_files = perm_src[n_calib:]

    chosen_tgt_files = (
        rng.choice(tgt_norm_all, size=n_target, replace=False).tolist()
        if n_target > 0
        else []
    )
    train_files = train_src_files + chosen_tgt_files

    X_train = np.vstack(
        [extract_context_frames_cached(resolve_wav_path(data_dir, f), cache_dir) for f in train_files]
    )
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + 1e-6
    X_train_norm = (X_train - mean) / std

    loader = DataLoader(TensorDataset(torch.from_numpy(X_train_norm)), batch_size=batch_size, shuffle=True)
    model = DenseAutoencoder(input_dim=X_train_norm.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for _ in range(epochs):
        model.train()
        for (bx,) in loader:
            bx = bx.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(bx), bx)
            loss.backward()
            optimizer.step()

    # Kalibracija praga na 95. percentilu source-normal kalibracionih snimaka
    calib_scores = [
        score_clip(model, (extract_context_frames_cached(resolve_wav_path(data_dir, f), cache_dir) - mean) / std, device)
        for f in calib_files
    ]
    threshold_95 = float(np.percentile(calib_scores, 95))

    # Evaluacija na test skupu
    test_df = df[(df["machine"] == machine) & (df["split"] == "test")].copy()
    test_df["anomaly_score"] = [
        score_clip(model, (extract_context_frames_cached(resolve_wav_path(data_dir, f), cache_dir) - mean) / std, device)
        for f in test_df["file_name"]
    ]
    test_df["threshold_95"] = threshold_95
    test_df["pred_anomaly"] = (test_df["anomaly_score"] > threshold_95).astype(int)

    run_dir = out_dir / f"seed-{seed}_target-{n_target}"
    run_dir.mkdir(parents=True, exist_ok=True)
    test_df[["file_name", "section", "domain", "label", "is_normal", "anomaly_score", "threshold_95", "pred_anomaly"]].to_csv(
        run_dir / "scores.csv", index=False
    )

    src_m = compute_domain_metrics(test_df[test_df["domain"] == "source"], threshold_95)
    tgt_m = compute_domain_metrics(test_df[test_df["domain"] == "target"], threshold_95)
    pooled_auc = float(
        roc_auc_score((test_df["label"] == "anomaly").astype(int), test_df["anomaly_score"])
    )

    return {
        "n_target": n_target,
        "seed": seed,
        "threshold_95": threshold_95,
        "source_auc": src_m["auc"],
        "source_fpr": src_m["fpr"],
        "source_recall": src_m["recall"],
        "target_auc": tgt_m["auc"],
        "target_fpr": tgt_m["fpr"],
        "target_recall": tgt_m["recall"],
        "pooled_auc": pooled_auc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Autoenkoder za bearing preko n_target=[0,1,5,10]")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("results/cache_frames"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/ae_bearing"))
    parser.add_argument("--machine", type=str, default="bearing")
    parser.add_argument("--targets", type=int, nargs="+", default=[0, 1, 5, 10])
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    csv_path = find_attributes_csv(args.data_dir, args.csv)
    df = load_metadata(csv_path)

    rows = []
    t0 = time.perf_counter()
    for nt in args.targets:
        rt0 = time.perf_counter()
        metrics = run_for_n_target(
            df=df,
            data_dir=args.data_dir,
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
            machine=args.machine,
            n_target=nt,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        metrics["elapsed_s"] = round(time.perf_counter() - rt0, 2)
        rows.append(metrics)
        print(
            f"n_target={nt:2d} | thr95={metrics['threshold_95']:.5f} | "
            f"src_AUC={metrics['source_auc']:.3f} (FPR={metrics['source_fpr']:.2f}, Rec={metrics['source_recall']:.2f}) | "
            f"tgt_AUC={metrics['target_auc']:.3f} (FPR={metrics['target_fpr']:.2f}, Rec={metrics['target_recall']:.2f}) | "
            f"{metrics['elapsed_s']}s"
        )

    summary_df = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / f"summary_seed-{args.seed}.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nUkupno vrijeme: {time.perf_counter() - t0:.1f} s | Sažetak: {summary_path}")


if __name__ == "__main__":
    main()