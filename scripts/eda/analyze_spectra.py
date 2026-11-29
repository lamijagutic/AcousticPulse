from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import matplotlib.pyplot as plt


def compute_spectral_features(
    wav_path: Path,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_mels: int = 64,
) -> dict:
    """Compute band-energy ratios, spectral centroid, rolloff, and mean log-mel vector."""
    audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    mono = audio if audio.ndim == 1 else np.mean(audio, axis=-1)

    mel_zeros = {f"mel_{i:02d}_mean": 0.0 for i in range(n_mels)}
    if mono.size == 0 or sr <= 0:
        return {
            "sr": sr,
            "low_band_ratio_0_500hz": 0.0,
            "mid_band_ratio_500_2000hz": 0.0,
            "high_band_ratio_2000_8000hz": 0.0,
            "spectral_centroid_mean": 0.0,
            "spectral_rolloff85_mean": 0.0,
            "logmel_std_across_time_mean": 0.0,
            **mel_zeros,
        }

    eps = 1e-12
    stft_power = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=hop_length)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    total_power = float(np.sum(stft_power)) + eps
    low_mask = freqs < 500.0
    mid_mask = (freqs >= 500.0) & (freqs < 2000.0)
    high_mask = freqs >= 2000.0

    low_ratio = float(np.sum(stft_power[low_mask]) / total_power)
    mid_ratio = float(np.sum(stft_power[mid_mask]) / total_power)
    high_ratio = float(np.sum(stft_power[high_mask]) / total_power)

    # librosa's centroid/rolloff expect a magnitude spectrogram, not power
    stft_mag = np.sqrt(stft_power)
    centroid = librosa.feature.spectral_centroid(S=stft_mag, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=stft_mag, sr=sr, roll_percent=0.85)[0]

    mel_power = librosa.feature.melspectrogram(
        S=stft_power, sr=sr, n_mels=n_mels, fmin=0.0, fmax=sr / 2.0
    )
    # Fixed reference (dB re. full scale) so level differences between clips are preserved
    log_mel = librosa.power_to_db(mel_power + eps, ref=1.0)
    mel_mean_vec = np.mean(log_mel, axis=1)
    time_std_mean = float(np.mean(np.std(log_mel, axis=1)))

    mel_dict = {f"mel_{i:02d}_mean": float(mel_mean_vec[i]) for i in range(n_mels)}

    return {
        "sr": sr,
        "low_band_ratio_0_500hz": low_ratio,
        "mid_band_ratio_500_2000hz": mid_ratio,
        "high_band_ratio_2000_8000hz": high_ratio,
        "spectral_centroid_mean": float(np.mean(centroid)),
        "spectral_rolloff85_mean": float(np.mean(rolloff)),
        "logmel_std_across_time_mean": time_std_mean,
        **mel_dict,
    }


def analyze_spectra(meta_df: pd.DataFrame, out_dir: Path, n_mels: int = 64) -> pd.DataFrame:
    """Run spectral analysis across all clips and export per-clip, summary, and mel-profile CSVs."""
    records = []
    missing = 0

    for row in meta_df.itertuples(index=False):
        wav_path = Path(getattr(row, "resolved_path", ""))
        if not wav_path.exists():
            missing += 1
            continue

        feats = compute_spectral_features(wav_path, n_mels=n_mels)
        records.append({
            "subset": row.subset,
            "split_dir": row.split_dir,
            "domain": row.domain,
            "label": row.label,
            "file_name": row.file_name,
            **feats,
        })

    if missing > 0:
        print(f"[WARNING] Skipped {missing} missing audio files.")

    spec_df = pd.DataFrame(records)
    mel_cols = [f"mel_{i:02d}_mean" for i in range(n_mels)]
    band_cols = [
        "low_band_ratio_0_500hz",
        "mid_band_ratio_500_2000hz",
        "high_band_ratio_2000_8000hz",
        "spectral_centroid_mean",
        "spectral_rolloff85_mean",
        "logmel_std_across_time_mean",
    ]

    # Save per-clip spectral summary (without bloating the main file if desired, or all columns)
    spec_df.to_csv(out_dir / "spectral_features_per_clip.csv", index=False)

    # Save band & spectral descriptor summary by subset, split, domain, and label
    band_summary = (
        spec_df.groupby(["subset", "split_dir", "domain", "label"], dropna=False)[band_cols]
        .agg(["mean", "median", "std"])
    )
    band_summary.columns = [f"{col}_{stat}" for col, stat in band_summary.columns]
    band_summary = band_summary.reset_index()
    band_summary.to_csv(out_dir / "spectral_bands_summary.csv", index=False)

    # Save mean log-mel profile across mel bins per subset, split, domain, and label
    mel_profiles = (
        spec_df.groupby(["subset", "split_dir", "domain", "label"], dropna=False)[mel_cols]
        .mean()
        .reset_index()
    )
    mel_profiles.to_csv(out_dir / "logmel_profiles_summary.csv", index=False)

    print("\n=== TEST SET SPECTRAL BAND RATIOS & CENTROID (MEAN) ===")
    test_spec = spec_df[spec_df["split_dir"] == "test"]
    print(
        test_spec.groupby(["subset", "domain", "label"], dropna=False)[band_cols]
        .mean()
        .round(4)
        .to_string()
    )

    return spec_df


def plot_spectral_profiles(spec_df: pd.DataFrame, out_dir: Path, n_mels: int = 64) -> None:
    """Plot test-set frequency band ratios and mean log-mel curves across subsets."""
    test_df = spec_df[spec_df["split_dir"] == "test"].copy()
    mel_cols = [f"mel_{i:02d}_mean" for i in range(n_mels)]
    subsets = ["bearing", "fan", "gearbox"]

    fig, axes = plt.subplots(2, len(subsets), figsize=(15, 8.5))
    conditions = [
        ("source", "normal", "tab:orange", "-"),
        ("source", "anomaly", "tab:blue", "--"),
        ("target", "normal", "tab:red", "-"),
        ("target", "anomaly", "tab:green", "--"),
    ]

    for col_idx, sub in enumerate(subsets):
        sub_df = test_df[test_df["subset"] == sub]

        # Top row: Mean energy share across low / mid / high frequency bands
        ax_band = axes[0, col_idx]
        band_means = []
        cond_labels = []
        for dom, lbl, _, _ in conditions:
            g = sub_df[(sub_df["domain"] == dom) & (sub_df["label"] == lbl)]
            if g.empty:
                continue
            cond_labels.append(f"{dom[:3]}|{lbl[:4]}")
            band_means.append([
                g["low_band_ratio_0_500hz"].mean(),
                g["mid_band_ratio_500_2000hz"].mean(),
                g["high_band_ratio_2000_8000hz"].mean(),
            ])

        if band_means:
            b_arr = np.array(band_means)
            x = np.arange(len(cond_labels))
            ax_band.bar(x, b_arr[:, 0], label="0–500 Hz")
            ax_band.bar(x, b_arr[:, 1], bottom=b_arr[:, 0], label="500–2k Hz")
            ax_band.bar(
                x, b_arr[:, 2], bottom=b_arr[:, 0] + b_arr[:, 1], label="2k–8k Hz"
            )
            ax_band.set_xticks(x)
            ax_band.set_xticklabels(cond_labels, fontsize=8)
            ax_band.set_ylim(0, 1.05)
            ax_band.set_title(f"{sub.upper()} — Band Energy Share")
            if col_idx == 0:
                ax_band.set_ylabel("Energy Ratio")
                ax_band.legend(fontsize=8, loc="upper right")

        # Bottom row: Mean log-mel profile across mel bins
        ax_mel = axes[1, col_idx]
        mel_x = np.arange(n_mels)
        for dom, lbl, color, ls in conditions:
            g = sub_df[(sub_df["domain"] == dom) & (sub_df["label"] == lbl)]
            if g.empty:
                continue
            curve = g[mel_cols].mean().to_numpy()
            ax_mel.plot(mel_x, curve, label=f"{dom} | {lbl}", color=color, linestyle=ls)

        ax_mel.set_title(f"{sub.upper()} — Mean Log-Mel Profile")
        ax_mel.set_xlabel("Mel Bin Index (0 = low, 63 = high)")
        if col_idx == 0:
            ax_mel.set_ylabel("Mean Log-Mel (dB re. full scale)")
            ax_mel.legend(fontsize=8, loc="lower left")

    plt.tight_layout()
    fig_path = out_dir / "eda_spectral_profiles.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved figure: {fig_path}")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    out_dir = script_dir / "eda_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / "metadata_parsed.csv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {meta_path}. Run scripts/eda/run_eda.py first to generate metadata_parsed.csv."
        )

    meta_df = pd.read_csv(meta_path)
    spec_df = analyze_spectra(meta_df, out_dir, n_mels=64)
    plot_spectral_profiles(spec_df, out_dir, n_mels=64)


if __name__ == "__main__":
    main()