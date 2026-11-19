from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import matplotlib.pyplot as plt


def compute_signal_dynamics(wav_path: Path, frame_length: int = 512, hop_length: int = 256) -> dict:
    """Compute time-domain and frame-level energy/impulse statistics for a single WAV file."""
    audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    mono = audio if audio.ndim == 1 else np.mean(audio, axis=-1)

    if mono.size == 0:
        return {
            "sr": sr,
            "rms_global": 0.0,
            "peak_global": 0.0,
            "crest_factor": 0.0,
            "frame_rms_mean": 0.0,
            "frame_rms_std": 0.0,
            "frame_rms_cv": 0.0,
            "frame_rms_p10": 0.0,
            "frame_rms_p50": 0.0,
            "frame_rms_p90": 0.0,
            "frame_rms_p99": 0.0,
            "frame_rms_p99_p10_ratio": 0.0,
            "high_energy_frame_ratio": 0.0,
        }

    eps = 1e-12
    rms_global = float(np.sqrt(np.mean(mono ** 2)))
    peak_global = float(np.max(np.abs(mono)))
    crest_factor = float(peak_global / max(rms_global, eps))

    frame_rms = librosa.feature.rms(y=mono, frame_length=frame_length, hop_length=hop_length)[0]
    f_mean = float(np.mean(frame_rms))
    f_std = float(np.std(frame_rms))
    f_cv = float(f_std / max(f_mean, eps))

    p10, p50, p90, p99 = [
        float(v) for v in np.percentile(frame_rms, [10, 50, 90, 99])
    ]
    p99_p10_ratio = float(p99 / max(p10, eps))

    # Ratio of frames exceeding 3x the clip's median frame RMS
    spike_thresh = max(3.0 * p50, eps)
    high_energy_frame_ratio = float(np.mean(frame_rms > spike_thresh))

    return {
        "sr": sr,
        "rms_global": rms_global,
        "peak_global": peak_global,
        "crest_factor": crest_factor,
        "frame_rms_mean": f_mean,
        "frame_rms_std": f_std,
        "frame_rms_cv": f_cv,
        "frame_rms_p10": p10,
        "frame_rms_p50": p50,
        "frame_rms_p90": p90,
        "frame_rms_p99": p99,
        "frame_rms_p99_p10_ratio": p99_p10_ratio,
        "high_energy_frame_ratio": high_energy_frame_ratio,
    }


def analyze_dynamics(meta_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Run dynamics analysis across all clips and save per-clip and summary CSVs."""
    records = []
    missing = 0

    for row in meta_df.itertuples(index=False):
        wav_path = Path(getattr(row, "resolved_path", ""))
        if not wav_path.exists():
            missing += 1
            continue

        metrics = compute_signal_dynamics(wav_path)
        records.append({
            "subset": row.subset,
            "split_dir": row.split_dir,
            "domain": row.domain,
            "label": row.label,
            "file_name": row.file_name,
            **metrics,
        })

    if missing > 0:
        print(f"[WARNING] Skipped {missing} missing audio files.")

    dyn_df = pd.DataFrame(records)
    dyn_df.to_csv(out_dir / "signal_dynamics_per_clip.csv", index=False)

    summary_cols = [
        "rms_global",
        "crest_factor",
        "frame_rms_cv",
        "frame_rms_p99_p10_ratio",
        "high_energy_frame_ratio",
    ]

    summary = (
        dyn_df.groupby(["subset", "split_dir", "domain", "label"], dropna=False)[summary_cols]
        .agg(["mean", "median", "std", "max"])
    )
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(out_dir / "signal_dynamics_summary.csv", index=False)

    print("\n=== TEST SET DYNAMICS SUMMARY (MEAN BY SUBSET, DOMAIN & LABEL) ===")
    test_dyn = dyn_df[dyn_df["split_dir"] == "test"]
    print(
        test_dyn.groupby(["subset", "domain", "label"], dropna=False)[summary_cols]
        .mean()
        .round(5)
        .to_string()
    )

    return dyn_df


def plot_dynamics_comparison(dyn_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot test-set crest factor and frame RMS variability across subsets, domains, and labels."""
    test_df = dyn_df[dyn_df["split_dir"] == "test"].copy()
    test_df["cond"] = test_df["domain"] + " | " + test_df["label"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    piv_crest = test_df.pivot_table(
        index="subset", columns="cond", values="crest_factor", aggfunc="mean"
    )
    piv_crest.plot(kind="bar", ax=axes[0])
    axes[0].set_title("Test Set Mean Crest Factor (Peak / RMS)")
    axes[0].set_ylabel("Mean Crest Factor")
    axes[0].set_xlabel("Subset")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(title="Domain | Label", fontsize=8)

    piv_cv = test_df.pivot_table(
        index="subset", columns="cond", values="frame_rms_cv", aggfunc="mean"
    )
    piv_cv.plot(kind="bar", ax=axes[1])
    axes[1].set_title("Test Set Mean Frame RMS Variability (Std / Mean)")
    axes[1].set_ylabel("Mean Frame RMS CV")
    axes[1].set_xlabel("Subset")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Domain | Label", fontsize=8)

    plt.tight_layout()
    fig_path = out_dir / "eda_energy_dynamics.png"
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
    dyn_df = analyze_dynamics(meta_df, out_dir)
    plot_dynamics_comparison(dyn_df, out_dir)


if __name__ == "__main__":
    main()