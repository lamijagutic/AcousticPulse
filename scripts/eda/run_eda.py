from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import librosa.display
import matplotlib.pyplot as plt


def resolve_data_root(script_dir: Path) -> Path:
    """Resolve dataset directory relative to repo root (when in scripts/eda) or script folder."""
    candidates = [
        script_dir.parent.parent / "data",
        script_dir.parent / "data",
        script_dir / "data",
        Path("data"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return (script_dir.parent.parent / "data").resolve()


def parse_dcase_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Extract machine, split, section, domain, label, and clip info from DCASE file_name."""
    pattern = (
        r"^([^/]+)/([^/]+)/section_(\d+)_"
        r"(source|target)_(train|test)_(normal|anomaly)_(\d+)_(.+)\.wav$"
    )
    extracted = df["file_name"].str.extract(pattern)
    extracted.columns = [
        "machine_prefix",
        "split_dir",
        "section",
        "domain",
        "split_tag",
        "label",
        "clip_index",
        "attr_suffix",
    ]
    unparsed = df.loc[extracted.isna().any(axis=1), "file_name"]
    if not unparsed.empty:
        raise ValueError(
            f"{len(unparsed)} file names do not match the DCASE naming pattern, e.g. {unparsed.iloc[0]}"
        )
    return pd.concat([df, extracted], axis=1)


def resolve_wav_path(data_root: Path, subset: str, rel_file: str) -> Path:
    """Resolve WAV file path, accounting for subset/prefix naming differences (e.g., fan_02named vs fan)."""
    direct = data_root / rel_file
    if direct.exists():
        return direct

    parts = Path(rel_file).parts
    if len(parts) > 1:
        alt_subset = data_root / subset / Path(*parts[1:])
        if alt_subset.exists():
            return alt_subset

        if subset == "fan":
            alt_fan = data_root / "fan_02named" / Path(*parts[1:])
            if alt_fan.exists():
                return alt_fan

    return direct


def audit_metadata(data_root: Path, subsets: list[str], out_dir: Path) -> pd.DataFrame:
    """Audit split counts, domains, labels, and attribute columns across subsets."""
    all_meta = []
    for subset in subsets:
        csv_path = data_root / subset / "attributes_00.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

        df = pd.read_csv(csv_path)
        meta = parse_dcase_metadata(df)
        meta["subset"] = subset
        meta["resolved_path"] = meta["file_name"].apply(
            lambda rel: str(resolve_wav_path(data_root, subset, rel))
        )
        all_meta.append(meta)

        print(f"\n=== METADATA AUDIT: {subset} ({len(meta)} rows) ===")
        print(meta.groupby(["split_dir", "domain", "label"], dropna=False).size())

        attr_cols = [c for c in df.columns if c != "file_name"]
        print(f"Attribute columns ({len(attr_cols)}): {attr_cols}")
        for col in attr_cols:
            vc = meta.groupby(["domain", "label", col], dropna=False).size()
            print(f"-- Breakdown by {col} --")
            print(vc)

    combined = pd.concat(all_meta, ignore_index=True)
    combined.to_csv(out_dir / "metadata_parsed.csv", index=False)
    return combined


def audit_audio_files(meta_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Check sample rate, channels, duration, amplitude, clipping, and RMS across all WAVs."""
    records = []
    for row in meta_df.itertuples(index=False):
        wav_path = Path(row.resolved_path)
        if not wav_path.exists():
            records.append({
                "subset": row.subset,
                "split_dir": row.split_dir,
                "domain": row.domain,
                "label": row.label,
                "file_name": row.file_name,
                "resolved_path": str(wav_path),
                "exists": False,
                "sample_rate": np.nan,
                "channels": np.nan,
                "frames": np.nan,
                "duration_sec": np.nan,
                "peak_abs": np.nan,
                "rms_energy": np.nan,
                "zero_sample_ratio": np.nan,
                "near_clip_ratio": np.nan,
            })
            continue

        audio, sample_rate = sf.read(wav_path, dtype="float32", always_2d=False)
        channels = 1 if audio.ndim == 1 else audio.shape[1]
        frames = audio.shape[0]

        mono = audio if audio.ndim == 1 else np.mean(audio, axis=-1)
        peak = float(np.max(np.abs(mono))) if mono.size > 0 else 0.0
        rms = float(np.sqrt(np.mean(mono ** 2))) if mono.size > 0 else 0.0
        zero_ratio = float(np.mean(mono == 0.0)) if mono.size > 0 else 1.0
        clip_ratio = float(np.mean(np.abs(mono) >= 0.999)) if mono.size > 0 else 0.0

        records.append({
            "subset": row.subset,
            "split_dir": row.split_dir,
            "domain": row.domain,
            "label": row.label,
            "file_name": row.file_name,
            "resolved_path": str(wav_path),
            "exists": True,
            "sample_rate": sample_rate,
            "channels": channels,
            "frames": frames,
            "duration_sec": frames / sample_rate if sample_rate else 0.0,
            "peak_abs": peak,
            "rms_energy": rms,
            "zero_sample_ratio": zero_ratio,
            "near_clip_ratio": clip_ratio,
        })

    audio_df = pd.DataFrame(records)
    audio_df.to_csv(out_dir / "audio_signal_audit.csv", index=False)

    missing_count = int((~audio_df["exists"]).sum())
    if missing_count > 0:
        print(f"\n[WARNING] {missing_count} audio files were not found. Sample missing paths:")
        print(audio_df.loc[~audio_df["exists"], ["subset", "file_name", "resolved_path"]].head(10))

    print("\n=== AUDIO TECHNICAL SUMMARY BY SUBSET ===")
    valid = audio_df[audio_df["exists"] == True]
    if not valid.empty:
        print(
            valid.groupby("subset").agg(
                files=("file_name", "count"),
                missing=("exists", lambda s: int((~s).sum())),
                sample_rates=("sample_rate", lambda s: sorted(s.unique().tolist())),
                channels=("channels", lambda s: sorted(s.unique().tolist())),
                min_dur_s=("duration_sec", "min"),
                max_dur_s=("duration_sec", "max"),
                mean_rms=("rms_energy", "mean"),
                max_peak=("peak_abs", "max"),
                any_clipped=("near_clip_ratio", lambda s: int((s > 0).sum())),
            )
        )

        print("\n=== RMS & PEAK BY SUBSET, DOMAIN, AND LABEL ===")
        print(
            valid.groupby(["subset", "domain", "label"]).agg(
                count=("file_name", "count"),
                mean_rms=("rms_energy", "mean"),
                std_rms=("rms_energy", "std"),
                mean_peak=("peak_abs", "mean"),
                max_peak=("peak_abs", "max"),
            )
        )

    return audio_df


def plot_sample_comparison(meta_df: pd.DataFrame, subset: str, out_dir: Path, n_mels: int = 64) -> None:
    """Save waveform + log-mel spectrogram comparison across domain & label for one subset."""
    sub = meta_df[(meta_df["subset"] == subset) & (meta_df["split_dir"] == "test")]
    cases = [
        ("source", "normal"),
        ("source", "anomaly"),
        ("target", "normal"),
        ("target", "anomaly"),
    ]

    fig, axes = plt.subplots(len(cases), 2, figsize=(13, 10), sharex="col")
    fig.suptitle(f"DCASE 2024 Task 2 — {subset.upper()} (Test Sample Comparison)", fontsize=14)

    plotted_any = False
    for row_idx, (dom, lbl) in enumerate(cases):
        ax_wave = axes[row_idx, 0]
        ax_spec = axes[row_idx, 1]

        matches = sub[(sub["domain"] == dom) & (sub["label"] == lbl)]
        existing_matches = matches[matches["resolved_path"].apply(lambda p: Path(p).exists())]

        if existing_matches.empty:
            ax_wave.set_title(f"{dom} | {lbl} — Missing sample", fontsize=10)
            ax_spec.set_title(f"{dom} | {lbl} — Missing sample", fontsize=10)
            continue

        sample_path = existing_matches.iloc[0]["resolved_path"]
        y, sr = librosa.load(sample_path, sr=None, mono=True)
        plotted_any = True

        librosa.display.waveshow(y, sr=sr, ax=ax_wave)
        ax_wave.set_title(f"{dom} | {lbl} — Waveform", fontsize=10)
        ax_wave.set_ylabel("Amplitude")

        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=512, n_mels=n_mels)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        img = librosa.display.specshow(
            mel_db, sr=sr, hop_length=512, x_axis="time", y_axis="mel", ax=ax_spec
        )
        ax_spec.set_title(f"{dom} | {lbl} — Log-Mel ({n_mels} mels)", fontsize=10)
        fig.colorbar(img, ax=ax_spec, format="%+2.0f dB")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = out_dir / f"eda_sample_{subset}.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    if plotted_any:
        print(f"Saved sample figure: {fig_path}")
    else:
        print(f"[WARNING] Saved placeholder figure with no audio samples for {subset}: {fig_path}")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    out_dir = script_dir / "eda_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    data_root = resolve_data_root(script_dir)
    print(f"Script dir: {script_dir}")
    print(f"Data root:  {data_root}")
    print(f"EDA out:    {out_dir}")

    subsets = ["bearing", "fan", "gearbox"]
    meta_df = audit_metadata(data_root, subsets, out_dir)
    audit_audio_files(meta_df, out_dir)

    for subset in subsets:
        plot_sample_comparison(meta_df, subset, out_dir)


if __name__ == "__main__":
    main()