from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def find_attr_pairs(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Find (param_col, val_col) pairs such as (d1p, d1v), (d1p.1, d1v.1), (d1p.2, d1v.2)."""
    param_cols = sorted(
        [c for c in df.columns if c == "d1p" or c.startswith("d1p.")],
        key=lambda c: 0 if c == "d1p" else int(c.split(".")[1]),
    )
    pairs: list[tuple[str, str]] = []
    for p_col in param_cols:
        suffix = "" if p_col == "d1p" else p_col[3:]  # "" or ".1", ".2"
        v_col = f"d1v{suffix}"
        if v_col in df.columns:
            pairs.append((p_col, v_col))
    return pairs


def analyze_split_and_sections(meta_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Summarize counts and percentages across subset, split_dir, section, domain, and label."""
    summary = (
        meta_df.groupby(["subset", "split_dir", "section", "domain", "label"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    split_totals = summary.groupby(["subset", "split_dir"])["count"].transform("sum")
    summary["pct_of_split"] = (summary["count"] / split_totals * 100.0).round(2)

    summary.to_csv(out_dir / "domain_split_section_summary.csv", index=False)

    print("\n=== SPLIT x DOMAIN x LABEL SUMMARY ===")
    split_agg = (
        meta_df.groupby(["subset", "split_dir", "domain", "label"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    tot = split_agg.groupby(["subset", "split_dir"])["count"].transform("sum")
    split_agg["pct_of_split"] = (split_agg["count"] / tot * 100.0).round(2)
    print(split_agg.to_string(index=False))

    print("\n=== SECTIONS PER SUBSET & DOMAIN ===")
    sec_agg = (
        meta_df.groupby(["subset", "split_dir", "section", "domain", "label"], dropna=False)
        .size()
        .unstack(fill_value=0)
    )
    print(sec_agg.to_string())

    return summary


def analyze_attributes(meta_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Inspect attribute distributions, domain overlap, and train/test coverage per subset."""
    pairs = find_attr_pairs(meta_df)
    records = []

    for subset, sub_df in meta_df.groupby("subset", dropna=False):
        print(f"\n=== ATTRIBUTE DEEP DIVE: {subset.upper()} ===")
        any_attr_found = False

        for p_col, v_col in pairs:
            non_null_params = sub_df[p_col].dropna().unique().tolist()
            non_null_vals = sub_df[v_col].dropna().unique().tolist()
            if not non_null_params and not non_null_vals:
                continue

            any_attr_found = True
            param_name = non_null_params[0] if len(non_null_params) == 1 else str(non_null_params)
            print(f"\n-- Attribute '{param_name}' ({p_col} -> {v_col}) --")

            ct = pd.crosstab(
                index=[sub_df["split_dir"], sub_df["domain"], sub_df["label"]],
                columns=sub_df[v_col].fillna("<NA>"),
                margins=True,
            )
            print(ct.to_string())

            # Check which values appear in source vs target
            src_vals = set(sub_df[sub_df["domain"] == "source"][v_col].dropna().unique())
            tgt_vals = set(sub_df[sub_df["domain"] == "target"][v_col].dropna().unique())
            trn_tgt_vals = set(
                sub_df[(sub_df["split_dir"] == "train") & (sub_df["domain"] == "target")][v_col]
                .dropna()
                .unique()
            )
            print(f"  Values in source : {sorted(src_vals, key=str)}")
            print(f"  Values in target : {sorted(tgt_vals, key=str)}")
            print(f"  Shared (src & tgt): {sorted(src_vals & tgt_vals, key=str)}")
            print(f"  Target-only vals : {sorted(tgt_vals - src_vals, key=str)}")
            print(f"  Covered in train target (10 clips): {sorted(trn_tgt_vals, key=str)}")

            grouped = (
                sub_df.groupby(["split_dir", "domain", "label", v_col], dropna=False)
                .size()
                .reset_index(name="count")
            )
            for r in grouped.to_dict(orient="records"):
                val = r[v_col]
                records.append({
                    "subset": subset,
                    "attr_param": param_name,
                    "val_col": v_col,
                    "attr_value": "<NA>" if pd.isna(val) else str(val),
                    "split_dir": r["split_dir"],
                    "domain": r["domain"],
                    "label": r["label"],
                    "count": r["count"],
                    "in_source_domain": (not pd.isna(val)) and (val in src_vals),
                    "in_target_domain": (not pd.isna(val)) and (val in tgt_vals),
                })

        if not any_attr_found:
            print("  No attribute columns present for this subset (signal-only metadata).")

    attr_df = pd.DataFrame(records)
    attr_df.to_csv(out_dir / "attribute_domain_breakdown.csv", index=False)
    return attr_df


def plot_domain_and_attributes(meta_df: pd.DataFrame, out_dir: Path) -> None:
    """Create a 2-panel figure showing train/test domain split and key attribute shift."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left panel: Train vs Test counts by subset, domain, and label
    grp = (
        meta_df.assign(cond=lambda d: d["domain"] + " | " + d["label"])
        .groupby(["subset", "split_dir", "cond"])
        .size()
        .reset_index(name="count")
    )
    grp["group_label"] = grp["subset"] + "\n(" + grp["split_dir"] + ")"
    piv = grp.pivot_table(index="group_label", columns="cond", values="count", fill_value=0)
    ordered_idx = [
        f"{sub}\n({sp})"
        for sub in ["bearing", "fan", "gearbox"]
        for sp in ["train", "test"]
        if f"{sub}\n({sp})" in piv.index
    ]
    piv = piv.reindex(ordered_idx)
    piv.plot(kind="bar", stacked=True, ax=axes[0])
    axes[0].set_title("Clip Counts by Subset, Split & Domain/Label")
    axes[0].set_ylabel("Number of Clips")
    axes[0].set_xlabel("Subset & Split")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(title="Domain | Label", fontsize=8)

    # Right panel: Bearing 'loc' (d1v.2) across domain & label (if present)
    bearing_sub = meta_df[meta_df["subset"] == "bearing"]
    if "d1v.2" in bearing_sub.columns and bearing_sub["d1v.2"].notna().any():
        loc_ct = (
            bearing_sub.assign(dom_lbl=lambda d: d["domain"] + " | " + d["label"])
            .groupby(["d1v.2", "dom_lbl"])
            .size()
            .unstack(fill_value=0)
        )
        loc_ct.plot(kind="bar", ax=axes[1])
        axes[1].set_title("Bearing Attribute 'loc' (d1v.2) Across Domain & Label")
        axes[1].set_ylabel("Number of Clips")
        axes[1].set_xlabel("Location Code (d1v.2)")
        axes[1].tick_params(axis="x", rotation=0)
        axes[1].legend(title="Domain | Label", fontsize=8)
    else:
        axes[1].axis("off")
        axes[1].set_title("No secondary attribute available")

    plt.tight_layout()
    fig_path = out_dir / "eda_domain_attributes.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved figure: {fig_path}")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    out_dir = script_dir / "eda_outputs"
    meta_path = out_dir / "metadata_parsed.csv"

    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {meta_path}. Run scripts/eda/run_eda.py first to generate metadata_parsed.csv."
        )

    meta_df = pd.read_csv(meta_path)

    audit_path = out_dir / "audio_signal_audit.csv"
    if audit_path.exists():
        audio_df = pd.read_csv(audit_path)
        keep_cols = [
            c for c in ["file_name", "rms_energy", "peak_abs", "duration_sec"]
            if c in audio_df.columns and c not in meta_df.columns
        ]
        if keep_cols:
            meta_df = meta_df.merge(audio_df[["file_name"] + keep_cols], on="file_name", how="left")

    analyze_split_and_sections(meta_df, out_dir)
    analyze_attributes(meta_df, out_dir)
    plot_domain_and_attributes(meta_df, out_dir)


if __name__ == "__main__":
    main()