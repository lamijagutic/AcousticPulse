"""Explore frozen PANNs CNN14 embeddings of normal training clips per machine and domain."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_distances
from acousticpulse.panns_knn import load_model, embedding

MACHINES = ("fan", "bearing", "gearbox")


def train_embeddings(model, data_root: Path, machine: str, out_dir: Path):
    """Embed every training clip of one machine, reusing the saved embeddings when present."""
    cache = out_dir / f"panns_train_embeddings_{machine}.npz"
    if cache.exists():
        stored = np.load(cache)
        return list(stored["names"]), stored["vectors"]
    paths = sorted((data_root / machine / "train").glob("*.wav"))
    if not paths:
        raise FileNotFoundError(f"No training WAV files for {machine}: {data_root / machine / 'train'}")
    vectors = []
    for i, path in enumerate(paths, 1):
        vectors.append(embedding(model, path))
        if i % 100 == 0 or i == len(paths):
            print(f"{machine}: embedded {i}/{len(paths)}")
    names = [p.name for p in paths]
    vectors = np.array(vectors)
    np.savez(cache, names=names, vectors=vectors)
    return names, vectors


def nearest_source_distances(names, vectors):
    """Cosine distance from each clip to its nearest other source clip."""
    domains = np.array(["target" if "_target_" in name else "source" for name in names])
    source_index = np.flatnonzero(domains == "source")
    distances = cosine_distances(vectors, vectors[source_index])
    distances[source_index, np.arange(len(source_index))] = np.inf
    return domains, distances.min(axis=1)


def summarize(machine: str, domains, nearest) -> list[dict]:
    return [dict(machine=machine, domain=domain, n=int((domains == domain).sum()),
                 median=float(np.median(nearest[domains == domain])),
                 p95=float(np.quantile(nearest[domains == domain], 0.95)))
            for domain in ("source", "target")]


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    data_root = script_dir.parent.parent / "data"
    out_dir = script_dir / "eda_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model()
    rows = []
    fig, axes = plt.subplots(1, len(MACHINES), figsize=(15, 5))
    for ax, machine in zip(axes, MACHINES):
        names, vectors = train_embeddings(model, data_root, machine, out_dir)
        domains, nearest = nearest_source_distances(names, vectors)
        rows += summarize(machine, domains, nearest)
        points = PCA(n_components=2).fit_transform(vectors)
        for domain, size in (("source", 8), ("target", 40)):
            mask = domains == domain
            ax.scatter(points[mask, 0], points[mask, 1], s=size, label=f"{domain} ({mask.sum()})")
        ax.set_title(machine)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend()
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "panns_nearest_source_distance.csv", index=False)
    print(summary.to_string(index=False))
    fig.tight_layout()
    fig.savefig(out_dir / "panns_embedding_pca.png", dpi=150)
    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()