"""Plot the method comparison from evaluator metrics.

Reads results/<method>/seed-*_target-*/metrics.csv for every method that has
results (MFCC/IF, autoencoder, PANNs/kNN) and writes PNG figures plus the
per-run DCASE-style harmonic mean to the output folder. Every point is the mean
over seeds 11, 22 and 33; error bars are the standard deviation over seeds.

Usage: python scripts/plot_results.py results docs/figures
"""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_methods import compare  # noqa: E402
from acousticpulse.evaluate import official_score  # noqa: E402

# Fixed order: a method keeps its colour and marker whichever methods are present.
STYLE = {
    'MFCC/IF': dict(color='#257de0', marker='o'),
    'Autoencoder': dict(color='#f47230', marker='s'),
    'PANNs/kNN': dict(color='#00b894', marker='^'),
}
MACHINES = ['bearing', 'fan', 'gearbox']
TARGETS = [0, 1, 5, 10]
TEXT = '#191919'
MUTED = '#666666'
GRID = '#e5e5e5'


def style_axes(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xticks(TARGETS)


def series(ax, frame, metric):
    for method, style in STYLE.items():
        rows = frame[frame['method'] == method]
        if rows.empty:
            continue
        stats = rows.groupby('target')[metric].agg(['mean', 'std']).reindex(TARGETS)
        ax.errorbar(stats.index, stats['mean'], yerr=stats['std'], label=method, linewidth=2,
                    markersize=7, capsize=3, markeredgecolor='white', markeredgewidth=1, **style)


def small_multiples(metrics, panels, title, path, ylim=(0, 1), chance=None):
    """One column per machine, one row per (domain, metric, label) panel."""
    fig, axes = plt.subplots(len(panels), len(MACHINES), figsize=(11, 3.3 * len(panels)),
                             sharex=True, sharey=True, squeeze=False)
    for r, (domain, metric, label) in enumerate(panels):
        for c, machine in enumerate(MACHINES):
            ax = axes[r][c]
            frame = metrics[(metrics['machine'] == machine) & (metrics['domain'] == domain)]
            if chance is not None:
                ax.axhline(chance, color=MUTED, linewidth=1, linestyle='--')
            series(ax, frame, metric)
            style_axes(ax)
            ax.set_ylim(*ylim)
            if r == 0:
                ax.set_title(machine, color=TEXT, fontsize=11)
            if c == 0:
                ax.set_ylabel(label, color=TEXT, fontsize=10)
            if r == len(panels) - 1:
                ax.set_xlabel('target-normal clips in fit set', color=TEXT, fontsize=10)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 0.995), fontsize=10)
    fig.suptitle(title, color=TEXT, fontsize=12, y=1.04)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def harmonic_means(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, seed, target), run in metrics.groupby(['method', 'seed', 'target']):
        rows.append(dict(method=method, seed=seed, target=target,
                         official_score=official_score(run.to_dict('records'))))
    return pd.DataFrame(rows)


def plot_harmonic(scores, path):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    series(ax, scores.assign(domain='all'), 'official_score')
    style_axes(ax)
    ax.set_ylim(0.4, 0.7)
    ax.set_xlabel('target-normal clips in fit set', color=TEXT, fontsize=10)
    ax.set_ylabel('harmonic mean', color=TEXT, fontsize=10)
    ax.set_title('DCASE-style harmonic mean over fan, bearing and gearbox\n'
                 '(source and target auc_dcase, pooled pAUC)', color=TEXT, fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('results', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--methods', nargs='+', default=['mfcc', 'ae', 'panns'])
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = compare(args.results, args.methods)
    if 'auc_dcase' not in metrics.columns or metrics['auc_dcase'].isna().any():
        raise ValueError('Some metrics lack auc_dcase; re-run acousticpulse.evaluate on their scores.csv')

    small_multiples(metrics, [('target', 'auc_dcase', 'target AUC (DCASE)'),
                              ('source', 'auc_dcase', 'source AUC (DCASE)')],
                    'Domain AUC (DCASE definition) as target-normal clips are added',
                    args.output / 'auc_dcase_vs_target_clips.png', ylim=(0.2, 0.85), chance=0.5)
    small_multiples(metrics, [('target', 'fpr', 'target FPR'), ('target', 'recall', 'target recall')],
                    'Target-domain errors at the source-calibrated threshold (95th percentile)',
                    args.output / 'target_fpr_recall.png', ylim=(-0.03, 1.0))

    scores = harmonic_means(metrics)
    plot_harmonic(scores, args.output / 'harmonic_mean.png')
    summary = scores.groupby(['method', 'target'])['official_score'].agg(['mean', 'std']).round(3)
    summary.to_csv(args.output / 'harmonic_mean.csv')
    print(summary.unstack('target').to_string())
    print(f'Saved figures to {args.output}')


if __name__ == '__main__':
    main()
