"""Draw the two poster figures for the fan from saved results.

fan_auc.png: target and source AUC (DCASE definition) against the number of target clips.
fan_false_alarms.png: share of healthy target clips flagged as anomalies, per operating
condition (n_X, n_Y), with 0 and 10 target clips.
Values are means over seeds 11, 22 and 33. Backgrounds are transparent.

Usage: python scripts/plot_poster.py results docs/figures/poster
"""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_methods import compare  # noqa: E402

METHODS = {'ae': 'Autoencoder', 'panns': 'PANNs/kNN', 'mfcc': 'MFCC/IF'}
STYLE = {'Autoencoder': ('#4d8a22', 's'), 'PANNs/kNN': ('#7a3fa0', '^'), 'MFCC/IF': ('#1f8fd6', 'o')}
SEEDS = [11, 22, 33]
TARGETS = [0, 1, 5, 10]
TEXT = '#2b2410'
GRID = '#cfd3ae'


def clean(ax):
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(TEXT)
    ax.tick_params(length=0, colors=TEXT, labelsize=13)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches='tight', transparent=True)
    plt.close(fig)


def plot_auc(results, path):
    metrics = compare(results, list(METHODS))
    fan = metrics[metrics['machine'] == 'fan']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, domain, title in zip(axes, ('target', 'source'), ('New condition (target)', 'Original condition (source)')):
        ax.axhline(0.5, color=TEXT, linewidth=1, linestyle='--')
        ends = {}
        for method, (color, marker) in STYLE.items():
            rows = fan[(fan['domain'] == domain) & (fan['method'] == method)]
            stats = rows.groupby('target')['auc_dcase'].agg(['mean', 'std']).reindex(TARGETS)
            ax.errorbar(stats.index, stats['mean'], yerr=stats['std'], color=color, marker=marker, label=method,
                        linewidth=2.5, markersize=9, capsize=3, markeredgecolor='white', markeredgewidth=1)
            ends.setdefault(f"{stats['mean'].iloc[-1]:.2f}", []).append(stats['mean'].iloc[-1])
        for label, values in ends.items():
            ax.annotate(label, (10, sum(values) / len(values)), xytext=(11, 0), textcoords='offset points',
                        va='center', fontsize=14, fontweight='bold', color=TEXT)
        clean(ax)
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set(xticks=TARGETS, xlim=(-0.5, 11.3), ylim=(0.2, 0.9))
        ax.set_title(title, fontsize=15, fontweight='bold', color=TEXT)
        ax.set_xlabel('target clips used', fontsize=14, color=TEXT)
    axes[0].set_ylabel('AUC (DCASE)', fontsize=14, color=TEXT)
    axes[1].text(-0.3, 0.485, 'chance', fontsize=12, color=TEXT, va='top')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, fontsize=14, labelcolor=TEXT)
    save(fig, path)


def false_alarms(results):
    rows = []
    for key, method in METHODS.items():
        for seed in SEEDS:
            for target in (0, 10):
                d = pd.read_csv(results / key / f'seed-{seed}_target-{target}' / 'scores.csv')
                d = d[d['machine'] == 'fan']
                threshold = d.loc[d['role'] == 'calibration', 'score'].quantile(0.95)
                healthy = d[(d['role'] == 'test') & (d['domain'] == 'target') & (d['label'] == 'normal')]
                condition = healthy['path'].str.extract(r'_n_([A-Z])')[0]
                for name, rate in (healthy['score'] > threshold).groupby(condition).mean().items():
                    rows.append(dict(method=method, seed=seed, target=target, condition=name, rate=rate))
    return pd.DataFrame(rows).groupby(['condition', 'method', 'target'])['rate'].mean()


def plot_false_alarms(results, path):
    rates = false_alarms(results)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
    for ax, condition in zip(axes, ('X', 'Y')):
        for i, (method, (color, _)) in enumerate(STYLE.items()):
            for offset, target, alpha in ((-0.2, 0, 0.4), (0.2, 10, 1)):
                rate = 100 * rates[condition, method, target]
                ax.bar(i + offset, rate, width=0.37, color=color, alpha=alpha)
                ax.text(i + offset, rate + 2, f'{rate:.0f}%', ha='center', fontsize=14, color=TEXT,
                        fontweight='bold' if target else 'normal')
        clean(ax)
        ax.set_xticks(range(len(STYLE)), ['Auto-\nencoder', 'PANNs/\nkNN', 'MFCC/\nIF'])
        ax.set(yticks=[], ylim=(0, 112))
        ax.set_title(f'Fan condition n_{condition}', fontsize=15, fontweight='bold', color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.legend(handles=[Patch(color=TEXT, alpha=0.4, label='0 target clips'), Patch(color=TEXT, label='10 target clips')],
               loc='upper center', ncol=2, frameon=False, fontsize=14, labelcolor=TEXT)
    save(fig, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('results', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_auc(args.results, args.output / 'fan_auc.png')
    plot_false_alarms(args.results, args.output / 'fan_false_alarms.png')


if __name__ == '__main__':
    main()
