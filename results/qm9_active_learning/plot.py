"""Regenerate figures from the committed aggregate tables; no models are fitted.

From the repository root: uv run python results/qm9_active_learning/plot.py
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COLORS = {'random': '#555555', 'diversity': '#0072B2',
          'uncertainty': '#D55E00', 'uncertainty_diversity': '#009E73'}
NAMES = {'random': 'Random', 'diversity': 'Diversity',
         'uncertainty': 'Uncertainty', 'uncertainty_diversity': 'Uncertainty + diversity'}

def main():
    curves = pd.read_csv(HERE / 'learning_curves.csv')
    pairs = pd.read_csv(HERE / 'paired_repeats.csv')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 160, 'svg.hashsalt': 'qm9-active-learning'})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), sharex=True)
    for row, evaluator in enumerate(['committee', 'rf']):
        for strategy, color in COLORS.items():
            d = curves[(curves.evaluator == evaluator) & (curves.strategy == strategy)]
            axes[row, 0].plot(d.label_count, d.mean_MAE_eV, color=color,
                              label=NAMES[strategy], linewidth=2)
            axes[row, 0].fill_between(d.label_count, d.mean_MAE_eV - d.sd_MAE_eV,
                                      d.mean_MAE_eV + d.sd_MAE_eV, color=color, alpha=.09)
            if strategy != 'random':
                axes[row, 1].plot(d.label_count, d.mean_delta_MAE_eV, color=color, linewidth=2)
                axes[row, 1].fill_between(d.label_count,
                    d.mean_delta_MAE_eV - d.sd_delta_MAE_eV,
                    d.mean_delta_MAE_eV + d.sd_delta_MAE_eV, color=color, alpha=.09)
        title = 'RF committee' if evaluator == 'committee' else 'Single RF'
        axes[row, 0].set(title=title + ' final-test learning curve', ylabel='MAE (eV)')
        axes[row, 1].set(title=title + ' paired difference from random',
                         ylabel='Strategy MAE - random MAE (eV)')
        axes[row, 1].axhline(0, color='#555555', linewidth=1, linestyle='--')
        for ax in axes[row]: ax.grid(alpha=.15)
    for ax in axes[1]: ax.set_xlabel('Training labels (including 200 initial labels)')
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle('QM9 retrospective active learning', fontsize=15)
    fig.text(.5, .015, 'Mean and +/-1 sample SD across five paired repeats; bands describe seeded-run variability.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .96))
    fig.savefig(HERE / 'learning_curves.png'); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
    strategies = ['diversity', 'uncertainty', 'uncertainty_diversity']
    for ax, evaluator in zip(axes, ['committee', 'rf']):
        for y, strategy in enumerate(strategies):
            d = pairs[(pairs.evaluator == evaluator) & (pairs.strategy == strategy)
                      & (pairs.label_count == 1200)].sort_values('repeat')
            ax.scatter(d.delta_MAE_eV, y + np.linspace(-.14, .14, len(d)),
                       color=COLORS[strategy], s=35, alpha=.8)
            ax.scatter(d.delta_MAE_eV.mean(), y, color='black', marker='D', s=35, zorder=3)
        ax.axvline(0, color='#555555', linestyle='--', linewidth=1)
        ax.set(title='RF committee' if evaluator == 'committee' else 'Single RF',
               xlabel='Strategy MAE - random MAE (eV)')
        ax.grid(axis='x', alpha=.15)
    axes[0].set_yticks(range(3), [NAMES[s] for s in strategies])
    axes[0].invert_yaxis()
    fig.suptitle('Final test at 1,200 labels: each dot is one paired repeat', fontsize=13)
    fig.text(.5, .02, 'Negative differences favor the acquisition strategy. Black diamonds show means.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .93))
    fig.savefig(HERE / 'paired_endpoint.png'); plt.close(fig)

if __name__ == '__main__': main()
