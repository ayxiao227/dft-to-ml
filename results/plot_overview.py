"""Render the three README figures from checked-in aggregate measurements."""
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
INK, BLUE, TEAL, ORANGE, PURPLE = '#182f48', '#265bad', '#007969', '#b54713', '#795696'


def rows(path):
    with (ROOT / path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def panel(title, subtitle):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.subplots_adjust(left=.11, right=.95, bottom=.16, top=.72)
    fig.text(.04, .905, title, fontsize=17, weight='bold')
    fig.text(.04, .838, subtitle, fontsize=11)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
    return fig, ax


def save(fig, folder):
    fig.savefig(ROOT / folder / 'overview.svg', metadata={'Date': None})
    plt.close(fig)


def selected():
    data = rows('selected_ml/summary.csv')
    fig, ax = panel('Chemical classification reduced kernel ridge error',
                    'QM9 validation MAE (eV)  ·  Mean of three overlapping starts on one split')
    ax.set_xlim(-.5, 2.5)
    ax.set_ylim(.34, .57)
    ax.grid(axis='y')
    for i, row in enumerate(data):
        a, b = float(row['global_krr_mae_eV']), float(row['class_krr_mae_eV'])
        ax.plot([i, i], [a, b], lw=3, color='#b9c7d4')
        for y, name, color, marker in [(a, 'Global', BLUE, 'o'), (b, 'By class', TEAL, 'D')]:
            ax.plot(i, y, marker, ms=9, color=color, label=name if i == 0 else None)
            ax.text(i+.07, y, f'{y:.4f}', va='center', color=color)
        ax.text(i-.07, (a+b)/2, '−'+row['reduction_pct']+'%', ha='right',
                va='center', weight='bold')
    ax.set_xticks(range(3), [f"{int(r['labels']):,}" for r in data])
    ax.set_xlabel('Training molecules')
    ax.legend(loc='lower right', bbox_to_anchor=(1, 1), ncol=2)
    save(fig, 'selected_ml')


def acquisition():
    data = rows('qm9_active_learning/learning_curves.csv')
    fig, ax = panel('Hybrid sampling and random sampling tracked closely',
                    'QM9 final-test MAE (eV)  ·  RF committee  ·  Shading shows ±1 SD across five repeats')
    ax.grid(axis='y')
    for key, name, color, marker, style in [
        ('uncertainty', 'Uncertainty', ORANGE, '^', '-'),
        ('diversity', 'Diversity', PURPLE, 's', ':'),
        ('random', 'Random', BLUE, 'o', '--'),
        ('uncertainty_diversity', 'Hybrid', TEAL, 'D', '-')]:
        series = sorted((r for r in data if r['evaluator'] == 'committee'
                         and r['strategy'] == key), key=lambda r: int(r['label_count']))
        x, y, sd = np.array([[float(r[k]) for k in ('label_count', 'mean_MAE_eV', 'sd_MAE_eV')]
                             for r in series]).T
        np.testing.assert_array_equal(x, np.arange(200, 1201, 100))
        ax.fill_between(x, y-sd, y+sd, color=color, alpha=.10, lw=0)
        ax.plot(x, y, marker=marker, ls=style, color=color, ms=5, lw=2, label=name)
    ax.set_xlabel('Training molecules')
    ax.legend(loc='lower right', bbox_to_anchor=(1, 1), ncol=4)
    save(fig, 'qm9_active_learning')


def predictors():
    data = rows('predictor_comparison/summary.csv')
    fig, ax = panel('Direct random forests outperformed corrected xTB',
                    'QM9 validation MAE (eV)  ·  1,200 training molecules  ·  One validation split')
    fig.subplots_adjust(left=.31, top=.77, bottom=.1)
    ax.grid(axis='x')
    for i, row in enumerate(data):
        value = float(row['validation_mae_eV'])
        ax.barh(i, value, height=.58, color=BLUE if i < 3 else TEAL)
        ax.text(value+.04, i, f'{value:.4f}', va='center')
    ax.set_yticks(range(len(data)), [r['method'] for r in data])
    ax.invert_yaxis()
    ax.set_xlim(0, 2.8)
    save(fig, 'predictor_comparison')


if __name__ == '__main__':
    with mpl.rc_context({'svg.fonttype': 'none', 'svg.hashsalt': 'qm9', 'font.size': 11,
                         'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK,
                         'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.spines.bottom': False,
                         'grid.color': '#dde5ed', 'legend.frameon': False}):
        selected()
        acquisition()
        predictors()
