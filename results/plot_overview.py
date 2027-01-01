"""Render the three README figures from checked-in aggregate measurements."""
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INK, BLUE, TEAL, ORANGE, PURPLE = '#182f48', '#265bad', '#007467', '#ac4716', '#795696'


def rows(path):
    with (ROOT / path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def panel(title, subtitle, *, left, right, top=.69, bottom=.14, height=4.5):
    fig, ax = plt.subplots(figsize=(9, height))
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    fig.text(.035, .90, title, fontsize=15, weight='bold')
    fig.text(.035, .817, subtitle, fontsize=12)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=8)
    ax.grid(axis='x')
    return fig, ax


def save(fig, folder):
    path = ROOT / folder / 'overview.svg'
    fig.savefig(path, facecolor='white', metadata={'Date': None})
    plt.close(fig)
    # Matplotlib puts spaces before line breaks in SVG paths.
    svg = path.read_text(encoding='utf-8')
    path.write_text('\n'.join(line.rstrip() for line in svg.splitlines()) + '\n', encoding='utf-8')


def selected():
    data = rows('selected_ml/summary.csv')
    fig, ax = panel('Grouping molecules reduced kernel ridge error',
                    'Validation MAE (eV)  ·  Lower is better  ·  Mean of three training samples',
                    left=.21, right=.79, top=.59)
    ax.set_xlim(.335, .585)
    ax.set_ylim(len(data) - .5, -.5)
    ax.set_xticks([.35, .40, .45, .50, .55])
    ax.set_yticks(range(len(data)), [f"{int(r['labels']):,}" for r in data])
    ax.text(-.04, 1.02, 'Training size', transform=ax.transAxes, ha='right', weight='bold')
    ax.text(1.04, 1.02, 'Reduction', transform=ax.transAxes, weight='bold')
    for i, row in enumerate(data):
        shared, grouped = float(row['global_krr_mae_eV']), float(row['class_krr_mae_eV'])
        ax.plot([grouped, shared], [i, i], lw=3, color='#a7bacc')
        for value, name, color, marker, offset, align in [
            (shared, 'One shared model', BLUE, 'o', 10, 'left'),
            (grouped, 'One model per chemical class', TEAL, 'D', -10, 'right'),
        ]:
            ax.plot(value, i, marker, ms=10, color=color, label=name if i == 0 else None)
            ax.annotate(f'{value:.4f}', (value, i), xytext=(offset, 0),
                        textcoords='offset points', ha=align, va='center', color=color)
        ax.text(1.20, i, row['reduction_pct'] + '%', transform=ax.get_yaxis_transform(),
                ha='right', va='center', weight='bold', fontsize=14)
    fig.legend(loc='center', bbox_to_anchor=(.5, .73), ncol=2, handletextpad=.3)
    save(fig, 'selected_ml')


def acquisition():
    data = [r for r in rows('qm9_active_learning/paired_repeats.csv')
            if r['evaluator'] == 'committee' and int(r['label_count']) == 1200]
    strategies = [('uncertainty_diversity', 'Hybrid', TEAL),
                  ('diversity', 'Diversity', PURPLE),
                  ('uncertainty', 'Uncertainty', ORANGE)]
    deltas = {}
    for key, _, _ in strategies:
        paired = sorted((r for r in data if r['strategy'] == key), key=lambda r: int(r['repeat']))
        if [int(r['repeat']) for r in paired] != list(range(5)):
            raise ValueError(f'Expected five paired repeats for {key}')
        deltas[key] = [float(r['delta_MAE_eV']) for r in paired]
    wins = {key: sum(x < 0 for x in values) for key, values in deltas.items()}
    fig, ax = panel(f"Hybrid sampling beat random selection in {wins['uncertainty_diversity']} of 5 runs",
                    'Final-test MAE at 1,200 training molecules  ·  Left of zero favors the strategy',
                    left=.21, right=.84, top=.67, bottom=.21)
    ax.set_xlim(-.045, .095)
    ax.set_ylim(2.5, -.5)
    ax.set_xticks([-.04, -.02, 0, .02, .04, .06, .08])
    ax.set_xlabel('Strategy error minus random error (eV)', labelpad=9)
    ax.set_yticks(range(3), [name for _, name, _ in strategies])
    ax.axvline(0, color=INK, lw=1.6)
    ax.text(0, 1.06, 'Same error as random', transform=ax.get_xaxis_transform(), ha='center')
    ax.text(1.1, 1.06, 'Wins', transform=ax.transAxes, ha='center', weight='bold')
    for i, (key, _, color) in enumerate(strategies):
        # Stagger neighboring dots vertically so close results remain distinct.
        for j, value in enumerate(sorted(deltas[key])):
            ax.plot(value, i + (-.14 if j % 2 else .14), 'o', ms=10, color=color)
        ax.text(1.1, i, f'{wins[key]}/5', transform=ax.get_yaxis_transform(),
                va='center', ha='center', weight='bold', fontsize=14)
    save(fig, 'qm9_active_learning')


def predictors():
    data = {r['method']: float(r['validation_mae_eV'])
            for r in rows('predictor_comparison/summary.csv') if int(r['labels']) == 1200}
    fig, ax = panel('Direct random forests had lower error than corrected xTB',
                    'Validation MAE (eV)  ·  1,200 training molecules  ·  Lower is better',
                    left=.43, right=.96, top=.79, bottom=.105, height=5.6)
    ax.set_ylim(7.6, -.6)
    ax.set_xlim(0, 2.85)
    ax.set_yticks([])
    ax.set_xticks([0, .5, 1, 1.5, 2, 2.5])
    groups = [
        ('Direct random forests', BLUE, [
            ('Direct RF', 'Baseline'),
            ('RF + conjugation', 'Baseline + conjugation'),
            ('RF + all additions', 'Baseline + four extra features')]),
        ('GFN2-xTB', TEAL, [
            ('Raw GFN2-xTB', 'Uncorrected'),
            ('xTB + mean offset', 'Constant offset'),
            ('xTB + learned correction', 'Learned correction')]),
    ]
    heading_transform = mpl.transforms.blended_transform_factory(fig.transFigure, ax.transData)
    for group, (name, color, methods) in enumerate(groups):
        start = group * 4
        ax.text(.035, start, name, transform=heading_transform,
                weight='bold', color=color, va='center', fontsize=13)
        for i, (key, label) in enumerate(methods, start + 1):
            value = data[key]
            ax.text(-.04, i, label, transform=ax.get_yaxis_transform(), ha='right', va='center')
            ax.barh(i, value, height=.58, color=color)
            ax.text(value + .055, i, f'{value:.3f}', va='center', weight='bold')
    save(fig, 'predictor_comparison')


if __name__ == '__main__':
    with mpl.rc_context({'svg.fonttype': 'none', 'svg.hashsalt': 'qm9', 'font.size': 12,
                         'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK,
                         'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.spines.bottom': False,
                         'grid.color': '#dde5ed', 'legend.frameon': False}):
        selected()
        acquisition()
        predictors()
