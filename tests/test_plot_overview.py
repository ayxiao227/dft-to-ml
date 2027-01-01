"""Regression check for the paired final-test overview."""
import unittest
from unittest.mock import patch

from results import plot_overview


class OverviewTest(unittest.TestCase):
    def test_committee_pairs_at_endpoint(self):
        with patch.object(plot_overview, 'save') as save:
            plot_overview.acquisition()
        fig, folder = save.call_args.args
        self.addCleanup(plot_overview.plt.close, fig)
        self.assertEqual(folder, 'qm9_active_learning')
        ax = fig.axes[0]
        data = plot_overview.rows('qm9_active_learning/paired_repeats.csv')
        for i, strategy in enumerate(('uncertainty_diversity', 'diversity', 'uncertainty')):
            expected = [float(r['MAE_eV']) - float(r['random_MAE_eV']) for r in data
                        if r['strategy'] == strategy and r['evaluator'] == 'committee'
                        and r['label_count'] == '1200']
            dots = [line.get_xdata()[0] for line in ax.lines
                    if line.get_marker() == 'o' and round(line.get_ydata()[0]) == i]
            self.assertEqual(len(dots), 5)
            for shown, actual in zip(sorted(dots), sorted(expected), strict=True):
                self.assertAlmostEqual(shown, actual)
