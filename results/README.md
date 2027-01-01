# Results

[Back to the project](../README.md)

## Predictor comparisons

- [Chemical classification and kernel ridge regression](selected_ml/README.md)
- [Direct prediction and xTB corrections](predictor_comparison/README.md)

These use development validation data. The active-learning benchmark below uses a different cohort and final-test split. Compare errors within each experiment.

Regenerate all three overview figures from the committed tables with `uv run --locked python results/plot_overview.py` from the repository root. To rerun the predictor experiments, follow the [comparison guide](../docs/comparisons.md).

## QM9 active-learning benchmark

The [QM9 benchmark](qm9_active_learning/README.md) reports the completed
119,452-molecule retrospective experiment: four acquisition strategies, five
repeats, and 220 checkpoints. It includes final-test learning curves, paired
comparisons, and summary CSVs. The hybrid's small mean endpoint advantage over
random was inconsistent across repeats.

## Historical results

Earlier baseline comparisons and plots are preserved in [historical/](historical/README.md).
Their original datasets and Gaussian logs are unavailable here, so their scores
remain exploratory and are separate from the QM9 benchmark.
