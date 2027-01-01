# Earlier exploratory results

[Back to the project](../../README.md)

The 44 plots in [`figures/`](figures/) record earlier model and descriptor comparisons.
They include predicted-versus-calculated gaps, residuals, and feature importance.
The `data_1` and `data_3` prefixes are historical dataset labels.

The 11 CSVs include [the cross-validation summary](cv_check_summary.csv)
with means and standard deviations of mean absolute error and R² by feature
set and model. The other files compare models or report permutation
importance. In the [feature-set notation](../../src/ml_analysis.py), `base`
uses core descriptors, `conj` adds conjugation features and `conj_fp` also
adds Morgan fingerprints. The `ml` label alone does not identify a feature set.

The source datasets, Gaussian logs, and complete run metadata are not included.
These figures therefore cannot establish the accuracy of the current workflow or
serve as a reproducible comparison with its active-learning experiments.

For a new baseline run, follow the [evaluation guide](../../docs/workflows.md#evaluate).
For strategy comparisons with saved splits and checkpoints, use the
[active-learning guide](../../docs/active_learning.md). Keep generated run artifacts
local; retain their data hashes, settings, and evaluation splits alongside results.

