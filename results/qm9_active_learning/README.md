# QM9 active-learning results

[Project](../../README.md) · [All results](../README.md)

I tested whether choosing which molecules to label improves HOMO–LUMO gap
prediction at a fixed training budget. The hybrid improved on uncertainty-only
sampling, but **none of the tested acquisition rules showed a consistent advantage
over random sampling** in this experiment.

> **Custom exclusions.** This benchmark used a custom exclusion list. The
> [M01 workflow](../../docs/comparisons.md#quick-start) has the same accepted
> count but independently defined membership. Its smaller example cannot
> recreate this benchmark.

## Experiment

- **Cohort:** 119,452 accepted, deduplicated QM9 molecules; 14,433 records excluded
  by the recorded curation rules.
- **Target:** publisher QM9 DFT orbital gap in eV, with recorded
  B3LYP/6-31G(2df,p) gas-phase provenance. These are not experimental optical gaps.
- **Representation:** 28 input-graph descriptors and 2,048-bit Morgan fingerprints
  (radius 2, chirality enabled), generated with RDKit.
- **Design:** four strategies × five repeats (seeds 42–46) × eleven checkpoints =
  220 model/acquisition checkpoints. Each training set starts at 200 labels and
  grows by ten batches of 100 to 1,200. The full eligible pool is scored.
- **Evaluation:** frozen chemical-group validation and final-test sets, excluded
  from acquisition. The group rule combines ring Murcko scaffolds with generic
  acyclic topology. It enforces group separation but does not guarantee general
  out-of-distribution performance.
- **Models:** training-mean and scaled Ridge baselines, a single random forest (RF), and a
  five-member molecule-bootstrap RF committee. Forests use 100 trees, depth 20,
  minimum leaf size 2, and max_features 1.0; Ridge alpha is 1.0.
- **Acquisition:** random; greedy MaxMin binary-Tanimoto diversity; descending
  committee disagreement; or uncertainty shortlisting followed by MaxMin diversity.
  Disagreement is the sample standard deviation (SD) of committee predictions, not a calibrated interval.

| Repeat | Initial labels | Initial pool | Validation | Final test |
|---|---:|---:|---:|---:|
| 0 | 200 | 70,469 | 26,295 | 22,488 |
| 1 | 200 | 75,340 | 21,186 | 22,726 |
| 2 | 200 | 75,871 | 26,353 | 17,028 |
| 3 | 200 | 67,463 | 29,984 | 21,805 |
| 4 | 200 | 68,205 | 26,615 | 24,432 |

Held-out labels are fixed additional evaluation overhead. They are not counted
in the 200–1,200 training-label budgets.

## Final-test results

The hybrid shortlists high-disagreement molecules, then picks structurally
diverse examples. Each dot shows the strategy’s mean absolute error (MAE)
minus random MAE on the same final-test molecules in one run. Left of zero
means lower error. Vertical offsets separate nearby points.

![Hybrid and diversity each beat random in two of five runs at 1,200 labels. Uncertainty alone never won.](overview.svg)

**Five forests** contribute to each committee prediction within a run.
**Five runs** give five paired comparisons per strategy. The table shows
equal-weight means ± sample SD across those runs at 1,200 training labels.
Each strategy is evaluated with both the committee and a single forest.

| Acquisition | Committee MAE (eV) | Single RF MAE (eV) | Paired committee ΔMAE vs. random (eV) | Committee wins |
|---|---:|---:|---:|---:|
| Random | 0.3508 ± 0.0194 | 0.4122 ± 0.0280 | — | — |
| Diversity | 0.3520 ± 0.0067 | 0.4216 ± 0.0080 | +0.0013 ± 0.0180 | 2/5 |
| Uncertainty | 0.4043 ± 0.0272 | 0.4774 ± 0.0402 | +0.0535 ± 0.0205 | 0/5 |
| Uncertainty + diversity | 0.3449 ± 0.0061 | 0.4094 ± 0.0119 | −0.0058 ± 0.0207 | 2/5 |

Uncertainty-only sampling had **15.3% higher mean committee MAE than random**.
The hybrid reduced mean MAE from 0.4043 to 0.3449 eV, **14.7% below uncertainty-only**.
Its mean endpoint MAE was 1.66% below random, but it won only two paired repeats;
the two gains outweighed three smaller losses. In repeat order (0–4), the
[paired differences](paired_repeats.csv) were **+0.0039, −0.0326, +0.0125,
−0.0232 and +0.0104 eV**. The lower mean does not establish consistent
superiority over random.

![The hybrid had two large gains and three smaller losses against random at the endpoint.](paired_endpoint.png)

The full learning curves give the same caution. The committee's normalized
trapezoidal area over 200–1,200 labels was **0.3816 eV for random** and
**0.3821 eV for the hybrid** (lower is better). The paired difference was
+0.0005 ± 0.0099 eV. This descriptive curve summary is not a percentage of labels
saved; no target-MAE threshold was prespecified.

![Random and hybrid have similar average error over eleven budgets. Uncertainty alone ends with the highest error.](learning_curves.png)

Bands show ±1 sample SD across seeded runs, not confidence intervals. Repeats
share molecules, so they are not independent chemical datasets. No significance
or equivalence claim follows from these descriptive comparisons.

## Uncertainty and validation

At 1,200 labels, mean Spearman correlations between committee disagreement and
absolute error were 0.2152 for random, 0.2018 for diversity, 0.1900 for uncertainty,
and 0.1626 for the hybrid. Disagreement had modest error-ranking value, which did
not translate into successful uncertainty-only acquisition. The records do not
establish a causal explanation for its poorer performance.

The private report predictions were checked against saved metrics. Follow-up
checks reproduced the ledger integrity seal, configuration and partition hashes,
checkpoint training-label hashes, and all final-result manifest hashes. No
registered chemical group crossed development, validation, or final test within
a repeat. Recorded fitting/acquisition events precede final-checkpoint completion
events. These checks establish internal consistency of the supplied artifacts;
they do not independently rule out unrecorded prior test-driven decisions.

## Summary files and reproduction limits

- [learning_curves.csv](learning_curves.csv): final-test MAE, RMSE, R² and paired
  MAE summaries for all four evaluators at all eleven budgets.
- [paired_repeats.csv](paired_repeats.csv): per-repeat final-test MAE differences
  from random, with matching evaluator and budget; no molecule-level records.
- [endpoint_summary.csv](endpoint_summary.csv): the 1,200-label rows for all evaluators.
- [plot.py](plot.py): regenerate both detailed PNGs from these committed tables.

  ```bash
  uv run --locked python results/qm9_active_learning/plot.py
  ```

Use the [overview generator](../../docs/comparisons.md#replot) for the SVG.

These are aggregate results calculated from the saved experiment artifacts.
Private source data, per-molecule predictions, databases, models, and full audit
artifacts remain outside this repository. The tables and figures can be inspected
and replotted here; reproducing training requires the private experiment artifacts.
The current checkout is not claimed to be the exact execution revision.

The configured features and fitted-model predictions have not been independently
rebuilt from the original QM9 archive. Raw-label quality, source authentication,
and complete model reproduction remain separate checks. The historical Extra
Trees scores in [earlier results](../historical/README.md) belong to a different
experiment and are not used in these comparisons.

This benchmark reveals existing QM9 labels after acquisition. **It did not run new
Gaussian calculations or measure DFT cost savings.** Reported compute-cost coverage
was unknown, and model/acquisition overhead is distinct from DFT calculation cost.
