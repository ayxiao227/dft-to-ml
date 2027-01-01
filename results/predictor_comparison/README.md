# Direct prediction and xTB corrections

[All results](../README.md) · [Summary CSV](summary.csv) · [Run with xTB](../../docs/comparisons.md#qm9-predictor-comparison) · [M03 protocol](../../docs/specs/M03.md)

Can a cheaper GFN2-xTB orbital gap improve on predicting the QM9 density functional theory (DFT) gap directly? A random forest learned a better correction than a constant offset, but direct prediction had lower mean absolute error (MAE) at all three budgets.

![Direct forests reached about 0.38 eV. Correcting xTB reduced validation error to 0.965 eV with a constant and 0.812 eV with a learned correction.](overview.svg)

With a **budget of 1,200 training molecules**, the simple direct baseline reached 0.381 eV. The expanded forest had the lowest displayed error at 0.377 eV. The bars and table include all 863 validation molecules from 336 groups.

| Predictor | Validation MAE (eV) |
|---|---:|
| Direct random forest baseline | 0.380981 |
| Baseline + conjugation | 0.383229 |
| Baseline + four extra features | 0.377352 |
| Uncorrected GFN2-xTB | 2.361592 |
| xTB + constant offset | 0.964699 |
| xTB + learned correction | 0.812123 |

**Training coverage.** Of the 1,200 planned training molecules, 16 failed 3D structure generation before xTB ran. Both the constant offset and the learned correction used the remaining **1,184 paired DFT and xTB gaps**. Raw xTB has no correction to fit.

The first addition measures the size of the largest conjugated component. The four-feature version also includes the fraction of heavy atoms that are fluorine and the minimum and maximum heavy-atom Gasteiger partial charges.

The constant offset adds the mean signed training difference (DFT gap minus xTB gap) to each successful xTB gap. The learned correction uses a forest to predict that difference for each molecule. This is called Δ-learning.

## Coverage and limits

- **Full cohort.** For 22 validation molecules, 3D structure generation failed before xTB ran. Each xTB approach substituted the direct baseline prediction for those molecules. The [failure audit](../../docs/archive/project_status.md#28--m03-real-comparison-and-independent-audit) separates these cases from training failures.
- **Matched analysis.** The separate comparison refit learned models on successful training inputs and evaluated only the 841 successful validation inputs. At 200, 600 and 1,200 labels, the learned correction beat the constant shift but lost to the direct baseline in both analyses. See [entry 30](../../docs/archive/project_status.md#30--m03-approved-and-stopped) for the full-cohort scores and conclusion.
- **Geometry.** Each successful xTB input used one unoptimized RDKit conformer. QM9 used optimized geometries. The error can reflect both geometry and electronic method.
- **Training order.** This study used one order on one development split. The saved-run review confirmed that its 1,200-label baseline matched start 0 of the [grouping study](../selected_ml/README.md) at 0.380981 eV. The latter’s shared forest averaged 0.4053 eV over three starts. Neither study used final-test labels.
