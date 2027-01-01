# Chemical classification and kernel ridge regression

[All results](../README.md) · [Kernel ridge means](summary.csv) · [Reproduce from QM9](../../docs/comparisons.md#quick-start) · [M03b protocol](../../docs/specs/M03b.md)

Does splitting a fixed training sample by chemistry help predict the QM9 orbital gap? **At 600 molecules, grouping helped kernel ridge regression and hurt random forests in all three samples.**

![Chemical grouping reduced kernel ridge validation error at every size, most at 200 training molecules.](overview.svg)

Each horizontal pair connects two mean absolute errors (MAE) on the same 863 validation molecules. Lower is better. The reduction is 100 × (shared − grouped) / shared.

| Total training molecules | Kernel ridge MAE, shared → grouped (eV) | Reduction | Wins | Random forest MAE, shared → grouped (eV) | Wins |
|---:|---:|---:|---:|---:|---:|
| 200 | 0.5388 → 0.4250 | 21.1% | 3/3 | 0.5147 → 0.4958 | 2/3 |
| 600 | 0.4814 → 0.3898 | 19.0% | 3/3 | 0.4317 → 0.4648 | 0/3 |
| 1,200 | 0.4491 → 0.3797 | 15.5% | 3/3 | 0.4053 → 0.4010 | 3/3 |

A win means the specialists had lower MAE than the shared model of the same family on the same training sample. Each cell averages three overlapping random starts. Within a start, larger samples contain the smaller ones. The nine kernel ridge wins share one development validation set. They cannot establish performance on an independent test set or quantify calculations saved.

## Where the 200 molecules go

In **start 0 only**, one model used all 200 molecules. The three specialists used 71, 72 and 57 molecules in classes 0, 1 and 2 respectively. A molecule’s class chooses its predictor. A separate split rule keeps related structures together by ring scaffold or acyclic topology. The 863 validation molecules span **336 such groups**.

| Molecule | Input SMILES | Class | Why |
|---|---|---:|---|
| Ethane | `CC` | 2 | Both carbons pass the saturated-atom check. |
| Acetamide | `CC(=O)N` | 1 | Its only unsaturated bond is the carbonyl and nitrogen is attached to that carbon. |
| Acetone | `CC(=O)C` | 0 | Neither nitrogen nor a single-bonded oxygen adjoins the carbonyl carbon. |

The [routing rules](../../src/active_learning/selectedml_rules.py) adapt the [SelectedML paper](https://doi.org/10.1039/D2MA00742H) to this implementation and split. The [predictor](../../src/active_learning/selectedml_models.py) uses the shared prediction when a class has fewer than five training labels. No saved prediction required that fallback.

## Why might grouping help?

A Morgan fingerprint records local structural features. Tanimoto similarity divides the number of shared fingerprint bits by the number present in either molecule. Kernel ridge regression subtracts the training mean gap before fitting and adds it back at prediction time. With little similarity to any training example, the prediction approaches that mean. Grouping changes both the mean and which neighbors contribute. A separate experiment would need to vary those choices independently to identify the cause.

## Evidence

The [original summary](https://github.com/ayxiao227/dft-to-ml/blob/efc549639bc6583110d3500037ca5514a84d7f47/README.md) and public CSV give rounded kernel ridge means. [Entry 39](../../docs/archive/project_status.md#39--m03b-independent-approval) records the paired mean differences, nine kernel ridge wins and prediction digest. The additional forest means, win counts, first-start allocation and fallback check come from a review of the saved run records and 31,068 validation predictions. The public aggregates alone cannot reconstruct individual starts.
