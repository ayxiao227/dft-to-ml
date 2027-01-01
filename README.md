# DFT-to-ML

**How much can chemical structure tell us about a molecule’s HOMO–LUMO gap when only a few hundred DFT calculations are available for training?**

My work with ruthenium catalysts made me curious about how ligand modifications affect electronic structure. Waiting for DFT calculations also made me wonder which trends a model could learn from molecular structure alone. I started this independent project with small organic molecules from QM9 so I could compare learning methods using the same SMILES-derived inputs and reference data.

[Quick start](#quick-start) · [Results](results/README.md) · [Reproduce comparisons](docs/comparisons.md) · [Active-learning results](results/qm9_active_learning/README.md) · [Gaussian workflow](docs/workflows.md#generate-inputs)

## Does chemical classification improve prediction?

![Global and class-specific kernel ridge validation errors at three training budgets](results/selected_ml/overview.svg)

**Training separate models by chemical class reduced kernel ridge regression error by 15.5–21.1% across three training budgets.** Random forests showed no consistent benefit from the same partition.

I adapted the chemical classification rules from [Mazouin, Schöpfer and von Lilienfeld (2022)](https://doi.org/10.1039/D2MA00742H) to compare one global model with models trained on subsets defined by features such as saturation, aromaticity and carbonyl groups. Both kernel ridge approaches used Tanimoto similarity between Morgan fingerprints and the same total number of labeled molecules.

| Training molecules | Global MAE (eV) | Class-specific MAE (eV) | Error reduction |
|---:|---:|---:|---:|
| 200 | 0.5388 | 0.4250 | 21.1% |
| 600 | 0.4814 | 0.3898 | 19.0% |
| 1,200 | 0.4491 | 0.3797 | 15.5% |

Each row averages mean absolute error (MAE) over three overlapping random training starts on **one development validation set** of 863 molecules from 336 chemical groups. The target is the QM9 DFT orbital gap, distinct from an experimental optical gap.

**Why might this help?** For a molecule with little similarity to the training set, the centered kernel model predicts a value near its training mean. Fitting by class changes both that mean and which molecules can influence the prediction. A follow-up experiment could vary these two choices separately.

[Results and interpretation](results/selected_ml/README.md) · [SelectedML protocol](docs/specs/M03b.md) · [Run the comparison](docs/comparisons.md#selectedml-predictor-comparison)

## QM9 active-learning benchmark

In a separate experiment, I compared four acquisition strategies on **119,452 curated QM9 molecules** across
**five repeats and 220 checkpoints**, growing each training set from 200 to 1,200
labels. The benchmark uses input molecular graphs and separate chemical-group
validation and final-test holdouts.

![Final-test learning curves for four acquisition strategies](results/qm9_active_learning/overview.svg)

At 1,200 training labels, final-test MAE was:

| Acquisition | RF committee MAE (eV) | Paired wins vs. random |
|---|---:|---:|
| Random | 0.351 ± 0.019 | — |
| Diversity | 0.352 ± 0.007 | 2/5 |
| Uncertainty | 0.404 ± 0.027 | 0/5 |
| Uncertainty + diversity | 0.345 ± 0.006 | 2/5 |

Values are mean ± sample SD across repeats. The hybrid reduced mean MAE by
**14.7% relative to uncertainty-only sampling**, but its small endpoint advantage
over random was inconsistent and did not extend to the committee's average
performance across the full learning curve. These results do not establish a
consistent active-learning advantage.

[Results, learning curves, and limitations](results/qm9_active_learning/README.md)
include paired comparisons and downloadable summary tables. This retrospective
experiment revealed existing QM9 labels after selection; it did not run new
Gaussian calculations or measure DFT cost savings. Full run artifacts stay outside
the repository.

## Can a lower-cost quantum calculation help?

I compared direct prediction with **Δ-learning**, where a random forest learns the difference between GFN2-xTB and DFT orbital gaps. At 1,200 training labels, the learned correction improved on a constant offset, but the direct random forest gave the lowest error of the three approaches.

![Validation errors for direct random forests and three xTB approaches](results/predictor_comparison/overview.svg)

Each xTB calculation used a single unoptimized RDKit conformer. Because the QM9 reference uses an optimized geometry, the correction can reflect differences in geometry as well as electronic structure method.

[Results and interpretation](results/predictor_comparison/README.md) · [Protocol](docs/specs/M03.md) · [Run the comparison](docs/comparisons.md#qm9-predictor-comparison)

## Project scope and contributions

I wrote the Python automation for the Gaussian workflow and directed the machine learning experiments. AI coding tools generated the ML implementation under my direction.

The next question I want to investigate is how much explicit 3D geometry adds to connectivity-based predictions, especially for transition-metal complexes with different ligand arrangements. The studies above cover small organic molecules. Predicting ruthenium catalyst behavior remains a longer-term goal.

## What it does

The [comparison guide](docs/comparisons.md) walks through QM9 preparation, the pilot split, xTB and SelectedML.

- **Prepare calculations:** generate molecular geometries, Gaussian inputs, and
  SLURM scripts from SMILES or molecule names.
- **Build datasets:** check calculation outputs, extract orbital gaps in eV, and
  calculate RDKit descriptors. QM9 and tmQM have separate benchmark importers;
  GDB-13 provides unlabeled candidate structures.
- **Compare models:** evaluate regression baselines and compare random, diversity,
  uncertainty, and combined uncertainty/diversity sampling in the active-learning
  workflow. Experiments save splits, model checkpoints, and predictions for later
  evaluation and reporting.

## Quick start

Use Python 3.12+ and [uv](https://docs.astral.sh/uv/). From a fresh checkout:

```bash
git clone https://github.com/ayxiao227/dft-to-ml.git
cd dft-to-ml
uv sync --locked
uv run python -m src.active_learning.smoke --output data/al_demo
```

This runs a small **synthetic** experiment, including strategy comparisons,
pause/resume checks, and report generation. It needs no Gaussian installation,
cluster access, or dataset download. The command prints the paths to the generated Markdown reports
under `data/al_demo/`. Use a new output directory when rerunning.

To run the offline tests:

```bash
uv run python -m unittest discover -s tests -v
```

For real data, follow the [QM9 walkthrough](docs/workflows.md#separate-qm9-benchmark)
or the [Gaussian workflow](docs/workflows.md#generate-inputs). Gaussian calculations
require Gaussian 16. Review the [SLURM setup](docs/workflows.md#hpc-compatibility)
before submitting jobs. The scripts inherit the Gaussian environment at submission.

[Earlier plots](results/historical/README.md) are exploratory. Their original datasets and calculation logs are unavailable for reproduction.

## Further reading

- [Workflow reference](docs/workflows.md): data preparation, Gaussian jobs, training,
  and evaluation commands.
- [Active-learning guide](docs/active_learning.md): experiment setup, selection
  strategies, resume behavior, and reports.
- [Historical audit](docs/archive/AUDIT.md) and [original acceptance checks](docs/archive/active_learning_acceptance.md).

The implementation is in [`src/`](src/), with configuration templates in
[`examples/active_learning/`](examples/active_learning/) and regression tests in
[`tests/`](tests/).

