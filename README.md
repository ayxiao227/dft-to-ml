# DFT-to-ML

Molecular-property prediction and active learning with DFT, RDKit, and Python.

I started this project to learn how to connect computational chemistry with machine
learning. It takes molecules from structure to Gaussian calculations, turns the
outputs into a dataset, and compares models that predict the orbital gap. I also
built a retrospective active-learning benchmark to investigate whether
choosing which molecules to label next improves prediction accuracy at a fixed
training-data budget.

[Quick start](#quick-start) · [Workflows](docs/workflows.md) · [Active learning](docs/active_learning.md)

## What it does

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
require Gaussian 16; the supplied submission scripts target Michigan’s Great Lakes
cluster and need adjustment for other clusters.

## QM9 active-learning benchmark

I compared four acquisition strategies on **119,452 curated QM9 molecules** across
**five repeats and 220 checkpoints**, growing each training set from 200 to 1,200
labels. The benchmark uses input molecular graphs and separate chemical-group
validation and final-test holdouts.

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

## Where the project stands

The repository includes dataset preparation, baseline modeling, and retrospective
and prospective active-learning workflows. The active-learning models use input
molecular graphs, with validation and final-test molecules kept separate from
acquisition.

[Earlier plots](results/historical/README.md) are exploratory work. Their original datasets
and calculation logs are not included, so they are not a reproducible benchmark of
the current code. The synthetic demo checks the software; it does not establish
that active learning beats random sampling or saves DFT time. The target throughout
is a **DFT orbital gap**, not an experimental optical gap.

## Further reading

- [Workflow reference](docs/workflows.md): data preparation, Gaussian jobs, training,
  and evaluation commands.
- [Active-learning guide](docs/active_learning.md): experiment setup, selection
  strategies, resume behavior, and reports.
- [Audit and limitations](AUDIT.md): scientific assumptions and remaining checks.

The implementation is in [`src/`](src/), with configuration templates in
[`examples/active_learning/`](examples/active_learning/) and regression tests in
[`tests/`](tests/).

