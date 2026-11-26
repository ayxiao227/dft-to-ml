# DFT-to-ML

Predicting molecular HOMO–LUMO gaps with RDKit and machine learning.

I started this project to learn how to connect computational chemistry with machine
learning. It takes molecules from structure to Gaussian calculations, turns the
outputs into a dataset, and compares models that predict the orbital gap. The
question I’m exploring now is whether choosing which molecules to calculate next
can reduce the amount of training data needed.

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

## Where the project stands

The repository includes dataset preparation, baseline modeling, and retrospective
and prospective active-learning workflows. The active-learning models use input
molecular graphs, with validation and final-test molecules kept separate from
acquisition.

[Earlier plots](results/README.md) are exploratory work. Their original datasets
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
