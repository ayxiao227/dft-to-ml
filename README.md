# DFT-to-ML

**Does grouping molecules by chemistry improve predictions when training data are scarce?**

While studying how ligand changes affect ruthenium catalysts at the University of Michigan, I often waited for density functional theory (DFT) calculations. I wanted to know how much I could learn from a small set of completed calculations.

For this independent project, I used small organic molecules from [QM9](https://doi.org/10.1038/sdata.2014.22) to predict the HOMO–LUMO gap, the energy difference between the highest occupied and lowest unoccupied molecular orbitals.

With **200 training molecules**, separate kernel ridge regression models for three chemical classes reduced mean absolute error by **21.1%, from 0.539 to 0.425 eV**, compared with one shared model. Both approaches used identical training molecules in each of three overlapping samples. I averaged their errors on the same 863 molecules set aside for validation. Random forests gave mixed results.

**My contribution.** I wrote the Python automation for Gaussian 16 inputs and SLURM job scripts. I directed the machine learning experiments and interpreted the results. AI coding tools generated the machine learning implementation under my direction.

[Try the demo](#quick-start) · [Reproduce the chemical grouping comparison](docs/comparisons.md#quick-start) · [Explore results](results/README.md) · [Prepare Gaussian jobs](docs/workflows.md#generate-inputs)

## Does chemical classification improve prediction?

Kernel ridge regression uses molecular similarity to predict a gap. The target is a calculated orbital gap, distinct from a measured optical gap. The shared model learns from the whole sample. Each specialist learns only from its chemical class. Mean absolute error (MAE) is the average distance between predicted and calculated gaps in electronvolts (eV). Lower is better.

![Class-specific kernel ridge error was lower at all three sizes. The reduction fell from 21.1% to 15.5%.](results/selected_ml/overview.svg)

**Figure 1.** The reduction was largest at 200 molecules, falling to 19.0% at 600 and 15.5% at 1,200. Each pair averages three samples on one validation set. The percentage measures error reduction at a fixed training size. These studies reused QM9 values and did not measure DFT cost savings.

[Worked example and random forest comparison](results/selected_ml/README.md) · [Reproduce Figure 1 from QM9](docs/comparisons.md#quick-start)

<a id="qm9-active-learning-benchmark"></a>

## Does choosing the next molecule help?

In a separate active-learning benchmark, I revealed existing QM9 gaps as each strategy selected molecules. Hybrid sampling shortlists molecules where five random forests disagree most, then chooses structurally diverse examples. I averaged the forests’ predictions and evaluated frozen models on reserved final-test molecules in each run.

![At 1,200 labels, hybrid and diversity each beat random in two of five runs. Uncertainty alone won none.](results/qm9_active_learning/overview.svg)

**Figure 2.** At 1,200 training molecules, hybrid averaged **0.345 eV** versus **0.351 eV** for random. Two gains outweighed three losses. Across the full learning curve, random had slightly lower average error. This benchmark used a different cohort and evaluation set from the predictor studies.

[Five paired runs, full curves and reproduction limits](results/qm9_active_learning/README.md)

## Can a lower-cost quantum calculation help?

I compared random forests that predict the DFT gap directly with a forest that learns a molecule-specific correction to a cheaper calculation (GFN2-xTB). I used the first training order from Figure 1 at each budget. The correction model used only molecules with both a DFT gap and an xTB gap.

![Direct forests reached about 0.38 eV validation error. A learned xTB correction reached 0.812 eV compared with 0.965 eV for a constant offset.](results/predictor_comparison/overview.svg)

**Figure 3.** With a budget of 1,200 training molecules, learning the correction lowered validation MAE from **0.965 to 0.812 eV**. The direct baseline reached **0.381 eV** and the expanded forest had the lowest error at **0.377 eV**. For 22 of 863 validation molecules, 3D input generation failed before xTB ran, so the xTB approaches used the baseline prediction.

[Six scores and geometry limitations](results/predictor_comparison/README.md) · [Reproduce with xTB](docs/comparisons.md#qm9-predictor-comparison)

<a id="project-scope-and-contributions"></a>

## What comes next?

The xTB calculation used one unoptimized 3D structure per successful input. I want to test how much explicit 3D geometry adds to predictions from connectivity, especially for different ligand arrangements in transition-metal complexes. Predicting ruthenium catalyst behavior remains a longer-term goal.

## Quick start

Use a Git clone with Python 3.12 and [uv](https://docs.astral.sh/uv/). These commands were checked on Linux. On Windows, use a Linux environment such as WSL. The active-learning tools import Unix modules (`fcntl` and `resource`).

```bash
git clone https://github.com/ayxiao227/dft-to-ml.git
cd dft-to-ml
uv sync --locked
uv run --locked python -m src.active_learning.smoke --output data/al_demo
```

This checks the software with **128 synthetic records**. No dataset download, Gaussian installation or cluster is needed. Open the printed `random/reports/<id>/report.md` and `group/reports/<id>/report.md` paths under `data/al_demo/`. In `acceptance.json`, check `resume` for identical selections and numerically equivalent predictions. Use a fresh output directory each time.

Run the offline tests with `uv run --locked --offline python -m unittest discover -s tests -v`.

<a id="what-it-does"></a>

## Further reading

- [Redraw the plots from tables](docs/comparisons.md#replot) or [run the predictor studies](docs/comparisons.md#quick-start).
- [Run the optimized-structure baseline](docs/workflows.md#separate-qm9-benchmark) or [choose another dataset](docs/workflows.md#choose-qm9-tmqm-or-gdb-13).
- [Generate Gaussian inputs](docs/workflows.md#generate-inputs), review [manual SLURM submission](docs/workflows.md#hpc-compatibility) or [set up active learning](docs/active_learning.md).
- Browse [source](src/), [example configurations](examples/active_learning/) and [tests](tests/).
- [Historical plots](results/historical/README.md), [audit](docs/archive/AUDIT.md) and [release checks](docs/archive/active_learning_acceptance.md) document earlier work.
