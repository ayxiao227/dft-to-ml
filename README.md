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

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). In a checkout containing
the M01 reproduction, install the locked environment from the repository root.

```bash
uv sync --locked
```

Choose any of the three routes from the repository root.

| Route | Command |
|---|---|
| Replot the published benchmark tables | `uv run --locked python results/qm9_active_learning/plot.py` |
| Check the software offline with synthetic labels | `uv run --locked python -m src.active_learning.smoke --output data/al_demo` |
| Train and report the real QM9 example | `uv run --locked python -m src.active_learning.qm9_demo --output data/qm9_demo` |

The synthetic check exercises strategy comparisons, pause and resume, and report
generation. Use a new output directory to repeat it. The real example downloads
two original Figshare files, verifies the pinned SHA-256 digests, then curates
the full archive. To use verified files already on disk, add
`--raw-dir /path/to/raw` with `dsgdb9nsd.xyz.tar.bz2` and
`uncharacterized.txt` in that directory. Run the same real command with the same
paths to resume after interruption. Plan for one CPU thread, several GiB of RAM
and a few GiB of free disk including the Python environment and about 87 MB of
raw inputs. Neither example requires a Gaussian installation, GPU or cluster.

The real example uses the independently versioned `qm9-official-m01-v1`
cohort. It reserves the union of three future chemical-group splits before
sampling 2,000 molecules by ID. The random and uncertainty arms share 100
initial training labels and acquire two batches of 25 each. The report shows MAE
on separate validation groups at 100, 125 and 150 labels. Validation labels are
additional to the training budget. The local final groups remain unused and
finalization is disabled.

Open the printed report and `trace.md` paths to follow an uncertainty selection
from its input SMILES and five forest predictions through its rank, revealed
QM9 gap and the change in committee validation MAE after refitting. The
`cohort/` directory records source hashes, curation rules, accepted IDs,
exclusions, reservations and sampled IDs. The `experiment/` directory keeps the
resolved configuration, partitions and saved checkpoints. `ordered_selections.json`
lists the selected molecules in batch order. `resources.json` gives measured wall time, peak process memory and
output disk usage. The one-split example measures workflow reproducibility.
It cannot establish a selection advantage, calibrated uncertainty, external
generalization or DFT savings. The protocol and verification gates are in
[the M01 specification](docs/specs/M01.md).

Run the offline regression tests after dependency setup.

```bash
uv run --locked --offline python -m unittest discover -s tests -v
```

## QM9 diversity pilot

After the M01 command completes, use a checkout containing M02 to compare
MaxMin with a uniform draw from the same high-disagreement shortlist.

```bash
uv run --locked python -m src.active_learning.diversity_pilot \
  --demo-dir data/qm9_demo --raw-dir data/qm9_demo/raw --output data/m02
```

Use the original raw directory you passed to M01 if you supplied one. Plan for
one CPU thread and several GiB of memory and disk including the environment.
The pilot verifies the M01 manifests and original source hashes, then samples
6,000 input graphs outside the reserved groups, the M01 sample, and the M01
local holdout groups. Four arms share 200 starting labels and acquire one
batch of 100 each. All four decisions are saved before any pool labels are
revealed. Repeat the same command with the same output path to resume.

The printed `report.md` path links the frozen decisions and score ranks,
paired validation MAE, similarity and chemical composition tables, and two
annotated MaxMin predictions. The report compares selection rules on one
validation split. Full-pool random remains the default. See
[the M02 specification](docs/specs/M02.md) for the four arms and their contrasts.

## QM9 predictor comparison

After M01 and M02, use a checkout containing M03 and a local xTB 6.7.1
installation. Start with the timing trial.

```bash
uv run --locked python -m src.active_learning.predictor_comparison \
  --demo-dir data/qm9_demo --pilot-dir data/m02 --raw-dir data/qm9_demo/raw \
  --xtb /path/to/xtb/bin/xtb --output data/m03 --trial-only
```

The trial uses the first 20 training IDs and records original per-input
costs, successful gaps and failures. Review `trial.json` and its example
success. The trial rows identify the archived output in the `singlepoints/`
subdirectory of the cache. Run the same command without `--trial-only` to
verify and reuse those attempts, process the remaining IDs and render the
comparison. The cache defaults to the sibling `data/m03-cache`. Supply
`--parameter-dir` if your xTB parameter files live outside the distribution's
`share/xtb` directory. Plan for one CPU thread and several GiB of memory and
disk including the environment.

The comparison holds training IDs fixed at 200, 600 and 1,200 labels. It reports
the baseline RF, two descriptor additions, raw xTB, a constant correction and
a learned residual correction. The full cohort counts baseline fallbacks
where inputs fail. The matched analysis refits learned models on the same
successful IDs. Open the printed `report.md` path for paired validation
errors, coverage, compute, failures and example structures. The
[M03 specification](docs/specs/M03.md) defines the frozen memberships and costs.

## SelectedML predictor comparison

M03b reuses the verified M01 data and the M02 input partitions. It needs
neither a completed M03 run nor an xTB installation. From the repository root,
run this offline after installing the locked environment.

```bash
uv run --locked --offline python -m src.active_learning.selectedml \
  --demo-dir data/qm9_demo --pilot-dir data/m02 \
  --raw-dir data/qm9_demo/raw --output data/m03b
```

Use the original raw directory if it differs. Choose an output path that
does not exist. If interrupted, keep the partial directory for inspection
and rerun with a fresh path. A complete run writes `manifest.json` last.
Plan for one thread and a few GiB of memory.

Open `data/m03b/report.md` to compare global and class-specific random
forests and Tanimoto kernel ridge regressors. Each method gets the same
200, 600 or 1,200 random training labels per start. Start 0 matches M03.
The two additional starts reuse its 863 validation molecules. These runs
measure sensitivity to training membership on one development split.
See the [M03b protocol](docs/specs/M03b.md) for the pinned SelectedML
rules, fallback, exclusions, hash evidence and interpretation.

## M04 acquisition study plan

The [M04 protocol](docs/specs/M04.md) asks whether choosing diverse
molecules from an uncertainty shortlist beats random sampling at the same
label budget. This command **only prepares the study**. It uses M01
cohort and partition files and the M02 input partition. No QM9 archive,
model fitting, acquisition, validation scores or final labels are needed.

```bash
uv run --locked --offline python -m src.active_learning.acquisition_study \
  --demo-dir data/qm9_demo --pilot-dir data/m02 --output data/m04-plan
```

Open `data/m04-plan/report.md` for counts and overlaps. All three reserved
final panels stay out of development. The remaining 34,507 eligible
molecules exclude earlier samples, though some share a topology with pilot
molecules. Each split has three starts of 200 molecules. The four arms
share each start and its pool. The pool is the sorted training universe
minus the initial IDs in `memberships.json`.

The scientific digest covers the resolved `protocol.json` and memberships.
`manifest.json` records that digest, file hashes and environment separately.
A missing manifest indicates an incomplete plan. Always use a new output
directory, including after interruption. Earlier benchmark scores below
belong to a separate experiment.

### Measure the first M04 acquisition round

After preflight, use the original verified QM9 raw directory to run the
[resource pilot](docs/specs/M04-execution.md). This is a separate,
offline command. It runs only split 1001 and start 42 on one CPU thread.

```bash
uv run --locked --offline python -m src.active_learning.study_pilot \
  --plan-dir data/m04-plan --demo-dir data/qm9_demo \
  --raw-dir data/qm9_demo/raw --output data/m04-run
```

The pilot trains one committee on the same 200 starting labels for all
four arms. It freezes their four 100-molecule batches before reading the
new labels. Each arm then trains on its own 300 labels. No validation or
final labels enter this run. Plan for several GiB of RAM and free disk,
including the environment. The feature arrays alone take about 262 MiB.

Repeat the same command with the same paths and environment to verify a
completed run or resume after interruption. Keep the local phase files
together. Incomplete stages can run again. Missing prerequisites,
changed numerical settings and corrupt artifacts stop the pilot.
The common model and its pool scores commit together. Recovery checks
model file hashes without loading saved pickles.

Read `data/m04-run/1001/42/complete/report.md` for query overlap,
timings and rough storage and compute projections. The completion
manifest is in the same directory. Review resource use and recovery
before scaling. No further rounds or accuracy evaluations run here.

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

- For experiment setup, strategy definitions and resume behavior, see
  [the active-learning guide](docs/active_learning.md).
- For legacy QM9 analysis on optimized structures, see
  [the separate QM9 benchmark workflow](docs/workflows.md#separate-qm9-benchmark).
- For optional Gaussian 16 and cluster setup, see
  [the Gaussian workflow](docs/workflows.md#generate-inputs).
- For background assumptions and limitations, see [the audit](AUDIT.md).

[`src/acquisition.py`](src/acquisition.py) downloads PubChem data.
[`src/active_learning/acquisition.py`](src/active_learning/acquisition.py) selects
molecules for the next labeling batch. See [the configuration templates](examples/active_learning/)
and [regression tests](tests/) for workflow entry points and examples.

