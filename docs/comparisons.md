# Reproduce the QM9 comparisons

[Project](../README.md) · [Results](../results/README.md)

| Goal | Route | What to open |
|---|---|---|
| Reproduce chemical grouping (Figure 1) | [M01](#quick-start) → [M02](#qm9-diversity-pilot) → [M03b](#selectedml-predictor-comparison), no xTB | `data/m03b/report.md` and completion marker `manifest.json` |
| Check selection (Figure 2) | [Historical tables](../results/qm9_active_learning/README.md#summary-files-and-reproduction-limits), exact retraining needs private records | `paired_repeats.csv` |
| Reproduce the correction (Figure 3) | [M01](#quick-start) → [M02](#qm9-diversity-pilot) → [M03](#qm9-predictor-comparison) with xTB 6.7.1 | `trial.json` then `report.md` |
| Check installation | [Synthetic demo](../README.md#quick-start) | Both `report.md` files and `acceptance.json` |
| Redraw images | [Replot](#replot) | Three SVGs or two PNGs |
| Run the optimized-structure baseline | [Separate importer](workflows.md#separate-qm9-benchmark) | `features.csv` |

## Quick start

Start both predictor routes here. Use Linux (WSL on Windows), Python 3.12 and
[uv](https://docs.astral.sh/uv/) at the root of a Git clone. SelectedML records
`HEAD` and working tree status, so a source ZIP is insufficient.
Leave [qm9_demo.json](../examples/active_learning/qm9_demo.json) byte-for-byte
unchanged. The M01 driver uses it and M03b checks its exact hash, even for formatting.

```bash
uv sync --locked
uv run --locked python -m src.active_learning.qm9_demo --output data/qm9_demo
```

The real example (M01) downloads
two original Figshare files, verifies the pinned SHA-256 digests, then curates
the full archive. To use verified files already on disk, add
`--raw-dir /path/to/raw` with `dsgdb9nsd.xyz.tar.bz2` and
`uncharacterized.txt` in that directory. Run the same real command with the same
paths to resume after interruption. Plan for one CPU thread, several GiB of RAM
and a few GiB of free disk including the Python environment and about 87 MB of
raw inputs. M01 requires a Gaussian installation, GPU or cluster.

The real example uses the independently versioned `qm9-official-m01-v1`
cohort. It reserves the union of three future chemical-group splits before
sampling 2,000 molecules by ID. The random and uncertainty arms share 100
initial training labels and acquire two batches of 25 each. The report shows mean absolute error (MAE)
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
[the M01 specification](specs/M01.md).

Run the offline regression tests after dependency setup.

```bash
uv run --locked --offline python -m unittest discover -s tests -v
```

## QM9 diversity pilot

After the real QM9 example completes, run the diversity pilot (M02) to compare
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
[the M02 specification](specs/M02.md) for the four arms and their contrasts.

Continue to [M03b](#selectedml-predictor-comparison) for chemical grouping
or [M03](#qm9-predictor-comparison) for the xTB comparison.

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
See the [M03b protocol](specs/M03b.md) for the pinned SelectedML
rules, fallback, exclusions, hash evidence and interpretation.


## QM9 predictor comparison

After the real QM9 example and diversity pilot, install xTB 6.7.1 locally.
If M01 used a custom raw directory, reuse it for `--raw-dir` in both M03 commands.
Replace the executable path below and start with the timing trial (M03).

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
the baseline random forest, two descriptor additions, raw xTB, a constant correction and
a learned residual correction. The full cohort counts baseline fallbacks
where inputs fail. The matched analysis refits learned models on the same
successful IDs. Open the printed `report.md` path for paired validation
errors, coverage, compute, failures and example structures. The
[M03 specification](specs/M03.md) defines the frozen memberships and costs.

## Replot

After locked setup, use a disposable checkout. These commands overwrite images
from the published tables without training. The first writes `overview.svg`
in each study directory. The second writes two PNGs in `results/qm9_active_learning/`.

```bash
uv run --locked python results/plot_overview.py
uv run --locked python results/qm9_active_learning/plot.py
```
