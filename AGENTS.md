# Working in dft-to-ml

This project predicts DFT HOMO–LUMO orbital gaps in eV. The QM9 experiments
use existing labels. The Gaussian 16 workflow prepares new calculations.

## Documentation and scope

- Write the README for scientifically literate nonspecialists.
  Keep implementation details in the linked documentation.
- Define technical terminology on first use.
- Preserve attribution, contribution disclosures and experimental
  limitations.
- Verify numerical claims against the relevant experimental evidence.
- Keep changes focused on the requested task. Report unrelated
  defects separately.
- Keep private planning documents, editing briefs and agent
  handoff notes outside the repository.
- Never merge a pull request without explicit user approval.

## Local checks

Work from the root of a Git checkout with a valid `HEAD`. SelectedML records
the commit ID even in tests. Use Python 3.12 and run `uv sync --locked`.

- **Code changes** — Add a small regression test in `tests/` for changed behavior.
  Run `uv run --locked --offline python -m unittest discover -s tests -v`.
- **Active-learning execution, recovery or reporting** — Run the synthetic smoke test
  `uv run --locked --offline python -m src.active_learning.smoke --output data/al_smoke`.
  Use a fresh output path. Check the `resume` field in `acceptance.json` for
  identical selections and equivalent predictions after a restart.
- **Prose only** — Check changed links, commands and claims against their sources.
  Skip model training and figure regeneration.

## Choose the right workflow

- [Active learning](docs/active_learning.md) uses `src/active_learning/acquisition.py`
  to choose molecules. `src/acquisition.py` handles PubChem requests.
- [QM9 comparisons](docs/comparisons.md) use the QM9 demo (M01) and diversity
  pilot (M02). [SelectedML](docs/specs/M03b.md) runs independently of the
  [xTB comparison](docs/specs/M03.md) and needs no xTB installation.
  If SelectedML stops early, retain the partial run and retry in a new directory.
- In the [Gaussian workflow](docs/workflows.md), `main.py` generates inputs and
  `src/dft_parser.py` parses logs. Keep SLURM submission manual. Use placeholders
  for cluster usernames, allocation IDs and private paths.

Use synthetic fixtures for routine checks. Keep datasets, calculation logs,
checkpoints and run directories out of Git. Preserve manifests and the SQLite
ledger. Start a fresh run when inputs or settings change.

## Code Review Rules

- **Feature leakage** — Build active-learning graph features from `input_smiles`.
  The Gaussian descriptor pipeline uses accepted `optimized_smiles`. Keep
  that distinction when sharing code. Fit preprocessing on training rows only.
- **Evaluation** — Freeze selections before revealing pool labels. Keep
  validation and final-test molecules out of acquisition. Reserve final-test
  labels for evaluating frozen models. Preserve paired seeds, splits and
  label budgets when comparing methods.
- **Label provenance** — Keep QM9, tmQM and custom Gaussian labels separate.
  Convert gaps in hartrees to eV exactly once. Accept organic Gaussian labels
  only after checking the input hash, protocol, molecular identity, optimization
  and frequencies. Normal termination alone cannot establish a valid label.

## Results and figures

Compare methods within each experiment in the [results tables](results/README.md).
The xTB and SelectedML studies report validation
errors. SelectedML's three training starts share one validation set.
The active-learning benchmark reports final-test errors on a different
cohort. Its retrospective label counts cannot establish DFT cost savings.

For figure changes, edit the plotting script and rerender from committed CSVs.

- README overview SVGs — `uv run --locked python results/plot_overview.py`
- Detailed active-learning PNGs — `uv run --locked python results/qm9_active_learning/plot.py`

Inspect figures at README width. Define model labels in plain language and
check units, evaluation split and uncertainty against the tables. The overview
script rewrites all three SVGs. Exclude unrelated rendering changes from the patch.
