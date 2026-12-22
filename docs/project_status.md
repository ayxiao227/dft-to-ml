# DFT-to-ML project status

**Active milestone** M04 · First paired acquisition approved, stopped for resource review
**Branch** `milestone/04-acquisition-study`
**M03b parent** `milestone/03b-selectedml` at `d893ae9ec4ba4f66e90f71ee3c85a8e7b2a307c3`
**M03 parent** `milestone/03-predictor-comparison` at `5e70e9fd21ce741997b4c8a77d407bb6b847bce8`
**M02 parent** `milestone/02-diversity-pilot` at `03c2f073b479143166859cabd157af2eeca18455`
**M01 parent** `milestone/01-qm9-reproduction` at `66ef7ddfceba9425cf1ef88aadc5ff0c59adf0fa`
**Base** `main` at `1b4ea68c2ef144e356738f51ecebce005e9d6c1a`
**Reference only** `feat/error-improvements` at `acee53d34ac53edb89e125d247169a51d8fadfa1`

Use the last entry for the next action. Each entry is recorded in the commit
that adds it. Run `git log --oneline -- docs/project_status.md` for checkpoint
IDs and `git status --short` for pending work. Only the project manager commits.
Keep main unchanged. No M04 push, PR, merge, final scoring or publication
without Austin’s approval.

## 01 · Project manager to Architect

- Read the supplied ROADMAP.md, section 1. Both original branch tips match the plan.
  Inspected the baseline and the two lookup optimizations in the reference branch.
- `git fsck --full` and `uv sync --locked` succeeded. The environment required
  per-command TLS exceptions for the public clone and package hosts. Verified
  the pinned commit IDs and used the existing lockfile.
- Figshare files 3195389 and 3195404 matched the metadata MD5 values.
  `sha256sum dsgdb9nsd.xyz.tar.bz2 uncharacterized.txt` gave
  `3a63848ac80691bdb8d41834b575afad345b9300d7a2db0c38adb7f6eaa8360c` and
  `3aa5115d540b356de94791d4a74c3bf1ed91c469ecf52a4f5d7cc0506fe02e24`.
  Use the official exclusions in a separately versioned cohort.
- Baseline `uv run --offline --locked python -m unittest discover -s tests -v`
  started on unmodified source. Review has not started.
- Next action is to inspect the Architect's M01 specification and record
  approval or requested revisions before handing off any implementation.

## 02 · Architect to project manager to Implementer

- M01 remains on the branch above. Prior status commit `fafef5b`.
  Approved [the specification](specs/M01.md) after comparing all seven
  first-milestone items with the repository and inspecting the first XYZ gap.
  The Architect changed documentation only.
- Baseline command from entry 01 passed all 46 tests in 90.848 s.
  The 3,054 unique publisher exclusions and both checksums were independently
  checked. A full source-only membership cross-check is running.
- No reviewer findings yet. The real experiment, recovery checks, legacy
  reporting and independent review are outstanding.
- Next action is for the Implementer to make only the M01 changes and tests
  in this working tree. Keep code uncommitted until independent approval.

## 03 · M01 implementation resumed after interruption

- Resumed from specification commit `886126e` on `milestone/01-qm9-reproduction`.
  Architect finished. The Sol Implementer resumed the partial, uncommitted
  implementation. No independent review yet.
- The separate baseline check used `datasets.load_source`, then
  `GroupShuffleSplit` and the specified ID ordering. It found 119,452 accepted
  records and 14,433 excluded. The union covers 6,470 of 13,404 groups.
  Of 59,980 remaining records the sorted sample IDs have canonical JSON
  SHA-256 `41bf010638d749b8328eead93e3b035e9918130c7f2dcd61166c4c1533860fb6`.
  Equal totals alone cannot establish identical historical membership.
- Created a legacy synthetic experiment with `test_al_state.fixture`, `run`,
  `finalize` and `report` on detached main. It produced 56 report files.
  Keep this fixture for comparison with the streaming reader.
- Started the specification's real command in a clean checkout of the
  candidate files, and a second local-input run with
  `demo("../resumed", "../raw", failpoint="after_reservation")`.
  Logs are in the workspace parent as clean-real.log and interrupted.log.
- Next action is to check both logs and finish the reporting code, tests and
  README. Resume any initialized experiments through the CLI. Compare the
  ordered IDs and all validation metrics before independent approval.

## 04 · Implementer to project manager to Reviewer

- M01 on `milestone/01-qm9-reproduction` at `75e5fc3`. The candidate is
  uncommitted pending independent review. See `git diff main` plus the new
  demo config, demo module, saved prediction reader and QM9 test module.
- Implemented the two lookup ports, official cohort and reservation manifests,
  validation-only example and pre-query trace, resumable final prediction
  shards, streaming report reader, compatibility tests and README routes.
- Initial tests found a stale single-file assertion and a test spy counting a
  deliberately rejected query. Updated checks retain explicit legacy coverage.
  `uv run --locked python -m unittest discover -s tests -p 'test_al_qm9_demo.py' -v`
  passed 3 tests. The same command for `test_al_reporting.py` passed 4.
  `git diff --check` passed. Full suite verification remains with the Reviewer.
- Offline install in the fresh checkout lacked one cached package.
  `uv sync --locked --native-tls` succeeded. The real CLI fetched and
  verified both pinned inputs. The replot command succeeded with unchanged
  CSVs. Matplotlib 3.11.2 and the archived 3.10.8 render different pixels.
  The old-format experiment gave identical 672 predictions and 96 metrics
  through both readers with fitting, prediction and oracle access disabled
  during v2 reporting. Subgroup means agreed to floating-point precision.
- No independent verdict yet. Next action is to review the full candidate,
  run all tests, reconcile the two real runs and inspect the synthetic smoke
  log. Do not commit implementation until the Reviewer approves.

## 05 · Reviewer findings during M01 verification

- M01 candidate remains uncommitted on `milestone/01-qm9-reproduction`
  after handoff `3e5d478`. The Reviewer reproduced two fixture failures.
  A label carrying a reserved ID could be inserted under an initial ID.
  Printed gaps exactly 0.0001 Hartree apart could be incorrectly classified
  as conflicting after conversion. No conflicting duplicates appeared in
  the original source cross-check. The smoke output also needs clearer wording.
- `uv run --locked python -m src.active_learning.smoke --output data/al_demo`
  passed both synthetic splits, 24 checkpoints each, resume parity, and
  synthetic recovery with eight labels from nine attempts. No Gaussian ran.
- Next action is to collect the independent tests and review verdict, then
  return the implementation findings to Sol for correction. Real-data
  evaluation and the independent suite are still in progress.

## 06 · Reviewer to Implementer for M01 corrections

- **CHANGES REQUIRED** on the same branch at `9c1c4f0`. The independent
  suite started before the new adversarial cases. The targeted QM9 tests
  reproduced the defects in entry 05 and a second inclusive cutoff at
  0.0002 Hartree in `parse_xyz`. Neither cutoff excluded records in the
  pinned baseline. The reviewer added boundary and mislabeled-input tests
  to `tests/test_al_qm9_demo.py`.
- Next action is to reject invalid IDs, protocols, provenance and units before
  building assets, handle both floating-point boundaries, clarify synthetic
  output and rerun the targeted tests. Send the patch back for full review.

## 07 · Implementer to Reviewer for M01 retest

- M01 on `milestone/01-qm9-reproduction` at `21e0b94`. Both pre-correction
  suite invocations passed 52 tests. The separate adversarial invocation
  failed under the original implementation as described in entry 06.
- Updated the curated label and record checks, clarified the synthetic
  message and applied absolute roundoff guards of 1e-12 in the respective
  units at the two inclusive limits. Preserved the independent test cases.
- `uv run --locked --offline python -m unittest discover -s tests -p 'test_al_qm9_demo.py' -v`
  passed 4 tests. Patterns `test_qm9.py` and `test_al_chemistry.py` passed
  2 and 4 tests respectively. `git diff --check` passed.
- Next action is to run the full suite on the corrections, verify the real
  results against the source and the interrupted run, then obtain the
  Reviewer's new verdict. No implementation commit yet.

## 08 · M01 independent retest and real cohort checkpoint

- On `milestone/01-qm9-reproduction` after `73e5f8f`, the Reviewer ran
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked python -m unittest discover -s tests -v`.
  All 53 tests passed in 458.997 seconds including the new regression cases.
  Independent checks found complete parity with main in 432 selection
  cases and identical first batches when all hidden targets were shifted
  by 100 eV on synthetic data. Streaming 50,000 legacy JSON rows took
  336,841 bytes of peak Python allocations in the parser alone.
- The local-input run produced all 2,000 expected IDs, 100 initial labels,
  1,125 pool, 335 validation and 440 unused local final rows. Exclusions
  matched the independent count by reason. No threshold-related exclusions.
- The real commands started before the guard fixes. Keep their work and
  confirm the label associations directly against the archive. The clean
  export began with the older report writer. Verify the updated reader
  against those saved checkpoints as well. No approval yet.
- Next action is to resume the intentional reservation interruption and run
  `check_targets.py` and `check_runs.py` from the workspace parent with
  the locked interpreter. These are local audit scripts, outside the project.
  Pass the outputs to the Reviewer for a final decision.

## 09 · Project manager to Reviewer for the M01 decision

- Resumed from `92e7289` on `milestone/01-qm9-reproduction`. The approved
  specification is at `886126e`. No code changes since the 53-test pass.
  The earlier identity and numerical boundary findings are addressed.
- The clean command in the specification finished in 1,888 s, using
  471,089,152 bytes peak RSS and 152,081,538 output bytes including inputs.
  The clean run used the original candidate report writer. The deliberate
  crash after reservation was confirmed. Recovery via
  `uv run --locked python -m src.active_learning.qm9_demo --output ../resumed --raw-dir ../raw`
  completed. Running the corrected command with
  `--output ../clean/data/qm9_demo` reopened those clean checkpoints and
  generated the v2 report and ordered export. No fresh training rerun.
- From the workspace parent, `dft-to-ml/.venv/bin/python check_targets.py`
  verified all 1,560 non-final gaps and IDs per run against pinned XYZ data.
  The same interpreter ran `check_committed.py` for all 300 committed labels
  per run and `check_runs.py` for group isolation, sample membership, artifact
  digests, independent committee ranking and validation MAE reconstruction.
  These one-off checks and logs live outside Git. The first selection was
  qm9_118409 with pre-query sample SD 1.411826 eV and gap 8.302194 eV.
- Both arms reached 100, 125 and 150 labels. All 24 MAEs matched exactly,
  with no final scores. `cmp` confirmed byte-identical ordered selections.
  All 8,040 validation rows matched except the checkpoint hash. The trace
  also differed only by this hash. Serialized models include run-specific
  timing and resolved configuration metadata. Both sets of hashes verified.
- Next action is for the Reviewer to assess this evidence and issue a
  verdict. Commit the candidate only on approval. No M02 work authorized.

## 10 · M01 final review and approval

- **APPROVED** by the independent Reviewer on `milestone/01-qm9-reproduction`
  after evidence checkpoint `7a7a7d5`. The approved specification is in
  `886126e`. The reviewed implementation and tests are in
  `c19d4d9b7458fa045fadd75f8f5633c3991d71d5`.
- The Reviewer independently checked coverage of all 133,885 records, the
  unreserved sample order, manifest digests, selection order, rank-one trace,
  committed target, locked environments and all 8,040 validation rows.
  No unresolved findings. The corrected full suite in entry 08 passed 53/53.
  The commands and measurements for both real runs are in entry 09.
  `git diff --cached --check` passed for the approved implementation.
- The two resolved source paths and measured fit times differ between
  runs. The scientific outputs agree. The full download-to-training run
  preceded the guard fixes and v2 replay. A fresh run from the final commit
  on a different machine and full-scale reporting remain unverified.
  This single grouped split cannot show a strategy advantage or DFT savings.
  No final evaluation, new Gaussian jobs or changes to historical results.
- M01 is complete. Next action is to wait for Austin's explicit direction.
  No push, merge, pull request, publication or next milestone has been started.

## 11 · M02 project manager to Architect

- Austin authorized M02 following the separate M01 push. On
  `milestone/02-diversity-pilot`, based on approved M01 at `66ef7dd`,
  `git ls-remote origin 'refs/heads/*'` verified that GitHub has the same
  M01 tip and main remains at `1b4ea68`. Clean working tree at handoff.
- Read roadmap section 2. Compare A through D on one common development
  split with a shared 200-label start and 100 new labels per strategy.
  The M01 suite passed 53 tests. No M02 tests or review yet.
- Next action is for the Architect to specify the pilot, controls, diagnostics,
  test plan and acceptance criteria in docs/specs/M02.md. Review before
  implementation. Keep M01 fixed, with no push or final scoring.

## 12 · M02 Architect to project manager to Implementer

- On `milestone/02-diversity-pilot` after `59ed30e`, approved
  [M02](specs/M02.md) after checking all roadmap section 2 requirements.
  Architect wrote the specification only. Use a predeclared 6,000-ID
  development sample, remove M01 sample IDs and local validation/final
  groups in addition to future reservations, and run a single grouped
  pilot. All four batches must be committed before revealing pool labels.
- `sha256sum` matched the two saved M01 cohort manifests, accepted inputs,
  future reservations, pinned raw files and partition contract in the spec.
  No changes to training code, no M02 test results or review findings yet.
- Next action is for the Implementer to implement the approved specification,
  add tests and document the command. Leave candidate changes uncommitted
  until independent approval. PM will verify the pilot using the M01 inputs
  in `../resumed` and `../raw` and arrange the full review.

## 13 · M02 input-only and selector checks

- PM checks on `milestone/02-diversity-pilot`, approved design `41d174f`.
  Implementation in progress, no Reviewer decision. The following temporary
  audit scripts and logs live in the workspace parent, outside the repository.
- `dft-to-ml/.venv/bin/python m02_population.py` independently reconstructed
  the split from public cohort metadata, chemical groups and a permutation
  of the sorted group names. Of 40,507 eligible molecules, the 6,000 sampled
  IDs have sorted canonical digest
  `2dfdce331cc9446bc52784674607a783226f51dc470ea1d2f8b1c0f8435e7ccf`.
  Expected 200 initial, 4,937 pool and 863 validation across 336 validation
  groups. Only 23 validation structures met the conjugated-carbonyl rule
  in an independent SMARTS check. No labels used.
- `PYTHONPATH=dft-to-ml dft-to-ml/.venv/bin/python m02_ties.py` used those
  actual candidate fingerprints with artificial scores of one or seven
  distinct values. Reversed input order and chunk sizes 63 and 6,000
  matched independently constructed A–D selections in all 16 cases.
  The reference computed similarity using RDKit BulkTanimotoSimilarity.
- Next action is to finish the candidate and targeted tests, then run the
  real pilot and arrange independent review. No M02 implementation committed.

## 14 · M02 resume and staged handoff

- On `milestone/02-diversity-pilot` at `fbc5f83`, the Sol Implementer hit
  a usage limit after saving the acquisition and configuration changes and
  the pilot driver. Resumed those files under the same approved specification
  `41d174f`. No approved code or M01 artifacts changed. The Architect is
  checking interpretation of the new split counts. The Reviewer is preparing
  independent adversarial tests. No M02 verdict or full suite yet.
- Confirmed the input and selector checks in entry 13 remain available.
  The Implementer handed off the real decision phase. PM started
  `uv run --offline --locked python` with
  `run_pilot(Path('../resumed'), Path('../raw'), Path('../m02'), failpoint='after_pilot_decision')`
  and BLAS/OpenMP thread counts of one. See `../m02-decision.log`.
- Next action is to check the interruption, validate the committed choices
  against independent RDKit calculations before any new labels, then resume
  from that same directory with the documented CLI after diagnostics land.
  Implementer continues reporting, tests and documentation in parallel.

## 15 · M02 Architect to Implementer on the decision boundary

- At `2bd4767` on `milestone/02-diversity-pilot`, the Architect confirmed
  the design in `41d174f` remains suitable. Weight the 23 conjugated-carbonyl
  observations by 23/863 and treat their tail error descriptively. No
  additional test was run for this consultation. No Reviewer verdict yet.
- Architect asked for an independent check before reveal of batch lengths,
  uniqueness and pool membership, B's ranked prefix and C/D's actual
  shortlist membership. Sent this to the Implementer for a guard and
  regression test. The pilot must pass those checks before proceeding.
- Next action is to verify the frozen decision, then resume after the
  Implementer adds the guards. Preserve the output directory in entry 14.

## 16 · M02 frozen batches and preliminary Reviewer findings

- On `milestone/02-diversity-pilot` after `9b22ed6`, the real interruption
  in entry 14 succeeded after 133.45 seconds, with no evaluation directory.
  `dft-to-ml/.venv/bin/python m02_check_decisions.py` in the workspace parent
  compared the sealed decision with the independent population and RDKit
  reference. All 6,000 roles, 4,937 ranks, 400 ordered picks and 100 MaxMin
  distances matched. There are 384 unique new requests across arms. The
  ordered shortlist digest is `b69a956dd00ea8752874de7b11deb2c77ea01fdc449d64bcdf3e37c5fe3e5cfd`.
- The Implementer added the membership checks in entry 15. Started
  `uv run --offline --locked python -m src.active_learning.diversity_pilot --demo-dir ../resumed --raw-dir ../raw --output ../m02`
  with the same one-thread settings and the verified decision. Check
  `../m02-real.log` for completion before resuming again.
- Four initial Reviewer tests passed. A fifth exposed a plotting loop
  overwriting the requested evaluator with committee. The reporting tests
  also found RF and committee shared a report path. Sent both symptoms
  to the Implementer, who renamed the loop variable. Retest with
  `uv run --offline --locked python -m unittest discover -s tests -p 'test_m02_review.py' -v`
  passed 5/5 in 5.469 s. No final verdict. Next action is to complete the
  targeted checks, verify real evidence and hand off for full review.

## 17 · M02 candidate to independent Reviewer

- Branch `milestone/02-diversity-pilot` after `a65d549`. Sol completed the
  selector, decision and evaluation phases, reporting and diagnostics,
  CLI controls, tests and usage notes. New files are untracked until
  approval. The Reviewer added `tests/test_m02_review.py`.
- The Implementer reported 6 pilot, 4 acquisition/model, 4 M01 integration
  and 5 independent regression passes. The evaluator-specific test in
  `test_al_reporting.py` passed on corrected source. Full reporting retest
  pending. `git diff --check` passed. No remaining confirmed issue.
- Reviewer started `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --offline --locked python -m unittest discover -s tests -v`
  with output in `../m02-review-full.log`. PM started `m02_targets.py`
  with the locked Python interpreter to verify raw gaps for the 200
  starting IDs, 384 committed queries and 863 validation IDs only.
- Next action is to independently check the real pilot metrics and diagnostics
  and give the evidence to the Reviewer for a final decision. Do not commit
  the implementation until approval.

## 18 · M02 Implementer completion

- On `milestone/02-diversity-pilot` at `d3b636c`, Implementer confirmed
  `git diff --check` and all 24 targeted tests passed with the fix.
  `uv run --offline --locked python -m unittest discover -s tests -p 'test_al_reporting.py' -v`
  passed 5/5 including the evaluator path assertion. This resolves both
  preliminary symptoms from entry 16. Other patterns were
  `test_al_diversity_pilot.py`, `test_m02_review.py`,
  `test_al_models_acquisition.py` and `test_al_qm9_demo.py`.
- The candidate remains uncommitted. Real evaluation and the independent
  full suite from entries 16–17 are underway. Next action is to compare
  the outputs against `m02_audit_results.py` in the parent workspace with
  the locked interpreter, then check the Reviewer's formal verdict.

## 19 · M02 real evidence to Reviewer

- At `2b6c0d1` on `milestone/02-diversity-pilot`, the resumed command
  from entry 16 finished in 329.55 seconds with 622,833,664 bytes peak
  RSS and 10,865,650 output bytes excluding raw data, environment and
  resources.json. The decision phase took another 133.45 seconds. These
  are interrupted and resumed timings, not a benchmark of a clean run.
- From the parent workspace `dft-to-ml/.venv/bin/python m02_targets.py`
  independently extracted exactly 1,447 permitted QM9 gaps from XYZ headers.
  The same interpreter ran `m02_audit_results.py`. It verified all five
  training ID and label sets, 4,315 validation predictions, mean and tail
  errors, linked observations, four paired contrasts, chemical classes,
  weighted contributions, disagreement quintiles, nearest neighbors and
  annotated examples. The saved decision digest still matched the file
  verified before reveal. No final scores or final label access.
- At 300 labels the paired differences D − C, C − B and D − A were
  +0.015779, +0.022672 and +0.040151 eV respectively. D reduced both
  within-batch and prior similarity compared with C. One draw cannot
  establish general superiority or explain the cause of the error change.
- Reviewer confirmed the full suite in entry 17 passed 65/65 in 268.928 s.
  No new blocking findings. Next action is to receive the final verdict
  after review of the real evidence and commit only if approved.

## 20 · M02 independent approval and stopping point

- **APPROVED** by the Astra Reviewer after evidence checkpoint `62d0ed4`
  on `milestone/02-diversity-pilot`. Parent M01 remains at `66ef7dd`.
  Specification `41d174f`. Approved implementation and tests in
  `4eafc5fe2f88cec083f3fc2fc75a6d4bfec6970d`.
- The Reviewer verified links, all 100 worst-error rankings, fixed model
  seeds, input and holdout membership, and recomputed all four differences
  from CSV. Weighted sums agreed to within 1e-12 eV. The reporting loop
  regression is resolved. No outstanding findings. Full suite 65/65
  passed as recorded in entry 19. `git diff --cached --check` passed.
- Random from the full pool remains the baseline. All observations are
  from one split and one batch with a 2,000-of-4,937 shortlist. Only 23
  validation rows had conjugated carbonyls. Independent replication on
  another machine, broader study conclusions and DFT savings are unverified.
  No new Gaussian jobs, final scoring, remote push, PR or merge.
- M02 is complete. Next action is to wait for Austin's explicit direction.
  Do not begin M03 or publish results without authorization.

## 21 · M03 project manager to Architect

- Austin authorized M03 after the verified M02 push. Started
  `milestone/03-predictor-comparison` from clean `03c2f07`. M02 passed
  65 tests. Using section 3 of the revised ROADMAP-M03.md, with a fixed
  random training order, descriptor checks and GFN2-xTB correction.
- `git status -sb` and `git log -3 --oneline` verified the starting point.
  The locked Python environment lacks xTB and PyTorch. No M03 tests or
  review yet. Next action is to establish an available xTB backend and
  approve the Architect's M03 specification before implementation.

## 22 · M03 Architect to PM to Implementer

- On `milestone/03-predictor-comparison` after `c7f43ef`, the Architect
  completed [M03](specs/M03.md) before a usage interruption and confirmed
  its completeness on resume. PM approved the six-method specification
  against the revised roadmap. Prioritize the full and matched comparisons.
  Leave the optional PyTorch model out of this run to keep dependencies fixed.
- From the workspace parent, `dft-to-ml/.venv/bin/python m03_ids.py`
  checked M02 membership against the independent input-only audit and
  matched all five ordered digests. `sha256sum` verified the Linux xTB
  6.7.1 archive against the publisher checksum and the executable against
  the specification. A water smoke test with `xtb water.xyz --sp --gfn 2 --chrg 0 --uhf 0 --json`
  converged and reported 14.64541042 eV, matching the printed summary.
  This was a software check, not the timing trial.
- No M03 verdict or training results yet. Next action is for the Implementer
  to write code and tests, with PM running the trial and verifying it before
  scaling. Use ../resumed, ../m02, ../raw and ../xtb-dist/bin/xtb as inputs.

## 23 · M03 preliminary review and independent input audit

- Branch `milestone/03-predictor-comparison` at `ea41ae0`. Reviewer found
  no design blocker. The xTB smoke log repeats the frontier table and
  rounds its eV eigenvalues. The Implementer was asked to allow printed
  precision, reject conflicting values, and flag small subgroup sizes.
- From the parent workspace
  `PYTHONPATH=dft-to-ml OPENBLAS_NUM_THREADS=1 dft-to-ml/.venv/bin/python m03_check_inputs.py`
  rebuilt the 2,063 graph rows independently. Removing non-conjugated
  bonds and counting non-singleton fragments agreed with v2 conjugation
  presence. Charges were finite. Fluorinated counts were 13/1,200 and
  4/863. All four fluorinated validation molecules were among the 250
  conjugated rows. Do not attribute individual feature effects to fluorine.
- PM started `dft-to-ml/.venv/bin/python m03_targets.py` in the parent
  for a separate audit of the permitted IDs only. No M03 approval yet.
  Next action is to verify target coverage and run the candidate trial
  after the Implementer hands it off.

## 24 · M03 Reviewer to Implementer before the timing trial

- At `209ddf7` on `milestone/03-predictor-comparison`, PM's independent
  `m03_targets.py` verified the 2,063 eligible gaps, reusing 1,143 prior
  checks and reading 920 additional permitted archive members. The
  independent `m03_ref_fit.py` reference fits on the frozen rows completed
  for the three direct forests at all three budgets. Pending comparison
  with implementation output. Logs live in the workspace parent.
- Reviewer tested the first xTB parser against the water fixture and
  altered outputs. Valid 14.64541042 eV parsed, but false termination,
  conflicting convergence, unsupported trailing units, a blank version
  and a conversion overflow exposed errors. PM sent the findings to the
  Implementer. No formal verdict yet.
- Next action is to check the regressions and run the initial 20-ID trial
  only, auditing saved geometry and orbitals before scaling.

## 25 · M03 corrected engine and timing handoff

- After `9832091` on `milestone/03-predictor-comparison`, the initial
  independent parser suite had six failing subcases and one error. The
  Implementer corrected the parser. Both PM and Reviewer confirmed 4/4
  passed with `uv run --offline --locked python -m unittest discover -s tests -p 'test_m03_review.py' -v`.
  Reviewer rechecked the actual water output. No unresolved trial finding.
- PM ran the direct reference models first, then
  `uv run --locked --offline python -m src.active_learning.predictor_comparison --demo-dir ../resumed --pilot-dir ../m02 --raw-dir ../raw --xtb ../xtb-dist/bin/xtb --output ../m03 --trial-only`
  with OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS set to 1.
  Zero cache hits. Of 20 attempts, 19 converged and qm9_38194 failed to
  embed. No redraw. Mean attempted stage cost 0.14865 s, projected 306.66 s
  over 2,063. From parent, `dft-to-ml/.venv/bin/python m03_validate_cache.py m03-cache trial`
  checked hashes, atoms, geometry seeds, three geometry reproductions,
  electron counts and all successful frontier gaps. Manually verified
  qm9_119341 at 7.11155922 eV. Scaling approved independently of accuracy.
- Started `PYTHONPATH=dft-to-ml dft-to-ml/.venv/bin/python -u m03_scale.py`
  with the same threads in the parent to call the candidate's verified
  membership, trial and measurement functions on the remaining 2,043 IDs.
  Next action is to inspect m03-scale.log and audit the cache, then run the
  complete CLI above without --trial-only after the implementation handoff.
  Preserve evidence and cached failures. No formal approval yet.

## 26 · M03 adversarial training-input handoff

- Branch `milestone/03-predictor-comparison` after `12d1ce8`. PM observed
  that keyed point records lacked an independent embedded identity check.
  The Reviewer reproduced a synthetic validation record substituted under
  a training ID changing the offset from 2.5 to 1.5 eV. A contract error
  was also treated as an ordinary missing value. Sent both cases to the
  Implementer to enforce ID, SMILES and failure checks before any fit.
  No corresponding data error has been observed in real inputs.
- The real scaling command in entry 25 continues. First 900 post-trial
  attempts had 890 successes and 10 embedding failures. No redrawing.
  Next action is to retest the guards and verify the full cache with
  `dft-to-ml/.venv/bin/python m03_validate_cache.py m03-cache full`
  followed by `dft-to-ml/.venv/bin/python m03_ref_matched.py` from the
  parent directory. These independent audit checks are queued. No verdict.

## 27 · M03 training boundary retest and CLI handoff

- After `979acba` on `milestone/03-predictor-comparison`, the Implementer
  added strict ID, canonical input SMILES and outcome guards. The independent
  mixed-failure test first errored on a noncanonical fixture spelling.
  The Reviewer fixed that fixture using canonical SMILES and confirmed
  6/6 tests passed via the discovery command from entry 25, including
  invalid label sources, mixed failures, no-pair and matched refit cases.
- The Implementer handed off the normal comparison CLI. The trial driver,
  feature and xTB sources still match the hashes saved at trial. Timing
  and accuracy checks will use the independently cached points. The full
  test suite and formal decision remain outstanding.
- Next action is to check the final cache audit and execute the entry 25
  command without --trial-only. Verify metrics with the independent
  `m03_audit_results.py` and inspect saved reports and plots.

## 28 · M03 real comparison and independent audit

- On `milestone/03-predictor-comparison` at `ecb66c9`, the Implementer's
  `uv run --offline --locked python -m unittest discover -s tests -p 'test_al_predictor_comparison.py' -v`
  passed 7 tests. The Reviewer passed 8 targeted tests including cost
  allocation and validation perturbation. The full suite is running via
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked --offline python -m unittest discover -s tests -v`.
- The entry 25 real command without --trial-only completed. The cache audit
  verified 2,025 gaps and 38 embedding failures, including 22 in validation.
  From the parent directory, `OPENBLAS_NUM_THREADS=1 dft-to-ml/.venv/bin/python -u m03_audit_results.py`
  verified every prediction against independent calculations (30,672,
  maximum absolute difference 0 eV), all 36 metrics rows, matched and full
  counts, subgroups, examples and xTB costs. `sha256sum -c ../m03-run-sources.txt`
  passed all seven production source checks. No RF correction beat both
  controls at any budget. Only development validation was evaluated.
- Next action is to verify the completed CLI replay and plots, confirm
  supplementary tests and obtain the independent full-suite verdict.
  Implementation files remain uncommitted until approval.

## 29 · M03 final Implementer handoff and replay

- On `milestone/03-predictor-comparison` after `57ee432`, the Implementer
  extended only the tests. With the entry 28 thread limits,
  `uv run --locked --offline python -m unittest discover -s tests -p 'test_al_predictor_comparison.py' -v`
  passed 10/10. Checks include interrupted and completed reuse, refusal
  of corrupt outputs or missing cache entries, changed coordinates,
  missing baseline rows, malformed units and unsuccessful trials.
  `git diff --check` passed.
- The entry 28 suite passed its initial 80/80. The Reviewer independently
  confirmed 36 paired metrics including P90, 180 subgroup rows, costs,
  examples, failures and plots. The PM repeated the full entry 25 CLI
  without --trial-only. It returned reused=true and
  `sha256sum -c ../m03-pre-replay.sha` confirmed an unchanged manifest.
  Both plots agree with the tables. For future reruns compare recorded
  code hashes manually or use a new output path after source changes.
  Completed reuse records historical source hashes without enforcing
  current source equality. The current hashes were verified in entry 28.
- Next action is to obtain the Reviewer's expanded suite results and
  final verdict. Only commit the reviewed implementation on approval.

## 30 · M03 approved and stopped

- Reviewer verdict **APPROVED** on `milestone/03-predictor-comparison`.
  Base `03c2f073b479143166859cabd157af2eeca18455`, specification
  `ea41ae0770c71068bd031f775d59976d6827ffed`, preapproval checkpoint
  `09373f6`, approved code and tests
  `34c063229eb6be091e98d3ada0e396db6f6b0a66`.
  The commit containing this entry is the final status checkpoint.
- The Reviewer's entry 28 full-suite command passed 82/82 in 128.222 s.
  Final supplementary discovery from entry 29 passed 10/10 in 6.803 s,
  including one later baseline guard test. Together these cover 83
  distinct tests. Source hashes and `git diff --cached --check` passed.
  Parser and identity findings are resolved. No outstanding change requests.
  Real-run manifest SHA-256 after replay is
  `c3b06b59ce44997ab0027bf40a766376721b3cb93f173ffa835dbfbec71f895a`.
- At 1,200 labels the full validation MAEs in eV were 0.380981 for RF,
  0.383229 with conjugation, 0.377352 with all additions, 2.361592 for raw
  xTB, 0.964699 with the mean shift and 0.812123 for the learned correction.
  The latter beat the mean shift but lost to direct RF at all budgets
  in both analyses. Keep the simple baseline. The negative corrected
  predictions for qm9_3572 at 600 and 1,200 labels remain in the errors.
- This is one previously examined validation split, with a single seeded
  unoptimized conformer per successful embedding. No final-test labels,
  new DFT calculations, external replication or optional GNN. Large raw
  outputs remain local. See entry 29 for the source-version caveat.
- Next action is to wait for Austin's explicit direction. No push, merge,
  PR, publication or M04 work authorized. Do not repeat M03 on resume.

## 31 · M03b setup and Architect handoff

- Austin authorized SelectedML on `milestone/03b-selectedml`. Verified
  `git ls-remote origin 'refs/heads/milestone/03*'` and `git rev-parse HEAD`
  agreed on `5e70e9fd21ce741997b4c8a77d407bb6b847bce8`. Created the local
  branch at that M03 commit. Inspected M01–M03 specs, reports, tests,
  partitions and comparison implementation. No earlier runs repeated.
- Recovered the Architect task after interruption. Fetched b3rn4rdm/SelectedML
  via `git fetch --depth=1` in a separate checkout. `git rev-parse HEAD`
  verified `88455549f53809e733ec5ea98851c000cada3c1a`. The Reviewer is
  preparing an independent input-only check. No M03b tests or verdict yet.
- Next action is to review the Architect's specification before handing
  code to the Implementer. Hold all commits until independent approval.

## 32 · M03b input-only checks

- Same local branch `milestone/03b-selectedml` at `5e70e9f`. From the
  workspace parent, the Reviewer ran `dft-to-ml/.venv/bin/python m03b_reviewer_classes.py`
  on the pinned authors' functions. Across 6,000 M02 graphs the ID to
  integer class map hashed to
  `9bb22ebb07c3a456a9ac72eff03f3827e0e8404bda25eee86670dd23b6295d10`.
  Class counts were 2,396 / 2,070 / 1,534 and validation 276 / 294 / 293.
- PM ran `dft-to-ml/.venv/bin/python m03b_pm_inputs.py`. Three starts
  retain M03 validation, preserve disjoint groups and give 3,657 unique
  permitted IDs. No labels used. No implementation findings yet.
  Next action is to check the specification against the reference counts
  and freeze the protocol before fitting.

## 33 · M03b Architect to Implementer

- On `milestone/03b-selectedml` at `5e70e9f`, PM approved [M03b](specs/M03b.md)
  before implementation. The upstream URL and pin, rule precedence,
  3,657-ID union and 31,068 forecasts check out. `git diff --check`
  passed. Input-only reference counts show at least 48 training examples
  per class. Test the predeclared below-five fallback on fixtures.
- Lock training-mean centered KRR with ridge 0.01, shared validation,
  three training starts and fixed M03 RF. No xTB or GNN. No test verdict
  yet. Next action is to implement the four methods, offline checks and
  report, then run the protocol on saved inputs and review independently.

## 34 · M03b upstream parity and label boundary

- Same branch `milestone/03b-selectedml` at `5e70e9f`. The Reviewer checked
  the production rule function against all 6,000 reference classes.
  Zero mismatches. From the parent directory,
  `dft-to-ml/.venv/bin/python m03b_reviewer_metrics.py` confirmed the
  three starts, reservations and 276 / 294 / 293 validation counts.
  Validation has 4 F-containing and 165 N-rich unsaturated molecules.
- PM ran `dft-to-ml/.venv/bin/python -u m03b_pm_targets.py` to verify
  the archive hash and check 1,594 additional development targets,
  retaining 2,063 previously verified values. Independent reference
  fits are running via `PYTHONPATH=dft-to-ml dft-to-ml/.venv/bin/python m03b_pm_fits.py R`
  for R = 0, 1, 2 with one thread each. They use RDKit pairwise
  similarities, sklearn KernelRidge and independent RF construction.
  Next action is to run the approved offline CLI after implementation,
  compare all forecasts and finish adversarial review. No verdict yet.

## 35 · M03b real comparison handoff

- At `5e70e9f` on `milestone/03b-selectedml`, the Implementer delivered
  the CLI, rules, models and reporting. README and offline tests are
  still in progress. No commits yet. PM captured `sha256sum src/active_learning/selectedml*.py`
  and started the run using the saved M01 and M02 artifacts.
- Command from the repository root
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked --offline python -m src.active_learning.selectedml --demo-dir ../resumed --pilot-dir ../m02 --raw-dir ../raw --output ../m03b`.
  Results pending. Next action is to verify predictions with the
  independent fits, then obtain the full test and review verdict.

## 36 · M03b Reviewer fixture handoff

- On `milestone/03b-selectedml` at `5e70e9f`, the Reviewer added
  `tests/test_m03b_review.py`. With entry 35 thread settings,
  `uv run --locked --offline python -m unittest discover -s tests -p 'test_m03b_review.py' -v`
  passed 3/3. Checks included charged aromatic precedence, N tags,
  fallback at zero and four examples, specialist fitting at five and
  training boundary perturbations.
- No open findings yet. Real run has frozen IDs and assignments. Next
  action is to finish targeted tests and send the complete diff to the
  Reviewer for suite and independent metric checks. Approval pending.

## 37 · M03b implementation to independent review

- At `5e70e9f` on `milestone/03b-selectedml`, README, the four
  SelectedML modules and tests are ready for review. With entry 35
  thread limits, `uv run --locked --offline python -m unittest discover -s tests -p 'test_al_selectedml.py' -v`
  passed 9/9. `git diff --check` and `sha256sum -c ../m03b-sources.sha`
  passed. Independent refits finished for all starts, including checks
  against the prior global RF forecasts. No open implementation findings.
- Next action is to compare the completed CLI outputs with independent
  predictions and obtain the Reviewer's suite, metric audit and verdict.
  Keep the implementation uncommitted until approval.

## 38 · M03b full suite and feature verification

- On `milestone/03b-selectedml` at `5e70e9f`, the Reviewer ran
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked --offline python -m unittest discover -s tests -v`.
  All 95 tests passed in 183.034 seconds. `sha256sum -c ../m03b-review-before.sha`
  confirmed unchanged production and test files. No additional tests pending.
- PM ran `PYTHONPATH=dft-to-ml dft-to-ml/.venv/bin/python m03b_pm_matrix.py`
  from the workspace parent and reproduced both saved feature digests
  (3,657 rows by 2,076 RF columns and 2,048 KRR bits).
- Next action is to check the entry 35 completion manifest and compare
  the full outputs to `m03b_verify.py m03b` and the independent Reviewer
  audit before a verdict. No open code changes requested.

## 39 · M03b independent approval

- Verdict **APPROVED** for `milestone/03b-selectedml` based on
  `5e70e9fd21ce741997b4c8a77d407bb6b847bce8`. The real command in
  entry 35 completed in 405.92 seconds through the tables with peak
  process RSS 456.5 MiB. Other work ran concurrently. Timings are local.
- From the workspace parent, `python m03b_verify.py m03b` verified
  31,068 predictions against independent fits. Maximum differences were
  0 for RF and below 1e-14 eV for KRR. Prediction CSV SHA-256
  `15d077f483249c2d0dac9453733dde6ac049abe602cb63b850ac8b35d3af4ea9`.
  Reviewer ran `OPENBLAS_NUM_THREADS=1 dft-to-ml/.venv/bin/python -u m03b_reviewer_metrics.py m03b`
  and checked memberships, every score, all 36 overall and 252 group
  rows, 72 fits, provenance and report. No unresolved findings.
- Across three overlapping starts, mean SML minus global MAE in eV at
  200 / 600 / 1,200 labels was −0.11378 / −0.09160 / −0.06941 for KRR
  and −0.01884 / +0.03310 / −0.00429 for RF. KRR improved in 9/9.
  These are descriptive development results on one validation set.
  Global RF remains the default. No final evaluation, new DFT, xTB,
  GNN, selector change or cross-platform claim.
- Next action is to record the approved commits and package the bundle,
  private report and run evidence. No push, merge, PR or later milestone.

## 40 · M03b stopping point

- On `milestone/03b-selectedml`, approved spec
  `8369a1645e16143d07ff86020c79d829d835359e` and implementation
  `a8df1493e6984afd94197723856782fc66bd644c`. This status commit records
  all handoffs together because Austin required approval before committing.
  The run manifest records the M03 base plus uncommitted source hashes.
  Verify the same hashes against the approved tree when auditing the run.
- All 95 tests passed and no changes remain requested. Keep data outside
  Git. The incremental bundle requires M03. Next action is to wait for
  Austin's explicit direction. No new branch push or later milestone yet.

## 41 · M03b remote verification and M04 design handoff

- Austin authorized pushing M03b and starting M04. Pushed only
  `refs/heads/milestone/03b-selectedml` with a non-forced Git push.
  `git ls-remote --heads origin` confirmed the approved tip
  `d893ae9ec4ba4f66e90f71ee3c85a8e7b2a307c3` and main at `1b4ea68`.
  Temporary CLI login removed. No merge, PR or remote M04 branch.
- Created local `milestone/04-acquisition-study` from that exact M03b
  tip. Reviewed ROADMAP-M03.md section 4, existing M01 reservations,
  M02 arms and historical study limitations. Architect is drafting
  the protocol. Reviewer is preparing an independent input-only audit.
  No new tests run yet. No labels required.
- Next action is PM review of the specification before the Implementer
  writes the study lock and input-only preflight. Keep all reserved IDs
  sealed. No new studies scored or results published.

## 42 · M04 independent population check

- `milestone/04-acquisition-study` at `d893ae9`. Reviewer ran
  `OPENBLAS_NUM_THREADS=1 dft-to-ml/.venv/bin/python -u m04_review_groups.py`
  from the parent. Independently reconstructed all 13,404 group keys,
  59,472 reserved IDs in 6,470 groups and 34,507 fresh development IDs
  in 5,737 groups. Sorted fresh ID digest
  `1d1cc10bd33aaa4873f735012c63ebf691bbd2f3e7e3bb2af969a161fe5d4635`.
  Held-out panels share 648 molecules across all three. Do not treat
  these as independent test sets.
- PM isolated seven M01/M02 input files in a temporary fixture with
  no raw archive, predictions, trial results or model checkpoints.
  Membership checks found zero M01/M02 sample overlap or M02 reserved
  IDs. Next action is spec approval and implementation of the planning
  command followed by independent comparison. No scoring or verdict.

## 43 · M04 Architect to Implementer

- On `milestone/04-acquisition-study` at `d893ae9`, PM approved the
  [M04 specification](specs/M04.md) before implementation. Architect
  inspected the roadmap, prior specs, acquisition and checkpoint paths.
  Read-only Python counts confirmed the fresh population and training
  universes of 26,533 / 22,032 / 28,368. `git diff --check` clean.
  The full reserved union is excluded from every development run. The
  earlier 6,000 pilot IDs are removed to avoid reusing examined examples.
- No production changes or tests yet. Next action is to implement the
  approved offline study lock, document the command and add tests.
  Subsequent training, scoring and release are outside this checkpoint.

## 44 · M04 independent split and start reference

- On `milestone/04-acquisition-study` at `d893ae9`, Reviewer ran
  `dft-to-ml/.venv/bin/python m04_review_plan.py` in the parent directory.
  All nine starts and three split counts independently reproduced the
  protocol. Start pairs share 0–5 IDs. Of 34,507 eligible molecules,
  27,650 share one of 878 topologies with the M02 pilot. The IDs are
  fresh, but prior examples include related structures.
- No unresolved input discrepancies. Next action is to compare the
  real plan with this reference once the Implementer hands off the CLI.

## 45 · M04 approved design checkpoint

- On `milestone/04-acquisition-study` based on `d893ae9`, the Reviewer
  confirmed the specification is ready. Inspected models, acquisition
  and runner conventions, independent memberships and the trapezoid
  and adoption rules. Execution must identify state by split, start and
  arm because repeat indices are reused across splits.
- `git diff --check` passed. Implementation review remains pending.
  Next action is to run the input-only CLI against the isolated fixture
  after code handoff. This checkpoint contains only design and status.

## 46 · M04 resumed input-only implementation

- On `milestone/04-acquisition-study` after `e695da0`, recovered the
  versioned configuration, paired-start helper and preflight CLI.
  The prior design and input-only references are intact. No previous
  M04 plan was present. Implementer is finishing tests and documentation.
  Reviewer is inspecting the implementation against the approved design.
- PM started `uv run --locked --offline python -m src.active_learning.acquisition_study --demo-dir ../m04-input-only/resumed --pilot-dir ../m04-input-only/m02 --output ../m04-plan`
  with OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS set to 1.
  Next action is to verify the plan and replay hash, then obtain the
  independent test and review verdict. No study labels needed.

## 47 · M04 implementation to Reviewer

- At `e695da0` on `milestone/04-acquisition-study`, Implementer completed
  the protocol, partition helper, CLI, README and offline tests.
  With the entry 46 thread limits, `uv run --locked --offline python -m unittest discover -s tests -p 'test_al_acquisition_study.py' -v`
  passed 5/5. `git diff --check` and `sha256sum -c ../m04-run.sha`
  passed. The real CLI finished with three splits and nine starts.
- Reviewer ran `OPENBLAS_NUM_THREADS=1 dft-to-ml/.venv/bin/python m04_review_evidence.py m04-plan`
  from the parent. PM checked `python m04_verify.py m04-plan`. All nine
  ordered starts, role digests, exact pool complements, exclusions,
  overlaps and threshold agree. The scientific SHA-256 is
  `53cc64ae7a700e36be072f1b6eacc73e3bec22e5bc1f23b2d2b8bac0edf4b658`.
- Next action is the full suite and adversarial review, followed by a
  clean replay of the reviewed source. No open findings so far.

## 48 · M04 independent fixtures and execution planning

- On `milestone/04-acquisition-study` at `e695da0`, Reviewer added
  ID-disjoint but topology-sharing starts and a validation-seed check at
  the minimum pool size. `uv run --locked --offline python -m unittest discover -s tests -p 'test_m04_review.py' -v`
  passed 2/2. Full discovery is underway. No open review issues.
- The Architect is assessing the subsequent development-only execution
  design and one-round cost check. No additional implementation until a
  specification is reviewed. Next action is to finish plan approval and
  a clean offline replay. No final labels or public release.

## 49 · Development-only execution specification

- Local `milestone/04-acquisition-study` at `e695da0`. Architect handed
  off [the execution specification](specs/M04-execution.md). PM approved
  the one-round scope against the locked digest, original M02 committee
  and M01 protections. `git diff --no-index --check` showed no whitespace
  problems. No change to the protocol, thresholds or final scoring.
- Allow split 1001, start 42 only. Require one shared initial fit, all
  four choices sealed together before revealing additions, four isolated
  refits and verified recovery. No validation or final targets. Stop at
  measured resource estimates before any expansion.
- Next action is to finish preflight approval, then implement and test
  the execution pilot before relying on it. No pilot data read yet.

## 50 · M04 preflight approved

- Reviewer **APPROVED** the input-only plan on `milestone/04-acquisition-study`.
  With entry 46 thread limits, `uv run --locked --offline python -m unittest discover -s tests -v`
  passed 102/102 in 150.271 s. `git diff --check` and
  `sha256sum -c ../m04-review-before.sha` passed. No open findings.
  Approved preflight implementation is `84d9a32`, design `e695da0`.
- PM started an audited replay using a clean detached worktree at
  `84d9a32`. Next action is to check byte-for-byte equality of the plan,
  protocol and summary. Implementer may now build the separately
  specified one-round development pilot. The preflight approval does
  not cover execution or final scoring.

## 51 · M04 clean replay and pilot recovery

- On `milestone/04-acquisition-study` after `8b41447`. A preliminary
  audit harness rejected NumPy's installed package metadata during
  import. After permitting the installed environment, the parent
  command `bash m04_check_replay.sh` passed from the clean detached
  `84d9a32` worktree. It checked all seven input fixture files with
  network and archive access blocked. Memberships, protocol and
  report matched byte-for-byte and the scientific digest is unchanged.
- PM `PYTHONPATH=dft-to-ml OPENBLAS_NUM_THREADS=1 dft-to-ml/.venv/bin/python m04_reference_X.py`
  in the workspace parent independently computed 26,533 input rows
  (2,076 RF features, including 2,048 binary fingerprint columns).
  No labels read. This audit file is separate from production.
- Recovered partial staging helper edits after interruption. Implementer
  and Reviewer resumed from the one-round specification. Next action
  is to finish and test the CLI, then run the monitored pilot only for
  split 1001, start 42. No other starts, validation or final data.

## 52 · Resource pilot independent reference

- At `79b9c8f` on `milestone/04-acquisition-study`, Reviewer recovered
  the independent choice audit. From the workspace parent,
  `OPENBLAS_NUM_THREADS=1 dft-to-ml/.venv/bin/python m04_reviewer_choices.py`
  verified 26,333 pool IDs, an independent all-tied MaxMin fixture,
  common bootstrap seeds and selection seeds 1862486290 / 1483709576
  for A / C. Expected ordered A hash
  `e706d43a121d3614bcaf28c69d8a98877f5407fd7b5098c808ab812421df393e`.
  No open reference discrepancy. Next action is to run the CLI with
  archive access monitored, then audit scores and choices before relying
  on any measurements. Pilot implementation and review remain pending.

## 53 · M04 feature preparation and selection review

- On `milestone/04-acquisition-study` at `79b9c8f`, Implementer delivered
  the draft pilot CLI. PM started `PYTHONPATH=. uv run --offline --locked python -u ../m04_prepare_matrix.py`
  with the entry 46 thread limits. The helper calls the CLI's input
  verifier and feature stage only, using the clean plan in ../m04-replay
  and an explicit guard against label requests. The locked draw,
  configuration and 26,533 training roles passed.
- Reviewer identified insufficient exact-rule verification of A/C draws
  and D ordering and distances before delivery. Returned the finding
  to Implementer. No new labels accessed. Next action is to test the
  strengthened checks before any batch is delivered. Test and CLI
  findings are pending.

## 54 · Resource pilot correction and guarded launch

- At `79b9c8f` on `milestone/04-acquisition-study`, completed feature
  staging with the target reader disabled. Exact matrix and fingerprint
  comparison against the independent reference passed. Feature phase
  digest `e30c423b74e7663c7edab84ca60ed6da24fb008a8f99568232234dcad7941c17`.
- Reviewer detected a zero-based selection order versus one-based rank
  mismatch after adding exact rule checks. Implementer fixed the index
  and summary ordering. PM's tiny end-to-end and reuse test passed.
  Reviewer `uv run --locked --offline python -m unittest discover -s tests -p 'test_m04_pilot_review.py' -v`
  passed 2/2 including eligible but reordered A/C/D picks and valid ties.
  Both corrections preceded real target delivery.
- PM launched `PYTHONPATH=. uv run --locked --offline python -u ../m04_pilot_guard.py --plan-dir ../m04-replay --demo-dir ../m04-input-only/resumed --raw-dir ../raw --output ../m04-run`
  with entry 46 thread limits. The wrapper invokes the study_pilot
  module while checking each archive member against the independent
  plan and sealed choices, logging requested IDs and converted gaps.
  Next action is to verify the five fit records, 26,333 scores, exact
  batches, recovery, costs and full suite with the Reviewer. No scaling.

## 55 · M04 implementation and independent feature audit

- On `milestone/04-acquisition-study` at `79b9c8f`, Implementer handed
  over the CLI, README and five synthetic tests. With entry 46 limits,
  `uv run --locked --offline python -m unittest discover -s tests -p 'test_al_study_pilot.py' -v`
  passed 5/5 in 5.559 s. `git diff --check` passed. Cases include three
  interrupted runs, no-op recovery, role isolation and corrupt models.
- Reviewer independently verified all 26,533 graph pairs and binary
  fingerprints, alignment, settings, lockfile and numerical sources with
  `OPENBLAS_NUM_THREADS=1 dft-to-ml/.venv/bin/python -u m04_verify_pilot_review.py m04-run --fingerprints`
  in the workspace parent. Supplementary discovery with
  `-p 'test_*pilot*.py'` passed 13/13 in 10.821 s. No open finding.
  Next action is to finish the guarded initial delivery, compare real
  predictions and batches, then verify costs, replay and full discovery.

## 56 · M04 independent first-round selection check

- On `milestone/04-acquisition-study` at `79b9c8f`, PM ran
  `dft-to-ml/.venv/bin/python -u m04_pm_predictions.py` in the workspace
  parent with entry 46 thread limits after the initial 200 were sealed.
  Using independently computed inputs, gap conversions, bootstrap draws
  and five direct sklearn fits, the score checks in
  `m04_check_choices_pm.py` found maximum discrepancies of 0.0 for both
  means and sample SDs across 26,333 candidates on this Linux machine.
- Reviewer independently verified full ranking, top 2,000 digest
  `ed9dae329653201fd7b9d888df1bf208685bacefca579c958621e4c0d02d002c`,
  seeds, all four ordered selections and RDKit Tanimoto distances.
  387 unique selections. Pair counts BC 4, BD 4, CD 5, all A pairs 0.
  Offline full discovery passed 105 tests in 185.925 s on the earlier
  snapshot. The 13-test supplement includes revised cases. These
  counts overlap. No unresolved selection finding. Next action is to
  confirm delivery, all five fits, resource projections, unchanged reuse
  and final-snapshot discovery. Stop after this pilot.

## 57 · M04 first paired acquisition approved, resource hold

- Reviewer verdict **APPROVED** for split 1001, start 42 through the
  first batch only. On `milestone/04-acquisition-study`, implementation
  `030f010e3ef21a9945e4595f342781559d2e7e94` follows the specification
  at `8b41447` and recovery point `79b9c8f`. The guarded run at the
  latter commit used uncommitted code. PM checked the executed source
  hashes and the final reviewed test hashes against the approved files.
  Feature preparation records its earlier draft of study_pilot.py.
  Selection checks were corrected before any target delivery.
- Final Reviewer command
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked --offline python -m unittest discover -s tests -v`
  passed 109/109 in 169.319 s. In the workspace parent,
  `OPENBLAS_NUM_THREADS=1 dft-to-ml/.venv/bin/python -u m04_verify_pilot_review.py m04-run`
  verified dependency links, phase and model hashes, bootstrap histories,
  training inputs and targets, all choices, counts and costs. No open
  review findings. PM `dft-to-ml/.venv/bin/python m04_check_choices_pm.py`
  confirmed exact committee and uncertainty vectors, every archive ID,
  one Hartree-to-eV conversion and each arm's own 300 training labels.
- The guarded CLI from entry 54 returned successfully. Each method
  added 100 to the shared 200. Of 600 requests counted with the start
  once, 587 were distinct. Five model bundles cover eight logical
  checkpoints. PM `PYTHONPATH=. uv run --locked --offline python ../m04_replay_pilot_pm.py`
  with the same thread limits verified all ten manifests unchanged in
  11.646 s with featurization, label delivery, fitting, loading, prediction
  and selection disabled. Completion SHA-256
  `0ecde50053afc16c4731895d0f44756bbba4c91d439db45e22ea4e1176d96291`.
- Timed components total 452.86 s including 251.06 s of archive scans.
  Peak process RSS 618.9 MiB, phase files 326,781,871 bytes before the
  summary. Independently checked projection for the whole study is
  9.99 one-thread hours and 11.70 GiB. The 15.46 GiB free at completion
  allows limited margin. Projection excludes verification, persistence
  time, scoring and reporting. No cross-platform replay, validation or
  final scoring. No inference about the best acquisition method.
- Preserve `../m04-run/1001/42`, `../m04-replay` and the pinned input
  paths. M04-evidence.zip backs up all phases privately, including
  training labels and model bytes. The original runtime and absolute
  raw paths are required for direct reuse. Audit helpers are local.
  **Exact next action** is to review storage headroom, available run
  time and recovery on the intended host with Austin. Then have the
  Architect specify the extension for the remaining rounds before
  implementation. Reuse this start and its immutable batches. No new
  starts, scoring, push, merge or subsequent milestone at this stop.
