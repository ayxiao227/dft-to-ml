# DFT-to-ML project status

**Active milestone** M01 · Reproduce a small real QM9 run
**Branch** `milestone/01-qm9-reproduction`
**Base** `main` at `1b4ea68c2ef144e356738f51ecebce005e9d6c1a`
**Reference only** `feat/error-improvements` at `acee53d34ac53edb89e125d247169a51d8fadfa1`

Use the last entry for the next action. Each entry is recorded in the commit
that adds it. Run `git log --oneline -- docs/project_status.md` for checkpoint
IDs and `git status --short` for pending work. Only the project manager commits.
Keep main unchanged. No PR, merge, publication or M02 without Austin's approval.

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
