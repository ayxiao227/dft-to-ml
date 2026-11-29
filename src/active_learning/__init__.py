"""Versioned, input-graph-only active learning. No network or HPC side effects."""

import os

# Before importing any numerical library. Runtime threadpool limits honor the config.
for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_key, "1")

SCHEMA_VERSION = 1
