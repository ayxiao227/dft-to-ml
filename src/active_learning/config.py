"""Strict, versioned configuration; canonical expanded settings are the contract."""

import copy
import hashlib
import json
import re
from pathlib import Path

from src.gaussian_records import protocol

LEGACY_STRATEGIES = ("random", "diversity", "uncertainty", "uncertainty_diversity")
STRATEGIES = (*LEGACY_STRATEGIES, "density_uncertainty")
KERNEL_MODELS = ("tanimoto_krr", "tanimoto_gp")
NEURAL_MODELS = ("evidential_mpnn", "schnet")
EXTRA_EVALUATORS = ("hist_gradient_boosting", *KERNEL_MODELS, *NEURAL_MODELS)

DEFAULTS = {
    "schema_version": 1,
    "mode": "retrospective",
    "dataset": "qm9",
    "task": "dft_homo_lumo_gap",
    "task_mode": "direct",
    "units": "eV",
    "source": {
        "path": "",
        "sha256": "",
        "exclusions_path": None,
        "exclusions_sha256": None,
        "exclusions_kind": "custom",
        "official_exclusions_sha256": None,
    },
    "representation": {
        "radius": 2,
        "bits": 2048,
        "chirality": True,
        "kind": "bit",
        "version": "input_2d_v2",
    },
    "split": {
        "mode": "group",
        "final_fraction": 0.2,
        "validation_fraction": 0.2,
        "policy": "murcko_plus_generic_acyclic_v1",
    },
    "budgets": {
        "initial": 200,
        "batch": 100,
        "max_labels": 1200,
        "max_attempts": 1200,
        "rounds": 10,
    },
    "repeat_seeds": [42, 43, 44, 45, 46],
    "models": {
        "members": 5,
        "trees": 100,
        "downstream_trees": 100,
        "max_depth": 20,
        "min_samples_leaf": 2,
        "max_features": 1.0,
        "ridge_alpha": None,
        "downstream_bootstrap": True,
        "downstream_max_features": 0.3,
        "extra_evaluators": [],
        "uncertainty_source": "committee",
        "kernel_alpha": 0.01,
        "nn_epochs": 30,
        "nn_batch_size": 32,
    },
    "acquisition": {
        "strategies": list(LEGACY_STRATEGIES),
        "shortlist_cap": 5000,
        "candidate_cap": None,
        "density_sample_size": 128,
        "beta": 1.0,
        "chunk_size": 4096,
    },
    "resources": {"threads": 1, "memory_mb": 2048, "enforce_os_limit": False},
    "retry": {"max_retries": 0},
    "target_mae_ev": None,
    "protocol": {
        "input_policy_id": None,
        "observed_protocol_id": None,
        "expected_revision": None,
        "options": {
            "basis": "def2-TZVP",
            "method": "b3lyp",
            "dispersion": "gd3bj",
            "multiplicity": 1,
            "seed": 42,
            "nproc": 1,
            "mem": "2GB",
        },
    },
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def hashed(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def seed_for(seed, repeat, round_number, purpose, member=0):
    return int(hashed([seed, repeat, round_number, purpose, member])[:8], 16) % (
        2**31 - 1
    )


def _merge(default, supplied, path="config"):
    if not isinstance(supplied, dict):
        raise ValueError(f"{path}: expected object")
    extra = set(supplied) - set(default)
    if extra:
        raise ValueError(f"{path}: unknown keys {sorted(extra)}")
    out = copy.deepcopy(default)
    for k, v in supplied.items():
        if isinstance(default[k], dict):
            out[k] = _merge(default[k], v, path + "." + k)
        else:
            out[k] = v
    return out


def validate(supplied):
    c = _merge(DEFAULTS, supplied)
    canonical(c)  # rejects NaN/Inf anywhere, including unused settings

    def enum(value, allowed, key):
        if value not in allowed:
            raise ValueError(f"{key}: expected one of {allowed}")

    def integer(value, minimum, key):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key}: expected integer >= {minimum}")

    enum(c["schema_version"], [1], "schema_version")
    if type(c["schema_version"]) is not int:
        raise ValueError("schema_version must be integer")
    enum(c["mode"], ["retrospective", "prospective"], "mode")
    enum(c["dataset"], ["qm9", "gaussian", "gdb13", "synthetic"], "dataset")
    enum(c["task_mode"], ["direct", "delta_xtb"], "task_mode")
    enum(c["task"], ["dft_homo_lumo_gap"], "task")
    enum(c["units"], ["eV"], "units")
    enum(c["split"]["mode"], ["random", "group"], "split.mode")
    enum(c["split"]["policy"], ["murcko_plus_generic_acyclic_v1"], "split.policy")
    enum(c["source"]["exclusions_kind"], ["custom", "official"], "exclusions_kind")
    enum(
        c["representation"]["version"],
        ["input_2d_v2", "input_2d_v3"],
        "representation.version",
    )
    enum(c["representation"]["kind"], ["bit", "count"], "representation.kind")
    for key in ["final_fraction", "validation_fraction"]:
        v = c["split"][key]
        if type(v) not in (int, float) or not 0 < v < 1:
            raise ValueError(f"{key}: fraction must be strictly between 0 and 1")
    if sum(c["split"][k] for k in ["final_fraction", "validation_fraction"]) >= 1:
        raise ValueError("No development fraction remains")
    for k, minimum in [
        ("initial", 1),
        ("batch", 1),
        ("max_labels", 1),
        ("max_attempts", 1),
        ("rounds", 0),
    ]:
        integer(c["budgets"][k], minimum, k)
    b = c["budgets"]
    if b["initial"] > b["max_labels"] or b["max_attempts"] < b["max_labels"]:
        raise ValueError("Require initial <= max_labels <= max_attempts")
    for k in [
        "nn_epochs",
        "nn_batch_size",
        "members",
        "trees",
        "downstream_trees",
        "max_depth",
        "min_samples_leaf",
    ]:
        integer(c["models"][k], 1, k)
    m = c["models"]
    if type(m["downstream_bootstrap"]) is not bool:
        raise ValueError("downstream_bootstrap must be boolean")
    extras = m["extra_evaluators"]
    if (
        not isinstance(extras, list)
        or any(e not in EXTRA_EVALUATORS for e in extras)
        or len(set(extras)) != len(extras)
    ):
        raise ValueError("Invalid or duplicate extra_evaluators")
    enum(
        m["uncertainty_source"],
        ["committee", *KERNEL_MODELS, "evidential_mpnn"],
        "uncertainty_source",
    )
    for k in ["max_features", "downstream_max_features", "kernel_alpha", "ridge_alpha"]:
        if k == "ridge_alpha" and m[k] is None:
            continue
        v = c["models"][k]
        if type(v) not in (int, float) or v <= 0:
            raise ValueError(f"{k}: positive finite number required")
    if max(m["max_features"], m["downstream_max_features"]) > 1:
        raise ValueError("max_features must be <= 1")
    integer(c["representation"]["radius"], 0, "radius")
    integer(c["representation"]["bits"], 1, "bits")
    if type(c["representation"]["chirality"]) is not bool:
        raise ValueError("chirality must be boolean")
    a = c["acquisition"]
    if (
        not isinstance(a["strategies"], list)
        or not a["strategies"]
        or not all(isinstance(s, str) for s in a["strategies"])
        or len(set(a["strategies"])) != len(a["strategies"])
    ):
        raise ValueError("Require unique strategies")
    for s in a["strategies"]:
        enum(s, STRATEGIES, "strategy")
    if c["models"]["members"] < 2:
        raise ValueError("Committee uncertainty requires at least two members")
    integer(a["shortlist_cap"], b["batch"], "shortlist_cap")
    if a["candidate_cap"] is not None:
        integer(a["candidate_cap"], b["batch"], "candidate_cap")
    integer(a["density_sample_size"], 1, "density_sample_size")
    if type(a["beta"]) not in (float, int) or a["beta"] < 0:
        raise ValueError("beta must be nonnegative")
    integer(a["chunk_size"], 1, "chunk_size")
    if type(c["resources"]["enforce_os_limit"]) is not bool:
        raise ValueError("enforce_os_limit must be boolean")
    integer(c["resources"]["threads"], 1, "threads")
    integer(c["resources"]["memory_mb"], 16, "memory_mb")
    integer(c["retry"]["max_retries"], 0, "max_retries")
    if (
        not isinstance(c["repeat_seeds"], list)
        or not c["repeat_seeds"]
        or not all(type(s) is int for s in c["repeat_seeds"])
        or len(set(c["repeat_seeds"])) != len(c["repeat_seeds"])
    ):
        raise ValueError("Require unique repeat seeds")
    for seed in c["repeat_seeds"]:
        integer(seed, 0, "repeat seed")
    if c["target_mae_ev"] is not None and (
        type(c["target_mae_ev"]) not in (int, float) or c["target_mae_ev"] < 0
    ):
        raise ValueError("target_mae_ev must be nonnegative or null")
    for k in ["sha256", "exclusions_sha256", "official_exclusions_sha256"]:
        v = c["source"][k]
        if v is None and k != "sha256":
            continue
        if not isinstance(v, str) or re.fullmatch("[a-f0-9]{64}", v) is None:
            raise ValueError(f"source.{k}: SHA-256 required")
    if not isinstance(c["source"]["path"], str) or not c["source"]["path"]:
        raise ValueError("source.path required")
    if c["source"]["exclusions_path"] is not None and not isinstance(
        c["source"]["exclusions_path"], str
    ):
        raise ValueError("exclusions_path must be string or null")
    if c["dataset"] == "qm9" and (
        not c["source"]["exclusions_path"] or not c["source"]["exclusions_sha256"]
    ):
        raise ValueError("QM9 requires an explicitly hashed exclusion set")
    if (
        c["source"]["exclusions_kind"] == "official"
        and c["source"]["official_exclusions_sha256"]
        != c["source"]["exclusions_sha256"]
    ):
        raise ValueError(
            "Official exclusions require matching independently verified declared hash"
        )
    policy = protocol(c["protocol"]["options"])
    for k in ["input_policy_id", "observed_protocol_id", "expected_revision"]:
        v = c["protocol"][k]
        if v is not None and (not isinstance(v, str) or not v.strip()):
            raise ValueError(f"protocol.{k}: nonempty string or null required")
    if c["protocol"]["input_policy_id"] not in (None, policy):
        raise ValueError("Declared input policy differs from options")
    if c["dataset"] == "gaussian" or c["mode"] == "prospective":
        if not all(
            c["protocol"][k]
            for k in ["input_policy_id", "observed_protocol_id", "expected_revision"]
        ):
            raise ValueError(
                "Gaussian initialization requires exact expected protocol/revision"
            )
    if c["mode"] == "prospective":
        if c["dataset"] not in ("gaussian", "gdb13"):
            raise ValueError(
                "Prospective requires separate organic Gaussian candidates"
            )
        if not all(
            c["protocol"][k]
            for k in ["input_policy_id", "observed_protocol_id", "expected_revision"]
        ):
            raise ValueError(
                "Prospective initialization requires explicit expected protocol/revision"
            )
    elif c["dataset"] not in ("qm9", "synthetic", "gaussian"):
        raise ValueError("Unlabeled candidates cannot be retrospective labels")
    return c


def validate_frozen(config):
    """Frozen configs must contain every field in their original expanded schema."""
    expanded = validate(config)
    if "task_mode" not in config:
        del expanded["task_mode"]
        for section, keys in {
            "models": (
                "downstream_bootstrap",
                "downstream_max_features",
                "extra_evaluators",
                "uncertainty_source",
                "kernel_alpha",
                "nn_epochs",
                "nn_batch_size",
            ),
            "resources": ("enforce_os_limit",),
            "acquisition": ("density_sample_size", "beta"),
        }.items():
            for key in keys:
                del expanded[section][key]
        if (
            expanded["models"]["ridge_alpha"] is None
            or expanded["representation"]["version"] != "input_2d_v2"
            or set(expanded["acquisition"]["strategies"]) - set(LEGACY_STRATEGIES)
        ):
            raise ValueError("Invalid legacy experiment settings")
    if expanded != config:
        raise ValueError("Incomplete or mixed expanded config")


def load(path):
    def no_duplicates(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k}")
            out[k] = v
        return out

    return validate(json.loads(Path(path).read_text(), object_pairs_hook=no_duplicates))
