"""Shared evaluators and molecule-bootstrap acquisition models, refit per round."""

import hashlib
import pickle
import platform
import time
from importlib import import_module

import numpy as np
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .config import KERNEL_MODELS, NEURAL_MODELS, hashed, seed_for
from .kernels import MolecularKernel, check_kernel_fit
from .resources import check_allocation

MODEL_VERSION = "input_models_v2"


def forest(config, seed, acquisition=False):
    m = config["models"]
    return RandomForestRegressor(
        n_estimators=m["trees"] if acquisition else m["downstream_trees"],
        max_depth=m["max_depth"],
        min_samples_leaf=m["min_samples_leaf"],
        max_features=float(
            m["max_features"]
            if acquisition
            else m.get("downstream_max_features", m["max_features"])
        ),
        bootstrap=False if acquisition else m.get("downstream_bootstrap", False),
        random_state=seed,
        n_jobs=config["resources"]["threads"],
    )


def fit(features, labels, config, repeat, round_number):
    ids = sorted(labels)
    if not ids:
        raise ValueError("Cannot fit without committed labels")
    m = config["models"]
    source = m.get("uncertainty_source", "committee")
    extras = list(m.get("extra_evaluators", []))
    if source != "committee" and source not in extras:
        extras.append(source)
    if config["representation"]["version"] != features.version:
        raise ValueError("Input descriptor schema differs from config")
    if set(extras).intersection(KERNEL_MODELS):
        bits = features.binary.shape[1]
        if features.names[-bits:] != tuple(f"morgan_{i}" for i in range(bits)):
            raise ValueError("Kernel requires an ordered Morgan fingerprint slice")
        check_kernel_fit(
            len(ids),
            len(features.names),
            config["acquisition"]["chunk_size"],
            config["resources"]["memory_mb"],
        )
    check_allocation(
        len(ids) * len(features.names) * 16,
        config["resources"]["memory_mb"],
        "Training features",
    )
    x = features.rows(ids)
    y = np.asarray([labels[i] for i in ids], dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite training target")
    if config.get("task_mode") == "delta_xtb":
        y -= features.offsets(ids)
    seed = config["repeat_seeds"][repeat]
    alphas = np.logspace(0, 5, 21) if m["ridge_alpha"] is None else [m["ridge_alpha"]]
    legacy = "task_mode" not in config
    if legacy or len(ids) == 1:
        # A single observation has no leave-one-out training fold.
        ridge = Ridge(alpha=float(alphas[0]))
    else:
        ridge = RidgeCV(alphas=alphas)
    evaluators = {
        "mean": DummyRegressor(strategy="mean"),
        "ridge": make_pipeline(StandardScaler(), ridge),
        "rf": forest(config, seed_for(seed, repeat, round_number, "downstream_rf")),
    }
    n_desc = len(features.names) - features.binary.shape[1]
    for name in extras:
        model_seed = seed_for(seed, repeat, round_number, name)
        if name == "hist_gradient_boosting":
            evaluators[name] = HistGradientBoostingRegressor(
                l2_regularization=1.0,
                learning_rate=0.05,
                max_leaf_nodes=31,
                random_state=model_seed,
            )
        elif name in KERNEL_MODELS:
            evaluators[name] = MolecularKernel(
                n_desc, config, posterior=name == "tanimoto_gp"
            )
        elif name in NEURAL_MODELS:
            neural = import_module(".nn_models", __package__)
            evaluators[name] = neural.NeuralRegressor(name, config, model_seed)
        else:
            raise ValueError(f"Unsupported evaluator {name}")
    started = time.perf_counter()
    with threadpool_limits(limits=config["resources"]["threads"]):
        for name, model in evaluators.items():
            model.fit(features.input_smiles(ids) if name in NEURAL_MODELS else x, y)
    evaluator_seconds = time.perf_counter() - started
    committee, member_seeds, bootstrap_hashes = [], [], []
    started = time.perf_counter()
    with threadpool_limits(limits=config["resources"]["threads"]):
        for member in range(m["members"]):
            bs = seed_for(seed, repeat, round_number, "outer_bootstrap", member)
            fs = seed_for(seed, repeat, round_number, "committee_forest", member)
            rows = np.random.default_rng(bs).integers(len(ids), size=len(ids))
            model = (
                MolecularKernel(n_desc, config)
                if source == "tanimoto_krr"
                else forest(config, fs, True)
            )
            model.fit(x[rows], y[rows])
            committee.append(model)
            seeds = {"bootstrap": bs}
            if source != "tanimoto_krr":
                seeds["forest"] = fs
            member_seeds.append(seeds)
            bootstrap_hashes.append(hashed([ids[j] for j in rows]))
    meta = {
        "version": "sklearn_fixed_v1" if legacy else MODEL_VERSION,
        "task_mode": config.get("task_mode", "direct"),
        "config_hash": hashed(config),
        "feature_hash": features.settings_hash,
        "feature_names": list(features.names),
        "training_features_sha256": hashlib.sha256(x).hexdigest(),
        "baseline_hash": features.baseline_hash,
        "training_targets_sha256": hashlib.sha256(y).hexdigest(),
        "label_ids_hash": hashed(ids),
        "labels_hash": hashed([[i, labels[i]] for i in ids]),
        "repeat": repeat,
        "round": round_number,
        "member_seeds": member_seeds,
        "bootstrap_hashes": bootstrap_hashes,
        "uncertainty_source": source,
        "threads": config["resources"]["threads"],
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "evaluator_seconds": evaluator_seconds,
        "committee_seconds": time.perf_counter() - started,
        "committee_role": "diagnostic and bootstrap acquisition uncertainty",
    }
    return {"metadata": meta, "evaluators": evaluators, "committee": committee}


def _posterior_source(bundle):
    source = bundle["metadata"].get("uncertainty_source")
    return source if source in ("tanimoto_gp", "evidential_mpnn") else None


def predict(bundle, features, ids, chunk_size=4096, *, uncertainty_only=False):
    if (
        features.settings_hash != bundle["metadata"]["feature_hash"]
        or list(features.names) != bundle["metadata"]["feature_names"]
    ):
        raise ValueError("Input features differ from the checkpoint")
    if bundle["metadata"].get("baseline_hash") != features.baseline_hash:
        raise ValueError("Input baseline differs from the checkpoint")
    output = {k: [] for k in bundle["evaluators"]}
    output.update(committee=[], uncertainty=[])
    source = _posterior_source(bundle)
    if source:
        output["committee_std"] = []
    with threadpool_limits(limits=bundle["metadata"].get("threads", 1)):
        for start in range(0, len(ids), chunk_size):
            batch_ids = ids[start : start + chunk_size]
            x = features.rows(batch_ids)
            offset = (
                features.offsets(batch_ids)
                if bundle["metadata"].get("task_mode") == "delta_xtb"
                and not uncertainty_only
                else 0.0
            )
            for name, model in bundle["evaluators"].items():
                inputs = (
                    features.input_smiles(batch_ids) if name in NEURAL_MODELS else x
                )
                if name == source:
                    mean, std = model.predict(inputs, return_std=True)
                    output["uncertainty"].extend(std.tolist())
                elif uncertainty_only:
                    continue
                else:
                    mean = model.predict(inputs)
                output[name].extend((mean + offset).tolist())
            if uncertainty_only and source:
                continue
            p = np.asarray([model.predict(x) for model in bundle["committee"]])
            if p.shape[0] < 2 or not np.isfinite(p).all():
                raise ValueError("Nonfinite/invalid committee predictions")
            output["committee"].extend((p.mean(axis=0) + offset).tolist())
            output["committee_std" if source else "uncertainty"].extend(
                p.std(axis=0, ddof=1).tolist()
            )
    if not all(np.isfinite(v).all() for v in output.values()):
        raise ValueError("Nonfinite predictions")
    return output["uncertainty"] if uncertainty_only else output


def serialize(bundle):
    return pickle.dumps(bundle, protocol=5)


def load(path, expected_hash, config, feature_hash):
    # Never load user-supplied arbitrary pickle paths: caller must use registered artifacts.
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_hash:
        raise ValueError("Model artifact hash mismatch")
    bundle = pickle.loads(content)
    meta = bundle["metadata"]
    if (
        meta["version"]
        != (MODEL_VERSION if "task_mode" in config else "sklearn_fixed_v1")
        or meta["config_hash"] != hashed(config)
        or meta["feature_hash"] != feature_hash
        or meta["sklearn"] != sklearn.__version__
        or meta["numpy"] != np.__version__
    ):
        raise ValueError("Stale/incompatible model artifact")
    return bundle
