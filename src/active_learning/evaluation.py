"""Defined metric edges and prediction records; no fitting in this module."""

import json

import numpy as np
from scipy.stats import spearmanr


def metrics(observed, predicted, uncertainty=None):
    y = np.asarray(observed, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if (
        y.shape != p.shape
        or not len(y)
        or not np.isfinite(y).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError("Invalid metric membership/values")
    residual = p - y
    absolute = np.abs(residual)
    reason = (
        "fewer than two targets"
        if len(y) < 2
        else ("constant targets" if np.ptp(y) == 0 else None)
    )
    out = {
        "n": len(y),
        "MAE_eV": float(absolute.mean()),
        "RMSE_eV": float(np.sqrt(np.mean(residual**2))),
        "R2": None
        if reason
        else float(1 - np.sum(residual**2) / np.sum((y - y.mean()) ** 2)),
        "R2_reason": reason,
        "median_AE_eV": float(np.quantile(absolute, 0.5, method="linear")),
        "P90_AE_eV": float(np.quantile(absolute, 0.9, method="linear")),
    }
    if uncertainty is not None:
        u = np.asarray(uncertainty, dtype=float)
        if u.shape != y.shape or not np.isfinite(u).all():
            raise ValueError("Invalid uncertainty")
        why = (
            "constant uncertainty/error or insufficient rows"
            if len(y) < 2 or np.ptp(u) == 0 or np.ptp(absolute) == 0
            else None
        )
        out["uncertainty_error_spearman"] = (
            None if why else float(spearmanr(u, absolute).statistic)
        )
        out["spearman_reason"] = why
    return out


def evaluator_std(predictions, evaluator, source="committee"):
    if evaluator == "committee":
        return predictions.get("committee_std", predictions["uncertainty"])
    if evaluator == source and source in ("tanimoto_gp", "evidential_mpnn"):
        return predictions["uncertainty"]
    return None


def prediction_rows(
    s,
    repeat,
    strategy,
    round_number,
    checkpoint_hash,
    ids,
    observed,
    predictions,
    label_count,
    attempt_count,
    partition,
):
    records = {
        r["id"]: json.loads(r["record"]) for r in s.rows("SELECT * FROM molecules")
    }
    rows = []
    config = s.meta("config")
    source = config["models"].get("uncertainty_source", "committee")
    for evaluator, values in predictions.items():
        if evaluator in ("uncertainty", "committee_std"):
            continue
        std = evaluator_std(predictions, evaluator, source)
        for i, ident in enumerate(ids):
            y = observed[ident]["gap_ev"]
            p = values[i]
            unc = std[i] if std is not None else None
            rows.append(
                {
                    "repeat": repeat,
                    "strategy": strategy,
                    "round": round_number,
                    "partition": partition,
                    "label_count": label_count,
                    "attempt_count": attempt_count,
                    "source_record_id": ident,
                    "input_structure_key": records[ident]["input_structure_key"],
                    "input_smiles": records[ident]["input_smiles"],
                    "task_mode": config.get("task_mode", "direct"),
                    "checkpoint_hash": checkpoint_hash,
                    "evaluator": evaluator,
                    "observed_gap_ev": y,
                    "predicted_gap_ev": p,
                    "residual_ev": p - y,
                    "absolute_error_ev": abs(p - y),
                    "uncertainty_ev": unc,
                    "units": "eV",
                }
            )
    return rows
