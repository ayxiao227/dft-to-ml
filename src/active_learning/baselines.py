"""Input-only GFN2-xTB single points used as offsets for delta learning."""

import time
from importlib import import_module, metadata

import numpy as np
from scipy.constants import physical_constants
from threadpoolctl import threadpool_limits

from .config import hashed
from .conformers import POLICY_HASH, conformer
from .costs import baseline_cost


class XTBCalculator:
    def __init__(self):
        try:
            self.calculator = import_module("tblite.interface").Calculator
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "delta_xtb requires tblite. Run uv sync --extra xtb"
            ) from exc
        self.policy = {
            "method": "GFN2-xTB",
            "backend": "tblite",
            "version": metadata.version("tblite"),
            "frontier": "closed_shell_v1",
        }

    def __call__(self, conf):
        if conf.unpaired:
            raise ValueError(
                "The closed-shell xTB baseline requires a closed-shell input"
            )
        angstrom_per_bohr = physical_constants["Bohr radius"][0] * 1e10
        calc = self.calculator(
            "GFN2-xTB",
            np.asarray(conf.z),
            np.asarray(conf.pos) / angstrom_per_bohr,
            charge=float(conf.charge),
            uhf=0,
        )
        calc.set("verbosity", 0)
        result = calc.singlepoint()
        energies = np.asarray(result.get("orbital-energies")).squeeze()
        occupations = np.asarray(result.get("orbital-occupations")).squeeze()
        if (
            energies.ndim != 1
            or occupations.shape != energies.shape
            or not np.isfinite(occupations).all()
            or not np.isfinite(energies).all()
        ):
            raise ValueError("Invalid closed-shell xTB orbital data")
        # GFN2 treats only valence electrons. Small thermal occupations need
        # not be integers, but the total is fixed by the closed-shell input.
        pairs = occupations.sum() / 2
        occupied = round(float(pairs))
        if abs(pairs - occupied) > 1e-5:
            raise ValueError("Nonintegral closed-shell xTB electron-pair count")
        if not 0 < occupied < len(energies) or np.any(np.diff(energies) < 0):
            raise ValueError("xTB returned invalid frontier orbitals")
        return (energies[occupied] - energies[occupied - 1]) * physical_constants[
            "Hartree energy in eV"
        ][0]


def baseline_table(smiles, threads, calculator=None):
    """Compute once per distinct input graph; persist independently of DFT labels."""
    if calculator is None:
        calculator = XTBCalculator()
    policy = {
        "conformer_policy_hash": POLICY_HASH,
        "calculator": calculator.policy,
        "threads": threads,
    }
    started, cpu = time.perf_counter(), time.process_time()
    gaps = {}
    with threadpool_limits(limits=threads):
        for smi in sorted(set(smiles)):
            gap = float(calculator(conformer(smi)))
            if not np.isfinite(gap) or gap < 0:
                raise ValueError(f"Invalid xTB baseline for {smi}")
            gaps[smi] = gap
    return {
        "policy": policy,
        "policy_hash": hashed(policy),
        "baseline_gap_ev": gaps,
        "cost": baseline_cost(
            len(gaps), time.perf_counter() - started, time.process_time() - cpu
        ),
    }
