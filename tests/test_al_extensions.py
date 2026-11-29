"""Input-only models, memory preflights and versioned representation contracts."""

import copy
import json
import resource
import sys
import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from test_al_models_acquisition import small_config
from test_al_state import fixture

from src.active_learning import acquisition, models
from src.active_learning.artifacts import atomic_write
from src.active_learning.baselines import baseline_table
from src.active_learning.config import validate
from src.active_learning.conformers import ConformerError, conformer
from src.active_learning.experiment import initialize, read_features
from src.active_learning.features import FingerprintRows, featurize
from src.active_learning.finalization import finalize
from src.active_learning.kernels import MolecularKernel
from src.active_learning.records import MolecularRecord
from src.active_learning.resources import check_allocation, memory_limit
from src.active_learning.runner import run
from src.active_learning.state import Store
from src.descriptors import FeatureError, input_features_v3
from src.feature_registry import INPUT_FEATURES, INPUT_FEATURES_V3

HAS_NEURAL = all(find_spec(name) for name in ("torch", "torch_geometric"))


def molecules():
    return [
        MolecularRecord.create("synthetic", str(i), s, "a" * 64)
        for i, s in enumerate(["C", "CC", "CCC", "CCCC", "CCO", "C=O"])
    ]


class ExtendedChemistry(unittest.TestCase):
    def test_v3_conjugation_charges_and_undefined_descriptors(self):
        for smi, size in [("C=CC=CCC=CC=C", 4), ("C=CC=CC=C", 6), ("CC", 0)]:
            desc, _ = input_features_v3(smi)
            self.assertEqual(list(desc), INPUT_FEATURES_V3)
            self.assertEqual(desc["max_conj_component_atoms"], size)
            self.assertTrue(np.isfinite(list(desc.values())).all())
            self.assertEqual(
                desc["MaxAbsPartialCharge"],
                max(abs(desc["MaxPartialCharge"]), abs(desc["MinPartialCharge"])),
            )
        for smi in ("bad", "", "[U]"):
            with self.assertRaises(FeatureError):
                input_features_v3(smi)
        with (
            patch("src.descriptors.Descriptors.MinEStateIndex", return_value=np.nan),
            self.assertRaises(FeatureError),
        ):
            input_features_v3("CC")

    def test_versions_memmaps_and_count_isolation(self):
        config = small_config()
        with tempfile.TemporaryDirectory() as tmp:
            settings = dict(config["representation"], version="input_2d_v3")
            features, _, _ = featurize(
                molecules(), dict(settings, kind="count"), array_dir=tmp
            )
            bits, _, _ = featurize(molecules(), settings)
            self.assertIsInstance(features.x, np.memmap)
            self.assertIsInstance(features.binary, np.memmap)
            self.assertEqual(features.x.dtype, np.float32)
            self.assertEqual(features.binary.dtype, np.uint8)
            np.testing.assert_array_equal(features.binary, bits.binary)
            self.assertGreater(features.x[:, len(INPUT_FEATURES_V3) :].max(), 1)
            self.assertEqual(
                features.names[: len(INPUT_FEATURES)], tuple(INPUT_FEATURES)
            )
            with self.assertRaises(FeatureError):
                replace(features, version="input_2d_v2")
            for name in (
                "gap_ev",
                "source_record_id",
                "optimized_smiles",
                "protocol_id",
            ):
                with self.assertRaises(FeatureError):
                    replace(features, names=(name, *features.names[1:]))

    def test_conformer_reembedding_and_failure(self):
        a = conformer("CCO")
        self.assertIs(conformer("CCO"), a)
        conformer.cache_clear()
        self.assertEqual(conformer("CCO"), a)
        self.assertEqual(len(a.z), 9)
        with (
            patch(
                "src.active_learning.conformers.AllChem.EmbedMolecule", return_value=-1
            ),
            self.assertRaises(ConformerError),
        ):
            conformer("NCC")
        with self.assertRaises(ConformerError):
            conformer("CCO", "different-policy")


class ExtendedModels(unittest.TestCase):
    def test_models_acquisition_posterior_and_chunks(self):
        config = small_config()
        config["models"].update(
            extra_evaluators=["hist_gradient_boosting", "tanimoto_krr"],
            uncertainty_source="tanimoto_gp",
        )
        config["acquisition"]["chunk_size"] = 2
        f, _, _ = featurize(molecules(), config["representation"])
        labels = {"0": 1.0, "1": 2.0, "2": 3.0, "3": 2.5}
        b = models.fit(f, labels, config, 0, 1)
        evaluators = b["evaluators"]
        self.assertIsInstance(evaluators["ridge"][1], RidgeCV)
        np.testing.assert_allclose(evaluators["ridge"][1].alphas, np.logspace(0, 5, 21))
        self.assertIsInstance(
            evaluators["hist_gradient_boosting"], HistGradientBoostingRegressor
        )
        self.assertTrue(evaluators["rf"].bootstrap)
        self.assertEqual(evaluators["rf"].max_features, 0.3)
        config_rf = copy.deepcopy(config)
        config_rf["models"].update(
            downstream_bootstrap=False, downstream_max_features=0.9
        )
        self.assertFalse(models.forest(config_rf, 3).bootstrap)
        self.assertEqual(models.forest(config_rf, 3).max_features, 0.9)
        p = models.predict(b, f, f.ids, 1)
        gp = evaluators["tanimoto_gp"]
        train = f.rows(sorted(labels))
        g = gp._gram(train)
        cross = gp._gram(f.x)
        inv = np.linalg.inv(g + gp.alpha * np.eye(len(labels)))
        expected_var = gp.signal_variance * (1.0 - np.diag(cross @ inv @ cross.T))
        np.testing.assert_allclose(
            np.square(p["uncertainty"]), expected_var, atol=1e-10
        )
        np.testing.assert_allclose(
            models.predict(b, f, f.ids, 100, uncertainty_only=True), p["uncertainty"]
        )
        sizes = []
        original = gp._gram

        def check_chunk(x):
            sizes.append(len(x))
            return original(x)

        with patch.object(gp, "_gram", check_chunk):
            chunked = models.predict(b, f, f.ids, 100)
        self.assertEqual(sizes, [2, 2, 2])
        repeated = models.predict(models.fit(f, labels, config, 0, 1), f, f.ids)
        for key in p:
            np.testing.assert_allclose(p[key], chunked[key])
            np.testing.assert_allclose(p[key], repeated[key])

    def test_exact_weighted_jaccard_and_empty_union(self):
        c = small_config()
        c["representation"]["kind"] = "count"
        x = np.array([[0, 2, 1], [0, 1, 2], [0, 0, 0]], dtype=np.float32)
        model = MolecularKernel(1, c).fit(x, [1, 2, 3])
        np.testing.assert_allclose(
            model._gram(x), [[1, 0.75, 0.5], [0.75, 1, 0.5], [0.5, 0.5, 1]]
        )

    def test_density_uses_chunked_full_pool_sample(self):
        c = small_config()
        f, _, _ = featurize(molecules(), c["representation"])
        c["acquisition"].update(chunk_size=2, density_sample_size=6, beta=2)
        get = FingerprintRows.__getitem__

        def bounded(view, key):
            out = get(view, key)
            if out.ndim == 2:
                self.assertLessEqual(len(out), 2)
            return out

        def score(ids):
            return np.array([int(i) + 1 for i in ids])

        with patch.object(FingerprintRows, "__getitem__", bounded):
            rows, meta = acquisition.select(
                "density_uncertainty", f.ids, [], f, 3, c, 0, 1, score
            )
            self.assertEqual(
                (rows, meta),
                acquisition.select(
                    "density_uncertainty", f.ids[::-1], [], f, 3, c, 0, 1, score
                ),
            )
        similarities = np.array(
            [1 - acquisition.distances(f.binary, ref, 100) for ref in f.binary]
        ).mean(axis=0)
        weights = score(f.ids) * similarities**2
        self.assertEqual(
            [r["source_record_id"] for r in rows],
            [f.ids[i] for i in np.argsort(-weights, kind="stable")[:3]],
        )
        for row in rows:
            self.assertAlmostEqual(
                row["acquisition_score"], weights[int(row["source_record_id"])]
            )

    def test_memory_and_strict_options(self):
        c = small_config()
        c["resources"]["memory_mb"] = 16
        with self.assertRaisesRegex(ValueError, "Gram matrix.*memory budget"):
            MolecularKernel(1, c).fit(
                np.zeros((2000, 2), dtype=np.float32), np.ones(2000)
            )
        with (
            patch("src.active_learning.resources._available_ram", return_value=[100]),
            self.assertRaisesRegex(ValueError, "cgroup"),
        ):
            check_allocation(101, 32, "test")
        for section, key, value in [
            ("models", "uncertainty_source", "schnet"),
            ("models", "kernel_alpha", float("inf")),
            ("acquisition", "beta", -1),
            ("resources", "enforce_os_limit", 1),
            ("representation", "version", "future"),
            ("models", "extra_evaluators", ["bad"]),
        ]:
            bad = copy.deepcopy(c)
            bad[section][key] = value
            with self.assertRaises(ValueError):
                validate(bad)

    @unittest.skipUnless(sys.platform == "linux", "Linux RLIMIT_DATA")
    def test_data_limit_scoped(self):
        with (
            patch(
                "resource.getrlimit",
                return_value=(resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            ),
            patch("resource.setrlimit") as setter,
        ):
            with memory_limit({"memory_mb": 32, "enforce_os_limit": True}):
                setter.assert_called_once_with(
                    resource.RLIMIT_DATA, (32 * 1024**2, resource.RLIM_INFINITY)
                )
            setter.assert_called_with(
                resource.RLIMIT_DATA, (resource.RLIM_INFINITY, resource.RLIM_INFINITY)
            )

    def test_delta_experiment_reconstruction_resume_and_provenance(self):
        class MockCalculator:
            policy = {"method": "atom-count-mock-v1"}

            def __call__(self, conf):
                return len(conf.z) / 10

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = fixture(root)
            c["task_mode"] = "delta_xtb"
            c["acquisition"]["strategies"] = ["density_uncertainty"]
            c["models"]["uncertainty_source"] = "tanimoto_gp"
            c["representation"]["version"] = "input_2d_v3"
            path = initialize(c, root / "al", baseline_calculator=MockCalculator())
            with Store(path) as s:
                run(s)
                finalize(s)
                f = read_features(s)
                self.assertEqual(
                    s.meta("baseline_cost")["unique_input_molecules"], len(f.ids)
                )
                for cp in s.rows("SELECT * FROM checkpoints"):
                    meta = json.loads(cp["metadata"])
                    self.assertGreater(meta["peak_rss_kib"], 0)
                    rows = json.loads((path / cp["predictions"]).read_text())
                    training = s.rows(
                        "SELECT l.id,l.value FROM labels l JOIN attempts a USING(repeat,strategy,id,attempt) WHERE a.round<=?",
                        (cp["round"],),
                    )
                    delta = np.mean(
                        [r["value"] - f.offsets([r["id"]])[0] for r in training]
                    )
                    for row in rows:
                        if row["evaluator"] == "mean":
                            self.assertAlmostEqual(
                                row["predicted_gap_ev"],
                                delta + f.offsets([row["source_record_id"]])[0],
                            )
                        elif row["evaluator"] == "tanimoto_gp":
                            self.assertIsNotNone(row["uncertainty_ev"])
            (path / "baseline.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Artifact hash"):
                with Store(path):
                    pass

    def test_missing_optional_dependencies(self):
        c = small_config()
        c["models"]["extra_evaluators"] = ["evidential_mpnn"]
        f, _, _ = featurize(molecules(), c["representation"])
        if not HAS_NEURAL:
            with self.assertRaisesRegex(RuntimeError, "uv sync --extra nn"):
                models.fit(f, {"0": 2.0, "1": 3.0}, c, 0, 0)
        with (
            patch(
                "src.active_learning.baselines.import_module", side_effect=ImportError()
            ),
            self.assertRaisesRegex(RuntimeError, "--extra xtb"),
        ):
            baseline_table(["C"], 1)


@unittest.skipUnless(HAS_NEURAL, "requires torch/torch_geometric")
class NeuralModels(unittest.TestCase):
    def check_network(self, kind):
        c = small_config()
        c["models"].update(extra_evaluators=[kind], nn_epochs=1, nn_batch_size=2)
        if kind == "evidential_mpnn":
            c["models"]["uncertainty_source"] = kind
        f, _, _ = featurize(molecules(), c["representation"])
        labels = {"0": 1.0, "1": 2.0, "2": 3.0}
        b = models.fit(f, labels, c, 0, 0)
        p = models.predict(b, f, f.ids)
        again = models.predict(models.fit(f, labels, c, 0, 0), f, f.ids)
        np.testing.assert_allclose(p[kind], again[kind])
        if kind == "evidential_mpnn":
            self.assertTrue(np.all(np.asarray(p["uncertainty"]) > 0))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pkl"
            sha = atomic_write(path, models.serialize(b))
            restored = models.load(path, sha, c, f.settings_hash)
            np.testing.assert_allclose(
                models.predict(restored, f, f.ids)[kind], p[kind]
            )

    def test_evidential_mpnn(self):
        self.check_network("evidential_mpnn")

    def test_schnet(self):
        self.check_network("schnet")
