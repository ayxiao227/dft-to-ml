"""Exact fingerprint Jaccard plus a train-standardized descriptor RBF kernel."""

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.sparse import csr_matrix, hstack
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

from .resources import check_allocation


def check_kernel_fit(n, width, chunk_size, memory_mb):
    # Dense factorization, distance/similarity blocks and input workspace.
    check_allocation(
        16 * n * n + 64 * min(n, chunk_size) * n + 16 * n * width,
        memory_mb,
        "training Gram matrix",
    )


class MolecularKernel:
    """Equal-weight PSD kernels. Counts use weighted Jaccard (sum min / sum max)."""

    def __init__(self, n_desc, config, posterior=False):
        self.n_desc = n_desc
        self.count = config["representation"]["kind"] == "count"
        self.alpha = config["models"]["kernel_alpha"]
        self.memory_mb = config["resources"]["memory_mb"]
        self.chunk_size = config["acquisition"]["chunk_size"]
        self.posterior = posterior

    def _presence(self, fingerprint):
        matrix = csr_matrix(fingerprint)
        if not self.count:
            return matrix
        # Each threshold contributes one shared bit to min(query_count, train_count).
        # Counts above the training maximum still contribute to the query union.
        return hstack(
            [
                (matrix >= level).astype(np.float32)
                for level in range(1, self.max_count + 1)
            ],
            format="csr",
        )

    def _gram(self, x):
        desc = self.scaler.transform(x[:, : self.n_desc])
        fingerprint = x[:, self.n_desc :]
        intersection = (self._presence(fingerprint) @ self.fp.T).toarray()
        union = fingerprint.sum(axis=1, dtype=float)[:, None] + self.sums - intersection
        jaccard = np.divide(
            intersection, union, out=np.ones(union.shape), where=union != 0
        )
        squared_distance = cdist(desc, self.desc, metric="sqeuclidean")
        return 0.5 * (jaccard + np.exp(-squared_distance / self.n_desc))

    def fit(self, x, y):
        n = len(x)
        check_kernel_fit(n, x.shape[1], self.chunk_size, self.memory_mb)
        self.scaler = StandardScaler().fit(x[:, : self.n_desc])
        self.desc = self.scaler.transform(x[:, : self.n_desc])
        fp = x[:, self.n_desc :]
        if self.count:
            self.max_count = max(1, int(fp.max()))
            check_allocation(
                32 * (int(fp.sum(dtype=float)) + self.max_count * (n + fp.shape[1])),
                self.memory_mb,
                "count fingerprint kernel workspace",
            )
        self.fp = self._presence(fp)
        self.sums = fp.sum(axis=1, dtype=float)
        kernel = np.empty((n, n), dtype=float, order="F")
        for start in range(0, n, self.chunk_size):
            rows = slice(start, start + self.chunk_size)
            kernel[rows] = self._gram(x[rows])
        kernel.flat[:: n + 1] += self.alpha
        factor = cholesky(kernel, lower=True, overwrite_a=True)
        self.mean = float(np.mean(y))
        centered = np.asarray(y, dtype=float) - self.mean
        self.weights = cho_solve((factor, True), centered)
        if self.posterior:
            self.factor = factor
            # Empirical Bayes covariance amplitude from committed training labels (eV²).
            self.signal_variance = max(float(centered @ self.weights / n), 1e-12)
        return self

    def predict(self, x, return_std=False):
        means, stds = [], []
        for start in range(0, len(x), self.chunk_size):
            block = x[start : start + self.chunk_size]
            check_allocation(
                64 * len(block) * len(self.weights) + 16 * block.size,
                self.memory_mb,
                "prediction Gram matrix",
            )
            kernel = self._gram(block)
            means.extend(kernel @ self.weights + self.mean)
            if return_std:
                solved = solve_triangular(self.factor, kernel.T, lower=True)
                latent = np.maximum(0.0, 1.0 - np.einsum("ij,ij->j", solved, solved))
                stds.extend(np.sqrt(self.signal_variance * latent))
        return (
            (np.asarray(means), np.asarray(stds)) if return_std else np.asarray(means)
        )
