"""IVF-PQ cluster index built from scratch with NumPy CPU ops.

Coarse quantizer: spherical k-means (inner-product assignment) over unit vectors.
Fine quantizer: product quantization of residuals x - centroid, m subspaces,
2**nbits centroids each. Search scans nprobe lists with asymmetric distance
computation (ADC) lookup tables.
"""
import numpy as np


def _kmeans_plusplus(x, k, rng):
    centers = np.empty((k, x.shape[1]), dtype=np.float32)
    centers[0] = x[rng.integers(len(x))]
    closest = ((x - centers[0]) ** 2).sum(1)
    for j in range(1, k):
        total = float(closest.sum())
        idx = rng.choice(len(x), p=closest / total) if total > 0 else rng.integers(len(x))
        centers[j] = x[idx]
        closest = np.minimum(closest, ((x - centers[j]) ** 2).sum(1))
    return centers


def _kmeans(x, k, rng, iters=25):
    centers = _kmeans_plusplus(x, k, rng)
    eye = np.eye(k, dtype=np.float32)
    labels = np.zeros(len(x), dtype=np.int64)
    for _ in range(iters):
        dist = (centers ** 2).sum(1)[None, :] - 2.0 * (x @ centers.T)
        labels = dist.argmin(1)
        sums = eye[labels].T @ x
        counts = np.bincount(labels, minlength=k)
        centers = sums / np.maximum(counts, 1)[:, None]
        empty = np.flatnonzero(counts == 0)
        if len(empty):
            centers[empty] = x[rng.choice(len(x), len(empty), replace=False)]
    labels = ((centers ** 2).sum(1)[None, :] - 2.0 * (x @ centers.T)).argmin(1)
    return centers.astype(np.float32), labels


def _spherical_kmeans(x, k, rng, iters=25):
    centers = x[rng.choice(len(x), k, replace=False)].copy()
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    labels = np.zeros(len(x), dtype=np.int64)
    for _ in range(iters):
        labels = (x @ centers.T).argmax(1)
        for j in range(k):
            members = x[labels == j]
            centers[j] = members.mean(0) if len(members) else x[rng.integers(len(x))]
        centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    labels = (x @ centers.T).argmax(1)
    return centers.astype(np.float32), labels


class Index:
    def __init__(self, vectors, nlist=64, m=96, nbits=8, seed=42, iters=25):
        x = np.ascontiguousarray(vectors, dtype=np.float32)
        n, dim = x.shape
        if dim % m:
            raise ValueError("m must divide the vector dimension")
        self.nlist, self.m, self.nbits = nlist, m, nbits
        self.dsub = dim // m
        self.ksub = 1 << nbits
        rng = np.random.default_rng(seed)

        self.centroids, labels = _spherical_kmeans(x, min(nlist, n), rng, iters)
        residuals = x - self.centroids[labels]

        self.codebooks = np.empty((m, self.ksub, self.dsub), dtype=np.float32)
        self.codes = np.empty((n, m), dtype=np.uint8)
        for j in range(m):
            sub = np.ascontiguousarray(residuals[:, j * self.dsub:(j + 1) * self.dsub])
            book, sub_labels = _kmeans(sub, self.ksub, rng, iters)
            self.codebooks[j] = book
            self.codes[:, j] = sub_labels.astype(np.uint8)

        order = np.argsort(labels, kind="stable")
        counts = np.bincount(labels, minlength=len(self.centroids))
        self.ids = order.astype(np.int32)
        self.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self._sub_idx = np.arange(m)

    def search(self, query, k, nprobe=4):
        if k <= 0:
            return []
        q = np.asarray(query, dtype=np.float32)
        sims = self.centroids @ q
        probe = np.argsort(-sims, kind="stable")[:min(nprobe, len(self.centroids))]
        qm = q.reshape(self.m, self.dsub)
        # IP scoring: q.x = q.c + q.r, so the ADC table uses q itself (not q - c).
        table = np.einsum("jd,jkd->jk", qm, self.codebooks)
        id_parts, score_parts = [], []
        for c in probe:
            lo, hi = self.offsets[c], self.offsets[c + 1]
            if lo == hi:
                continue
            members = self.ids[lo:hi]
            scores = float(sims[c]) + table[self._sub_idx, self.codes[members]].sum(1)
            id_parts.append(members)
            score_parts.append(scores)
        if not id_parts:
            return []
        ids = np.concatenate(id_parts)
        scores = np.concatenate(score_parts)
        k = min(k, len(ids))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return ids[top].tolist()

    def index_bytes(self):
        """Serialized size of centroids, codebooks, PQ codes and inverted lists.
        Input vectors are not needed at search time and are not counted."""
        return (self.centroids.nbytes + self.codebooks.nbytes +
                self.codes.nbytes + self.ids.nbytes + self.offsets.nbytes)