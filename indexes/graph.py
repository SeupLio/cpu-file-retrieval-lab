"""HNSW graph index (Malkov & Yashunin, 2016) built from scratch with NumPy CPU ops.

Similarity is the inner product of unit vectors; internal distances are its negation.
"""
import heapq
import math

import numpy as np


class Index:
    def __init__(self, vectors, M=16, efConstruction=100, seed=42):
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        n = len(self.vectors)
        self.M = M
        self.M0 = 2 * M
        self.efConstruction = efConstruction
        self.mL = 1.0 / math.log(M) if M > 1 else 1.0
        self.adj = [None] * n
        self.entry = -1
        self.top = -1
        rng = np.random.default_rng(seed)
        levels = np.floor(-np.log(np.maximum(rng.random(n), 1e-12)) * self.mL).astype(np.int64)

        for i in range(n):
            level = int(levels[i])
            self.adj[i] = [[] for _ in range(level + 1)]
            if self.entry < 0:
                self.entry, self.top = i, level
                continue
            q = self.vectors[i]
            ep = [self.entry]
            for lc in range(self.top, level, -1):
                ep = [self._search_layer(q, ep, 1, lc)[0][1]]
            for lc in range(min(level, self.top), -1, -1):
                found = self._search_layer(q, ep, self.efConstruction, lc)
                neighbors = self._select_neighbors(q, found, self.M)
                self.adj[i][lc] = neighbors
                m_max = self.M0 if lc == 0 else self.M
                for j in neighbors:
                    links = self.adj[j][lc]
                    links.append(i)
                    if len(links) > m_max:
                        qj = self.vectors[j]
                        dists = -(self.vectors[links] @ qj)
                        cand = [(float(d), t) for d, t in zip(dists, links)]
                        self.adj[j][lc] = self._select_neighbors(qj, cand, m_max)
                ep = [t for _, t in found]
            if level > self.top:
                self.entry, self.top = i, level

    def _search_layer(self, q, entry_points, ef, layer):
        """Beam search on one layer; returns a list of (distance, node) pairs."""
        X, adj = self.vectors, self.adj
        visited = set(entry_points)
        dists = -(X[list(entry_points)] @ q)
        candidates = [(float(d), t) for d, t in zip(dists, entry_points)]
        heapq.heapify(candidates)
        results = [(-d, t) for d, t in candidates]
        heapq.heapify(results)
        while candidates:
            dc, c = heapq.heappop(candidates)
            if len(results) >= ef and dc > -results[0][0]:
                break
            fresh = [t for t in adj[c][layer] if t not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            nd = -(X[fresh] @ q)
            worst = -results[0][0]
            for t, d in zip(fresh, nd):
                d = float(d)
                if len(results) < ef or d < worst:
                    heapq.heappush(candidates, (d, t))
                    heapq.heappush(results, (-d, t))
                    if len(results) > ef:
                        heapq.heappop(results)
                        worst = -results[0][0]
        return [(-nd, t) for nd, t in results]

    def _select_neighbors(self, q, candidates, m):
        """Heuristic of Algorithm 4: keep candidates closer to q than to any kept
        neighbor, then fill remaining slots with the closest discarded ones."""
        ranked = sorted(candidates)
        if len(ranked) <= m:
            return [t for _, t in ranked]
        ids = [t for _, t in ranked]
        sims = self.vectors[ids] @ self.vectors[ids].T
        kept, kept_pos, discarded = [], [], []
        for pos, (d, t) in enumerate(ranked):
            if len(kept) >= m:
                break
            if all(sims[pos, s] < -d for s in kept_pos):
                kept.append(t)
                kept_pos.append(pos)
            else:
                discarded.append(t)
        if len(kept) < m:
            kept.extend(discarded[:m - len(kept)])
        return kept

    def search(self, query, k, efSearch=128):
        if self.entry < 0 or k <= 0:
            return []
        q = np.asarray(query, dtype=np.float32)
        k = min(k, len(self.vectors))
        ep = [self.entry]
        for lc in range(self.top, 0, -1):
            ep = [self._search_layer(q, ep, 1, lc)[0][1]]
        found = self._search_layer(q, ep, max(efSearch, k), 0)
        found.sort()
        return [t for _, t in found[:k]]

    def index_bytes(self):
        """Compact serialized size of the graph: 4 bytes per directed edge plus
        4 bytes per node level. Input vectors are shared and not counted."""
        edges = sum(len(links) for node in self.adj if node for links in node)
        return 4 * edges + 4 * len(self.vectors)