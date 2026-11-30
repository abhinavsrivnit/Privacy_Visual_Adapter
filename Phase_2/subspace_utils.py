"""
NumPy-only helpers for choosing the starting subspace Ws of the eraser (Phase 2).
No torch import, so they can be tested anywhere (see test_adapter.py).

Ws must be a (d x k) matrix with orthonormal columns. A good start points it at directions that
already carry the private attributes:
    class_mean_directions : directions along which the classes of one attribute differ most
    probe_directions      : dominant directions of the trained Hacker's first layer
    build_subspace        : stack the directions in priority order, drop dependent ones, pad with
                            random directions up to rank k
"""
import numpy as np


def class_mean_directions(feats, y, tol=1e-6):
    """Orthonormal directions spanned by the (weighted) class means. feats (N, d), y (N,).
    Returns (d, r) with r <= (number of classes - 1)."""
    feats = np.asarray(feats, dtype=np.float64)
    y = np.asarray(y)
    grand = feats.mean(axis=0)
    rows = []
    for c in np.unique(y):
        m = y == c
        rows.append(np.sqrt(m.sum()) * (feats[m].mean(axis=0) - grand))  # weights make rank C-1
    _, s, vt = np.linalg.svd(np.stack(rows), full_matrices=False)
    r = int((s > tol * s[0]).sum())
    return vt[:r].T


def probe_directions(proj_weight, norm_weight, r):
    """Top-r right singular vectors of the probe's first linear layer (with the LayerNorm gain
    folded in). proj_weight (d_model, d_in), norm_weight (d_in,). Returns (d_in, <=r)."""
    w = np.asarray(proj_weight, np.float64) * np.asarray(norm_weight, np.float64)[None, :]
    _, _, vt = np.linalg.svd(w, full_matrices=False)
    return vt[:r].T


def interleave(blocks):
    """Round-robin the columns of several (d, r_i) blocks: b1[:,0], b2[:,0], ..., b1[:,1], ..."""
    cols = []
    for j in range(max(b.shape[1] for b in blocks)):
        for b in blocks:
            if j < b.shape[1]:
                cols.append(b[:, j])
    return np.stack(cols, axis=1)


def build_subspace(blocks, k, d, seed=0, tol=1e-4):
    """Orthonormalize the columns of `blocks` in order (Gram-Schmidt), skipping columns that are
    (nearly) dependent on earlier ones, stop at k, then pad with random directions.
    Returns (Q float32 (d, k), number of columns that came from data)."""
    assert k <= d, "k cannot exceed the embedding dimension"
    rng = np.random.default_rng(seed)
    Q = np.zeros((d, 0))

    def try_add(v):
        nonlocal Q
        n0 = np.linalg.norm(v)
        if n0 == 0:
            return
        for _ in range(2):  # twice, for numerical stability
            v = v - Q @ (Q.T @ v)
        n1 = np.linalg.norm(v)
        if n1 > tol * n0:
            Q = np.concatenate([Q, (v / n1)[:, None]], axis=1)

    for B in blocks:
        for j in range(B.shape[1]):
            if Q.shape[1] >= k:
                break
            try_add(B[:, j])
    n_data = Q.shape[1]
    while Q.shape[1] < k:
        try_add(rng.standard_normal(d))
    return Q.astype(np.float32), n_data
