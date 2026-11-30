"""
INLP-style starting subspace for the eraser (Phase 2), plus cached mean-pooling.

INLP (iterative nullspace projection, Ravfogel et al. 2020 -- verify the citation before using it):
    repeat: fit a linear classifier for each private attribute on the current data,
            add its direction(s) to the subspace, project those directions out of the data,
            until the classifier can no longer beat chance (or the budget k is used up).
The collected directions are orthonormal and ORDERED by importance, so the first k columns of the
result are a valid rank-k subspace for every k <= the number found.

Implementation notes
    - The linear classifier is a closed-form ridge regression on centered one-hot targets, which is
      fast and deterministic (no iterative solver); `ridge` is relative to the mean feature variance.
    - Works on token-AVERAGED features. Averaging commutes with a linear projection, so the result
      applies unchanged to every token.
    - NumPy + SciPy only.
"""
import os

import numpy as np
from scipy.stats import rankdata


def auroc_binary(y, s):
    """AUROC of scores s for the boolean labels y (rank / Mann-Whitney formulation)."""
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_scores(y, S):
    """AUROC from class scores S (n, C): binary uses column 1 vs 0, otherwise macro one-vs-rest."""
    y = np.asarray(y)
    if S.shape[1] == 2:
        return auroc_binary(y == 1, S[:, 1] - S[:, 0])
    return float(np.mean([auroc_binary(y == c, S[:, c]) for c in range(S.shape[1])]))


def ridge_fit(X, y, n_classes, ridge=1e-2):
    """Ridge-regression classifier on centered one-hot targets. X (n, d) must be centered.
    Returns W (d, n_classes); class scores are X @ W."""
    d = X.shape[1]
    Y = np.eye(n_classes)[np.asarray(y)]
    Y = Y - Y.mean(axis=0)
    G = X.T @ X
    lam = ridge * np.trace(G) / d
    return np.linalg.solve(G + lam * np.eye(d), X.T @ Y)


def directions_from_W(W, tol=1e-6):
    """Orthonormal basis of the column space of W (the directions the classifier uses)."""
    u, s, _ = np.linalg.svd(W, full_matrices=False)
    return u[:, : int((s > tol * s[0]).sum())]


def inlp_subspace(X, y, X_dev, y_dev, k_max, ridge=1e-2, stop_auroc=0.55, max_iter=400):
    """Collect up to k_max directions that carry the private attributes linearly.

    X, X_dev : (n, d) token-averaged features (train / held-out)
    y, y_dev : {attribute: int labels}
    An attribute is dropped once its held-out AUROC falls below `stop_auroc`.
    Returns (Q float32 (d, n_found), history list of dicts). n_found can be 0."""
    attrs = list(y)
    d = X.shape[1]
    mu = X.mean(axis=0)
    Xc = (X - mu).astype(np.float64)
    Xd = (X_dev - mu).astype(np.float64)
    n_classes = {a: int(max(np.max(y[a]), np.max(y_dev[a])) + 1) for a in attrs}
    active = set(attrs)
    Q = np.zeros((d, 0))
    history = []
    for it in range(max_iter):
        if not active or Q.shape[1] >= k_max:
            break
        cand = []
        for a in attrs:
            if a not in active:
                continue
            W = ridge_fit(Xc, y[a], n_classes[a], ridge)
            auc = auroc_scores(y_dev[a], Xd @ W)
            history.append({"iteration": it, "attribute": a, "dev_auroc": auc, "directions_so_far": int(Q.shape[1])})
            if auc < stop_auroc:
                active.discard(a)
            else:
                cand.append(directions_from_W(W))
        if not cand:
            break
        order = []  # round-robin over attributes, most important direction first
        for j in range(max(c.shape[1] for c in cand)):
            for c in cand:
                if j < c.shape[1]:
                    order.append(c[:, j])
        added = []
        for v in order:
            if Q.shape[1] + len(added) >= k_max:
                break
            for _ in range(2):  # orthogonalize twice against everything collected so far
                v = v - Q @ (Q.T @ v)
                if added:
                    A = np.stack(added, axis=1)
                    v = v - A @ (A.T @ v)
            n = np.linalg.norm(v)
            if n > 1e-6:
                added.append(v / n)
        if not added:
            break
        Qn = np.stack(added, axis=1)
        Q = np.concatenate([Q, Qn], axis=1)
        Xc -= (Xc @ Qn) @ Qn.T  # move to the nullspace of everything collected
        Xd -= (Xd @ Qn) @ Qn.T
    return Q.astype(np.float32), history


def cached_meanpool(mm, cache_path, chunk=64):
    """Token-averaged features (N, d) of a (N, tokens, d) memmap, cached next to the features."""
    if os.path.isfile(cache_path):
        x = np.load(cache_path)
        if x.shape[0] == len(mm):
            return x
    out = np.concatenate([mm[s:s + chunk].astype(np.float32).mean(axis=1) for s in range(0, len(mm), chunk)])
    np.save(cache_path, out)
    return out
