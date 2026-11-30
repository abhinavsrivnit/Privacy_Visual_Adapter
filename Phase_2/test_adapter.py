"""
Unit tests for Phase 2. Run:  python test_adapter.py
The NumPy tests run anywhere; the torch tests are skipped if torch is not installed.
"""
import numpy as np

from inlp import auroc_binary, auroc_scores, inlp_subspace, ridge_fit
from subspace_utils import build_subspace, class_mean_directions, interleave, probe_directions

try:
    import torch
    from adapter import AdversarialVisualAdapter, NaiveResidualAdapter, SubspaceEraser
except ImportError:
    torch = None


def _toy_features(n=600, d=64, seed=0):
    rng = np.random.default_rng(seed)
    y2 = rng.integers(0, 2, n)
    y4 = rng.integers(0, 4, n)
    x = rng.normal(size=(n, d))
    x[:, 0] += 3 * (y2 * 2 - 1)           # attribute A lives on axis 0
    x[:, 1] += 3 * (y4 - 1.5)             # attribute B lives on axis 1
    x[:, 2] += 2 * (y4 == 3)              # and a bit on axis 2
    return x, y2, y4


# ------------------------------ NumPy tests ------------------------------
def test_class_mean_directions_rank():
    x, y2, y4 = _toy_features()
    assert class_mean_directions(x, y2).shape[1] == 1      # 2 classes -> 1 direction
    assert class_mean_directions(x, y4).shape[1] == 3      # 4 classes -> 3 directions


def test_class_mean_direction_finds_signal():
    x, y2, _ = _toy_features()
    v = class_mean_directions(x, y2)[:, 0]
    assert abs(v[0]) > 0.9, "direction should point along the axis that carries attribute A"


def test_build_subspace_orthonormal_and_padded():
    x, y2, y4 = _toy_features()
    blocks = [interleave([class_mean_directions(x, y2), class_mean_directions(x, y4)])]
    q, n_data = build_subspace(blocks, k=10, d=64)
    assert q.shape == (64, 10) and n_data == 4
    assert np.allclose(q.T @ q, np.eye(10), atol=1e-5)


def test_build_subspace_contains_directions_and_skips_duplicates():
    x, y2, _ = _toy_features()
    v = class_mean_directions(x, y2)
    q, n_data = build_subspace([v, v, v], k=5, d=64)    # duplicates must be dropped
    assert n_data == 1
    assert np.allclose(q @ (q.T @ v), v, atol=1e-5), "the data direction must lie inside the subspace"


def test_probe_directions_shape_and_orthonormal():
    rng = np.random.default_rng(1)
    w, g = rng.normal(size=(16, 64)), rng.uniform(0.5, 1.5, 64)
    p = probe_directions(w, g, r=8)
    assert p.shape == (64, 8) and np.allclose(p.T @ p, np.eye(8), atol=1e-8)


# ------------------------------ INLP tests (NumPy) ------------------------------
def _correlated_data(n=1600, d=48, seed=0, signal=1.0):
    """Anisotropic noise, so one linear direction is not enough to remove the label."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) * (0.9 ** np.arange(d))[None, :]
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, d)) @ A.T
    X += (2 * y - 1)[:, None] * signal * rng.normal(size=d)[None, :]
    return X, y


def test_auroc_binary_matches_bruteforce():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 80)
    s = rng.normal(size=80) + y
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
    assert abs(auroc_binary(y, s) - brute) < 1e-9


def test_inlp_removes_linear_signal():
    X, y = _correlated_data()
    Xtr, ytr, Xdv, ydv = X[:1000], y[:1000], X[1000:], y[1000:]
    Q, hist = inlp_subspace(Xtr, {"a": ytr}, Xdv, {"a": ydv}, k_max=40, stop_auroc=0.55)
    assert 1 <= Q.shape[1] <= 40
    assert np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-5), "directions must be orthonormal"
    assert hist[0]["dev_auroc"] > 0.8, "the raw data must start out linearly separable"
    Xe = X - (X @ Q) @ Q.T                       # erase, then re-fit a fresh linear classifier
    mu = Xe[:1000].mean(0)
    W = ridge_fit(Xe[:1000] - mu, ytr, 2)
    assert auroc_scores(ydv, (Xe[1000:] - mu) @ W) < 0.62, "linear leak should be near chance after INLP"


def test_inlp_returns_nothing_when_no_signal():
    X, y = _correlated_data(signal=0.0)
    Q, _ = inlp_subspace(X[:1000], {"a": y[:1000]}, X[1000:], {"a": y[1000:]}, k_max=10, stop_auroc=0.6)
    assert Q.shape[1] == 0


def test_inlp_prefix_is_valid_subspace():
    X, y = _correlated_data()
    Q, _ = inlp_subspace(X[:1000], {"a": y[:1000]}, X[1000:], {"a": y[1000:]}, k_max=40)
    k = max(1, Q.shape[1] // 2)
    assert np.allclose(Q[:, :k].T @ Q[:, :k], np.eye(k), atol=1e-5)


# ------------------------------ torch tests ------------------------------
def _randomize_bottleneck(adapter):
    torch.nn.init.normal_(adapter.bottleneck.up.weight, std=0.5)   # make the bottleneck matter


def test_eraser_projects_out_subspace():
    ad = AdversarialVisualAdapter(d=64, k=8)
    v = torch.randn(3, 5, 64)
    q = ad.eraser.basis()
    assert torch.allclose(q.T @ q, torch.eye(8), atol=1e-5)
    assert (ad.erase(v) @ q).abs().max() < 1e-4
    assert torch.allclose(ad.erase(ad.erase(v)), ad.erase(v), atol=1e-4), "projection must be idempotent"


def test_starts_close_to_erased_identity():
    ad = AdversarialVisualAdapter(d=64, k=8)
    v = torch.randn(2, 5, 64)
    rel = (ad(v) - ad.erase(v)).norm() / ad.erase(v).norm()
    assert rel < 0.05, f"bottleneck should start near zero, got relative size {rel:.3f}"


def test_private_direction_cannot_pass_through_adapter():
    ad = AdversarialVisualAdapter(d=64, k=8)
    _randomize_bottleneck(ad)
    v = torch.randn(2, 5, 64)
    u = ad.eraser.basis()[:, 0]
    assert torch.allclose(ad(v), ad(v + 5 * u), atol=1e-4), "output must ignore the erased direction"


def test_naive_residual_lets_it_through():
    ad = NaiveResidualAdapter(d=64)
    _randomize_bottleneck(ad)
    v = torch.randn(2, 5, 64)
    u = torch.randn(64); u = u / u.norm()
    assert (ad(v + 5 * u) - ad(v)).abs().max() > 1.0


def test_project_output_option():
    ad = AdversarialVisualAdapter(d=64, k=8, project_output=True)
    _randomize_bottleneck(ad)
    q = ad.eraser.basis()
    assert (ad(torch.randn(2, 5, 64)) @ q).abs().max() < 1e-3


def test_gradients_reach_eraser_and_bottleneck():
    ad = AdversarialVisualAdapter(d=64, k=8)
    ad(torch.randn(4, 5, 64)).pow(2).mean().backward()
    for name, p in ad.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"no/invalid gradient for {name}"


def test_init_is_respected():
    x, y2, y4 = _toy_features()
    q, _ = build_subspace([interleave([class_mean_directions(x, y2), class_mean_directions(x, y4)])], k=6, d=64)
    ad = AdversarialVisualAdapter(d=64, k=6, init=q)
    d_axis0 = torch.zeros(64); d_axis0[0] = 1
    assert (ad.eraser.basis().T @ d_axis0).norm() > 0.9, "axis 0 (attribute A) should lie in the subspace"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    torch_tests = {"test_eraser_projects_out_subspace", "test_starts_close_to_erased_identity",
                   "test_private_direction_cannot_pass_through_adapter", "test_naive_residual_lets_it_through",
                   "test_project_output_option", "test_gradients_reach_eraser_and_bottleneck", "test_init_is_respected"}
    failed = 0
    for name, fn in tests:
        if name in torch_tests and torch is None:
            print(f"SKIP {name} (torch not installed)")
            continue
        try:
            fn(); print(f"ok   {name}")
        except Exception as e:
            failed += 1; print(f"FAIL {name}: {e!r}")
    print("\nall passed" if not failed else f"\n{failed} FAILED")
    raise SystemExit(1 if failed else 0)
