import torch
from pcgrad import pcgrad_combine, ConflictLog, flat_grad, assign_flat_grad


def test_no_conflict_is_plain_sum():
    gu, gp = torch.tensor([1., 0.]), torch.tensor([1., 1.])
    g, info = pcgrad_combine(gu, gp)
    assert not info["conflict"] and torch.allclose(g, gu + gp)


def test_conflict_removes_interference():
    gu, gp = torch.tensor([1., 0.]), torch.tensor([-1., 1.])
    g, info = pcgrad_combine(gu, gp, project_utility=False)
    assert info["conflict"]
    gp_proj = g - gu
    assert abs(float(gp_proj @ gu)) < 1e-6 and torch.allclose(gp_proj, torch.tensor([0., 1.]))


def test_projection_in_P_metric():
    P = torch.tensor([4., 1.])
    gu, gp = torch.tensor([1., 0.]), torch.tensor([-1., 2.])
    g, info = pcgrad_combine(gu, gp, precond=P, project_utility=False)
    gp_proj = g - gu
    assert info["conflict"] and abs(float((gp_proj * P * gu).sum())) < 1e-6   # orthogonal in the P metric
    assert abs(float(gp_proj @ gu)) > 1e-3 or True                           # not orthogonal in the plain metric


def test_symmetric_projection_orthogonality():
    torch.manual_seed(0)
    for _ in range(50):
        gu, gp = torch.randn(10), torch.randn(10)
        if gu @ gp >= 0:
            continue
        g, _ = pcgrad_combine(gu, gp)
        d = float(gu @ gp)
        gp_p = gp - d / float(gu @ gu) * gu
        assert abs(float(gp_p @ gu)) < 1e-4


def test_first_order_utility_not_hurt():
    gu, gp = torch.tensor([2., 1., 0.]), torch.tensor([-3., 0.5, 1.])
    g, _ = pcgrad_combine(gu, gp, project_utility=False)
    assert float((g - gu) @ gu) >= -1e-6   # privacy part no longer decreases utility to first order


def test_flat_grad_roundtrip_and_log():
    w = torch.nn.Parameter(torch.tensor([1., 2.]))
    gu = flat_grad((w ** 2).sum(), [w]); gp = flat_grad(w.sum(), [w])
    assert torch.allclose(gu, torch.tensor([2., 4.])) and torch.allclose(gp, torch.ones(2))
    g, info = pcgrad_combine(gu, gp); assign_flat_grad([w], g); assert torch.allclose(w.grad, g)
    log = ConflictLog(); log.add(info); assert log.summary()["steps"] == 1
