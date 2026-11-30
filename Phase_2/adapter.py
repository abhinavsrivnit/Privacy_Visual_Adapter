"""
Phase 2: the Privacy Visual Adapter.

    AdversarialVisualAdapter : V' = V_e + Bottleneck(V_e),   V_e = V (I - Ws Ws^T)
    NaiveResidualAdapter     : V' = V + Bottleneck(V)         (the baseline that should fail)

Key design decision: the bottleneck reads the ERASED tokens V_e, never the raw V. Otherwise raw
private information would flow through the bottleneck and bypass the eraser.

Tokens may have any leading shape: (..., d), e.g. (batch, 576, 1024).
"""
import numpy as np
import torch
import torch.nn as nn

from subspace_utils import build_subspace, class_mean_directions, interleave, probe_directions


class SubspaceEraser(nn.Module):
    """V -> V - (V Q) Q^T where Q = orthonormalized columns of a learnable (d x k) matrix W.
    Orthonormality is enforced exactly with a QR decomposition on every forward pass, so the
    result is always a true projection regardless of what the optimizer does to W."""

    def __init__(self, d, k, init=None, seed=0):
        super().__init__()
        if init is None:
            g = torch.Generator().manual_seed(seed)
            init = torch.randn(d, k, generator=g)
        init = torch.as_tensor(init, dtype=torch.float32)
        assert init.shape == (d, k), f"init must be ({d}, {k}), got {tuple(init.shape)}"
        self.W = nn.Parameter(init.clone())

    def basis(self):
        q, _ = torch.linalg.qr(self.W)  # (d, k), orthonormal columns
        return q

    def forward(self, v):
        q = self.basis().to(v.dtype)
        return v - (v @ q) @ q.T


class Bottleneck(nn.Module):
    """GELU(V Wdown) Wup, with the output layer initialised near zero so training starts from
    the identity (on the erased tokens)."""

    def __init__(self, d, hidden):
        super().__init__()
        self.down = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(hidden, d, bias=False)
        nn.init.normal_(self.up.weight, std=1e-3)

    def forward(self, v):
        return self.up(nn.functional.gelu(self.down(v)))


class AdversarialVisualAdapter(nn.Module):
    def __init__(self, d=1024, k=64, hidden=None, init=None, project_output=False, seed=0):
        super().__init__()
        self.eraser = SubspaceEraser(d, k, init=init, seed=seed)
        self.bottleneck = Bottleneck(d, hidden or d // 8)
        self.project_output = project_output  # optionally erase again after the bottleneck

    def erase(self, v):
        return self.eraser(v)

    def forward(self, v):
        ve = self.eraser(v)
        out = self.bottleneck(ve)  # reads the ERASED tokens
        if self.project_output:
            out = self.eraser(out)
        return ve + out


class NaiveResidualAdapter(nn.Module):
    """The simple adapter V' = V + Adapter(V): the original tokens pass through untouched."""

    def __init__(self, d=1024, hidden=None):
        super().__init__()
        self.bottleneck = Bottleneck(d, hidden or d // 8)

    def forward(self, v):
        return v + self.bottleneck(v)


# ------------------- choosing the starting subspace -------------------
def probe_arrays(path):
    """Load a trained Hacker (probe.py) and return the arrays needed for probe_directions."""
    sd = torch.load(path, map_location="cpu")
    return sd["proj.weight"].numpy(), sd["norm.weight"].numpy()


def build_init(meanpooled, labels, probe_paths, k, method="mixed", seed=0):
    """Starting Ws as a (d, k) float32 array.
    meanpooled: (N, d) token-averaged features; labels: {attr: (N,) ints};
    probe_paths: {attr: path to probe_<attr>.pt}.
    method: 'lda'   class-mean directions only (at most sum(C-1) of them), rest random
            'probe' leading directions of each trained Hacker's first layer, rest random
            'mixed' class-mean directions first, then probe directions, rest random
            'random' no data-driven directions
    Returns (Ws, number of columns that came from data)."""
    d = meanpooled.shape[1]
    attrs = list(labels)
    blocks = []
    if method in ("lda", "mixed"):
        blocks.append(interleave([class_mean_directions(meanpooled, labels[a]) for a in attrs]))
    if method in ("probe", "mixed"):
        blocks.append(interleave([probe_directions(*probe_arrays(probe_paths[a]), r=k) for a in attrs]))
    return build_subspace(blocks, k, d, seed=seed)
