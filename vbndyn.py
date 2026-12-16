"""VBN / VBNDyn / VBNDyn-1

    A (B,N_in,K) | W1 (N_in,N_out) | W2/W3: vbndyn (N_in,N_out), vbndyn1 (N_in,P,N_out)
    granularity: outer=node-level, inner=edge-level, both=hybrid; variant: vbn has no W2/W3
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def wrap_gate(cos, wrap="clamp"):
    """Monotonically map P_cos in [-1,1] to [0,1]."""
    if wrap == "sin":
        return torch.sin(math.pi / 4 * cos + math.pi / 4)
    return torch.clamp(cos + 1.0, 0.0, 1.0)


class VBNDynLayer(nn.Module):
    """Single layer of VBN / VBNDyn / VBNDyn-1."""

    def __init__(self, n_in, n_out, k, variant="vbndyn", granularity="both",
                 wrap="clamp", bypass=1, w2_same=True, w3_same=True,
                 eg=1.0, prodp_init=1.0, n_init=1.0, dropout=0.0):
        super().__init__()
        assert variant in ("vbn", "vbndyn", "vbndyn1")
        assert granularity in ("outer", "inner", "both")
        self.n_in, self.n_out, self.k = n_in, n_out, k
        self.variant, self.granularity, self.wrap = variant, granularity, wrap
        self.bypass = int(bypass) if variant == "vbndyn1" else 1
        self.drop = float(dropout)
        self.has_ref = variant != "vbn"          # VBN has no W2/W3; ref path falls back to static bias

        self.use_outer = granularity in ("outer", "both")
        self.use_inner = granularity in ("inner", "both")

        std = 1.0 / math.sqrt(eg * n_in)
        self.W1 = nn.Parameter(torch.randn(n_in, n_out) * std)
        shape2 = (n_in, self.bypass, n_out) if variant == "vbndyn1" else (n_in, n_out)
        if self.has_ref and self.use_outer:
            self.W2 = nn.Parameter(torch.randn(*shape2) * std)
            with torch.no_grad():
                if w2_same:                     # W2 starts from the same matrix as W1
                    self.W2.copy_(self.W1.unsqueeze(1).expand_as(self.W2)
                                  if variant == "vbndyn1" else self.W1)
        else:
            self.register_parameter("W2", None)
        if self.has_ref and self.use_inner:
            self.W3 = nn.Parameter(torch.randn(*shape2) * std)
            with torch.no_grad():
                if w3_same:
                    self.W3.copy_(self.W1.unsqueeze(1).expand_as(self.W3)
                                  if variant == "vbndyn1" else self.W1)
        else:
            self.register_parameter("W3", None)

        for i in (1, 2):
            self.register_parameter(f"Prod{i}", nn.Parameter(torch.ones(k))
                                    if self.use_outer else None)
        for i in (3, 4):
            self.register_parameter(f"Prod{i}", nn.Parameter(torch.ones(k))
                                    if self.use_inner else None)
        self.PRODP1 = nn.Parameter(torch.tensor(float(prodp_init)))
        self.PRODP2 = nn.Parameter(torch.tensor(float(prodp_init)))
        for i in (1, 2):
            self.register_parameter(f"n{i}", nn.Parameter(torch.tensor(float(n_init)))
                                    if self.use_outer else None)
        for i in (3, 4):
            self.register_parameter(f"n{i}", nn.Parameter(torch.tensor(float(n_init)))
                                    if self.use_inner else None)
        for name in ("e2", "e4"):
            self.register_parameter(name, nn.Parameter(torch.zeros(n_out, k))
                                    if self.use_outer else None)
        for name in ("e7", "e9"):
            self.register_parameter(name, nn.Parameter(torch.zeros(n_out, k))
                                    if self.use_inner else None)
        self.e5 = nn.Parameter(torch.ones(n_out, k))
        self.bias = nn.Parameter(torch.zeros(n_out, k))
        self.last_cos = None

    def _proj(self, A, W):
        """Edge expansion c[b,i,j,k]=A[b,i,k]*W[i,j]; for 3-D W, average over P."""
        if W.dim() == 3:                                   # VBNDyn-1
            c = torch.einsum("bik,ipj->bipjk", A, W)
            return c.mean(dim=2)
        return torch.einsum("bik,ij->bijk", A, W)

    def forward(self, A):
        c1 = self._proj(A, self.W1)
        V1 = c1.sum(dim=1)
        V2 = self._proj(A, self.W2).sum(dim=1) if self.W2 is not None else None
        V3 = self._proj(A, self.W3).sum(dim=1) if self.W3 is not None else None

        # Outer gate (node-level scalar)
        if self.granularity in ("outer", "both"):
            p1 = self.PRODP1 * (self.n1 * V1 * self.Prod1 + self.e2)
            p2 = (self.PRODP2 * (self.n2 * V2 * self.Prod2 + self.e4)
                  if V2 is not None else self.PRODP2 * self.e4)
            cos = F.cosine_similarity(p1, p2, dim=-1)
            self.last_cos = cos.detach()
            g = wrap_gate(cos, self.wrap)
        else:
            self.last_cos = None
            g = None

        # Inner gate (edge-level scalar)
        if self.granularity in ("inner", "both"):
            q1 = self.PRODP1 * (self.n3 * c1 * self.Prod3 + self.e7)
            q2 = (self.PRODP2 * (self.n4 * V3 * self.Prod4 + self.e9)
                  if V3 is not None else self.PRODP2 * self.e9)
            cos_in = F.cosine_similarity(q1, q2.unsqueeze(1), dim=-1)
            g_in = wrap_gate(cos_in, self.wrap)
            O = (g_in.unsqueeze(-1) * c1 * self.e5).sum(dim=1)
        else:
            O = (c1 * self.e5).sum(dim=1)                  # g_in == 1

        out = O if g is None else g.unsqueeze(-1) * O      # skip when g_j == 1
        out = out + self.bias
        if self.training and self.drop > 0:
            m = out.new_empty(out.shape[0], self.n_out, 1).bernoulli_(1 - self.drop)
            out = out * m / (1 - self.drop)
        return out


class VBNDyn(nn.Module):
    """Full model: input encoding -> L layers -> readout.

    readout: shared = one (K,) projection for all outputs | node = one per
    output node | mean = mean projection over K
    """

    def __init__(self, d_in, d_out, nodes=32, k=4, layers=3, variant="vbndyn",
                 granularity="outer", wrap="clamp", bypass=1, readout="shared",
                 w2_same=True, w3_same=True, eg=1.0, dropout=0.0,
                 encode="random", in_proj=None):
        super().__init__()
        assert readout in ("shared", "node", "mean")
        self.d_in, self.d_out, self.k, self.readout = d_in, d_out, k, readout
        if in_proj is not None:                        # externally given input projection (d_in, K)
            self.register_buffer("proj", in_proj.clone())
        elif encode == "identity":                      # one unit direction per feature
            self.register_buffer("proj", torch.eye(d_in, k))
        else:                                           # fixed random unit directions, not trained
            self.register_buffer(
                "proj", F.normalize(torch.randn(d_in, k), p=2, dim=-1, eps=1e-8))
        dims = [d_in] + [nodes] * (layers - 1) + [d_out]
        self.blocks = nn.ModuleList([
            VBNDynLayer(dims[i], dims[i + 1], k, variant=variant,
                        granularity=granularity, wrap=wrap, bypass=bypass,
                        w2_same=w2_same, w3_same=w3_same, eg=eg,
                        dropout=(dropout if i < layers - 1 else 0.0))
            for i in range(layers)])
        if readout == "shared":
            self.head_w = nn.Parameter(torch.ones(k) / math.sqrt(k))
        elif readout == "node":
            self.head_w = nn.Parameter(torch.randn(d_out, k) / math.sqrt(k))
        else:
            self.register_parameter("head_w", None)
        self.head_b = nn.Parameter(torch.zeros(d_out))

    def forward(self, x):
        A = x.unsqueeze(-1) * self.proj.view(1, self.d_in, self.k)   # (B, d_in, K)
        for blk in self.blocks:
            A = blk(A)
        if self.readout == "shared":
            return (A * self.head_w.view(1, 1, self.k)).sum(-1) + self.head_b
        if self.readout == "node":
            return (A * self.head_w.view(1, -1, self.k)).sum(-1) + self.head_b
        return A.mean(-1) + self.head_b


@torch.no_grad()
def measure_eg(model, x, iters=3, seed=0):
    """Per-layer measured eg1/eg2: variance ratio across the gate under standard
    normal random input; used to calibrate W1 initialization via eg1/eg2."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    A0 = torch.randn(x.shape[0] if x.dim() == 2 else 2048,
                     model.d_in, model.k, generator=g).to(next(model.parameters()).device)
    out = []
    for lay in model.blocks:
        c1 = lay._proj(A0, lay.W1)
        V1 = c1.sum(1)
        if lay.granularity in ("inner", "both"):
            q1 = lay.PRODP1 * (lay.n3 * c1 * lay.Prod3 + lay.e7)
            if lay.W3 is not None:
                V3 = lay._proj(A0, lay.W3).sum(1)
                q2 = lay.PRODP2 * (lay.n4 * V3 * lay.Prod4 + lay.e9)
            else:
                q2 = lay.PRODP2 * lay.e9
            g_in = wrap_gate(F.cosine_similarity(q1, q2.unsqueeze(1), dim=-1), lay.wrap)
            O = (g_in.unsqueeze(-1) * c1 * lay.e5).sum(1)
        else:
            O = (c1 * lay.e5).sum(1)
        eg1 = float(O.var() / V1.var())
        if lay.granularity in ("outer", "both"):
            p1 = lay.PRODP1 * (lay.n1 * V1 * lay.Prod1 + lay.e2)
            if lay.W2 is not None:
                V2 = lay._proj(A0, lay.W2).sum(1)
                p2 = lay.PRODP2 * (lay.n2 * V2 * lay.Prod2 + lay.e4)
            else:
                p2 = lay.PRODP2 * lay.e4
            gj = wrap_gate(F.cosine_similarity(p1, p2, dim=-1), lay.wrap)
            eg2 = float((gj.unsqueeze(-1) * O).var() / O.var())
        else:
            eg2 = 1.0
        out.append((eg1, eg2))
        A0 = lay(A0)
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    for variant, gran in [("vbn", "outer"), ("vbndyn", "outer"),
                          ("vbndyn", "both"), ("vbndyn1", "outer")]:
        m = VBNDyn(28, 2, nodes=32, k=8, layers=3, variant=variant,
                   granularity=gran, wrap="clamp", bypass=2, readout="shared")
        x = torch.randn(16, 28)
        y = m(x)
        n_par = sum(p.numel() for p in m.parameters())
        print(f"{variant:9s} {gran:6s}  out={tuple(y.shape)}  params={n_par:,}  "
              f"std={float(y.std()):.4f}")
    m = VBNDyn(28, 2, nodes=128, k=8, layers=10, variant="vbndyn",
               granularity="outer", wrap="clamp", readout="shared")
    print(f"\nHIGGS setup (vbndyn/outer/128 x K8 x 10 layers) params = "
          f"{sum(p.numel() for p in m.parameters()):,}")
    print("measured per-layer eg1,eg2 =", [(round(a, 3), round(b, 3)) for a, b in measure_eg(m, torch.randn(8, 28))])
