# Vector Basis Networks (VBN)

> Each node state is represented as a **K-dimensional vector**, and nonlinearity is produced by the **cosine similarity** between learned projections — decoupling directional pattern selection from magnitude scaling.

Element-wise activations (ReLU, GELU, etc.) adjust magnitude locally based on a node's current state, which makes it hard to explicitly exploit the **directional relationships** among multi-dimensional features. VBN derives its gate from the similarity between two learned projections (a value pathway and a reference pathway), turning the output objective into a constraint on the relative relation between vectors.

---

## Core Mechanism

```
V      = A·W₁                              value pathway (A: (B, N_in, K))
p₁     = V + e₁
p₂     = wp·(A·W₂) + e₂                     reference pathway
g      = clamp(1 + cos(p₁, p₂), 0, 1)       node-level gate (per-node scalar)
out    = g ⊙ V ⊙ b + bias
```

The full form supports both **node-level (outer)** and **edge-level (inner)** gating:

$g_j=\phi\!\left(\mathrm{Cos}\!\left(n_1 V_{1,j}\odot\mathrm{Prod1}+e_{2,j},\; n_2 V_{2,j}\odot\mathrm{Prod2}+e_{4,j}\right)\right)$

$g_{\mathrm{in},i,j}=\phi\!\left(\mathrm{Cos}\!\left(n_3 c_{1,i,j}\odot\mathrm{Prod3}+e_{7,j},\; n_4 V_{3,j}\odot\mathrm{Prod4}+e_{9,j}\right)\right)$

$O_{j,k}=\sum_{i=1}^{N_{\mathrm{in}}}g_{\mathrm{in},i,j}\cdot c_{1,i,j,k}\cdot e_{5,j,k},\qquad A_{j,k}^{(l)}=g_j\cdot O_{j,k}+\mathrm{bias}_{j,k}$

| Property           | Description                                                                                                                                   |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Node-level weights | `W` has shape `(N_out, N_in)`; the K dimensions share one scalar weight (unlike a plain FC layer of shape `(N_out·K, N_in·K)`)                |
| Initialization     | `W₁ ~ N(0, 1/√(eg2·c_in))`, where `eg2 = E[g²]` is an analytic estimate. With `W₂ = W₁` copy, initial `cos ≡ 1` and the gate is identically 1 |
| Gate wrapping      | `clamp(1+cos, 0, 1)` / `sin(π/4·cos + π/4)`                                                                                                   |
| Readout            | Shared `1/√K` projection across all classes                                                                                                   |


## Implementation

Minimal implementation:

```python
class VBNDynLayer(nn.Module):
    def forward(self, A):                                  # A: (B, N_in, K)
        V  = torch.einsum("bik,ji->bjk", A, self.W1) + self.b1.view(1, -1, 1)
        V2 = torch.einsum("bik,ji->bjk", A, self.W2) + self.b2.view(1, -1, 1)
        cos = F.cosine_similarity(V + self.e1, self.wp * V2 + self.e2, dim=2)
        return torch.clamp(1.0 + cos, 0.0, 1.0).unsqueeze(2) * V * self.b + self.bias

```

---
