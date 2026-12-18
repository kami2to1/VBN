# Vector Basis Networks (VBN)

> Each node state is represented as a **K-dimensional vector**, and nonlinearity is produced by the **cosine similarity** between learned projections — decoupling directional pattern selection from magnitude scaling.

Element-wise activations (ReLU, GELU, etc.) adjust magnitude locally based on a node's current state, which makes it hard to explicitly exploit the **directional relationships** among multi-dimensional features. VBN derives its gate from the similarity between two learned projections (a value pathway and a reference pathway), turning the output objective into a constraint on the relative relation between vectors.

---

## Core Mechanism

$$
\begin{aligned}
V &= A \cdot W_1 && \text{value pathway } (A: (B, N_{\mathrm{in}}, K)) \\
p_1 &= V + e_1 \\
p_2 &= wp \cdot (A \cdot W_2) + e_2 && \text{reference pathway} \\
g &= \mathrm{clamp}(1 + \cos(p_1, p_2),\, 0,\, 1) && \text{node-level gate (per-node scalar)} \\
\mathrm{out} &= g \odot V \odot b + \mathrm{bias}
\end{aligned}
$$

The full form supports both **node-level (outer)** and **edge-level (inner)** gating:

$$
g_j = \phi\!\left(\mathrm{Cos}\!\left(n_1 V_{1,j}\odot \mathrm{Prod1} + e_{2,j},\; n_2 V_{2,j}\odot \mathrm{Prod2} + e_{4,j}\right)\right)
$$

$$
g_{\mathrm{in},i,j} = \phi\!\left(\mathrm{Cos}\!\left(n_3 c_{1,i,j}\odot \mathrm{Prod3} + e_{7,j},\; n_4 V_{3,j}\odot \mathrm{Prod4} + e_{9,j}\right)\right)
$$

$$
O_{j,k} = \sum_{i=1}^{N_{\mathrm{in}}} g_{\mathrm{in},i,j} \cdot c_{1,i,j,k} \cdot e_{5,j,k}, \qquad
A_{j,k}^{(l)} = g_j \cdot O_{j,k} + \mathrm{bias}_{j,k}
$$

| Property           | Description                                                                                                                                   |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Node-level weights | `W` has shape `(N_out, N_in)`; the K dimensions share one scalar weight (unlike a plain FC layer of shape `(N_out·K, N_in·K)`)                |
| Initialization     | `W₁ ~ N(0, 1/√(eg2·c_in))`, where `eg2 = E[g²]` is an analytic estimate. With `W₂ = W₁` copy, initial `cos ≡ 1` and the gate is identically 1 |
| Gate wrapping      | `clamp(1+cos, 0, 1)` / `sin(π/4·cos + π/4)`                                                                                                   |
| Readout            | Shared `1/√K` projection across all classes                                                                                                   |

---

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

## Notation

| Symbol                            | Meaning                                                  | Shape                                                               |
| --------------------------------- | -------------------------------------------------------- | ------------------------------------------------------------------- |
| $N$                               | Nodes per layer (node dimension)                         | scalar                                                              |
| $K$                               | Spatial dimension of each node state                     | scalar                                                              |
| $L$                               | Number of hidden layers                                  | scalar                                                              |
| $A$                               | Node state tensor                                        | $(B, N_{\mathrm{in}}, K)$                                           |
| $W_{1}$                           | Weight matrix of the value pathway                       | $(N_{\mathrm{out}}, N_{\mathrm{in}})$                               |
| $W_{2}$                           | Projection matrix of the outer gate bypass               | $(N_{\mathrm{out}}, N_{\mathrm{in}})$                               |
| $W_{3}$                           | Projection matrix of the inner gate bypass               | $(N_{\mathrm{out}}, N_{\mathrm{in}})$                               |
| $V$                               | Linear state $V = A W_{1}$                               | $(B, N_{\mathrm{out}}, K)$                                          |
| $c_{1,i,j}$                       | Edge-level projection (input node $i$ → output node $j$) | $(K,)$                                                              |
| $O$                               | State after inner-gate reduction                         | $(B, N_{\mathrm{out}}, K)$                                          |
| $p_{1}, p_{2}$                    | States of the two outer gate pathways                    | $(B, N_{\mathrm{out}}, K)$                                          |
| $g$                               | Gate value, reduced along $K$                            | $(B, N_{\mathrm{out}})$ or $(B, N_{\mathrm{in}}, N_{\mathrm{out}})$ |
| $\phi(\cdot)$                     | Gate wrapping: clamp / sin / RBF                         | —                                                                   |
| $\cos(u,v)$                       | Cosine similarity                                        | scalar                                                              |
| $\mathrm{eg2}$                    | Analytic estimate of the gate second moment $E[g^{2}]$   | scalar                                                              |
| $wp$                              | Reference-pathway scaling (default 0.1)                  | scalar                                                              |
| $\mathrm{Prod1}$–$\mathrm{Prod4}$ | Per-channel scaling of the four pathways                 | $(K,)$                                                              |
| $n_{1}$–$n_{4}$                   | Magnitude coefficients of the four pathways              | scalar                                                              |
| $e_{2}, e_{4}$                    | Biases of the two outer pathways                         | $(N_{\mathrm{out}}, K)$                                             |
| $e_{7}, e_{9}$                    | Biases of the two inner pathways                         | $(N_{\mathrm{out}}, K)$                                             |
| $e_{5}$                           | Scaling of the inner output contribution                 | $(N_{\mathrm{out}}, K)$                                             |
| $b$                               | Per-channel scaling                                      | $(K,)$                                                              |
| $\mathrm{bias}$                   | Output bias                                              | $(N_{\mathrm{out}}, K)$                                             |

**Note.** The gate is computed from the directional similarity of the two pathways and reduced along $K$ to a node-level scalar. The gate therefore acts on *nodes*, not on individual spatial dimensions.
