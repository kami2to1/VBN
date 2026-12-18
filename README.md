# Vector Basis Networks (VBN)

**Vector-valued Neural Networks with Cosine Similarity Gating**

> Each node maintains a **K-dimensional vector state**, while nonlinear gating is determined by the **cosine similarity between learned projection pathways**. VBN introduces directional relationship modeling into neural network nonlinearities, separating directional pattern selection from magnitude scaling.

Conventional element-wise activations (ReLU, GELU, etc.) primarily transform individual feature values. They do not explicitly model directional relationships between multidimensional feature representations.

**Vector Basis Networks (VBN)** take a different approach: instead of generating nonlinear responses solely from individual feature magnitudes, VBN computes gates from the cosine similarity between learned value and reference projections.

This enables nonlinear information propagation to depend on the relative directional relationships between vector-valued node states.

---

## Key Advantages

- **Vector-valued representations:** Each node maintains a \(K\)-dimensional state, allowing multidimensional information to propagate through the network.
- **Similarity-based nonlinearities:** Cosine similarity between learned projection pathways determines the gating response.
- **Directional relationship modeling:** Nonlinear responses depend on the relative alignment of projected states, rather than only individual feature values.
- **Flexible gating granularity:** Supports both node-level (outer) and edge-level (inner) gating.
- **Parameter-efficient node mixing:** A scalar connection weight is shared across the \(K\) spatial dimensions of each node connection.
- **Deep architecture experiments:** Evaluated in configurations with up to 128 layers, without residual connections or normalization in the reported deep fitting experiment.

---

## Core Mechanism

### 1. Basic VBN Layer

Let the input node states be:

\[
A\in\mathbb{R}^{B\times N_{\mathrm{in}}\times K}
\]

where \(B\) is the batch size, \(N_{\mathrm{in}}\) is the number of input nodes, and \(K\) is the vector dimension.

The value and reference pathways are:

\[
V=AW_1
\]

\[
p_1=V+e_1
\]

\[
p_2=wp\cdot(AW_2)+e_2
\]

The node-level gate is computed as:

\[
g=\operatorname{clamp}
\left(1+\cos(p_1,p_2),0,1\right)
\]

The output is:

\[
\boxed{
\mathrm{out}=g\odot V\odot b+\mathrm{bias}
}
\]

Here, cosine similarity is computed along the vector dimension \(K\), producing one scalar gate per node.

The gate therefore controls the propagation of the entire vector state, rather than independently activating each spatial dimension.

### 2. Unified Outer and Inner Gating

The full VBN formulation supports both node-level and edge-level gating.

**Outer (node-level) gate:**

\[
g_j=\phi\left(
\operatorname{Cos}\left(
n_1V_{1,j}\odot\mathrm{Prod1}+e_{2,j},
n_2V_{2,j}\odot\mathrm{Prod2}+e_{4,j}
\right)\right)
\]

**Inner (edge-level) gate:**

\[
g_{\mathrm{in},i,j}=
\phi\left(
\operatorname{Cos}\left(
n_3c_{1,i,j}\odot\mathrm{Prod3}+e_{7,j},
n_4V_{3,j}\odot\mathrm{Prod4}+e_{9,j}
\right)\right)
\]

The inner gate controls individual input-to-output node connections:

\[
O_{j,k}=
\sum_{i=1}^{N_{\mathrm{in}}}
g_{\mathrm{in},i,j}
\cdot c_{1,i,j,k}
\cdot e_{5,j,k}
\]

The outer gate then controls the resulting node state:

\[
\boxed{
A_{j,k}^{(l)}
=
g_j\cdot O_{j,k}
+\mathrm{bias}_{j,k}
}
\]

This formulation provides two complementary levels of information control:

- **Inner gating:** Selectively modulates individual connections.
- **Outer gating:** Modulates the aggregated output state of each node.

---

## Architectural Properties

| Property | Description |
|---|---|
| Node-level weights | \(W\in\mathbb{R}^{N_{\mathrm{out}}\times N_{\mathrm{in}}}\). Each scalar connection weight is shared across all \(K\) vector dimensions. |
| Vector-valued states | Each node maintains a \(K\)-dimensional representation. |
| Similarity gating | Cosine similarity between learned pathways determines the gate. |
| Initialization | \(W_1\sim\mathcal{N}(0,1/(\mathrm{eg2}\cdot c_{\mathrm{in}}))\), where \(\mathrm{eg2}=E[g^2]\) is an analytic estimate. |
| Reference initialization | When \(W_2=W_1\) and the corresponding pathway parameters are copied, the initial cosine similarity is 1 and the clamp gate equals 1, assuming nonzero projected states. |
| Gate functions | \(\operatorname{clamp}(1+\cos,0,1)\), \(\sin(\frac{\pi}{4}\cos+\frac{\pi}{4})\), and other configurable mappings. |
| Readout | Shared \(1/\sqrt K\) projection across output classes. |

---

## Implementation

A minimal node-level implementation of the dynamic VBN layer:

```python
class VBNDynLayer(nn.Module):
    def forward(self, A):
        # A: (B, N_in, K)

        # Value pathway
        V = torch.einsum("bik,ji->bjk", A, self.W1)
        V = V + self.b1.view(1, -1, 1)

        # Reference pathway
        V2 = torch.einsum("bik,ji->bjk", A, self.W2)
        V2 = V2 + self.b2.view(1, -1, 1)

        # Cosine similarity-based node gate
        cos = F.cosine_similarity(
            V + self.e1,
            self.wp * V2 + self.e2,
            dim=2
        )

        gate = torch.clamp(1.0 + cos, 0.0, 1.0)

        # Vector-valued state propagation
        return (
            gate.unsqueeze(2) * V * self.b
            + self.bias
        )
```

The implementation above illustrates the outer-gating mechanism. The full formulation additionally supports edge-level gating and other configurable projection pathways.

---

## Experimental Results

VBN was evaluated on synthetic function approximation, architectural ablations, deep networks, and large-scale tabular classification.

### 1. HIGGS: Large-scale Tabular Classification

The full HIGGS dataset was used:

| Dataset property | Value |
|---|---:|
| Training samples | 10,500,000 |
| Test samples | 500,000 |
| Input dimensions | 28 |
| Random seeds | 4 |
| Training epochs | 20 |

VBN was compared with a parameter-matched MLP-GELU baseline.

| Model | Parameters | Accuracy | AUC | R² |
|---|---:|---:|---:|---:|
| MLP-GELU | 164,549 | 0.7792 ± 0.0004 | 0.8643 ± 0.0003 | 0.3989 ± 0.0005 |
| **VBN** | **163,852** | **0.7884 ± 0.0006** | **0.8740 ± 0.0008** | **0.4212 ± 0.0017** |
| VBNDyn | 299,928 | 0.7910 ± 0.0023 | 0.8766 ± 0.0023 | 0.4275 ± 0.0055 |

**VBN vs. parameter-matched MLP-GELU:**

- Accuracy: **+0.92 percentage points**
- AUC: **+0.0097**
- R²: **+0.0223**

VBN outperformed the parameter-matched MLP-GELU baseline across all three reported metrics and all four paired random seeds.

VBNDyn achieved further improvements with an additional reference pathway and a larger parameter budget.

### 2. Deep Function Approximation: Up to 128 Layers

To investigate depth scalability, VBN was evaluated on two high-frequency sinusoidal functions:

\[
f(x)=\sin(20x)
\]

\[
f(x)=\sin(30x)
\]

Experimental configuration:

| Property | Value |
|---|---:|
| Number of layers | 128 |
| Nodes per layer | 32 |
| Vector dimension | 4 |
| Parameters | 310,124 |
| Training epochs | 1,000 |
| Random seeds | 4 |
| Residual connections | None |
| Normalization | None |

Results:

| Target function | Mean Test R² | Test MSE |
|---|---:|---:|
| \(\sin(20x)\) | **0.9999979** | \(1.04\times10^{-6}\) |
| \(\sin(30x)\) | **0.9999908** | \(4.54\times10^{-6}\) |

The results show that VBN maintains high fitting accuracy in the tested 128-layer configurations without residual connections or normalization.

### 3. Function Approximation and Baseline Comparisons

The one-dimensional function approximation experiments compare VBN-family models with:

- MLP
- GLU
- KAN
- SIREN
- VBNDyn

In the reported experiments, VBN-family models outperform the MLP baseline and achieve performance close to KAN and SIREN.

The relative performance depends on the target function and training configuration.

### 4. Architectural Ablations

Additional experiments investigate:

- Vector dimension \(K\)
- Network depth \(L\)
- Number of nodes \(N\)
- Node-level versus edge-level gating
- Alternative gate functions
- Identity reconstruction
- Different readout configurations
- Node-state and gating behavior

These experiments provide an initial analysis of how vector-space capacity and gating structure affect model behavior.

---

## Model Variants

| Model | Description |
|---|---|
| **VBN** | Vector-valued node states with cosine similarity-based gating. |
| **VBNDyn** | Dynamic variant with additional reference projection pathways. |
| **VBNDyn-1** | Simplified dynamic configuration. |

---

## Notation

| Symbol | Meaning | Shape |
|---|---|---|
| \(N\) | Number of nodes per layer | Scalar |
| \(K\) | Vector dimension of each node state | Scalar |
| \(L\) | Number of hidden layers | Scalar |
| \(A\) | Node state tensor | \((B,N_{\mathrm{in}},K)\) |
| \(W_1\) | Value-pathway weights | \((N_{\mathrm{out}},N_{\mathrm{in}})\) |
| \(W_2\) | Outer reference-pathway weights | \((N_{\mathrm{out}},N_{\mathrm{in}})\) |
| \(W_3\) | Inner reference-pathway weights | \((N_{\mathrm{out}},N_{\mathrm{in}})\) |
| \(V\) | Value projection | \((B,N_{\mathrm{out}},K)\) |
| \(c_{1,i,j}\) | Edge-level projection from node \(i\) to node \(j\) | \((K,)\) |
| \(O\) | State after inner-gate reduction | \((B,N_{\mathrm{out}},K)\) |
| \(p_1,p_2\) | Outer reference pathway states | \((B,N_{\mathrm{out}},K)\) |
| \(g\) | Gate values | \((B,N_{\mathrm{out}})\) |
| \(\phi\) | Gate mapping function | — |
| \(\operatorname{Cos}(u,v)\) | Cosine similarity | Scalar |
| \(\mathrm{eg2}\) | Analytic estimate of \(E[g^2]\) | Scalar |
| \(wp\) | Reference-pathway scaling | Scalar |
| \(\mathrm{Prod1}\)–\(\mathrm{Prod4}\) | Per-channel pathway scaling | \((K,)\) |
| \(n_1\)–\(n_4\) | Pathway magnitude coefficients | Scalar |
| \(e_2,e_4\) | Outer-pathway biases | \((N_{\mathrm{out}},K)\) |
| \(e_7,e_9\) | Inner-pathway biases | \((N_{\mathrm{out}},K)\) |
| \(e_5\) | Inner output scaling | \((N_{\mathrm{out}},K)\) |
| \(b\) | Per-channel scaling | \((K,)\) |
| \(\mathrm{bias}\) | Output bias | \((N_{\mathrm{out}},K)\) |

**Important:** The cosine similarity is reduced along the vector dimension \(K\), producing a scalar gate for each node or edge. The gate therefore acts on the vector state as a whole, rather than independently on each spatial dimension.

---

## Limitations and Future Work

The computational and memory costs increase with the vector dimension \(K\). Effective learning also depends on sufficient model capacity and data coverage of the target representation space.

The current evaluation focuses on synthetic function approximation and HIGGS tabular classification. Further evaluation on additional datasets, tasks, and computational budgets is needed to establish the broader applicability of VBN.

---

## Summary

**VBN introduces similarity-based nonlinear gating over vector-valued node states.**

Its central idea is to use the directional relationships between learned projection pathways to determine how vector-valued information propagates through a neural network.

The reported experiments demonstrate promising results in:

- Parameter-matched large-scale HIGGS classification.
- High-frequency function approximation.
- Deep network fitting with up to 128 layers.
- Flexible node-level and edge-level gating configurations.

VBN provides an alternative architectural framework for exploring directional relationships and nonlinear representation learning.
