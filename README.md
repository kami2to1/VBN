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

---

## Experimental Results

### HIGGS Large-Scale Classification (10.5M train / 500K test, 4 seeds × 20 epochs)

| Model                              | Params  | Accuracy            | AUC                 | Prob. R²            |
| ---------------------------------- | ------- | ------------------- | ------------------- | ------------------- |
| **VBN**                            | 163,852 | **0.7884 ± 0.0006** | **0.8740 ± 0.0008** | **0.4212 ± 0.0017** |
| MLP-GELU (param-matched)           | 164,549 | 0.7792 ± 0.0004     | 0.8643 ± 0.0003     | 0.3989 ± 0.0005     |
| **VBNDyn** (+W₂ reference pathway) | 299,928 | **0.7910 ± 0.0023** | **0.8766 ± 0.0023** | **0.4275 ± 0.0055** |

- VBN vs MLP-GELU: paired t-test on accuracy gives **t = 27.4, p = 1.1×10⁻⁴**; VBN wins on all four seeds
- VBNDyn vs param-matched MLP (299,299): accuracy advantage **+1.10 points** (t = 11.4, p = 1.5×10⁻³)

![HIGGS comparison](figures_sync_v2/image11.png)

### Parameter Efficiency (Identity Reconstruction)

Per-layer parameter count can be as low as **2d** (or **4d** for faster search), versus **d²** for a conventional fully connected layer. With `N·K = d`, test accuracy reaches 96%.

![Representation capacity](figures_sync_v2/image1.png)

### Depth Scaling

On sinusoidal targets, fitting quality improves continuously from 2 to 128 layers, with **no fitting plateau** observed.

![Depth ablation](figures_sync_v2/image9.png)

### 1D Function Fitting

VBN-family models outperform MLP baselines and approach KAN and SIREN.

![Function fitting comparison](figures_sync_v2/image10.png)

### Shallow Small-K Approaching Deep Large-K (single seed, full data, 30 epochs)

| Model                        | Params      | Accuracy     | AUC          | Brier        |
| ---------------------------- | ----------- | ------------ | ------------ | ------------ |
| **VBNDyn 128×6, K=4, W1=W2** | **147,776** | **79.6634%** | **0.882158** | **0.139256** |
| MLP 256×6 (He init)          | 336,898     | 79.2532%     | 0.877730     | 0.141910     |

VBNDyn surpasses the MLP with **44% of the parameters** (+0.34 accuracy points, +0.0040 AUC). The MLP baseline must use He initialization — PyTorch's default `kaiming_uniform_(a=√5)` is derived for linear activations and is 2.45× too small for ReLU (per-layer variance gain 1/6, decaying to 2.1×10⁻⁵ over 6 layers).

![MLP vs VBNDyn training curves](figures_sync_v2/image17_mlp_vs_vbndyn.png)

---

## Quick Start

```bash
# Self-contained minimal reproduction (no external model files)
python repro_mlp_vs_vbndyn.py --epochs 2 --n_train 300000   # 11-second sanity check
python repro_mlp_vs_vbndyn.py                               # full 10.5M, 30 epochs
```

Minimal implementation:

```python
class VBNDynLayer(nn.Module):
    def forward(self, A):                                  # A: (B, N_in, K)
        V  = torch.einsum("bik,ji->bjk", A, self.W1) + self.b1.view(1, -1, 1)
        V2 = torch.einsum("bik,ji->bjk", A, self.W2) + self.b2.view(1, -1, 1)
        cos = F.cosine_similarity(V + self.e1, self.wp * V2 + self.e2, dim=2)
        return torch.clamp(1.0 + cos, 0.0, 1.0).unsqueeze(2) * V * self.b + self.bias
```

Dependencies: `torch`, `numpy`, `scikit-learn`; data at `data_uci/higgs_full_{train,test}.npz`.

---

## Repository Structure

```
├── vbndyn.py                  # VBNDyn module (vbn / vbndyn / vbndyn1 variants)
├── repro_mlp_vs_vbndyn.py     # Minimal MLP vs VBNDyn reproduction
├── vbn_variant_cmp.py         # Gating-form comparison (VBNDyn / pure VBN / GLU / dot / K1 / knm)
├── mlp_higgs.py               # MLP baseline (--init default|he)
├── higgs_ckpt.py              # HIGGS training (--w2_same / --calib / --n_train)
├── eval_vbndyn_auc.py         # Full-test-set metric evaluation
├── polished_draft.md          # Paper manuscript
└── figures_sync_v2/           # Paper figures (17 images)
```

---

## Variants

| Variant       | Description                                                                                                                                           |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| **VBN**       | No W₂; the reference pathway degenerates to a static bias `e₄` (note `e₄` must not be all-zero, otherwise `cos(p₁,0)=0` makes the gate identically 1) |
| **VBNDyn**    | W₁ value pathway + W₂ reference pathway                                                                                                               |
| Gate wrapping | `clamp` / `sin` (sin is differentiable everywhere; clamp has a dead zone for cos ≤ −1)                                                                |
| Granularity   | `outer` node-level / `inner` edge-level / `both` hybrid                                                                                               |

---



---

*[中文版 README](README_zh.md)*
