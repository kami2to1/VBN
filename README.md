<div align="center">

# Vector Basis Networks (VBN)

**A new neural architecture that takes directional similarity as the source of nonlinearity**

![status](https://img.shields.io/badge/status-research-blue)

![paradigm](https://img.shields.io/badge/paradigm-vector--valued%20gating-8a2be2)

![tasks](https://img.shields.io/badge/tasks-function%20fitting%20%7C%20tabular%20classification-green)

</div>

---

## Introduction

**Vector Basis Networks (VBN)** represent the state of each node as a K-dimensional vector and introduce nonlinearity through the **cosine similarity** between learned spatial projections. The method separates directional pattern selection from magnitude scaling.

Whereas element-wise activations mainly perform local magnitude adjustment based on a node's current state and struggle to explicitly exploit directional relationships among multi-dimensional features, VBN generates nonlinear gating from the similarity between learned projections of different feature trajectories. It turns the output objective into a constraint on relative relationships between vectors, so that representations satisfying the objective correspond to a richer feasible set of states, and jointly learns direction selection and magnitude propagation in a shared vector space.

### Design Motivation

In MLPs, KANs, and similar structures, scalar activations or fixed vector updates often couple state magnitude with nonlinear response, limiting a node's ability to express directional information. VBN keeps weighted input aggregation but grounds nonlinearity in directional consistency between different projections: at initialization, matching pathways make the layer approximately linear; training then gradually separates the pathways' projections and produces input-dependent similarity. For each node, the angular relation between its learned reference direction and the input direction acts like a pattern label, and the discrepancy between the actual and reference projections determines the activation strength. In this way, the output objective becomes a constraint on vector combinations and relative relations rather than a purely static mapped state.

## Key Features

- **Vector-valued states**: each node maintains a K-dimensional vector, allowing richer directional structure and interpretable information.
- **Cosine gating**: nonlinearity comes not from fixed activations but from whether two pathways' projections agree in direction.
- **Dual-granularity gating**: the outer (node-level) gate yields one scalar per output node; the inner (edge-level) gate assigns an independent gate to every connection. They can be enabled separately or combined.
- **Decoupled direction and magnitude**: cosine similarity is invariant to positive scaling, i.e., $\cos(u\cdot|a|, v)=\cos(u, v)$. The gate decides only whether directions match; pathway magnitudes decide how much is propagated.
- **Adjustable capacity**: the number of nodes N sets how many states exist, while the spatial dimension K sets each state's directional freedom. The two are complementary rather than fully interchangeable.
- **Trainable at extreme depth**: without residual connections, normalization, or specialized stabilization techniques, a 128-layer VBN still reliably fits high-frequency sinusoidal targets.

## Method Overview

Cosine similarity is defined as:

$$
\operatorname{Cos}(u,v)=\frac{\langle u,v\rangle}{\|u\|\,\|v\|}=\frac{\sum_{k=1}^{K}u_kv_k}{\sqrt{\sum_{k=1}^{K}u_k^2}\sqrt{\sum_{k=1}^{K}v_k^2}},\quad u,v\in\mathbb{R}^{K}
$$

Its range is $[-1,1]$. Propagation through a single hidden layer consists of five steps:

1. **Input encoding**: assign each input node a K-dimensional state $A^{(0)}_{i,k}=x_i\cdot r_{i,k}$, where $r$ is a fixed, non-trainable random direction matrix.
2. **Edge-level expansion**: three pathways with different weights $W_1,W_2,W_3$ project the input state into a K-dimensional state $c_1,c_2,c_3$ for every connection $(i\to j)$.
3. **Node aggregation**: sum over input nodes to obtain $V_1,V_2,V_3$.
4. **Outer gating**: compare the two aggregated pathways to produce a scalar gate for each output node:
   $$
   g_j=\varphi\big(\operatorname{Cos}(n_1 V_1\odot \mathrm{Prod}_1+e_2,\; n_2 V_2\odot \mathrm{Prod}_2+e_4)\big)
   $$
5. **Inner gating and output**: compare each edge's own $c_1$ with the aggregated reference $V_3$ to obtain an edge-level gate:
   $$
   g^{\text{in}}_{i,j}=\varphi\big(\operatorname{Cos}(n_3 c_1\odot \mathrm{Prod}_3+e_7,\; n_4 V_3\odot \mathrm{Prod}_4+e_9)\big)
   $$
   then produce the output via weighted summation and outer gating:
   $$
   O_{j,k}=\sum_i g^{\text{in}}_{i,j}\cdot c_{1,i,j,k}\cdot e_{5,j,k},\qquad A^{(l)}_{j,k}=g_j\cdot O_{j,k}+\mathrm{bias}_{j,k}
   $$

The gate function supports two forms, **clamped** $\min(\max(P_{\cos}+1,0),1)$ and **sinusoidal** $\sin(\frac{\pi}{4}P_{\cos}+\frac{\pi}{4})$; both map $P_{\cos}\in[-1,1]$ monotonically onto $[0,1]$. The gate remains differentiable, so gradients can pass through it to the linear information pathway, letting signals exhibit different activation states across regions.

### Variants and Configurations

| Variant | Description |
| --- | --- |
| **VBN** | Neither pathway contains input-dependent projections; only static weights are kept, making it the lightest structure |
| **VBNDyn** | Introduces dynamic projections; the outer reference pathway varies with the input |
| **VBNDyn-1** | $W_2,W_3$ have shape $(n,P,m)$, sharing projections across $P$ parallel branches |

- **Gating granularity**: outer only (node-level), inner only (edge-level), or hybrid gating.
- **Readout modes**: mean projection, fully-connected projection, or fully-connected hidden-layer projection (with independent or shared parameters).

## Complexity

Let a single layer have input dimension $n$, output dimension $m$, and spatial dimension $k$:

| Variant | Time complexity | Space complexity |
| --- | --- | --- |
| VBNDyn | $O(cnmk+3km+c_2km)$ | $O(2nm+m+2km)$ |
| VBN | $O(nmk+3km+c_2km)$ | $O(nm+2km+mk)$ |
| VBNDyn-1 | $O(nmk+npk+mpk+3km+c_2km)$ | $O(nm+np+mp+2km)$ |

With edge gating enabled, the time cost increases by an additional $nmk+km$ for VBNDyn and $km$ for VBN. Edge gating is the main edge-level overhead; using node gating only avoids part of that cost.

## Gradient Perspective

Let node $i$ have expected state $a_i$ in K-dimensional space, loss $\mathcal{L}$, gradient $g_i=\nabla_{a_i}\mathcal{L}$, and learning rate $\eta_i>0$; then its state displacement after one update is $\delta_i=-\eta_i g_i$. Denote the post-update directional similarity between nodes $i$ and $j$ by $s_{ij}(\delta_i,\delta_j)$. For small displacements, the first-order expansion of the similarity change $\Delta s_{ij}=s_{ij}(\delta_i,\delta_j)-s_{ij}(0,0)$ is

$$
\Delta s_{ij}=-\eta_i u_{ij}^{\top}g_i-\eta_j v_{ij}^{\top}g_j+O\big(\eta_i^2\|g_i\|^2+\eta_j^2\|g_j\|^2\big)
$$

where $u_{ij}$ and $v_{ij}$ are the gradients of cosine similarity with respect to $a_i$ and $a_j$, respectively. Notably, when all nodes share the same gradient and learning rate, the relative displacement $a_i'-a_j'$ of a node pair stays unchanged, but the coefficient $u_{ij}+v_{ij}$ depends on the pair's specific positions, so different node pairs still experience different changes in cosine similarity. In other words, even under a common gradient signal, the gating geometry adapts per node, which enables VBN to learn dynamic representations.

## Training and Initialization

- All experiments use AdamW except the full HIGGS experiment, which uses Adam. Synthetic tasks mostly use a learning rate of $10^{-3}$; depth experiments use $10^{-4}$ with cosine annealing down to 1% of the initial value.
- Weights are scaled by gating variance ratios: using standard normal random inputs, measure the variance ratios before and after gating, $e_{g1}$ and $e_{g2}$, set $\mathrm{std}=1/\sqrt{c_{in}\cdot e_{g1}\cdot e_{g2}}$, and reset that layer's weights. This procedure is repeated three times ($e_g$ depends on the weights, and the weights depend on $e_g$).
- $W_2$ and $W_3$ are initialized identically to $W_1$; gating biases $e_2,e_4,e_7,e_9$ start at 0; channel scales $\mathrm{Prod}_1\text{–}\mathrm{Prod}_4$ and $e_5$ start at 1; the readout head is a single $1/K$ vector shared by all classes.
- The 128-layer experiments use $N=32$, $K=4$ without residual connections, normalization, or specialized stabilization; $\sin(20x)$ and $\sin(30x)$ are each trained for 1000 epochs with four random seeds.

## Experimental Results

| Task | Setting | Main result |
| --- | --- | --- |
| Identity reconstruction | $d\in\{128,256,512\}$ | With sufficient channels and extended training, $R^2\to 1$; parameters per layer can be as low as about $2d$, far below the $d^2$ of a fully-connected layer |
| 1D function fitting | $\sin(20x)$, $\sin(30x)$ | Outperforms MLP baselines and approaches KAN and SIREN; performance keeps improving as VBN depth grows to 128 layers |
| Ultra-deep fitting | $L=128$, $N=32$, $K=4$ | Test $R^2=0.9999979$ on $\sin(20x)$ and $0.9999908$ on $\sin(30x)$, with no performance collapse |
| HIGGS classification | 10.5M train / 500k test, 28 features | VBN accuracy 0.7884, AUC 0.8740, $R^2$ 0.4212; VBNDyn reaches 0.7910 / 0.8766 / 0.4275 |
| State visualization | 4-layer VBNDyn fitting $\sin(xy)$ | Under variance-matching regularization, $R^2=0.999919$, with pre/post-gating variance differences all below 0.013 |

On HIGGS, VBN with 163,852 parameters outperforms the parameter-matched MLP-GELU baseline (164,549 parameters; accuracy 0.7792, AUC 0.8643, $R^2$ 0.3989) across all metrics, leading on all three metrics under all four random seeds (paired t-test on accuracy: $t=27.4$, $p=1.1\times 10^{-4}$).

## References

1. Rumelhart et al. Learning representations by back-propagating errors. *Nature*, 1986.
2. Liu et al. KAN: Kolmogorov–Arnold Networks. *ICLR*, 2025.
3. Dauphin et al. Language modeling with gated convolutional networks. *ICML*, 2017.
4. Sabour et al. Dynamic routing between capsules. *NeurIPS*, 2017.
5. Deng et al. Vector Neurons: A general framework for SO(3)-equivariant networks. *ICCV*, 2021.
6. Sitzmann et al. Implicit neural representations with periodic activation functions. *NeurIPS*, 2020.
7. Kingma & Ba. Adam: A method for stochastic optimization. *ICLR*, 2015.
8. Loshchilov & Hutter. Decoupled weight decay regularization. *ICLR*, 2019.

---

<div align="center"><sub>VBN · Direction decides activation, magnitude decides strength</sub></div>
