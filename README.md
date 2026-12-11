<p align="right"><b>English</b> &nbsp;|&nbsp; <a href="README_zh.md">简体中文</a></p>

<div align="center">

<h1>HyperbolicMomentum</h1>

<h3>Optimizing Hyperbolic Models with Learned Curvature</h3>

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-15857B?style=flat-square)](LICENSE)

<p>
  <a href="#-overview"><b>Overview</b></a> &nbsp;·&nbsp;
  <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
  <a href="#-theory"><b>Theory</b></a> &nbsp;·&nbsp;
  <a href="#-results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#-getting-started"><b>Getting started</b></a> &nbsp;·&nbsp;
  <a href="#-reproducing-the-paper"><b>Reproduction</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

<img src="assets/overview.png" alt="One HyperbolicMomentum iteration. Top: the fast path computes the Riemannian gradient, forms the momentum, takes a curvature-normalized geodesic step and transports the momentum. Bottom: the slow path updates the curvature, bounds its change, and maps the point and the momentum by the same homothety." width="100%" />

<sub><b>Figure 1.</b> One HyperbolicMomentum iteration for a structural group. <i>Top:</i> the fast path averages the Riemannian gradient with the stored momentum, takes a curvature-normalized geodesic step, and transports the momentum. <i>Bottom:</i> the slow path updates the curvature on a slower timescale and maps the point and the momentum by the same homothety, which keeps their canonical state (q, p) fixed.</sub>

</div>

## 📖 Overview

Negative curvature makes hyperbolic representations efficient on hierarchical data: the volume of a ball grows exponentially with its radius, just as the number of nodes in a tree grows with its depth. The best curvature depends on the data and is rarely known in advance, so modern hyperbolic models learn it, often one value per relation, layer, or subtree. Their optimizers, however, were designed for a fixed manifold, and learning the curvature changes the manifold between steps:

- **Points leave the manifold.** A point of the manifold of curvature $-K$ does not lie on the manifold of curvature $-K'$, so every curvature update must also move the parameters.
- **Momentum becomes outdated.** Momentum is a tangent vector at the old point of the old manifold. Remapping only the point leaves it at the wrong scale, and the momentum memory accumulates the error.
- **Steps become unstable.** The exponential map stretches transverse perturbations by $\sinh(\sqrt{K}r)/(\sqrt{K}r)$, so a step that is harmless at small curvature becomes unstable and numerically fragile at large curvature.

All three effects arise because lengths enter the geometry only through their product with $\sqrt{K}$. **HyperbolicMomentum** builds on this fact and treats curvature as part of the optimizer state. It learns one curvature per structural group on a slower timescale than the parameters, normalizes every geodesic step by the curvature–momentum scale $\sqrt{K}\lVert\widetilde m\rVert$, and carries each point and its momentum to the new curvature with a single homothety.

We prove that this state map is exact whereas point-only remapping accumulates a bias, that the normalized step is Lipschitz uniformly in the curvature, that the two-timescale dynamics reach stationarity at explicit rates, that the gain from grouping is governed by Hessian-weighted spreads of the preferred curvatures, and that the full optimizer state is algorithmically stable. In experiments, HyperbolicMomentum reduces the held-out distortion of fixed-curvature momentum by up to **35%** on hierarchies whose metric drifts during training and attains a lower distortion in **all 48** configurations of a tree-reconstruction grid. Its learned curvatures follow branching factor and relation type and improve link prediction, and operator-level measurements match the theory.

This repository is the official PyTorch implementation of the paper. It contains the optimizer, the code and configuration of every experiment, and the saved results behind the paper's tables.

## 🧩 Method

Each structural group (a relation, a subtree, or a class) holds points $x$ in the Lorentz model $\mathbb{H}^d_{-K}$ of curvature $-K$, a momentum $m$ in the tangent space at $x$, and a curvature $K=K_-+\mathrm{softplus}(c)$. In the canonical coordinates

```math
q=\sqrt{K}\,x\in\mathbb{H}^d_{-1},\qquad p=\sqrt{K}\,m\in T_q\mathbb{H}^d_{-1},
```

a change of curvature is a change of scale on one fixed manifold, and the curvature acts as a preconditioner. Each iteration (Algorithm 1 in the paper) has a fast path and a slow path (Figure 1).

**Fast path: move on the current manifold.** The Riemannian gradient $\widehat g_t$ is averaged with the stored momentum, the step size is divided by the curvature–momentum scale, and the point and its momentum move together:

```math
\widetilde m_t=\beta\,m_t+(1-\beta)\,\widehat g_t,\qquad
\eta^{\mathrm{geo}}_t=\frac{\eta_t}{1+\gamma\sqrt{K_t}\,\lVert\widetilde m_t\rVert_{x_t}},
```

```math
x_{t+\frac12}=\mathrm{Exp}^{K_t}_{x_t}\big(-\eta^{\mathrm{geo}}_t\,\widetilde m_t\big),\qquad
m_{t+\frac12}=\mathrm{PT}^{K_t}_{x_t\to x_{t+\frac12}}\big(\widetilde m_t\big).
```

**Slow path: new curvature, joint state map.** The curvature takes a smaller step $\rho_t\ll\eta_t$ along its gradient $\widehat h_t$, computed at the fixed canonical point $q_t=\sqrt{K_t}x_t$, and the point and the momentum are mapped by the same factor:

```math
K_{t+1}=K_-+\mathrm{softplus}\big(c_t-\rho_t\,\widehat h_t\big),\qquad
a_t=\sqrt{K_t/K_{t+1}},
```

```math
x_{t+1}=a_t\,x_{t+\frac12},\qquad
m_{t+1}=\mathrm{Proj}_{x_{t+1}}\big(a_t\,m_{t+\frac12}\big).
```

Each mechanism removes one failure of fixed-manifold optimizers:

| When the curvature is learned | HyperbolicMomentum | Guarantee |
| :--- | :--- | :--- |
| Points leave the manifold | maps every point by the homothety $x\mapsto ax$ | the canonical state $(q,p)$ is preserved exactly |
| Momentum is left at the wrong scale | maps the momentum by the same factor $a$ | no bias, whereas point-only remapping settles at the relative error $\lvert 1-e^{\delta/2}\rvert/(1-\beta e^{\delta/2})$ |
| Step sensitivity grows with $\sqrt{K}$ | divides the step by $1+\gamma\sqrt{K}\lVert\widetilde m\rVert$ | the step is $\eta$-Lipschitz at every curvature once $\eta/\gamma\le\sqrt{6}$ |

Here $\delta$ is the change of $\log K$ per step and $\beta$ the momentum coefficient. At $\delta=-0.01$, point-only remapping leaves a momentum bias of 4.8% for $\beta=0.9$ and 20% for $\beta=0.98$. The implementation also caps each log-curvature step at $\pm\Delta$, keeps $K$ in $[K_-,K_+]$, bounds the canonical radius, and re-projects the momentum to remove floating-point tangency error. In knowledge-graph models whose entity embeddings are shared across relations, an entity belongs to no single manifold; for these models the learned curvatures and the normalized step are kept and the momentum map is omitted.

`Geometry.step()` in [`experiments/revision/geometry.py`](experiments/revision/geometry.py) implements this iteration; [Getting started](#-getting-started) shows how to use it.

## 📐 Theory

In the canonical coordinates, every group lives on a fixed hyperboloid of curvature $-1$, and one iteration of HyperbolicMomentum reads

```math
\begin{aligned}
p_t&=\beta P_{t-1}p_{t-1}+(1-\beta)\,A(u_t)\,\widehat g_t,\\
q_{t+1}&=\mathrm{Exp}^{1}_{q_t}\big[-\eta\,N_\gamma(p_t)\big],\qquad u_{t+1}=u_t-\rho\,\widehat b_t,
\end{aligned}
```

where $u=\log K$, $`A(u)=\mathrm{diag}(K_g I)_g`$ is a block-scalar preconditioner, $N_\gamma(v)=v/(1+\gamma\lVert v\rVert)$, $P_{t-1}$ is parallel transport, and $\widehat g_t,\widehat b_t$ are the stochastic gradients in $q$ and $u$. The table summarizes the main results (Table 1 of the paper). Section 4 states them, and Appendix B proves them; it opens with a notation table and a proof roadmap.

| Result | Statement | Paper |
| :--- | :--- | :--- |
| **Exact state map** | The joint homothety leaves $(q,p)$ unchanged, and the exact curvature gradient adds a homothety term, $\partial_{u_g}F=\partial_{u_g}\mathcal{J}-\tfrac12\nabla_{x_g}\mathcal{J}^{\top}x_g$. Point-only remapping instead settles at the momentum bias $\varepsilon_\infty=\lvert 1-e^{\delta/2}\rvert/(1-\beta e^{\delta/2})\approx\lvert\delta\rvert/(2(1-\beta))$. | Prop. 4.2, Cor. 4.3 |
| **Curvature-free sensitivity** | The optimal Lipschitz constant of the normalized step is $\eta\Lambda(\eta/\gamma)$ at every curvature, and the step is $\eta$-Lipschitz once $\eta/\gamma\le\sqrt{6}$. Without normalization, the constant grows exponentially in $\sqrt{K}$. | Thm. 4.5, Cor. 4.6 |
| **Momentum tracking** | The momentum tracks its moving target $A(u_t)g_t$, the canonical gradient preconditioned by the current curvatures, with an explicit finite-time error bound. | Thm. B.112 |
| **Two-timescale convergence** | With $\eta\asymp T^{-1/2}$, $\rho\asymp T^{-3/4}$, and growing batches, the average squared gradient norm decays as $O(T^{-1/2})$ for the points and as $O(T^{-1/4})$ for the curvatures. With constant batches, $\eta,\rho\asymp T^{-3/5}$, and $1-\beta\asymp T^{-2/5}$, both decay as $O(T^{-2/5})$. | Thms. 4.8, 4.9 |
| **Gain of grouping** | The excess loss of the best shared curvature lies between $\tfrac12V_\mu$ and $\tfrac12V_L$, two Hessian-weighted spreads of the preferred log-curvatures, and both bounds are attained. A $b$-ary tree with level spacing $\Delta r$ matches the volume growth of $\mathbb{H}^d_{-K}$ exactly at $K=\big(\log b/((d-1)\Delta r)\big)^2$. | Prop. 4.10, Thm. 4.12 |
| **Local dynamics** | Near a critical point, the slow curvature performs gradient descent on the profiled loss: $\zeta_k(\rho)=1-\rho\mu_k(S_\ast)+O(\rho^2)$, where $S_\ast$ is the Schur complement of the Hessian. An explicit region of attraction is given. | Thms. 4.13, B.257 |
| **Stability and generalization** | The full optimizer state (point, curvature, and momentum) is uniformly stable, $\epsilon_T=O\big(n^{-1}\sum_{k\lt T}r_\ast^k\big)$ with $r_\ast$ the Perron root of a $3\times3$ comparison matrix. This bounds the generalization gap in expectation and with high probability. | Lem. 4.14, Thms. 4.15, 4.16 |
| **Risk of grouping** | Grouped curvatures attain a lower population risk than a shared one whenever $\tfrac12V_\mu$ exceeds the optimization error plus twice the uniform deviation. | Thm. B.274, Cor. B.277 |

## 📊 Results

All hyperbolic optimizers share the model, the data split, the budget, and the FP32 Lorentz operations; they differ only in how they treat curvature and optimizer state. **Fixed-K** is Riemannian heavy-ball momentum with parallel transport at $K=1$, **Learned-K** learns grouped curvatures with Riemannian SGD and no momentum, and **Point-only** is HyperbolicMomentum without the momentum map. Every configuration is trained once. Table and figure numbers follow the paper, and `python scripts/paper_tables.py` prints Tables 2, 3, 11, and 12 from the saved records.

### Hierarchies with drifting metrics

Four trees of 250 nodes with branching factors 2, 4, 8, and 16 are embedded in one three-dimensional Lorentz factor each, and their pairwise tree distances are fitted on 80% of the node pairs; 10% are held out for validation and 10% for testing. Under smooth $s\times$ drift, the target distances of group $g$ grow linearly during training to $1+(s-1)g/4$ times their initial values, so each group needs a different and changing curvature. The abrupt condition jumps to the endpoint of $8\times$ drift at the midpoint of training, and the heterogeneous condition uses branching factors 2, 8, 32, and 128 without drift.

<div align="center">

<sub><b>Table 2.</b> Held-out distortion (%) on drifting hierarchies after 2000 updates from K₀ = 1 (lower is better); the reduction is relative to Fixed-K.</sub>

| Condition | Fixed-K | HyperbolicMomentum | Reduction |
| :--- | :---: | :---: | :---: |
| Static | 27.34 | **27.27** | 0.3% |
| Heterogeneous | 25.10 | **24.70** | 1.6% |
| Smooth 2× | 33.28 | **32.95** | 1.0% |
| Smooth 5× | 62.25 | **43.47** | **30.2%** |
| Smooth 8× | 74.11 | **48.13** | **35.1%** |
| Abrupt 8× | 74.17 | **61.76** | **16.7%** |

</div>

HyperbolicMomentum attains the lower distortion in every condition, and its margin grows with the drift: it removes about a third of the distortion under 5× and 8× smooth drift and keeps a 17% lead after the abrupt jump. Figure 2 shows why. A fixed curvature fixes the length scale of the geometry, so once the targets outgrow what $K=1$ can represent, the training loss of Fixed-K turns upward and keeps rising. HyperbolicMomentum instead lowers the curvature of each drifting group, which stretches its geometry with the data, and its loss levels off and then decreases. Point-only tracks HyperbolicMomentum in training loss because the curvatures move slowly; the [mechanism checks](#mechanism-checks) measure the momentum bias that remains.

<div align="center">
<img src="assets/drift_loss.png" alt="Training loss over 2000 updates under 2x, 5x and 8x smooth drift for Fixed-K momentum, HyperbolicMomentum and the point-only map." width="100%" />

<sub><b>Figure 2.</b> Training loss under smooth metric drift. Target distances grow up to (a) 2×, (b) 5×, and (c) 8× over 2000 updates from K₀ = 1.</sub>
</div>
<br />

The learned curvatures follow volume-growth matching (Figure 3): under weak drift they rise with the branching factor, and under strong drift they fall fastest in the group whose distances grow fastest. Broken down by group (Figure 5, Appendix D.1), the gain grows with the drift rate of the group; under 8× drift, HyperbolicMomentum nearly halves the distortion of the fastest-drifting group, from 75.3% to 38.9%.

<div align="center">
<img src="assets/curvature_trajectories.png" alt="Learned curvature of each of the four groups over 2000 updates under 2x, 5x and 8x smooth drift." width="62%" />

<sub><b>Figure 3.</b> Group curvatures learned by HyperbolicMomentum under smooth drift of (a) 2×, (b) 5×, and (c) 8×. Group g has branching factor 2<sup>g</sup>; dashed: K₀ = 1.</sub>
</div>
<br />

**Small but consistent gains without drift.** Binary, 4-ary, 8-ary, and variable-branching trees with 10³, 5·10³, and 10⁴ nodes are reconstructed in products of Lorentz factors of total dimension 2, 5, 10, and 20. On these 48 configurations the curvature has nothing to track, and all methods run 2000 updates with one fixed setting and no tuning. HyperbolicMomentum still ends below Fixed-K in every configuration (Appendix D.2). The margins are small and largest on the smallest trees. On stationary trees the advantage shows mainly in speed: on variable-branching trees, HyperbolicMomentum has the lowest distortion at every checkpoint from update 400 on (Table 15).

<div align="center">

<sub><b>Table 11.</b> Configurations in which HyperbolicMomentum ends below Fixed-K, and the relative reduction (%) in final distortion.</sub>

| Tree family | Wins | Mean reduction | Max reduction |
| :--- | :---: | :---: | :---: |
| Binary | 12/12 | 0.10 | 0.32 |
| 4-ary | 12/12 | 0.24 | 0.79 |
| 8-ary | 12/12 | 0.19 | 0.36 |
| Variable branching | 12/12 | 0.20 | 0.64 |
| **All families** | **48/48** | 0.18 | 0.79 |

</div>

### Learned curvature follows structure

On synthetic trees, the learned curvature of a group increases with its branching factor, as volume-growth matching predicts. Table 3 confirms this on a stress test with branching factors from 2 to 128, where HyperbolicMomentum also attains the lowest distortion. A larger curvature step $\rho$ lets the curvatures spread further and lowers the distortion, and HyperbolicMomentum is best at every step size. Beyond $\rho=10^{-2}$, the default, the training loss starts to rise.

<div align="center">

<sub><b>Table 3.</b> <i>Top:</i> distortion (%) and learned curvatures for branching factors 2, 8, 32, and 128. <i>Bottom:</i> distortion (%) on variable-branching trees after 1000 updates for three curvature steps (Fixed-K: 24.44), and the spread of the curvatures learned by HyperbolicMomentum.</sub>

| Branching heterogeneity | Distortion ↓ | Learned curvatures |
| :--- | :---: | :---: |
| Fixed-K | 22.87 | 1, 1, 1, 1 |
| Learned-K | 22.39 | 0.77, 0.94, 1.01, 1.03 |
| **HyperbolicMomentum** | **22.36** | 0.77, 0.95, 1.02, 1.03 |

| Curvature step ρ | 10⁻³ | 10⁻² | 10⁻¹ |
| :--- | :---: | :---: | :---: |
| Learned-K | 24.43 | 23.98 | 23.57 |
| **HyperbolicMomentum** | **24.39** | **23.95** | **23.51** |
| Spread of our curvatures | 0.01 | 0.07 | 0.16 |

</div>

<div align="center">
<img src="assets/learned_curvatures.png" alt="Learned curvature of each WN18RR relation, of the 15 FB15k-237 relations with the largest values, and of synthetic tree groups with different branching factors." width="100%" />

<sub><b>Figure 7.</b> Learned curvatures of (a) the 11 WN18RR relations, (b) the 15 FB15k-237 relations with the largest values, and (c) groups of synthetic trees with different branching factors. Dashed: fixed K = 1.</sub>
</div>
<br />

Relation curvatures mirror the hierarchy. On WN18RR, the hierarchical relations *member meronym*, *hypernym*, *has part*, and *instance hypernym* learn large curvatures, and *derivationally related form* reaches the upper bound, whereas the symmetric relations *similar to*, *verb group*, and *also see* stay close to $K=1$. FB15k-237 is less tree-like, and the spread of its curvatures is about a quarter of that on WN18RR (0.07 against 0.29).

**Better link prediction.** With the same Adam optimizer and scoring function, relation-specific curvatures raise WN18RR Hits@10 by 4.1% and lower its training loss by 2.8% (Table 12), and they raise FB15k-237 MRR by 2.2% (relative changes). These runs use sampled, unfiltered tail ranking, so they isolate the value of relation-specific curvature and are not comparable with filtered benchmark numbers.

<div align="center">

<sub><b>Table 12.</b> Link prediction on WN18RR with fixed and learned relation curvature, averaged over the last 5 or 10 evaluations. MRR and Hits@k in % (higher is better); training loss (lower is better).</sub>

| Evaluations | Curvature | MRR | Hits@1 | Hits@10 | Training loss |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Last 5 | Fixed K = 1 | 13.32 | **2.82** | 35.10 | 2.13 |
| Last 5 | Learned | **13.45** | 2.70 | **36.52** | **2.07** |
| Last 10 | Fixed K = 1 | 13.26 | **2.80** | 34.91 | 2.13 |
| Last 10 | Learned | **13.57** | 2.68 | **36.85** | **2.07** |

</div>

### Mechanism checks

<div align="center">
<img src="assets/mechanism_checks.png" alt="Left: transverse gain of one step versus sqrt(K) times the momentum norm, for the plain exponential step and the normalized step. Right: largest momentum error under curvature drift for point-only remapping and for the joint map in FP32 and FP64." width="62%" />

<sub><b>Figure 4.</b> Operator-level checks of the theory (curves: theory; marks: measurements). (a) Transverse gain of one step at the origin, η = γ = 1. (b) Largest momentum error over 2000 updates under the curvature drift K<sub>t</sub> = s<sup>−2t/2000</sup>, β = 0.98.</sub>
</div>
<br />

Across curvatures from 0.01 to 100, the measured transverse gain of one step lies on the theoretical curve to within $5.1\times10^{-8}$. The plain exponential step amplifies a transverse perturbation like $\sinh\lambda/\lambda$, more than a thousandfold at $\sqrt{K}\lVert m\rVert=10$, whereas the normalized step contracts it at every curvature, so one step size works at every curvature. Under a prescribed curvature drift, point-only remapping settles exactly on the predicted bias $\varepsilon_\infty$, whereas the joint map keeps the canonical momentum at round-off level in both FP32 and FP64, at the cost of one scalar multiplication per group.

## 🚀 Getting started

### Installation

```bash
git clone https://github.com/Hik289/manifold-hyperbolic-optimization.git
cd manifold-hyperbolic-optimization
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

[`requirements.txt`](requirements.txt) covers the optimizer, the synthetic experiments, and plotting. Add [`requirements-full.txt`](requirements-full.txt) for the graph, text, image, and knowledge-graph tasks. [`requirements-reproduction.txt`](requirements-reproduction.txt) records the exact versions used for the benchmark (Python 3.11, PyTorch 2.5.1, CUDA 12.4).

### Use the optimizer

The optimizer is implemented in [`experiments/revision/geometry.py`](experiments/revision/geometry.py). `Geometry` is a PyTorch module that owns the hyperbolic points of every structural group together with their momentum and curvature, and `method="B5"` selects HyperbolicMomentum. From the repository root:

```python
import torch
from experiments.revision.geometry import Geometry, L

groups, n, dim = 3, 64, 4
target = 1 + 2 * torch.rand(groups, n, n)          # toy target distances, one matrix per group
i, j = torch.triu_indices(n, n, 1)                 # all point pairs

# Each group holds n points in the Lorentz model of H^dim and learns its own curvature.
opt = Geometry([(n, dim)] * groups, method="B5", device="cpu", lr=1.0, rho=1e-2, beta=0.9)

for _ in range(200):
    opt.zero_grad()
    x, K = torch.stack(opt.chart_points()), opt.K()  # points (groups, n, dim + 1), curvatures (groups,)
    dist = L.dist(x[:, i], x[:, j], K[:, None])      # geodesic distances within each group
    loss = (dist / target[:, i, j] - 1).square().mean()
    loss.backward()                                  # gradients reach the points and the curvatures
    opt.step()                                       # fast path, then curvature step and joint map

print(f"loss {loss.item():.3f}; learned curvatures {[round(k, 3) for k in opt.K().tolist()]}")
```

`chart_points()` returns the points as functions of the curvature at fixed canonical coordinates, so autograd delivers the exact curvature gradient, homothety term included. `step()` runs the fast path of every group and then the slow curvature path with the joint state map. The other optimizers of the paper are selected with these codes:

| Method in the paper | `method` | Learned curvature | Momentum | Normalized step | Joint point–momentum map |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HyperbolicMomentum** | `B5` | ✓ per group | ✓ | ✓ | ✓ |
| Point-only | `A5` | ✓ per group | ✓ | ✓ | ✗ |
| Shared-K | `shared` | ✓ one for all groups | ✓ | ✓ | ✓ |
| Learned-K | `B4` | ✓ per group | ✗ | ✗ | ✗ |
| Fixed-K+N | `B35` | ✗ | ✓ | ✓ | ✗ |
| Fixed-K | `B3` | ✗ | ✓ | ✗ | ✗ |
| RSGD | `B2` | ✗ | ✗ | ✗ | ✗ |

The task models also accept `E`, a Euclidean control trained with the task's own optimizer.

### Run the checks

```bash
python experiments/revision/validate_geometry.py       # geometry operations and curvature derivatives
python -m unittest discover -s tests -v                # invariants and a three-update CPU run
python scripts/run_experiment.py --smoke --device cpu  # small synthetic run without downloads
```

All three run on a CPU in seconds. The smoke run writes to `artifacts/reproduction/runs/fixture_mechanism_B5/` and is marked `fixture_only`: it checks that the code runs and is not a benchmark result.

## 🧪 Reproducing the paper

Every experiment is a registered configuration in [`manifest.json`](experiments/revision/manifest.json) that fixes its training length, data split, and evaluation rule. `python scripts/run_experiment.py --list --family mechanism` lists the configurations of one family, and results go to `artifacts/reproduction/runs/<ID>/` unless `--work-dir` is given.

| Paper | Experiment | Code | Saved records |
| :--- | :--- | :--- | :--- |
| Table 2, Figures 2, 3, 5 | Drifting hierarchies | `scripts/run_experiment.py`, family `mechanism` | [`results/revision/`](results/revision/) |
| Table 11, Figure 6 | Tree-reconstruction grid | `scripts/run_experiment.py`, family `synthetic` | [`results/revision/`](results/revision/) |
| Table 3, Tables 15–16, Figures 7c, 8b | Grouped trees: branching, curvature step, convergence | [`experiments/train_multigroup.py`](experiments/train_multigroup.py) | [`results/historical/`](results/historical/), [`analysis/tables/`](analysis/tables/) |
| Tables 12–14, Figures 7a–b, 8a | Link prediction on WN18RR and FB15k-237 | [`experiments/train_kg.py`](experiments/train_kg.py) | [`results/historical/`](results/historical/), [`analysis/tables/`](analysis/tables/) |
| Figure 4 | Operator-level checks | [`experiments/revision/theory_diagnostics.py`](experiments/revision/theory_diagnostics.py) | written to `--out` |

**Drifting hierarchies.** Eighteen runs on generated trees, with no download; Table 2 uses `B3` and `B5`, and Figure 2 adds `A5`. Each saved run took two to three minutes.

```bash
for condition in static heterogeneous smooth2 smooth5 smooth8 abrupt8; do
  for method in B3 B5 A5; do  # Fixed-K, HyperbolicMomentum, Point-only
    python scripts/run_experiment.py --id mechanism_${condition}_independent_lorentz_3_${method} --device cuda
  done
done
```

**Tree-reconstruction grid.** All 48 configurations for each of the six optimizers in the grid:

```bash
python scripts/run_experiment.py --all-retained --family synthetic --device cuda
```

**Operator-level checks.** Measures the transverse gain and the momentum error of Figure 4 and writes `sensitivity.csv`, `transport.csv`, and `summary.json`; it needs a CUDA device:

```bash
python experiments/revision/theory_diagnostics.py --out artifacts/theory_diagnostics
```

**Grouped trees and link prediction.** These results come from the earlier scripts [`experiments/train_multigroup.py`](experiments/train_multigroup.py) and [`experiments/train_kg.py`](experiments/train_kg.py); `--help` lists their options. Their summaries are in [`results/historical/`](results/historical/) and [`analysis/tables/`](analysis/tables/).

**Check the numbers without training.**

```bash
python scripts/paper_tables.py       # Tables 2, 3, 11 and 12 from the saved records
python scripts/summarize_results.py  # completion status and configuration match of every saved run
```

The registered benchmark also covers graph, text, image, continual-learning, recommendation, taxonomy, link-prediction, and retrieval tasks. The [experiment guide](docs/EXPERIMENTS.md) explains data preparation and the evaluation rules for every task family, and the [results guide](results/README.md) describes the saved records.

## 📁 Repository structure

```text
experiments/
  revision/         optimizer (geometry.py), experiment runners, configurations, data preparation
  lorentz.py        Lorentz-model operations: distance, Exp, Log, parallel transport, projections
  train_*.py        earlier experiment scripts (grouped trees, link prediction, images)
scripts/            experiment launcher, record checks, and the paper's result tables
results/            records of every completed run
analysis/tables/    summaries of the earlier experiments (grouped trees, link prediction)
figures/            earlier plotting scripts
assets/             figures shown in this README
docs/               experiment guide, release notes, and the original research plan
tests/              geometry invariants, protocol checks, and the CPU entry point
```

## 📝 Citation

If you use HyperbolicMomentum in your research, please cite:

```bibtex
@misc{hyperbolicmomentum2026,
  title        = {HyperbolicMomentum: Optimizing Hyperbolic Models with Learned Curvature},
  author       = {{HyperbolicMomentum Contributors}},
  year         = {2026},
  howpublished = {GitHub},
  url          = {https://github.com/Hik289/manifold-hyperbolic-optimization}
}
```

## 📜 License

The code is released under the [MIT License](LICENSE). Third-party files keep their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
