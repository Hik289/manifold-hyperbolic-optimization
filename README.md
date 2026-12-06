<div align="center">

<h1>HyperbolicMomentum</h1>

<h3>Optimizing Hyperbolic Models with Learned Curvature</h3>

[![License: MIT](https://img.shields.io/badge/License-MIT-15857B?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)

<br />

<img src="assets/overview.png" alt="One HyperbolicMomentum iteration. Top: the fast path computes the Riemannian gradient, forms the momentum, takes a curvature-normalized geodesic step and transports the momentum. Bottom: the slow path updates the curvature, bounds its change, and maps the point and the momentum by the same homothety." width="100%" />

<sub><b>Figure 1.</b> One HyperbolicMomentum iteration for a structural group: the fast path moves on the current manifold (top), and the slow path updates the curvature and maps the point and its momentum together (bottom).</sub>

</div>

## Overview

Hyperbolic representations owe their efficiency on hierarchical data to negative curvature: the volume of a ball grows exponentially with its radius, as the number of nodes in a tree grows with its depth. The best curvature is a property of the data and is rarely known in advance, so modern hyperbolic models learn it, often one value per relation, layer, or subtree. Their optimizers, however, were designed for a fixed manifold, and learning the curvature moves the manifold under them:

- **Points leave the manifold.** A point of the manifold of curvature $-K$ does not lie on the manifold of curvature $-K'$.
- **Momentum goes stale.** Momentum is a tangent vector at the old point of the old manifold. Remapping only the point leaves it at the wrong scale, and the momentum memory accumulates the error.
- **Steps become unstable.** The exponential map stretches transverse perturbations by $\sinh(\sqrt{K}r)/(\sqrt{K}r)$, so a step that is harmless at small curvature becomes unstable, and numerically fragile, at large curvature.

The three effects share one source: lengths enter the geometry only through their product with $\sqrt{K}$. **HyperbolicMomentum** builds on this fact and treats curvature as part of the optimizer state. It learns one curvature per structural group on a slower timescale than the parameters, normalizes every geodesic step by the curvature–momentum scale $\sqrt{K}\lVert\widetilde m\rVert$, and carries each point and its momentum to the new curvature with a single homothety.

Against fixed-curvature momentum, HyperbolicMomentum reduces held-out distortion by up to **35%** on hierarchies whose metric drifts during training, and it attains a lower distortion in **all 48** configurations of a tree-reconstruction grid. The analysis proves that the state map is exact, that the normalized step is stable at every curvature, and that the coupled dynamics converge and generalize.

This repository contains the optimizer, the code and configuration of every experiment, the saved results, and the data behind the paper's figures and tables.

## Method

Each structural group (a relation, a subtree, or a class) holds points $x$ in the Lorentz model $\mathbb{H}^d_{-K}$ of curvature $-K$, a momentum $m$ in the tangent space at $x$, and a curvature $K=K_-+\mathrm{softplus}(c)$. In the canonical coordinates

```math
q=\sqrt{K}\,x\in\mathbb{H}^d_{-1},\qquad p=\sqrt{K}\,m\in T_q\mathbb{H}^d_{-1},
```

a change of curvature is a change of scale on one fixed manifold, and the curvature acts as a preconditioner. Each iteration has a fast path and a slow path (Figure 1).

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
| Momentum is stranded at the wrong scale | maps the momentum by the same factor $a$ | no bias, whereas point-only remapping settles at the relative error $\lvert 1-e^{\delta/2}\rvert/(1-\beta e^{\delta/2})$ |
| Step sensitivity grows with $\sqrt{K}$ | divides the step by $1+\gamma\sqrt{K}\lVert\widetilde m\rVert$ | the step is $\eta$-Lipschitz at every curvature once $\eta/\gamma\le\sqrt{6}$ |

Here $\delta$ is the change of $\log K$ per step and $\beta$ the momentum coefficient: at $\delta=-0.01$, point-only remapping leaves a momentum bias of 4.8% for $\beta=0.9$ and 20% for $\beta=0.98$. The implementation also caps each log-curvature step at $\pm\Delta$, keeps $K$ in $[K_-,K_+]$, bounds the canonical radius, and re-projects the momentum to remove floating-point tangency error. In knowledge-graph models whose entity embeddings are shared across relations, an entity has no single home manifold; there the learned curvatures and the normalized step are kept and the momentum map is omitted.

## Theory at a glance

The paper analyzes the iteration in canonical coordinates, where the curvature acts as a block-scalar preconditioner on a fixed manifold. Section 4 states the results; Appendix B proves them and opens with a notation table and a proof roadmap.

| Result | What it says |
| :--- | :--- |
| **Exact state map** | The joint homothety leaves $(q,p)$ unchanged. The exact curvature gradient adds a homothety term to the partial derivative: $\partial_{u_g}F=\partial_{u_g}\mathcal{J}-\tfrac12\nabla_{x_g}\mathcal{J}^{\top}x_g$, with $u_g=\log K_g$. |
| **Point-only bias** | Remapping only the point drives the momentum to the relative error $\varepsilon_\infty(\delta)=\lvert 1-e^{\delta/2}\rvert/(1-\beta e^{\delta/2})\approx\lvert\delta\rvert/(2(1-\beta))$, so the momentum memory amplifies the per-step error. |
| **Curvature-uniform sensitivity** | The singular values of the normalized step depend on the curvature and the momentum only through $\sqrt{K}\lVert m\rVert$, and its optimal Lipschitz constant does not depend on $K$. Once $\eta/\gamma\le\sqrt{6}$, the step is $\eta$-Lipschitz at every curvature. |
| **Two-timescale stationarity** | With $\eta\asymp T^{-1/2}$, $\rho\asymp T^{-3/4}$ and growing batches, the average squared gradient norm decays as $O(T^{-1/2})$ for the points and as $O(T^{-1/4})$ for the curvature. With constant batches, $\eta,\rho\asymp T^{-3/5}$ and $1-\beta\asymp T^{-2/5}$, both decay as $O(T^{-2/5})$. |
| **Volume-growth matching** | A $b$-ary tree with level spacing $\Delta r$ matches the sphere growth of $\mathbb{H}^d_{-K}$ exactly when $K=\big(\log b/((d-1)\Delta r)\big)^2$, so more branching calls for more curvature. |
| **Gain of grouping** | The excess loss of the best shared curvature lies between $\tfrac12V_\mu$ and $\tfrac12V_L$, two Hessian-weighted spreads of the preferred log-curvatures, and both bounds are attained. |
| **Stability and generalization** | The full optimizer state (point, curvature, and momentum) is uniformly stable, with an explicit $3\times3$ comparison system; this bounds the generalization gap in expectation and with high probability. |

## Results

All hyperbolic optimizers share the model, the data split, the budget, and the FP32 Lorentz operations; they differ only in how they treat curvature and optimizer state. **Fixed-K** is Riemannian heavy-ball momentum with parallel transport at $K=1$, **Learned-K** learns grouped curvatures with Riemannian SGD and no momentum, and **Point-only** is HyperbolicMomentum without the momentum map. Every configuration is trained once, and `python scripts/paper_tables.py` prints Tables 1–4 from the saved records.

### Hierarchies with drifting metrics

Four trees of 250 nodes with branching factors 2, 4, 8, and 16 are embedded in one three-dimensional Lorentz factor each, and their pairwise tree distances are fitted on 80% of the node pairs. Under smooth $s\times$ drift, the target distances of group $g$ grow linearly to $1+(s-1)g/4$ times their initial values, so each group needs a different and changing curvature. The abrupt condition applies the final rescaling of $8\times$ drift at once, at the midpoint, and the heterogeneous condition uses branching factors 2, 8, 32, and 128 without drift.

<div align="center">

<sub><b>Table 1.</b> Held-out distortion (%) on drifting hierarchies after 2000 updates from K₀ = 1 (lower is better).</sub>

| Condition | Fixed-K | HyperbolicMomentum | Reduction |
| :--- | :---: | :---: | :---: |
| Static | 27.34 | **27.27** | 0.3% |
| Heterogeneous | 25.10 | **24.70** | 1.6% |
| Smooth 2× | 33.28 | **32.95** | 1.0% |
| Smooth 5× | 62.25 | **43.47** | **30.2%** |
| Smooth 8× | 74.11 | **48.13** | **35.1%** |
| Abrupt 8× | 74.17 | **61.76** | **16.7%** |

</div>

HyperbolicMomentum attains the lower distortion in every condition, and its margin grows with the drift: under 5× and 8× smooth drift it removes about a third of the distortion, and after the abrupt jump it keeps a clear lead. Figure 2 shows why. Once the targets outgrow what $K=1$ can represent, the training loss of Fixed-K turns upward and keeps rising, whereas HyperbolicMomentum lowers the curvature of each drifting group, and its loss levels off and then decreases.

<div align="center">
<img src="assets/drift_loss.png" alt="Training loss over 2000 updates under 2x, 5x and 8x smooth drift for Fixed-K momentum, HyperbolicMomentum and the point-only map." width="100%" />

<sub><b>Figure 2.</b> Training loss under smooth metric drift. Target distances grow up to (a) 2×, (b) 5×, and (c) 8× over 2000 updates from K₀ = 1.</sub>
</div>
<br />

The learned curvatures follow the volume-growth rule (Figure 3). Under weak drift they rise with the branching factor; under strong drift they fall fastest in the group whose distances grow fastest.

<div align="center">
<img src="assets/curvature_trajectories.png" alt="Learned curvature of each of the four groups over 2000 updates under 2x, 5x and 8x smooth drift." width="62%" />

<sub><b>Figure 3.</b> Group curvatures learned by HyperbolicMomentum under smooth drift of (a) 2×, (b) 5×, and (c) 8×. Group g has branching factor 2<sup>g</sup>; dashed: K₀ = 1.</sub>
</div>

### Tree reconstruction grid

Binary, 4-ary, 8-ary, and variable-branching trees with 10³, 5·10³, and 10⁴ nodes are reconstructed in products of Lorentz factors of total dimension 2, 5, 10, and 20. Each of the 48 configurations is trained for 2000 updates with one fixed setting and no tuning.

<div align="center">

<sub><b>Table 2.</b> Configurations in which HyperbolicMomentum beats Fixed-K, and the relative reduction (%) in final distortion.</sub>

| Tree family | Wins | Mean reduction | Max reduction |
| :--- | :---: | :---: | :---: |
| Binary | 12/12 | 0.10 | 0.32 |
| 4-ary | 12/12 | 0.24 | 0.79 |
| 8-ary | 12/12 | 0.19 | 0.36 |
| Variable branching | 12/12 | 0.20 | 0.64 |
| **All families** | **48/48** | 0.18 | 0.79 |

</div>

HyperbolicMomentum reaches a lower final distortion than Fixed-K in all 48 configurations, for every tree family, size, and dimension. On these stationary trees the margins are small and largest on the smallest trees; because the grid uses one fixed setting, the consistent wins reflect the optimizer rather than a search.

### Learned curvature follows structure

<div align="center">
<img src="assets/learned_curvatures.png" alt="Learned curvature of each WN18RR relation, of the 15 FB15k-237 relations with the largest values, and of synthetic tree groups with different branching factors." width="100%" />

<sub><b>Figure 4.</b> Learned curvatures of (a) the 11 WN18RR relations, (b) the 15 FB15k-237 relations with the largest values, and (c) groups of synthetic trees with different branching factors. Dashed: fixed K = 1.</sub>
</div>
<br />

On WN18RR, the hierarchical relations *member meronym*, *hypernym*, *has part*, and *instance hypernym* learn large curvatures, and *derivationally related form* reaches the upper bound, whereas the symmetric relations *similar to*, *verb group*, and *also see* stay close to $K=1$. FB15k-237, whose relations are less tree-like, learns a much narrower spread. On synthetic trees, the learned curvature of a group increases with its branching factor, as volume-growth matching predicts. Table 3 confirms this on a stress test with branching factors from 2 to 128, where HyperbolicMomentum also attains the lowest distortion.

<div align="center">

<sub><b>Table 3.</b> Final distortion (%) and learned curvatures of four groups with branching factors 2, 8, 32, and 128.</sub>

| Method | Distortion ↓ | Learned curvatures |
| :--- | :---: | :---: |
| Fixed-K | 22.87 | 1, 1, 1, 1 |
| Learned-K | 22.39 | 0.77, 0.94, 1.01, 1.03 |
| **HyperbolicMomentum** | **22.36** | 0.77, 0.95, 1.02, 1.03 |

</div>

How far the curvatures move is set by the curvature step size $\rho$. A larger step lets the group curvatures spread further and lowers the distortion, and HyperbolicMomentum attains the lowest distortion at every step size (Table 4). At $\rho=10^{-1}$ the training loss starts to rise, so $\rho=10^{-2}$ is the default.

<div align="center">

<sub><b>Table 4.</b> Final distortion (%) on variable-branching trees after 1000 updates, and the spread of the curvatures learned by HyperbolicMomentum. Fixed-K reaches 24.44.</sub>

| Curvature step size | 10⁻³ | 10⁻² | 10⁻¹ |
| :--- | :---: | :---: | :---: |
| Learned-K | 24.43 | 23.98 | 23.57 |
| **HyperbolicMomentum** | **24.39** | **23.95** | **23.51** |
| Curvature spread | 0.01 | 0.07 | 0.16 |

</div>

Learned curvature also improves link prediction. With the same Adam optimizer and scoring function, relation-specific curvatures raise WN18RR Hits@10 by 4.1% and lower its training loss by 2.8%, and they raise FB15k-237 MRR by 2.2% (relative changes). These runs use sampled, unfiltered tail ranking, so they isolate the value of relation-specific curvature and are not comparable with filtered benchmark numbers.

### Mechanism checks

<div align="center">
<img src="assets/mechanism_checks.png" alt="Left: transverse gain of one step versus sqrt(K) times the momentum norm, for the plain exponential step and the normalized step. Right: largest momentum error under curvature drift for point-only remapping and for the joint map in FP32 and FP64." width="62%" />

<sub><b>Figure 5.</b> Operator-level checks of the theory (curves: theory; marks: measurements). (a) Transverse gain of one step at the origin, η = γ = 1. (b) Largest momentum error over 2000 updates under the curvature drift K<sub>t</sub> = s<sup>−2t/2000</sup>, β = 0.98.</sub>
</div>
<br />

Across curvatures from 0.01 to 100, the measured transverse gain of one step lies on the theoretical curve to within $5.1\times10^{-8}$. The plain exponential step amplifies a transverse perturbation like $\sinh\lambda/\lambda$, more than a thousandfold at $\sqrt{K}\lVert m\rVert=10$, whereas the normalized step contracts it. Under a prescribed curvature drift, point-only remapping settles exactly on the predicted bias $\varepsilon_\infty$, whereas the joint map keeps the canonical momentum at round-off level in both FP32 and FP64, at the cost of one scalar multiplication per group.

## Getting started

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

torch.manual_seed(0)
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

The smoke run writes to `artifacts/reproduction/runs/fixture_mechanism_B5/` and is marked `fixture_only`: it checks that the code runs and is not a benchmark result.

## Reproducing the paper

Every experiment is a registered configuration in [`manifest.json`](experiments/revision/manifest.json) that fixes its training length, seed, data split, and evaluation rule. `python scripts/run_experiment.py --list --family mechanism` lists the configurations of one family, and results go to `artifacts/reproduction/runs/<ID>/` unless `--work-dir` is given.

**Drifting hierarchies (Table 1, Figures 2–3).** Twelve runs on generated trees, with no download:

```bash
for condition in static heterogeneous smooth2 smooth5 smooth8 abrupt8; do
  for method in B3 B5; do  # Fixed-K and HyperbolicMomentum
    python scripts/run_experiment.py --id mechanism_${condition}_independent_lorentz_3_${method} --device cuda
  done
done
```

**Tree reconstruction grid (Table 2).** All 48 configurations, for each of the six optimizers in the grid:

```bash
python scripts/run_experiment.py --all-retained --family synthetic --device cuda
```

**Learned curvature (Tables 3–4, Figure 4).** These results come from the earlier grouped-tree and link-prediction scripts, [`experiments/train_multigroup.py`](experiments/train_multigroup.py) and [`experiments/train_kg.py`](experiments/train_kg.py). Their summaries are in [`results/historical/`](results/historical/) and [`analysis/tables/`](analysis/tables/).

**Check the numbers without training.**

```bash
python scripts/paper_tables.py       # Tables 1-4 from the saved records
python scripts/summarize_results.py  # completion status and configuration match of every saved run
```

**Compile the paper.** [`paper/main.tex`](paper/main.tex) is the complete paper in one file. Compile it with `python paper/scripts/build_paper.py` (TeX Live with `latexmk`), or upload the `paper/` folder to Overleaf with `main.tex` as the main document and pdfLaTeX as the compiler. `python paper/scripts/icml_figures.py` redraws Figures 2, 4, and 5 of the paper from the logged data, and `python paper/figure_sources/method_vector/render.py` redraws Figure 1; both reproduce the included figures exactly.

The registered benchmark also covers graph, text, image, continual-learning, recommendation, taxonomy, link-prediction, and retrieval tasks. The [experiment guide](docs/EXPERIMENTS.md) explains data preparation and the evaluation rules for every task family, and the [results guide](results/README.md) describes the saved records.

## Repository structure

```text
experiments/
  revision/         optimizer (geometry.py), experiment runners, configurations, data preparation
  lorentz.py        Lorentz-model operations: distance, Exp, Log, parallel transport, projections
  train_*.py        earlier experiment scripts (grouped trees, link prediction, images)
scripts/            experiment launcher, record checks, and the paper's main tables
results/            records of every completed run
analysis/tables/    summaries of the earlier experiments behind Tables 3 and 4
paper/              LaTeX sources of the paper (main.tex), its figures and figure code, data, and evidence records
figures/            earlier plotting scripts
assets/             figures shown in this README
docs/               experiment guide, release notes, and the original research plan
tests/              geometry invariants, protocol checks, and the CPU entry point
```

## Citation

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

## License

The code is released under the [MIT License](LICENSE). Third-party files, including the LaTeX style files, keep their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
