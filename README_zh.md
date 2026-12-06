<div align="center">

<h1>HyperbolicMomentum</h1>

<h3>在学习曲率的同时优化双曲模型</h3>

[![License: MIT](https://img.shields.io/badge/License-MIT-15857B?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)

<br />

<img src="assets/overview.png" alt="HyperbolicMomentum 的一次迭代。上：快路径计算黎曼梯度、形成动量、沿测地线走一步按曲率归一化的步长，并平行移动动量。下：慢路径更新曲率、限制曲率的变化幅度，并用同一个位似变换映射点与动量。" width="100%" />

<sub><b>图 1.</b> HyperbolicMomentum 对一个结构组的一次迭代：快路径在当前流形上移动（上），慢路径更新曲率，并把点与动量一起映射到新流形（下）。</sub>

</div>

## 概述

双曲表示之所以擅长层级数据，靠的是负曲率：球的体积随半径指数增长，正如树的节点数随深度指数增长。最合适的曲率取决于数据，事先很难知道，因此现代双曲模型直接学习曲率，常常每个关系、每层或每棵子树各学一个。然而，它们使用的优化器都是为固定流形设计的；一旦学习曲率，流形就在优化器脚下移动：

- **点离开流形。** 曲率为 $-K$ 的流形上的点并不在曲率为 $-K'$ 的流形上。
- **动量失效。** 动量是旧流形上旧点处的切向量。只重映射点会让动量停留在错误的尺度上，而动量的记忆会不断累积这个误差。
- **步长失稳。** 指数映射把横向扰动放大 $\sinh(\sqrt{K}r)/(\sqrt{K}r)$ 倍，因此在小曲率下无害的一步，到大曲率下会变得不稳定，数值上也很脆弱。

这三个问题同出一源：长度只以与 $\sqrt{K}$ 的乘积进入几何。**HyperbolicMomentum** 正是基于这一点，把曲率当作优化器状态的一部分：它为每个结构组学习一个曲率，更新速度慢于参数；用曲率–动量尺度 $\sqrt{K}\lVert\widetilde m\rVert$ 归一化每一步测地线更新；并用同一个位似变换把每个点和它的动量一起带到新的曲率。

与固定曲率的动量方法相比，HyperbolicMomentum 在度量随训练漂移的层级数据上把留出点对的失真最多降低 **35%**，并在树重建网格的 **全部 48 个** 配置上取得更低的失真。理论分析证明了状态映射是精确的、归一化步长在任意曲率下都稳定，以及耦合动力学的收敛性与泛化性。

本仓库包含优化器、每个实验的代码与配置、已保存的结果，以及论文图表背后的数据。

## 方法

每个结构组（一个关系、一棵子树或一个类别）在曲率为 $-K$ 的 Lorentz 模型 $\mathbb{H}^d_{-K}$ 中保存点 $x$、位于 $x$ 处切空间中的动量 $m$，以及曲率 $K=K_-+\mathrm{softplus}(c)$。在规范坐标

```math
q=\sqrt{K}\,x\in\mathbb{H}^d_{-1},\qquad p=\sqrt{K}\,m\in T_q\mathbb{H}^d_{-1}
```

下，改变曲率只是在同一个固定流形上改变尺度，曲率的作用相当于预条件子。每次迭代分为快、慢两条路径（图 1）。

**快路径：在当前流形上移动。** 将黎曼梯度 $\widehat g_t$ 与已存的动量加权平均，用曲率–动量尺度归一化步长，再让点和动量一起移动：

```math
\widetilde m_t=\beta\,m_t+(1-\beta)\,\widehat g_t,\qquad
\eta^{\mathrm{geo}}_t=\frac{\eta_t}{1+\gamma\sqrt{K_t}\,\lVert\widetilde m_t\rVert_{x_t}},
```

```math
x_{t+\frac12}=\mathrm{Exp}^{K_t}_{x_t}\big(-\eta^{\mathrm{geo}}_t\,\widetilde m_t\big),\qquad
m_{t+\frac12}=\mathrm{PT}^{K_t}_{x_t\to x_{t+\frac12}}\big(\widetilde m_t\big).
```

**慢路径：更新曲率并联合映射状态。** 曲率沿梯度 $\widehat h_t$ 走一小步 $\rho_t\ll\eta_t$，该梯度在固定的规范点 $q_t=\sqrt{K_t}x_t$ 处计算；随后点和动量乘以同一个系数：

```math
K_{t+1}=K_-+\mathrm{softplus}\big(c_t-\rho_t\,\widehat h_t\big),\qquad
a_t=\sqrt{K_t/K_{t+1}},
```

```math
x_{t+1}=a_t\,x_{t+\frac12},\qquad
m_{t+1}=\mathrm{Proj}_{x_{t+1}}\big(a_t\,m_{t+\frac12}\big).
```

每个机制各自消除固定流形优化器的一个问题：

| 学习曲率时的问题 | HyperbolicMomentum 的做法 | 理论保证 |
| :--- | :--- | :--- |
| 点离开流形 | 用位似变换 $x\mapsto ax$ 映射每个点 | 规范状态 $(q,p)$ 严格保持不变 |
| 动量停留在错误尺度 | 用同一个系数 $a$ 映射动量 | 没有偏差；只映射点时，相对误差收敛到 $\lvert 1-e^{\delta/2}\rvert/(1-\beta e^{\delta/2})$ |
| 步长敏感度随 $\sqrt{K}$ 增长 | 步长除以 $1+\gamma\sqrt{K}\lVert\widetilde m\rVert$ | 只要 $\eta/\gamma\le\sqrt{6}$，任意曲率下每一步都是 $\eta$-Lipschitz 的 |

其中 $\delta$ 是每步 $\log K$ 的变化量，$\beta$ 是动量系数：当 $\delta=-0.01$ 时，只映射点会让动量偏差在 $\beta=0.9$ 时达到 4.8%，在 $\beta=0.98$ 时达到 20%。实现中还把每步对数曲率的变化限制在 $\pm\Delta$ 以内，让 $K$ 保持在 $[K_-,K_+]$ 中，限制规范半径，并把动量重新投影到切空间以消除浮点误差。知识图谱模型的实体嵌入由多个关系共享，一个实体没有唯一所属的流形；这种情况下保留学习的曲率和归一化步长，省略动量的跨曲率映射。

## 理论概览

论文在规范坐标下分析这一迭代：曲率在固定流形上表现为分块标量预条件子。第 4 节给出结果，附录 B 给出全部证明，并在开头附有符号表和证明路线图。

| 结果 | 内容 |
| :--- | :--- |
| **精确的状态映射** | 联合位似变换保持 $(q,p)$ 不变。精确的曲率梯度在偏导数之外多出一个位似项：$\partial_{u_g}F=\partial_{u_g}\mathcal{J}-\tfrac12\nabla_{x_g}\mathcal{J}^{\top}x_g$，其中 $u_g=\log K_g$。 |
| **只映射点的偏差** | 只映射点会使动量的相对误差收敛到 $\varepsilon_\infty(\delta)=\lvert 1-e^{\delta/2}\rvert/(1-\beta e^{\delta/2})\approx\lvert\delta\rvert/(2(1-\beta))$，即动量记忆把每步的误差放大。 |
| **对曲率一致的敏感度** | 归一化步长的奇异值只通过 $\sqrt{K}\lVert m\rVert$ 依赖曲率和动量，其最优 Lipschitz 常数与 $K$ 无关。只要 $\eta/\gamma\le\sqrt{6}$，任意曲率下每一步都是 $\eta$-Lipschitz 的。 |
| **双时间尺度的平稳性** | 取 $\eta\asymp T^{-1/2}$、$\rho\asymp T^{-3/4}$ 并逐步增大批量时，梯度范数平方的平均值对点以 $O(T^{-1/2})$、对曲率以 $O(T^{-1/4})$ 衰减。批量固定时，取 $\eta,\rho\asymp T^{-3/5}$ 和 $1-\beta\asymp T^{-2/5}$，两者都以 $O(T^{-2/5})$ 衰减。 |
| **体积增长匹配** | 层间距为 $\Delta r$ 的 $b$ 叉树，恰好在 $K=\big(\log b/((d-1)\Delta r)\big)^2$ 时与 $\mathbb{H}^d_{-K}$ 中球面的增长速度一致：分支越多，所需曲率越大。 |
| **分组的收益** | 最优共享曲率的额外损失介于 $\tfrac12V_\mu$ 与 $\tfrac12V_L$ 之间，二者是各组偏好对数曲率的 Hessian 加权离散度，且两个界都可以取到。 |
| **稳定性与泛化** | 优化器的完整状态（点、曲率和动量）是一致稳定的，并由一个显式的 $3\times3$ 比较系统刻画；由此得到期望意义下和高概率意义下的泛化误差界。 |

## 实验结果

所有双曲优化器使用相同的模型、数据划分、训练预算和 FP32 Lorentz 运算，只在处理曲率与优化器状态的方式上不同。**Fixed-K** 是在 $K=1$ 下带平行移动的黎曼 heavy-ball 动量；**Learned-K** 用不带动量的黎曼 SGD 学习分组曲率；**Point-only** 是去掉动量映射的 HyperbolicMomentum。每个配置训练一次，`python scripts/paper_tables.py` 可以从已保存的记录中打印表 1–4。

### 度量漂移的层级结构

把四棵 250 个节点的树（分支因子分别为 2、4、8、16）各自嵌入一个三维 Lorentz 因子，用 80% 的节点对拟合树上距离。在平滑 $s\times$ 漂移下，第 $g$ 组的目标距离在训练中线性增长到初始值的 $1+(s-1)g/4$ 倍，因此各组需要不同且不断变化的曲率。突变条件在训练中点一次性施加 $8\times$ 漂移的最终缩放；异质条件使用分支因子 2、8、32、128，没有漂移。

<div align="center">

<sub><b>表 1.</b> 从 K₀ = 1 出发训练 2000 步后，漂移层级结构上留出点对的失真（%，越低越好）。</sub>

| 条件 | Fixed-K | HyperbolicMomentum | 降低 |
| :--- | :---: | :---: | :---: |
| 静态 | 27.34 | **27.27** | 0.3% |
| 异质 | 25.10 | **24.70** | 1.6% |
| 平滑 2× | 33.28 | **32.95** | 1.0% |
| 平滑 5× | 62.25 | **43.47** | **30.2%** |
| 平滑 8× | 74.11 | **48.13** | **35.1%** |
| 突变 8× | 74.17 | **61.76** | **16.7%** |

</div>

HyperbolicMomentum 在每个条件下的失真都更低，而且漂移越强优势越大：在 5× 和 8× 平滑漂移下，它消除了约三分之一的失真；突变之后也保持明显领先。图 2 说明了原因：一旦目标距离超出 $K=1$ 的表示能力，Fixed-K 的训练损失就转而上升并持续增大，而 HyperbolicMomentum 降低了每个漂移组的曲率，损失先趋于平稳，随后下降。

<div align="center">
<img src="assets/drift_loss.png" alt="在 2×、5×、8× 平滑漂移下，Fixed-K 动量、HyperbolicMomentum 和只映射点的方法在 2000 步内的训练损失。" width="100%" />

<sub><b>图 2.</b> 平滑度量漂移下的训练损失。从 K₀ = 1 出发，目标距离在 2000 步内分别增长到 (a) 2×、(b) 5×、(c) 8×。</sub>
</div>
<br />

学到的曲率符合体积增长规律（图 3）：漂移较弱时，曲率随分支因子增大；漂移较强时，距离增长最快的组，曲率下降也最快。

<div align="center">
<img src="assets/curvature_trajectories.png" alt="在 2×、5×、8× 平滑漂移下，四个组学到的曲率在 2000 步内的变化。" width="62%" />

<sub><b>图 3.</b> 在 (a) 2×、(b) 5×、(c) 8× 平滑漂移下 HyperbolicMomentum 学到的各组曲率。第 g 组的分支因子为 2<sup>g</sup>；虚线：K₀ = 1。</sub>
</div>

### 树重建网格

在总维数为 2、5、10、20 的 Lorentz 因子乘积空间中，重建节点数为 10³、5·10³、10⁴ 的二叉树、4 叉树、8 叉树和变分支树。全部 48 个配置都训练 2000 步，使用同一组固定设置，不做调参。

<div align="center">

<sub><b>表 2.</b> HyperbolicMomentum 优于 Fixed-K 的配置数，以及最终失真的相对降低（%）。</sub>

| 树的类型 | 胜出 | 平均降低 | 最大降低 |
| :--- | :---: | :---: | :---: |
| 二叉树 | 12/12 | 0.10 | 0.32 |
| 4 叉树 | 12/12 | 0.24 | 0.79 |
| 8 叉树 | 12/12 | 0.19 | 0.36 |
| 变分支树 | 12/12 | 0.20 | 0.64 |
| **全部** | **48/48** | 0.18 | 0.79 |

</div>

HyperbolicMomentum 在全部 48 个配置中的最终失真都低于 Fixed-K，覆盖每一种树、每一种规模和每一个维数。在这些静态的树上，优势幅度较小，在最小的树上最大；由于整个网格只用一组固定设置，稳定的胜出反映的是优化器本身，而不是调参。

### 学到的曲率反映结构

<div align="center">
<img src="assets/learned_curvatures.png" alt="WN18RR 各关系、FB15k-237 中曲率最大的 15 个关系，以及不同分支因子的合成树组学到的曲率。" width="100%" />

<sub><b>图 4.</b> 学到的曲率：(a) WN18RR 的 11 个关系，(b) FB15k-237 中曲率最大的 15 个关系，(c) 不同分支因子的合成树组。虚线：固定 K = 1。</sub>
</div>
<br />

在 WN18RR 上，层级关系 *member meronym*、*hypernym*、*has part* 和 *instance hypernym* 学到较大的曲率，*derivationally related form* 达到上界；而对称关系 *similar to*、*verb group* 和 *also see* 的曲率接近 $K=1$。FB15k-237 的关系不那么像树，学到的曲率分布也窄得多。在合成树上，一组的曲率随分支因子增大，与体积增长匹配的预测一致。表 3 在分支因子从 2 到 128 的压力测试中验证了这一点，HyperbolicMomentum 在其中的失真也最低。

<div align="center">

<sub><b>表 3.</b> 分支因子为 2、8、32、128 的四个组的最终失真（%）与学到的曲率。</sub>

| 方法 | 失真 ↓ | 学到的曲率 |
| :--- | :---: | :---: |
| Fixed-K | 22.87 | 1, 1, 1, 1 |
| Learned-K | 22.39 | 0.77, 0.94, 1.01, 1.03 |
| **HyperbolicMomentum** | **22.36** | 0.77, 0.95, 1.02, 1.03 |

</div>

曲率能移动多远由曲率步长 $\rho$ 决定。步长越大，各组曲率分得越开，失真也越低；在每个步长下，HyperbolicMomentum 的失真都最低（表 4）。当 $\rho=10^{-1}$ 时训练损失开始上升，因此默认取 $\rho=10^{-2}$。

<div align="center">

<sub><b>表 4.</b> 变分支树上训练 1000 步后的最终失真（%），以及 HyperbolicMomentum 学到的曲率的离散度。Fixed-K 为 24.44。</sub>

| 曲率步长 | 10⁻³ | 10⁻² | 10⁻¹ |
| :--- | :---: | :---: | :---: |
| Learned-K | 24.43 | 23.98 | 23.57 |
| **HyperbolicMomentum** | **24.39** | **23.95** | **23.51** |
| 曲率离散度 | 0.01 | 0.07 | 0.16 |

</div>

学习曲率也能改进链接预测。在相同的 Adam 优化器和打分函数下，按关系学习的曲率使 WN18RR 的 Hits@10 提高 4.1%、训练损失降低 2.8%，使 FB15k-237 的 MRR 提高 2.2%（均为相对变化）。这些实验使用采样的、未过滤的尾实体排序，用来单独衡量按关系学习曲率的作用，不能与过滤设置下的基准数字直接比较。

### 机制验证

<div align="center">
<img src="assets/mechanism_checks.png" alt="左：普通指数映射步和归一化步的单步横向增益随 sqrt(K) 乘以动量范数的变化。右：曲率漂移下，只映射点与联合映射（FP32 和 FP64）的最大动量误差。" width="62%" />

<sub><b>图 5.</b> 理论的算子级验证（曲线：理论；标记：实测）。(a) 原点处单步的横向增益，η = γ = 1。(b) 曲率按 K<sub>t</sub> = s<sup>−2t/2000</sup> 漂移时 2000 步内的最大动量误差，β = 0.98。</sub>
</div>
<br />

在 0.01 到 100 的曲率范围内，实测的单步横向增益与理论曲线的差距不超过 $5.1\times10^{-8}$。普通指数映射步按 $\sinh\lambda/\lambda$ 放大横向扰动，在 $\sqrt{K}\lVert m\rVert=10$ 时放大一千倍以上，而归一化步会把它压缩。在给定的曲率漂移下，只映射点的误差恰好收敛到理论预测的偏差 $\varepsilon_\infty$；联合映射则在 FP32 和 FP64 下都把规范动量的误差保持在舍入误差量级，代价只是每组一次标量乘法。

## 快速上手

### 安装

```bash
git clone https://github.com/Hik289/manifold-hyperbolic-optimization.git
cd manifold-hyperbolic-optimization
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

[`requirements.txt`](requirements.txt) 包含优化器、合成实验和绘图所需的依赖。运行图、文本、图像和知识图谱任务时，还需安装 [`requirements-full.txt`](requirements-full.txt)。[`requirements-reproduction.txt`](requirements-reproduction.txt) 记录了完整实验所用的确切版本（Python 3.11、PyTorch 2.5.1、CUDA 12.4）。

### 使用优化器

优化器实现在 [`experiments/revision/geometry.py`](experiments/revision/geometry.py) 中。`Geometry` 是一个 PyTorch 模块，持有每个结构组的双曲点及其动量和曲率；`method="B5"` 即 HyperbolicMomentum。在仓库根目录运行：

```python
import torch
from experiments.revision.geometry import Geometry, L

torch.manual_seed(0)
groups, n, dim = 3, 64, 4
target = 1 + 2 * torch.rand(groups, n, n)          # 示例用的目标距离，每组一个矩阵
i, j = torch.triu_indices(n, n, 1)                 # 所有点对

# 每组在 H^dim 的 Lorentz 模型中保存 n 个点，并学习自己的曲率。
opt = Geometry([(n, dim)] * groups, method="B5", device="cpu", lr=1.0, rho=1e-2, beta=0.9)

for _ in range(200):
    opt.zero_grad()
    x, K = torch.stack(opt.chart_points()), opt.K()  # 点 (groups, n, dim + 1)，曲率 (groups,)
    dist = L.dist(x[:, i], x[:, j], K[:, None])      # 各组内部的测地距离
    loss = (dist / target[:, i, j] - 1).square().mean()
    loss.backward()                                  # 梯度同时传到点和曲率
    opt.step()                                       # 先走快路径，再更新曲率并联合映射

print(f"loss {loss.item():.3f}; learned curvatures {[round(k, 3) for k in opt.K().tolist()]}")
```

`chart_points()` 在规范坐标固定的前提下把点表示为曲率的函数，因此自动微分直接给出包含位似项的精确曲率梯度。`step()` 先对每个组执行快路径，再执行慢路径的曲率更新与联合状态映射。论文中的其他优化器用以下代号选择：

| 论文中的方法 | `method` | 学习曲率 | 动量 | 归一化步长 | 点与动量联合映射 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HyperbolicMomentum** | `B5` | ✓ 每组一个 | ✓ | ✓ | ✓ |
| Point-only | `A5` | ✓ 每组一个 | ✓ | ✓ | ✗ |
| Shared-K | `shared` | ✓ 所有组共享 | ✓ | ✓ | ✓ |
| Learned-K | `B4` | ✓ 每组一个 | ✗ | ✗ | ✗ |
| Fixed-K+N | `B35` | ✗ | ✓ | ✓ | ✗ |
| Fixed-K | `B3` | ✗ | ✓ | ✗ | ✗ |
| RSGD | `B2` | ✗ | ✗ | ✗ | ✗ |

任务模型还接受 `E`，即使用任务自身欧氏优化器的欧氏对照。

### 运行检查

```bash
python experiments/revision/validate_geometry.py       # 几何运算与曲率导数
python -m unittest discover -s tests -v                # 不变量检查和三步 CPU 运行
python scripts/run_experiment.py --smoke --device cpu  # 无需下载数据的小型合成运行
```

小型运行的输出位于 `artifacts/reproduction/runs/fixture_mechanism_B5/`，带有 `fixture_only` 标记：它只检查代码能否运行，不是基准结果。

## 复现论文

每个实验都是 [`manifest.json`](experiments/revision/manifest.json) 中登记的配置，规定了训练长度、随机种子、数据划分和评估规则。`python scripts/run_experiment.py --list --family mechanism` 列出一个任务族的全部配置；结果默认保存在 `artifacts/reproduction/runs/<ID>/`，也可以用 `--work-dir` 指定位置。

**度量漂移的层级结构（表 1，图 2–3）。** 共 12 次运行，数据由程序生成，无需下载：

```bash
for condition in static heterogeneous smooth2 smooth5 smooth8 abrupt8; do
  for method in B3 B5; do  # Fixed-K 与 HyperbolicMomentum
    python scripts/run_experiment.py --id mechanism_${condition}_independent_lorentz_3_${method} --device cuda
  done
done
```

**树重建网格（表 2）。** 网格中六种优化器各自的全部 48 个配置：

```bash
python scripts/run_experiment.py --all-retained --family synthetic --device cuda
```

**学到的曲率（表 3–4，图 4）。** 这些结果来自早期的分组树与链接预测脚本 [`experiments/train_multigroup.py`](experiments/train_multigroup.py) 和 [`experiments/train_kg.py`](experiments/train_kg.py)，汇总记录保存在 [`results/historical/`](results/historical/) 和 [`analysis/tables/`](analysis/tables/) 中。

**无需训练即可核对数字。**

```bash
python scripts/paper_tables.py       # 从已保存的记录生成表 1-4
python scripts/summarize_results.py  # 检查每个已保存运行的完成状态与配置是否一致
```

**编译论文。** [`paper/main.tex`](paper/main.tex) 是单文件的完整论文。可以用 `python paper/scripts/build_paper.py`（需要 TeX Live 和 `latexmk`）编译，也可以把 `paper/` 文件夹上传到 Overleaf，主文件选 `main.tex`，编译器选 pdfLaTeX。`python paper/scripts/icml_figures.py` 用记录的数据重画论文的图 2、4、5，`python paper/figure_sources/method_vector/render.py` 重画图 1；两者都能完全复现仓库中的图。

登记的基准还包括图、文本、图像、持续学习、推荐、分类层级、链接预测和检索任务。[实验指南](docs/EXPERIMENTS.md)说明了每个任务族的数据准备和评估规则，[结果说明](results/README.md)介绍了已保存的记录。

## 仓库结构

```text
experiments/
  revision/         优化器（geometry.py）、实验运行器、配置和数据准备
  lorentz.py        Lorentz 模型运算：距离、Exp、Log、平行移动和投影
  train_*.py        早期实验脚本（分组树、链接预测、图像）
scripts/            实验启动、记录检查与论文主表
results/            所有已完成运行的记录
analysis/tables/    表 3 和表 4 所用早期实验的汇总
paper/              论文 LaTeX 源码（main.tex）、论文的图与画图代码、数据和证据记录
figures/            早期绘图脚本
assets/             本 README 中的图
docs/               实验指南、发布说明和最初的研究计划
tests/              几何不变量、实验流程检查和 CPU 入口检查
```

## 引用

如果 HyperbolicMomentum 对你的研究有帮助，请引用：

```bibtex
@misc{hyperbolicmomentum2026,
  title        = {HyperbolicMomentum: Optimizing Hyperbolic Models with Learned Curvature},
  author       = {{HyperbolicMomentum Contributors}},
  year         = {2026},
  howpublished = {GitHub},
  url          = {https://github.com/Hik289/manifold-hyperbolic-optimization}
}
```

## 许可证

代码以 [MIT 许可证](LICENSE)发布。第三方文件（包括 LaTeX 样式文件）保留各自的许可证，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
