<p align="right"><a href="README.md">English</a> &nbsp;|&nbsp; <b>简体中文</b></p>

<div align="center">

<h1>HyperbolicMomentum</h1>

<h3>在学习曲率的同时优化双曲模型</h3>

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-15857B?style=flat-square)](LICENSE)

<p>
  <a href="#-概述"><b>概述</b></a> &nbsp;·&nbsp;
  <a href="#-方法"><b>方法</b></a> &nbsp;·&nbsp;
  <a href="#-理论"><b>理论</b></a> &nbsp;·&nbsp;
  <a href="#-实验结果"><b>实验结果</b></a> &nbsp;·&nbsp;
  <a href="#-快速上手"><b>快速上手</b></a> &nbsp;·&nbsp;
  <a href="#-复现论文"><b>复现论文</b></a> &nbsp;·&nbsp;
  <a href="#-引用"><b>引用</b></a>
</p>

<img src="assets/overview.png" alt="HyperbolicMomentum 的一次迭代。上：快路径计算黎曼梯度、形成动量、沿测地线走一步按曲率归一化的步长，并平行移动动量。下：慢路径更新曲率、限制曲率的变化幅度，并用同一个位似变换映射点与动量。" width="100%" />

<sub><b>图 1.</b> HyperbolicMomentum 对一个结构组的一次迭代。<i>上：</i>快路径把黎曼梯度与已存的动量加权平均，沿测地线走一步按曲率归一化的步长，并平行移动动量。<i>下：</i>慢路径以更慢的时间尺度更新曲率，并用同一个位似变换映射点与动量，使二者的规范状态 (q, p) 保持不变。</sub>

</div>

## 📖 概述

双曲表示之所以擅长层级数据，靠的是负曲率：球的体积随半径指数增长，正如树的节点数随深度指数增长。最合适的曲率取决于数据，事先很难知道，因此现代双曲模型直接学习曲率，常常每个关系、每层或每棵子树各学一个。然而，它们使用的优化器都是为固定流形设计的；一旦学习曲率，流形就会在相邻两步之间改变：

- **点离开流形。** 曲率为 $-K$ 的流形上的点并不在曲率为 $-K'$ 的流形上，因此每次更新曲率都必须同时移动参数。
- **动量失效。** 动量是旧流形上旧点处的切向量。只重映射点会让动量停留在错误的尺度上，而动量的记忆会不断累积这个误差。
- **步长失稳。** 指数映射把横向扰动放大 $\sinh(\sqrt{K}r)/(\sqrt{K}r)$ 倍，因此在小曲率下无害的一步，到大曲率下会变得不稳定，数值上也很脆弱。

这三个问题同出一源：长度只以与 $\sqrt{K}$ 的乘积进入几何。**HyperbolicMomentum** 正是基于这一点，把曲率当作优化器状态的一部分：它为每个结构组学习一个曲率，更新速度慢于参数；用曲率–动量尺度 $\sqrt{K}\lVert\widetilde m\rVert$ 归一化每一步测地线更新；并用同一个位似变换把每个点和它的动量一起带到新的曲率。

我们证明了：这一状态映射是精确的，而只映射点会累积偏差；归一化步长的 Lipschitz 常数与曲率无关；双时间尺度动力学以显式速率达到平稳点；分组带来的收益由各组偏好曲率的 Hessian 加权离散度决定；优化器的完整状态具有算法稳定性。实验中，在度量随训练漂移的层级数据上，HyperbolicMomentum 把固定曲率动量方法的留出点对失真最多降低 **35%**，并在树重建网格的 **全部 48 个** 配置上取得更低的失真。学到的曲率反映分支因子和关系类型，并能改进链接预测；算子级的实测结果也与理论一致。

本仓库是论文的官方 PyTorch 实现，包含优化器、每个实验的代码与配置，以及论文表格所依据的已保存结果。

## 🧩 方法

每个结构组（一个关系、一棵子树或一个类别）在曲率为 $-K$ 的 Lorentz 模型 $\mathbb{H}^d_{-K}$ 中保存点 $x$、位于 $x$ 处切空间中的动量 $m$，以及曲率 $K=K_-+\mathrm{softplus}(c)$。在规范坐标

```math
q=\sqrt{K}\,x\in\mathbb{H}^d_{-1},\qquad p=\sqrt{K}\,m\in T_q\mathbb{H}^d_{-1}
```

下，改变曲率只是在同一个固定流形上改变尺度，曲率的作用相当于预条件子。每次迭代（论文中的算法 1）分为快、慢两条路径（图 1）。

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

其中 $\delta$ 是每步 $\log K$ 的变化量，$`\beta`$ 是动量系数：当 $\delta=-0.01$ 时，只映射点会让动量偏差在 $\beta=0.9$ 时达到 4.8%，在 $\beta=0.98$ 时达到 20%。实现中还把每步对数曲率的变化限制在 $\pm\Delta$ 以内，让 $K$ 保持在 $[K_-,K_+]$ 中，限制规范半径，并把动量重新投影到切空间以消除浮点误差。知识图谱模型的实体嵌入由多个关系共享，一个实体没有唯一所属的流形；这种情况下保留学习的曲率和归一化步长，省略动量的跨曲率映射。

[`experiments/revision/geometry.py`](experiments/revision/geometry.py) 中的 `Geometry.step()` 实现了这一迭代，用法见[快速上手](#-快速上手)。

## 📐 理论

在规范坐标下，每个组都位于曲率为 $-1$ 的固定双曲面上，HyperbolicMomentum 的一次迭代可写为

```math
\begin{aligned}
p_t&=\beta P_{t-1}p_{t-1}+(1-\beta)\,A(u_t)\,\widehat g_t,\\
q_{t+1}&=\mathrm{Exp}^{1}_{q_t}\big[-\eta\,N_\gamma(p_t)\big],\qquad u_{t+1}=u_t-\rho\,\widehat b_t,
\end{aligned}
```

其中 $u=\log K$，$`A(u)=\mathrm{diag}(K_g I)_g`$ 是分块标量预条件子，$`N_\gamma(v)=v/(1+\gamma\lVert v\rVert)`$，$`P_{t-1}`$ 是平行移动，$`\widehat g_t,\widehat b_t`$ 分别是关于 $q$ 和 $u$ 的随机梯度。下表汇总了主要结果（对应论文表 1）。第 4 节给出这些结果，附录 B 给出全部证明，并在开头附有符号表和证明路线图。

| 结果 | 内容 | 论文位置 |
| :--- | :--- | :--- |
| **精确的状态映射** | 联合位似变换保持 $(q,p)$ 不变，精确的曲率梯度在偏导数之外多出一个位似项：$`\partial_{u_g}F=\partial_{u_g}\mathcal{J}-\tfrac12\nabla_{x_g}\mathcal{J}^{\top}x_g`$。只映射点则会使动量的相对误差收敛到 $\varepsilon_\infty=\lvert 1-e^{\delta/2}\rvert/(1-\beta e^{\delta/2})\approx\lvert\delta\rvert/(2(1-\beta))$。 | 命题 4.2、推论 4.3 |
| **与曲率无关的敏感度** | 归一化步长的最优 Lipschitz 常数在任意曲率下都等于 $\eta\Lambda(\eta/\gamma)$；只要 $\eta/\gamma\le\sqrt{6}$，每一步都是 $\eta$-Lipschitz 的。不做归一化时，该常数随 $\sqrt{K}$ 指数增长。 | 定理 4.5、推论 4.6 |
| **动量跟踪** | 动量跟踪其不断移动的目标 $A(u_t)g_t$，即经当前曲率预条件的规范梯度，并有显式的有限时间误差界。 | 定理 B.112 |
| **双时间尺度收敛** | 取 $\eta\asymp T^{-1/2}$、$`\rho\asymp T^{-3/4}`$ 并逐步增大批量时，梯度范数平方的平均值对点以 $O(T^{-1/2})$、对曲率以 $O(T^{-1/4})$ 衰减。批量固定时，取 $\eta,\rho\asymp T^{-3/5}$ 和 $1-\beta\asymp T^{-2/5}$，两者都以 $O(T^{-2/5})$ 衰减。 | 定理 4.8、4.9 |
| **分组的收益** | 最优共享曲率的额外损失介于 $\tfrac12V_\mu$ 与 $\tfrac12V_L$ 之间，二者是各组偏好对数曲率的 Hessian 加权离散度，且两个界都可以取到。层间距为 $\Delta r$ 的 $b$ 叉树恰好在 $K=\big(\log b/((d-1)\Delta r)\big)^2$ 时与 $\mathbb{H}^d_{-K}$ 的体积增长一致。 | 命题 4.10、定理 4.12 |
| **局部动力学** | 在临界点附近，慢变的曲率相当于在轮廓损失上做梯度下降：$`\zeta_k(\rho)=1-\rho\mu_k(S_\ast)+O(\rho^2)`$，其中 $S_\ast$ 是 Hessian 的 Schur 补；论文还给出了显式的吸引域。 | 定理 4.13、B.257 |
| **稳定性与泛化** | 优化器的完整状态（点、曲率和动量）是一致稳定的，$`\epsilon_T=O\big(n^{-1}\sum_{k\lt T}r_\ast^k\big)`$，其中 $r_\ast$ 是一个 $3\times3$ 比较矩阵的 Perron 根；由此得到期望意义下和高概率意义下的泛化误差界。 | 引理 4.14、定理 4.15、4.16 |
| **分组的风险** | 只要 $\tfrac12V_\mu$ 大于优化误差与两倍一致偏差之和，分组曲率的总体风险就低于共享曲率。 | 定理 B.274、推论 B.277 |

## 📊 实验结果

所有双曲优化器使用相同的模型、数据划分、训练预算和 FP32 Lorentz 运算，只在处理曲率与优化器状态的方式上不同。**Fixed-K** 是在 $K=1$ 下带平行移动的黎曼 heavy-ball 动量；**Learned-K** 用不带动量的黎曼 SGD 学习分组曲率；**Point-only** 是去掉动量映射的 HyperbolicMomentum。每个配置训练一次。下文的表号和图号与论文一致，`python scripts/paper_tables.py` 可以从已保存的记录中打印表 2、3、11 和 12。

### 度量漂移的层级结构

把四棵 250 个节点的树（分支因子分别为 2、4、8、16）各自嵌入一个三维 Lorentz 因子，用 80% 的节点对拟合树上距离，另各留 10% 用于验证和测试。在平滑 $s\times$ 漂移下，第 $g$ 组的目标距离在训练中线性增长到初始值的 $1+(s-1)g/4$ 倍，因此各组需要不同且不断变化的曲率。突变条件在训练中点直接跳到 $8\times$ 漂移的终点；异质条件使用分支因子 2、8、32、128，没有漂移。

<div align="center">

<sub><b>表 2.</b> 从 K₀ = 1 出发训练 2000 步后，漂移层级结构上留出点对的失真（%，越低越好）；降低幅度相对于 Fixed-K。</sub>

| 条件 | Fixed-K | HyperbolicMomentum | 降低 |
| :--- | :---: | :---: | :---: |
| 静态 | 27.34 | **27.27** | 0.3% |
| 异质 | 25.10 | **24.70** | 1.6% |
| 平滑 2× | 33.28 | **32.95** | 1.0% |
| 平滑 5× | 62.25 | **43.47** | **30.2%** |
| 平滑 8× | 74.11 | **48.13** | **35.1%** |
| 突变 8× | 74.17 | **61.76** | **16.7%** |

</div>

HyperbolicMomentum 在每个条件下的失真都更低，而且漂移越强优势越大：在 5× 和 8× 平滑漂移下，它消除了约三分之一的失真；突变之后也保持 17% 的领先。图 2 说明了原因：固定的曲率意味着固定的几何长度尺度，一旦目标距离超出 $K=1$ 的表示能力，Fixed-K 的训练损失就转而上升并持续增大；HyperbolicMomentum 则降低每个漂移组的曲率，让几何随数据一起伸展，损失先趋于平稳，随后下降。由于曲率变化缓慢，Point-only 的训练损失与 HyperbolicMomentum 几乎重合；它在动量中残留的偏差由[机制验证](#机制验证)测量。

<div align="center">
<img src="assets/drift_loss.png" alt="在 2×、5×、8× 平滑漂移下，Fixed-K 动量、HyperbolicMomentum 和只映射点的方法在 2000 步内的训练损失。" width="100%" />

<sub><b>图 2.</b> 平滑度量漂移下的训练损失。从 K₀ = 1 出发，目标距离在 2000 步内分别增长到 (a) 2×、(b) 5×、(c) 8×。</sub>
</div>
<br />

学到的曲率符合体积增长匹配（图 3）：漂移较弱时，曲率随分支因子增大；漂移较强时，距离增长最快的组，曲率下降也最快。按组拆分（附录 D.1 图 5）可见，优势随该组的漂移速度增大：在 8× 漂移下，HyperbolicMomentum 把漂移最快的组的失真从 75.3% 降到 38.9%，几乎减半。

<div align="center">
<img src="assets/curvature_trajectories.png" alt="在 2×、5×、8× 平滑漂移下，四个组学到的曲率在 2000 步内的变化。" width="62%" />

<sub><b>图 3.</b> 在 (a) 2×、(b) 5×、(c) 8× 平滑漂移下 HyperbolicMomentum 学到的各组曲率。第 g 组的分支因子为 2<sup>g</sup>；虚线：K₀ = 1。</sub>
</div>
<br />

**没有漂移时，优势小而稳定。** 在总维数为 2、5、10、20 的 Lorentz 因子乘积空间中，重建节点数为 10³、5·10³、10⁴ 的二叉树、4 叉树、8 叉树和变分支树。在这 48 个配置上曲率无需跟踪任何变化，所有方法都训练 2000 步，使用同一组固定设置，不做调参。HyperbolicMomentum 仍在每个配置上都低于 Fixed-K（附录 D.2）。优势幅度较小，在最小的树上最大。在静态的树上，优势主要体现在速度上：在变分支树上，从第 400 步起，HyperbolicMomentum 在每个检查点的失真都最低（表 15）。

<div align="center">

<sub><b>表 11.</b> HyperbolicMomentum 最终失真低于 Fixed-K 的配置数，以及最终失真的相对降低（%）。</sub>

| 树的类型 | 胜出 | 平均降低 | 最大降低 |
| :--- | :---: | :---: | :---: |
| 二叉树 | 12/12 | 0.10 | 0.32 |
| 4 叉树 | 12/12 | 0.24 | 0.79 |
| 8 叉树 | 12/12 | 0.19 | 0.36 |
| 变分支树 | 12/12 | 0.20 | 0.64 |
| **全部** | **48/48** | 0.18 | 0.79 |

</div>

### 学到的曲率反映结构

在合成树上，一组的曲率随分支因子增大，与体积增长匹配的预测一致。表 3 在分支因子从 2 到 128 的压力测试中验证了这一点，HyperbolicMomentum 在其中的失真也最低。曲率步长 $\rho$ 越大，各组曲率分得越开，失真也越低；在每个步长下，HyperbolicMomentum 的失真都最低。超过默认值 $\rho=10^{-2}$ 后，训练损失开始上升。

<div align="center">

<sub><b>表 3.</b> <i>上：</i>分支因子为 2、8、32、128 时的失真（%）与学到的曲率。<i>下：</i>变分支树上训练 1000 步后，三种曲率步长下的失真（%）（Fixed-K 为 24.44），以及 HyperbolicMomentum 学到的曲率的离散度。</sub>

| 分支异质性 | 失真 ↓ | 学到的曲率 |
| :--- | :---: | :---: |
| Fixed-K | 22.87 | 1, 1, 1, 1 |
| Learned-K | 22.39 | 0.77, 0.94, 1.01, 1.03 |
| **HyperbolicMomentum** | **22.36** | 0.77, 0.95, 1.02, 1.03 |

| 曲率步长 ρ | 10⁻³ | 10⁻² | 10⁻¹ |
| :--- | :---: | :---: | :---: |
| Learned-K | 24.43 | 23.98 | 23.57 |
| **HyperbolicMomentum** | **24.39** | **23.95** | **23.51** |
| 曲率离散度 | 0.01 | 0.07 | 0.16 |

</div>

<div align="center">
<img src="assets/learned_curvatures.png" alt="WN18RR 各关系、FB15k-237 中曲率最大的 15 个关系，以及不同分支因子的合成树组学到的曲率。" width="100%" />

<sub><b>图 7.</b> 学到的曲率：(a) WN18RR 的 11 个关系，(b) FB15k-237 中曲率最大的 15 个关系，(c) 不同分支因子的合成树组。虚线：固定 K = 1。</sub>
</div>
<br />

关系的曲率反映了层级结构。在 WN18RR 上，层级关系 *member meronym*、*hypernym*、*has part* 和 *instance hypernym* 学到较大的曲率，*derivationally related form* 达到上界；而对称关系 *similar to*、*verb group* 和 *also see* 的曲率接近 $K=1$。FB15k-237 的关系不那么像树，曲率的离散度约为 WN18RR 的四分之一（0.07 对 0.29）。

**链接预测更好。** 在相同的 Adam 优化器和打分函数下，按关系学习的曲率使 WN18RR 的 Hits@10 提高 4.1%、训练损失降低 2.8%（表 12），使 FB15k-237 的 MRR 提高 2.2%（均为相对变化）。这些实验使用采样的、未过滤的尾实体排序，用来单独衡量按关系学习曲率的作用，不能与过滤设置下的基准数字直接比较。

<div align="center">

<sub><b>表 12.</b> WN18RR 上固定与学习关系曲率的链接预测结果，取最后 5 次或 10 次评估的平均。MRR 与 Hits@k 以 % 计（越高越好）；训练损失越低越好。</sub>

| 评估 | 曲率 | MRR | Hits@1 | Hits@10 | 训练损失 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 最后 5 次 | 固定 K = 1 | 13.32 | **2.82** | 35.10 | 2.13 |
| 最后 5 次 | 学习 | **13.45** | 2.70 | **36.52** | **2.07** |
| 最后 10 次 | 固定 K = 1 | 13.26 | **2.80** | 34.91 | 2.13 |
| 最后 10 次 | 学习 | **13.57** | 2.68 | **36.85** | **2.07** |

</div>

### 机制验证

<div align="center">
<img src="assets/mechanism_checks.png" alt="左：普通指数映射步和归一化步的单步横向增益随 sqrt(K) 乘以动量范数的变化。右：曲率漂移下，只映射点与联合映射（FP32 和 FP64）的最大动量误差。" width="62%" />

<sub><b>图 4.</b> 理论的算子级验证（曲线：理论；标记：实测）。(a) 原点处单步的横向增益，η = γ = 1。(b) 曲率按 K<sub>t</sub> = s<sup>−2t/2000</sup> 漂移时 2000 步内的最大动量误差，β = 0.98。</sub>
</div>
<br />

在 0.01 到 100 的曲率范围内，实测的单步横向增益与理论曲线的差距不超过 $5.1\times10^{-8}$。普通指数映射步按 $\sinh\lambda/\lambda$ 放大横向扰动，在 $\sqrt{K}\lVert m\rVert=10$ 时放大一千倍以上，而归一化步在任意曲率下都会把它压缩，因此同一个步长适用于任意曲率。在给定的曲率漂移下，只映射点的误差恰好收敛到理论预测的偏差 $\varepsilon_\infty$；联合映射则在 FP32 和 FP64 下都把规范动量的误差保持在舍入误差量级，代价只是每组一次标量乘法。

## 🚀 快速上手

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

三项检查都能在 CPU 上几秒内完成。小型运行的输出位于 `artifacts/reproduction/runs/fixture_mechanism_B5/`，带有 `fixture_only` 标记：它只检查代码能否运行，不是基准结果。

## 🧪 复现论文

每个实验都是 [`manifest.json`](experiments/revision/manifest.json) 中登记的配置，规定了训练长度、数据划分和评估规则。`python scripts/run_experiment.py --list --family mechanism` 列出一个任务族的全部配置；结果默认保存在 `artifacts/reproduction/runs/<ID>/`，也可以用 `--work-dir` 指定位置。

| 论文 | 实验 | 代码 | 已保存的记录 |
| :--- | :--- | :--- | :--- |
| 表 2，图 2、3、5 | 度量漂移的层级结构 | `scripts/run_experiment.py`，任务族 `mechanism` | [`results/revision/`](results/revision/) |
| 表 11，图 6 | 树重建网格 | `scripts/run_experiment.py`，任务族 `synthetic` | [`results/revision/`](results/revision/) |
| 表 3、15、16，图 7c、8b | 分组树：分支、曲率步长、收敛 | [`experiments/train_multigroup.py`](experiments/train_multigroup.py) | [`results/historical/`](results/historical/)、[`analysis/tables/`](analysis/tables/) |
| 表 12–14，图 7a–b、8a | WN18RR 与 FB15k-237 上的链接预测 | [`experiments/train_kg.py`](experiments/train_kg.py) | [`results/historical/`](results/historical/)、[`analysis/tables/`](analysis/tables/) |
| 图 4 | 算子级验证 | [`experiments/revision/theory_diagnostics.py`](experiments/revision/theory_diagnostics.py) | 写入 `--out` 指定的目录 |

**度量漂移的层级结构。** 共 18 次运行，数据由程序生成，无需下载；表 2 使用 `B3` 和 `B5`，图 2 另加 `A5`。每次已保存的运行耗时两到三分钟。

```bash
for condition in static heterogeneous smooth2 smooth5 smooth8 abrupt8; do
  for method in B3 B5 A5; do  # Fixed-K、HyperbolicMomentum、Point-only
    python scripts/run_experiment.py --id mechanism_${condition}_independent_lorentz_3_${method} --device cuda
  done
done
```

**树重建网格。** 网格中六种优化器各自的全部 48 个配置：

```bash
python scripts/run_experiment.py --all-retained --family synthetic --device cuda
```

**算子级验证。** 测量图 4 中的横向增益与动量误差，输出 `sensitivity.csv`、`transport.csv` 和 `summary.json`；需要 CUDA 设备：

```bash
python experiments/revision/theory_diagnostics.py --out artifacts/theory_diagnostics
```

**分组树与链接预测。** 这些结果来自早期脚本 [`experiments/train_multigroup.py`](experiments/train_multigroup.py) 和 [`experiments/train_kg.py`](experiments/train_kg.py)，`--help` 会列出它们的选项；汇总记录保存在 [`results/historical/`](results/historical/) 和 [`analysis/tables/`](analysis/tables/) 中。

**无需训练即可核对数字。**

```bash
python scripts/paper_tables.py       # 从已保存的记录打印表 2、3、11 和 12
python scripts/summarize_results.py  # 检查每个已保存运行的完成状态与配置是否一致
```

登记的基准还包括图、文本、图像、持续学习、推荐、分类层级、链接预测和检索任务。[实验指南](docs/EXPERIMENTS.md)说明了每个任务族的数据准备和评估规则，[结果说明](results/README.md)介绍了已保存的记录。

## 📁 仓库结构

```text
experiments/
  revision/         优化器（geometry.py）、实验运行器、配置和数据准备
  lorentz.py        Lorentz 模型运算：距离、Exp、Log、平行移动和投影
  train_*.py        早期实验脚本（分组树、链接预测、图像）
scripts/            实验启动、记录检查与论文结果表
results/            所有已完成运行的记录
analysis/tables/    早期实验（分组树、链接预测）的汇总
figures/            早期绘图脚本
assets/             本 README 中的图
docs/               实验指南、发布说明和最初的研究计划
tests/              几何不变量、实验流程检查和 CPU 入口检查
```

## 📝 引用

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

## 📜 许可证

代码以 [MIT 许可证](LICENSE)发布。第三方文件保留各自的许可证，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
