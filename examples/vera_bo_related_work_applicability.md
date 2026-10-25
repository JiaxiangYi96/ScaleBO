# 审稿人提出方法的文献检索与适用性分析

> 本文件完整保留上一条回复的分析内容，将聊天中的引文标记替换为标准 Markdown 原始文献链接。数学公式保留为 LaTeX。整理日期：2026-10-25。

**能检索到，而且其中的 GP 类方法确实适用于你们的主要实验场景。** 审稿人要求补充这类相关工作和 baseline，有明确的技术依据。

这次检索还发现一个比上一轮更直接的先例：**2025 年的 kernel-smoothing MLHGP 相关工作已经做了 mean–variance 风险厌恶 BO。** 因此，贡献区分不能只停留在“我们优化 mean–variance，既有工作优化其他风险目标”。

需要保留一个边界：审稿意见没有附完整参考文献表，所以可以定位方法对应的经典论文，但**不能确认其 `[3]` 和 `[5]` 究竟指哪一篇**。下面按“单次带噪观测、输入相关方差、mean–variance 目标、固定原始评估预算”这一场景判断。

## 一、方法名对应哪些文献

| 审稿人给的方法名 | 能定位的原始文献 | 对你们场景的判断 |
|---|---|---|
| **Chained GP** | Saul, Hensman, Vehtari & Lawrence. **[Chained Gaussian Processes](https://proceedings.mlr.press/v51/saul16.pdf)**. AISTATS 2016. | **适合作为替代 surrogate。** 其异方差 Gaussian 实例同时建模均值与噪声，可接相同风险采集函数。[S1] |
| **Most Likely Heteroscedastic GP** | Kersting, Plagemann, Pfaff & Burgard. **[Most Likely Heteroscedastic Gaussian Process Regression](https://people.csail.mit.edu/kersting/papers/kersting07icml_mlHetGP.pdf)**. ICML 2007. | **适合。** 从普通输入输出观测学习异方差，不要求以同一点的重复实验样本方差作为输入。[S2] |
| **MLHGP 的改进版本** | Zhang & Ni. **[Improved Most Likely Heteroscedastic Gaussian Process Regression via Bayesian Residual Moment Estimator](https://ira.lib.polyu.edu.hk/bitstream/10397/88339/1/Zhang_Improved_%20Most_Likely.pdf)**. IEEE TSP 2020. | **适合，而且与残差方差学习很相关。** 包含用平方残差构造噪声学习目标的版本。[S3] |
| **MLHGP 的近期版本** | Faza et al. **[Most likely heteroscedastic Gaussian process via kernel smoothing](https://doi.org/10.1016/j.knosys.2025.114202)**. *Knowledge-Based Systems* 328, 114202, 2025. | **应优先关注。** 已确认正式发表信息；下文给出其相关会议论文中直接的风险 BO 证据。[S4] |
| **Variational Hetero GP** | Lázaro-Gredilla & Titsias. **[Variational Heteroscedastic Gaussian Process Regression](https://icml.cc/2011/papers/456_icmlpaper.pdf)**. ICML 2011. | **非常合适的替代 surrogate。** 原文显式给出 latent mean uncertainty 与噪声方差的分解。[S5] |
| **In-context learning surrogate** | Müller et al. **[PFNs4BO: In-Context Learning for Bayesian Optimization](https://proceedings.mlr.press/v202/muller23a/muller23a.pdf)**. ICML 2023. | **相关，但原版不能直接当作完整的风险方差模型。** 需要区分观测预测分布与独立的 aleatoric variance 输出。[S6] |
| **更近的 in-context 分解方法** | Bergna, Depeweg & Hernández-Lobato. **[Decoupled PFNs: Identifiable Epistemic–Aleatoric Decomposition via Structured Synthetic Priors](https://arxiv.org/abs/2605.06413)**. 2026 preprint. | **机制上很相关，适配后可以比较。** 它显式分开输出两类不确定性，但原始主要采集规则是 latent LogEI。无法确认这就是审稿人的 `[5]`。[S7] |

因此，**Chained GP、原始 MLHGP、VHGPR 的方法身份相当清楚；MLHGP 的第二个引用以及 in-context 方法的具体身份仍有歧义。**

## 二、最关键的新发现：已有直接的 mean–variance BO 先例

我读到了 Faza、Loka、Moens 的会议论文：

**[Heteroscedastic Gaussian Process through Kernel Smoothing](https://lirias.kuleuven.be/retrieve/9d2508da-0931-4452-b674-635a212d0225)**，UNCECOMP 2025。

它与上表的五作者期刊论文需要分别引用。**以下公式和实验位置来自已读到的会议论文，不能把页码归到期刊版。**

### 它与我们的设定有多接近

该文 §4.3、式 (21) 明确采用最小化目标：

$$
MV(x)=f(x)+\alpha\rho^2(x).
$$

其风险项就是**方差**。同节比较了：

- KSMLHGP-RAHBO；
- MLHGP-RAHBO；
- GP-LCB。

还测试了初始观测数量 $n_{\mathrm{init}}=3,10,20$。这同时对应了你们审稿中的“免重复采样风险 BO baseline”和“初始样本量敏感性”两项问题。[S8]

我也读取了作者的公开实现：[hetgp-eval](https://github.com/fazaghifari/hetgp-eval)。其中 [src/bo.py](https://github.com/fazaghifari/hetgp-eval/blob/main/src/bo.py) 的每轮优化只调用一次真实目标函数；风险采集规则使用：

$$
-\widehat\mu(x)
+\beta\,\widehat\sigma_{\mathrm{ep}}(x)
-\alpha\,\widehat\sigma_{\mathrm{al}}^2(x),
$$

这里的负均值是因为实现采用最小化任务。

**这已经非常接近你们摘要与审稿描述中的采集结构：奖励 epistemic uncertainty，惩罚 aleatoric variance。**

### 这对回复意味着什么

不能笼统回复：

- 这些文献只做一般回归；
- 这些文献没有考虑风险；
- 这些文献都要重复评估；
- 我们用 mean–variance，所以和它们没有直接关系。

可以区分的是**具体 surrogate、噪声估计方式、推断方法、batch 策略、理论分析和实际表现**。这些区别需要明确说明，并由公平实验支持。

另外，上一轮提到的 Griffiths 等人异方差 BO 工作也确实相关，不过其 ANPEI 使用标准差惩罚。**现在找到的 2025 年会议文提供了更直接的方差目标先例，比较优先级应相应提高。** [S9] [S8]

## 三、为什么 Chained GP、MLHGP、VHGPR 可以用于我们的场景

核心问题是：它们是否能在不强制重复实验的情况下，提供风险采集函数所需的三个量？

$$
\widehat f(x),\qquad
\widehat\sigma_{\mathrm{ep}}(x),\qquad
\widehat v(x).
$$

**答案是可以。**

### 1. VHGPR 的原文已经明确给出了这三个量

VHGPR §4 给出近似后验：

$$
q(f_*)=\mathcal N(a_*,c_*^2),\qquad
q(g_*)=\mathcal N(\mu_*,s_*^2),
$$

其中观测噪声方差采用 $e^{g_*}$。其预测方差为：

$$
\operatorname{Var}_q(y_*)
=
\underbrace{c_*^2}_{\text{latent mean 的 epistemic variance}}
+
\underbrace{e^{\mu_*+s_*^2/2}}_{\text{噪声方差的后验期望}}.
$$

这不是只能输出“混在一起的总不确定性”的模型。[S5]

据此，**我的适配建议**是直接构造：

$$
a_t(x)
=
\widehat f_t(x)
+\lambda_t\widehat\sigma_{\mathrm{ep},t}(x)
-\alpha\widehat v_t(x),
$$

其中 $\lambda_t$ 表示统一的 exploration coefficient。这样可以保留采集函数结构，只替换 surrogate。

实现时尤其要避免把总预测方差当作 epistemic variance；否则 GP baseline 会因为观测噪声大而获得探索奖励，比较就偏离了要检验的问题。

### 2. Chained GP 也具有相应的模型结构

Chained GP 的异方差 Gaussian 实例采用：

$$
y_i\mid f,g,x_i
\sim \mathcal N\!\left(f(x_i),e^{g(x_i)}\right),
$$

并对两个 latent processes 做变分推断。原文还包含稀疏近似和异方差 Gaussian 实验。[S1]

**适用性判断：**它可以提供同样角色的均值、latent uncertainty 和噪声估计。原论文主要研究回归与推断，确实没有直接提出你们整套 BO 算法；但将它接到相同 acquisition 下，是合理且有针对性的 surrogate 对照。

### 3. MLHGP 中的“多次 sampling”不能误认为黑箱重复实验

原始 MLHGP 的噪声估计使用当前 GP 的 predictive samples 和已有观测构造目标。那些 samples 是**从模型预测分布中采样**，不是重新调用昂贵黑箱获取多次观测。原文 §4 对这一过程写得很清楚。[S2]

因此，从你们所关注的 raw-evaluation budget 看，它属于不强制同点重复评估的方法。

### 4. “从残差学习方差”也有非常直接的先例

Zhang & Ni 2020 的 Algorithm 2 先计算残差，再用其绝对值或平方训练第二个 GP。平方残差版本尤其贴近你们所描述的方差学习路线。该文也明确依赖均值模型误差可忽略等近似条件。[S3]

因此，较宽泛的“用单次观测的残差学习输入相关方差”不能单独承担创新性。可以进一步比较的是：

- 残差如何构造；
- 如何控制训练内残差偏差；
- 均值模型与方差模型如何交互；
- posterior inference 与 uncertainty calibration；
- 对优化决策的实际影响。

## 四、这些方法有哪些真实限制，哪些限制不足以排除它们

### 能从 single-shot 数据学习，不等于有限样本下精确识别

上述模型通过核、函数平滑性或先验，在不同输入位置之间共享信息。因此，它们不要求每个位置都获得独立样本方差。

但这不意味着单个 $y_i$ 就能独立确定该点的真实方差。有限数据、均值模型失配、噪声场变化过快时，估计仍可能不准。

**这个问题是双方都应检验的统计问题，不能作为只排除 GP baseline 的理由。**

### 500–600 个样本、最高 8 维，不足以说明 GP 不适用

VHGPR 原论文已经报告了 3,133 个训练样本、8 个输入属性，以及约 3,000 个训练样本、17 或 26 个属性的回归实验。[S5]

由此可以作出的判断是：**你们当前规模不存在一个显然的、原则性的 GP 适用障碍。**

这不能保证它们在 BO 中表现更好，但“GP 无法处理我们的维度或样本量”需要实际耗时和性能证据，不能直接当作排除理由。更有价值的比较因素是核选择、输入编码、小样本超参数稳定性、反复重训成本，以及均值和噪声的实际复杂度。

### Batch 需要对齐，但不构成模型层面的否定理由

若你们采用 $q=10$ 联合 batch，而公开实现是 sequential，确实不能不加说明地直接比较。

我的建议是：

- 优先保留相同 batch acquisition 和优化协议，只替换 surrogate；
- 如需函数样本，应保留候选点之间的联合 posterior covariance；
- 如果短期无法完成同等 batch 适配，另外给出所有方法统一 $q=1$ 的受控比较。

同样，“能更新后验”和“已证明自适应 BO 下的统一置信界”是两件事。使用这些 GP 作经验基线，并不等于主张其近似后验自动满足你们理论中的校准假设。

## 五、in-context 方法需要区分，不能一概说适用或不适用

### PFNs4BO：相关，但原版不是现成的 aleatoric-risk surrogate

PFNs4BO 主要学习观测的 posterior predictive distribution。原论文 §8 还将更完善的 heteroscedastic priors 列为未来工作，并指出无法直接进行多点 joint sampling 对一些 acquisition 的适配造成限制。[S6]

**我的判断：**

- 应作为 neural / in-context BO surrogate 的相关工作讨论；
- 可以作为一般优化性能参考；
- 若要公平比较 mean–variance risk，需要明确它如何得到独立的噪声方差估计；
- 不能直接把观测预测分布的总方差代入风险项，或同时拿来当 epistemic exploration bonus。

所以，如果审稿人的 `[5]` 指原版 PFNs4BO，可以有依据地说明：**它与本文相关，但原版输出和风险目标尚未直接对齐。**

### Decoupled PFNs：更接近，适配后有比较价值

这篇 2026 年预印本显式区分 latent-signal posterior 与 aleatoric variance。它用合成任务提供的信号和噪声真值训练，在真实任务测试时接收 noisy context；**不能把它误述成“测试时需要真实噪声标签”。** 原版主要使用 latent-signal LogEI，而不是显式 mean–variance penalty。[S7]

**我的判断：**它提供了构造匹配风险采集函数所需的输出，因此机制上是有竞争关系的。需要核对预训练信息、合成先验迁移和可用实现。所查版本的 checklist 写明尚未提供完整公开复现代码，因此仅凭论文不能确认它能立即作为现成 baseline 跑起来。[S7]

在审稿人未给出完整 citation 前，回复中最好明确区分这两种可能，避免把 `[5]` 直接认成其中某一篇。

## 六、对 rebuttal 和补实验的具体建议

**我不建议把回复目标设为证明这些方法“不适用”。GP 类方法的适用性已经相当明确，真正需要检验的是 VeBNN 是否带来额外收益。**

### 建议优先补两组比较

**第一组：MLHGP／KS-MLHGP + 统一的 mean–variance acquisition。**

这组最直接回应“已有 replication-free 风险 BO”的问题。作者的[公开仓库](https://github.com/fazaghifari/hetgp-eval/blob/main/README.md)已有相关 surrogate 与风险采集实现。建议复用模型部分，将 objective、regret、预算和初始化接入你们统一的框架，并核对标准差／方差及最小化／最大化约定。

**第二组：VHGPR 或 Chained heteroscedastic Gaussian GP + 同一 acquisition。**

这覆盖另一种概率推断路线，能避免比较仅局限于几种类似的残差估计器。若只能选一个，VHGPR 的预测矩分解非常清楚，适合做解释性较强的受控对照。

in-context 方法可以先补相关讨论；其具体 baseline 优先级，应在 `[5]` 的完整引用明确后决定。

### 回复中可以守住的区别

你们仍然可以讨论和证明：

- 特定的残差构造与在线学习机制；
- BNN 与 GP 在这些任务中的噪声估计精度和校准差异；
- 在相同评估预算下的优化收益；
- 计算成本和 batch 适配；
- 理论揭示的偏差项、条件和边界。

但下面几项宽泛表述需要谨慎：

- “已有方法普遍依赖同点重复实验”；
- “分别建模均值与噪声是 BNN 特有的能力”；
- “从单次残差学习噪声方差是新的”；
- “采用 mean–variance 目标就与全部既有 replication-free BO 区分开了”。

**最有说服力的回应，是承认这些适用的先例，并用相同目标、采集形式、初始化、batch 协议和原始评估预算下的结果，说明 VeBNN 的具体优势及其适用范围。**

[S1]: https://proceedings.mlr.press/v51/saul16.pdf "Saul et al., Chained Gaussian Processes, AISTATS 2016"
[S2]: https://people.csail.mit.edu/kersting/papers/kersting07icml_mlHetGP.pdf "Kersting et al., Most Likely Heteroscedastic Gaussian Process Regression, ICML 2007"
[S3]: https://ira.lib.polyu.edu.hk/bitstream/10397/88339/1/Zhang_Improved_%20Most_Likely.pdf "Zhang and Ni, Improved Most Likely Heteroscedastic Gaussian Process Regression via Bayesian Residual Moment Estimator, IEEE TSP 2020"
[S4]: https://researchportal.helsinki.fi/en/publications/most-likely-heteroscedastic-gaussian-process-via-kernel-smoothing/ "Faza et al., Most likely heteroscedastic Gaussian process via kernel smoothing, Knowledge-Based Systems 2025"
[S5]: https://icml.cc/2011/papers/456_icmlpaper.pdf "Lázaro-Gredilla and Titsias, Variational Heteroscedastic Gaussian Process Regression, ICML 2011"
[S6]: https://proceedings.mlr.press/v202/muller23a/muller23a.pdf "Müller et al., PFNs4BO: In-Context Learning for Bayesian Optimization, ICML 2023"
[S7]: https://arxiv.org/html/2605.06413v1 "Bergna et al., Decoupled PFNs, arXiv 2026"
[S8]: https://lirias.kuleuven.be/retrieve/9d2508da-0931-4452-b674-635a212d0225 "Faza, Loka and Moens, Heteroscedastic Gaussian Process through Kernel Smoothing, UNCECOMP 2025"
[S9]: https://arxiv.org/html/1910.07779v3 "Griffiths et al., Achieving Robustness to Aleatoric Uncertainty with Heteroscedastic Bayesian Optimisation"

