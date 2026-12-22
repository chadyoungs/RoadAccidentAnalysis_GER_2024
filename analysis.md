# 聚类分析学习笔记（以本项目 2024 德国交通事故数据为例）

> 这份文档配套本仓库的重构管线，用**本项目的真实输入与真实结果**解释聚类分析里常见的一整套概念：标准化与 PCA、KMeans 与选 k、轮廓系数 / Calinski-Harabasz / Davies-Bouldin、Ward / GMM / DBSCAN / HDBSCAN、ARI / NMI、Bootstrap Bagging、Consensus Clustering（共现矩阵、PAC、CDF）、以及孤立点检测与根因分析。
>
> 对应代码：`src/road_accident_analysis/clustering.py`、`alternatives.py`、`anomalies.py`、`bagging.py`。
> 对应结果：`outputs/tables/`、`outputs/figures/`、`outputs/reports/`（200 次 bagging 迭代，随机种子 42）。
>
> **原始项目归属**：上游 notebooks 来自 Farah Javed 的
> [`Road_Accident_Analysis_Germany_2024`](https://github.com/Farahjaved/Road_Accident_Analysis_Germany_2024)（commit `0e6dad0`）。本文档与 Python 重构、扩展分析均为本地新增，详见 `README.md` 与 `NOTICE.md`。

---

## 0. 一句话总览

本项目做的事可以拆成四层：

1. **描述结构**：把 2,447 个市镇的 20 维事故画像标准化、降到 PCA 8 维，用 KMeans 分成 8 个可解释的"事故环境画像"。
2. **检验结构是否唯一**：换 Ward / GMM / DBSCAN / HDBSCAN，比较它们和 KMeans 的一致性。
3. **检验结构是否稳定**：用 Bootstrap Bagging 看每个市镇反复抽样后是否还落在同一簇；用随机子空间 Consensus Clustering 看"经常一起出现"的市镇是否形成稳定块。
4. **检验边界之外有什么**：用四种异常检测方法投票找"不属于主流簇"的市镇，并把"为什么异常"拆成可核查的线索。

一个核心提醒先说在前面：

> **聚类结果不是"自然界的真实分类"。** 它是算法在给定特征、距离、超参数下对连续空间的一种切分。所以必须同时回答三个问题：切得好不好（内部指标）、换算法还成不成立（外部/一致性对比）、换样本/换特征还成不成立（稳定性）。

---

## 1. 数据与特征空间

### 1.1 分析单元与样本筛选

- 单元：德国市镇（8 位 AGS 代码）。
- 原始数据：2024 年 Unfallatlas 共 268,519 起事故、9,508 个市镇。
- 聚类样本：`accident_count >= 20` 且有可用人口/面积且 20 个特征完整的市镇，最终 **2,447 个**，覆盖 **84.3%** 的事故（226,278 起）。

为什么要设 `>= 20` 起事故的门槛？因为很多特征是以事故数为分母的**比率**（致死率、湿滑率、黄昏率、各类行为占比……）。分母越小，比率越不稳定：一个 3 起事故的市镇出现 1 起死亡，致死率就是 33%，会制造出大量"极端点"，把聚类拉成噪声。设置门槛是**用样本量换稳定性**，代价是丢弃了大量小市镇（它们仍然进入后续的异常分析基线，但不在 2,447 个聚类样本里）。

### 1.2 20 个特征

| 类别 | 特征 |
|---|---|
| 暴露度（2） | `log_accidents_per_100k`、`log_accidents_per_km2` |
| 严重度（2） | `fatal_rate`、`severe_rate` |
| 光照（2） | `twilight_rate`、`darkness_rate` |
| 路面（2） | `wet_rate`、`winter_slippery_rate` |
| 行为占比（7） | 驾驶失误、转弯让行、直行交叉、行人过街、静止车辆、同向碰撞、其他 |
| 涉入车辆占比（5） | 自行车、行人、摩托车、重型货车、其他 |

对计数型比率取了对数（`log_accidents_per_100k`、`log_accidents_per_km2`），是为了压缩长尾；其余是比例，已经在 `[0, 1]` 内。

### 1.3 为什么必须标准化

KMeans、PCA、Ward、GMM 都默认各特征在欧氏距离里**同等重要**。如果直接算距离，`log_accidents_per_100k` 的方差可能是某个比例特征的上百倍，距离会被它一个特征主导，其他 19 个特征等于白给。

`StandardScaler` 对每个特征做：

\[
z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}
\]

标准化后每个特征均值 0、标准差 1。注意两件事：

- 标准化假设"每个特征同等重要"。这是建模选择，不是真理；如果某个特征测量噪声很大，标准化反而会放大噪声。
- 标准化后单位消失，特征不再有物理量纲，只能解释为"偏离全国均值多少个标准差"。

### 1.4 PCA：降维、去相关与解释方差

20 个特征之间有共线性（例如自行车涉入和行人涉入往往此消彼长，严重度和致死率相关）。PCA 对标准化矩阵的协方差矩阵做特征分解：

\[
\Sigma = \frac{1}{n-1} Z^\top Z = V \Lambda V^\top
\]

把样本投影到前 8 个主成分：`Z_pca = Z @ V[:, :8]`。主成分彼此正交（线性不相关），方差依次递减。

- **解释方差比**：第 m 个主成分解释了总方差的 \(\lambda_m / \sum_j \lambda_j\)。
- 本项目 **PCA8 累计解释 66.2% 的方差**：20 维压到 8 维，丢了约三分之一方差；换来的是距离更集中、噪声更小、可视化方便（前两维画散点）。
- PCA 是**线性**降维；如果真实结构是非线性的（例如密度团块），PCA 可能把它们压扁或重叠。这也是为什么后面还要用 2D/8D 的 DBSCAN 做对照。

---

## 2. KMeans、Inertia 与怎么选 k

### 2.1 目标函数

KMeans 把 n 个样本分到 k 个簇 \(C_1,\dots,C_k\)，最小化**簇内平方误差和**（inertia / SSE）：

\[
J = \sum_{c=1}^{k} \sum_{x_i \in C_c} \lVert x_i - \mu_c \rVert_2^2, \qquad \mu_c = \frac{1}{|C_c|}\sum_{x_i \in C_c} x_i
\]

算法交替两步：① 把每个点分给最近的中心；② 用簇内均值更新中心。它等价于假设各簇**大致球形、方差相近**的高斯混合且硬分配。

本项目的实现：`KMeans(n_clusters=8, n_init=50, random_state=42)`。`n_init=50` 表示跑 50 次不同初始化（k-means++），取 inertia 最小的一次，减少局部最优风险。

### 2.2 选 k 的四把尺子

#### (a) Elbow（肘部法）

画出 k 与 inertia 的曲线，inertia 一定随 k 单调下降（k=n 时为 0），找"下降突然变缓"的拐点。缺点是拐点经常不明显，是主观判断。本项目以内部指标和业务可解释性综合选 k，没有单靠肘部法。

#### (b) 轮廓系数 Silhouette（Rousseeuw, 1987）

对每个点 i：

- \(a(i)\)：i 到**同簇**其他点的平均距离（越小越内聚）；
- \(b(i)\)：i 到**最近的其他簇**所有点的平均距离（越大越分离）；
- \(s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}\)，单点簇记为 0。

总轮廓系数是全体 \(s(i)\) 的均值，范围 \([-1, 1]\)：

| 取值 | 含义 |
|---|---|
| 接近 1 | 点远离其他簇、紧贴本簇 |
| 接近 0 | 点位于两簇边界，或簇之间严重重叠 |
| 负值 | 点可能被分错簇，离别的簇中心更近 |

它的**计算复杂度是 \(O(n^2)\)**（要算点对距离，2447 个点约 300 万对，可以接受；但几十万点就不行了，需抽样近似）。

#### (c) Calinski-Harabasz（CH，方差比）

\[
\mathrm{CH} = \frac{\mathrm{tr}(B_k)/(k-1)}{\mathrm{tr}(W_k)/(n-k)}
\]

其中 \(B_k\) 是簇间散度矩阵，\(W_k\) 是簇内散度矩阵。直观理解：**簇间方差 / 簇内方差**，越大越好。它对凸簇较敏感，且随 k 增大往往先升后降。

#### (d) Davies-Bouldin（DB，1987）

\[
\mathrm{DB} = \frac{1}{k}\sum_{i=1}^{k}\max_{j \ne i}\frac{S_i + S_j}{M_{ij}}
\]

\(S_i\) 是簇 i 内点到其质心的平均距离，\(M_{ij}\) 是两个质心之间的距离。含义：**每个簇找它最像的邻居，看"内部松散度之和 / 中心距离"**，越小越好。

### 2.3 本项目 k=2..12 的真实结果

| k | Silhouette ↑ | Calinski-Harabasz ↑ | Davies-Bouldin ↓ | 最小簇规模 |
|---:|---:|---:|---:|---:|
| 2 | 0.151 | 479.1 | 2.098 | 1,194 |
| 3 | 0.153 | 400.7 | 1.900 | 392 |
| 4 | **0.158** | 382.7 | 1.808 | 241 |
| 5 | 0.129 | 351.0 | 1.871 | 187 |
| 6 | 0.124 | 323.7 | 1.844 | 182 |
| 7 | 0.118 | 302.7 | 1.793 | 168 |
| **8** | **0.114** | **279.1** | **1.781** | **161** |
| 9 | 0.102 | 260.4 | 1.838 | 132 |
| 10 | 0.103 | 245.0 | 1.840 | 114 |
| 11 | 0.097 | 230.8 | 1.862 | 100 |
| 12 | 0.097 | 220.6 | 1.894 | 88 |

怎么读这张表：

1. **轮廓系数在 k=4 最高（0.158），k=8 只有 0.114**。如果只看轮廓系数，似乎 k=4 更好——这正好复现了上游的 k=4 结论。
2. 但 0.158 和 0.114 都**非常低**（一般 >0.5 算强结构，0.25–0.5 算中等）。这说明 accident-profile 空间是连续体，不存在"分离良好的天然类别"。
3. k=4 时簇太大（最小 241，两个大簇混合了摩托车、行人、自行车等完全不同的事故模式），解释力弱。k=8 时 **DB 达到全局最小 1.781**，且每个簇仍有 ≥161 个市镇，能把农村摩托车、农村夜晚、行人过街、城市静态车等分出来。
4. 所以 k=8 是**可解释性 + DB + 最小簇规模**的综合默认，不是"轮廓系数最优"的 k；README 与代码都允许 `--k` 复现或探索其他选择。

> **方法论**：内部指标没有哪一个是"裁判"。它们各自编码了不同的几何偏好：Silhouette 偏好紧凑分离的球，CH 偏好簇间/簇内方差比，DB 偏好"每个簇和邻居保持距离"。当它们和业务可解释性冲突时，应该**如实报告冲突**，而不是只挑支持自己结论的那个数字。

### 2.4 8 个簇长什么样（200 轮 bagging 的参考基线）

| ID | 自动标签（由 top z-score 特征拼出） | 市镇数 | 事故数 | 典型特征 |
|---|---|---:|---:|---|
| C0 | 密集城市 / 静止车辆碰撞 / 其他车辆 | 161 | 47,618 | Hamburg 占 72% |
| C1 | 其他行为 | 214 | 11,773 | 低严重度，Bayern 27% |
| C2 | 自行车涉入 / 驾驶失误 | 319 | 16,153 | Bayern 52% |
| C3 | 转弯/交叉碰撞 / 让行 / 自行车 | 473 | 63,666 | 最大簇，占 28.1% |
| C4 | 农村摩托车涉入 / 驾驶失误 / 高严重度 | 251 | 7,939 | 致死率 2.37% |
| C5 | 行人过街 / 行人涉入 | 408 | 50,760 | 占 22.4% |
| C6 | 同向碰撞 / 重型货车 / 高事故率 | 263 | 12,363 | 致死率 1.70% |
| C7 | 农村湿滑 / 夜间 / 黄昏 | 358 | 16,006 | 致死率 1.94% |

> 这些是"事故环境画像"，不是"某市镇的安全评级"。C0 事故多很大程度是因为 Hamburg 是城市州（人口/密度分母大），而不是"C0 行为更危险"。

---

## 3. 换算法检验：Ward、GMM、DBSCAN、HDBSCAN

KMeans 的 8 簇会不会只是 KMeans 的伪影？`alternatives` 阶段在**同一 2,447 × 20 特征、同一 PCA8 空间**上跑了其他方法。

### 3.1 层次聚类 Ward

- 凝聚式层次聚类：每个点自成一簇，反复合并距离最近的两簇。
- Ward 的合并准则是**使簇内 SSE 增量最小**：

\[
\Delta(A,B) = \frac{n_A n_B}{n_A + n_B}\lVert \mu_A - \mu_B \rVert_2^2
\]

- 它倾向产生大小相近的球形簇，对噪声敏感。切树得到 k 个簇（`k=8`）。

### 3.2 高斯混合模型 GMM

- 假设数据由 k 个高斯分布混合：

\[
p(x_i) = \sum_{c=1}^{k} \pi_c \, \mathcal{N}(x_i \mid \mu_c, \Sigma_c)
\]

- 用 EM 算法估计 \(\pi_c, \mu_c, \Sigma_c\)；每个点得到**软分配**（后验概率）。
- 本项目用 `covariance_type="full"`，每个簇有自己的完整协方差，能表达椭球形簇，但参数多，需要足够样本。它比 KMeans 灵活，但也更容易被局部最优和协方差退化影响。

### 3.3 DBSCAN（基于密度，Ester et al., 1996）

- 参数：`eps`（邻域半径）、`min_samples`（成为核心点所需的最少邻居数）。
- 定义：
  - **核心点**：以它为中心、半径 `eps` 内至少有 `min_samples` 个点（含自己）；
  - **边界点**：不是核心点，但在某个核心点的 `eps` 内；
  - **噪声点**：既不是核心点也不在任何核心点邻域内。
- 从核心点出发，沿密度可达关系扩展成簇。**优点**：不需要指定 k，能发现任意形状的簇，自动标噪声。**缺点**：`eps` 极敏感；数据密度不均匀时一组参数很难同时适配城市核心和稀疏农村；高维空间距离集中（欧氏距离在 20 维/8 维区分度差），容易塌缩成"一簇 + 一堆噪声"。

### 3.4 HDBSCAN（Campello et al., 2013）

- 对每个点定义核心距离 `core_k(x)`（到第 k 个最近邻的距离）；
- 用 **相互可达距离**：

\[
d_{\mathrm{mreach}}(a,b) = \max\{\mathrm{core}_k(a),\, \mathrm{core}_k(b),\, d(a,b)\}
\]

- 在这个距离上建最小生成树/层次树，按簇的**稳定性**（在多个密度层次上持续存在的程度）提取簇，剩下的标噪声。
- 相比 DBSCAN，它不需要单一全局 `eps`，能同时处理不同密度的簇；但依然受高维距离和 `min_cluster_size`/`min_samples` 影响。

### 3.5 本项目对比结果

| 方法 | 空间/配置 | 簇数 | 噪声 | Silhouette ↑ | CH ↑ | DB ↓ | ARI vs KMeans |
|---|---|---:|---:|---:|---:|---:|---:|
| KMeans 基线 | PCA8, k=8, n_init=50 | 8 | 0 | 0.114 | 279.1 | 1.781 | 1.000 |
| Ward | PCA8, k=8, linkage=ward | 8 | 0 | 0.060 | 209.4 | 2.187 | 0.277 |
| GMM | PCA8, k=8, covariance=full | 8 | 0 | 0.056 | 193.3 | 2.436 | 0.282 |
| DBSCAN | PCA2, eps=0.525, min_samples=15 | 2 | 201 (8.2%) | 0.437 | 138.6 | 0.466 | 0.006 |
| HDBSCAN | PCA2, min_cluster_size=25, min_samples=2 | 2 | 194 (7.9%) | 0.446 | 197.8 | 0.488 | 0.008 |

参数不是随便挑的：扫描了 123 组 DBSCAN（eps × min_samples，PCA2/PCA8）和 68 组 HDBSCAN；可行配置要求 ≥2 簇、每簇 ≥20 个市镇、噪声 ≤25%，再最大化 `silhouette − 0.5 × noise_share`。

怎么读：

- **Ward 和 GMM 都给出 8 簇，但 ARI 只有 0.28 左右**，轮廓系数也更低（0.06）。意思是：它们和 KMeans 的 8 簇**部分重合、部分不同**；8 这个数字不是唯一答案，切边界由算法假设决定。KMeans 仍是主划分，Ward/GMM 作为敏感性检查。
- **8D 密度法塌缩**：PCA8 上 DBSCAN 几乎只给出 1 个簇，HDBSCAN 把绝大部分点判成噪声——这就是高维距离集中 + 密度不均的直接体现。
- **2D 密度法只分离出高密度城市核心**：DBSCAN 的 25 个核心市镇里 92% 是 Hamburg、8% 是 Berlin；HDBSCAN 的 35 个里 91%/9%。其余 2,221 / 2,218 个都是"主流"大簇。DBSCAN 的 silhouette 0.437 看似很高，但那只是**"极度同质的城市核心 vs 其他所有"**的二分离，不是 8 类行为结构。
- 所以 DBSCAN/HDBSCAN 的噪声标记被并入异常分析的**佐证**（不是投票成员），它们的价值是"帮忙找边界点"，不是"给出主分类"。

---

## 4. 两次划分之间怎么比较：ARI 与 NMI

### 4.1 Adjusted Rand Index（ARI，Hubert & Arabie 1985）

给定两个划分 \(U\) 和 \(V\)，看所有样本对：

\[
\mathrm{RI} = \frac{a + d}{\binom{n}{2}}
\]

其中 \(a\) = 在两边都同簇的点对数，\(d\) = 在两边都不同簇的点对数。但 RI 对随机划分也会有较高值，所以调整：

\[
\mathrm{ARI} = \frac{\mathrm{RI} - \mathbb{E}[\mathrm{RI}]}{\max(\mathrm{RI}) - \mathbb{E}[\mathrm{RI}]}
\]

性质：

- 相同划分为 1；随机划分期望为 0（可能为负）；
- 只看"点对是否被放在一起"，**对簇标签的排列不变**（把簇 1 和簇 2 改名不影响 ARI）；
- 不要求两个划分簇数相同，所以可以比较 KMeans(k=8) 与 DBSCAN(2 簇)。

### 4.2 Normalized Mutual Information（NMI）

把两个划分看作两个随机变量的取值，计算互信息并用熵归一化：

\[
\mathrm{NMI}(U,V) = \frac{I(U;V)}{\tfrac{1}{2}\big(H(U)+H(V)\big)}
\]

（sklearn 默认用算术平均；也有几何平均或 max 的变体。）

- 范围 [0,1]（注意 NMI 对聚类数不同会有偏：簇越多通常 NMI 越高）；
- ARI 校正了随机期望，NMI 没有；两者一起看更稳妥。

### 4.3 本项目中的实际用途

| 比较 | ARI | NMI | 解读 |
|---|---:|---:|---|
| Ward vs KMeans | 0.277 | — | 中度一致：8 簇存在但边界依赖算法 |
| GMM vs KMeans | 0.282 | — | 同上 |
| DBSCAN vs KMeans | 0.006 | — | 密度法几乎不共享 KMeans 的 8 类划分 |
| Consensus(k=8) vs KMeans | **0.400** | **0.482** | 加入特征子空间扰动后，8 类共识划分与 KMeans 只有中等一致 |

ARI = 0.40 意味着：在所有样本对中，KMeans 和 Consensus 对"是否同簇"的判断有相当一部分不同。NMI = 0.482 更高一些，是因为 NMI 对簇数量结构更宽容；两者都说明 **k=8 的切分有实质性的算法/特征依赖**。

---

## 5. Bootstrap Bagging：抽样稳定性

### 5.1 动机

KMeans 只对一个固定样本、固定特征空间跑一次。如果某个市镇只是"刚好落在边界附近"，换一批样本它可能就会换簇。我们想知道：**每个市镇的归属有多确定？哪些簇本身不稳定？**

Bagging（Bootstrap Aggregating，Breiman 1996）的标准做法：从 n 个样本中有放回地抽 n 个（bootstrap 样本），重复 B 次，每次训练一个模型，再把 B 个结果聚合。

一个常被忽略的数学事实：bootstrap 样本平均只包含约 **63.2%** 的唯一原始样本，因为

\[
\left(1-\frac{1}{n}\right)^n \to e^{-1} \approx 0.368
\]

所以约 36.8% 的点在某一轮中没被抽到。在 KMeans 里，如果只给被抽到的点打标签，会漏掉这些点；因此本项目每次拟合后**对全体 2,447 个点做 `predict`**，得到完整的 N 维标签向量。

### 5.2 标签对齐（为什么需要匈牙利算法）

KMeans 的簇编号是任意的：第 b 轮里的"簇 3"可能对应参考划分里的"簇 5"。直接统计 share 会得到无意义的 0.1 左右。

解决办法：固定参考划分（KMeans k=8），对每一轮 b，构造混淆矩阵 \(M\)（参考簇 × 本轮簇），用**匈牙利算法**（`scipy.optimize.linear_sum_assignment`）找使对角线和最大的 1-1 标签置换 \(\pi\)，然后按 \(\pi\) 重命名本轮标签。这一步叫 **label alignment**，是所有 ensemble 聚类里必须注意的细节。

### 5.3 逐点指标

对齐后，对点 i 统计它在 B 次中落在每个簇 c 的频率：

\[
p_{ic} = \frac{1}{B}\sum_{b=1}^{B}\mathbf{1}[\pi_b(z_i^{(b)}) = c]
\]

由此定义：

- **bagging_confidence** \(= \max_c p_{ic}\)：最常落入簇的占比，范围 [1/k, 1]；
- **bagging_second_cluster / second_confidence**：第二名簇及占比；
- **bagging_margin** \(= p_{(1)} - p_{(2)}\)：第一和第二的差距；
- **bagging_entropy** \(= -\frac{1}{\log k}\sum_c p_{ic}\log p_{ic}\)：归一化到 [0,1]，分布越均匀越接近 1；
- 低置信阈值：confidence < 0.6。

### 5.4 Ensemble 级指标

- **mean ARI vs KMeans**：每轮全量预测与参考划分的 ARI 的平均，衡量"单轮 bag 能复现多少参考结构"；
- **mean pairwise ARI**：任取两轮 bag，比较它们的全量预测标签的 ARI，再取平均（B 大时抽最多 200 对），衡量"不同 bootstrap 之间互相有多像"。

### 5.5 本项目 200 轮结果

- mean ARI vs KMeans = **0.619**；mean pairwise ARI = **0.547**；mean confidence = **0.787**；confidence < 0.6 的比例 = **20.8%**。
- 按 KMeans 簇看稳定性：

| 簇 | n | 平均 confidence | 低置信占比 | 平均 entropy | 平均 margin |
|---|---:|---:|---:|---:|---:|
| C0 | 161 | **0.904** | 9.3% | 0.122 | 0.848 |
| C1 | 214 | **0.560** | **65.9%** | 0.415 | 0.208 |
| C2 | 319 | 0.735 | 28.5% | 0.313 | 0.549 |
| C3 | 473 | 0.768 | 13.3% | 0.302 | 0.593 |
| C4 | 251 | 0.843 | 15.9% | 0.192 | 0.733 |
| C5 | 408 | 0.848 | 10.5% | 0.205 | 0.751 |
| C6 | 263 | **0.912** | 6.8% | 0.120 | 0.845 |
| C7 | 358 | 0.743 | 27.4% | 0.320 | 0.584 |

> 表中低置信占比/均值来自 200 轮产物；C1 的平均 confidence 只有 0.56，虽然高于随机水平（1/8 = 0.125），但远低于其他簇的 0.74–0.91，说明 **C1（"其他行为"）本身就是一个混合簇**，边界不稳；C0/C6 则非常稳（0.90+）。

### 5.6 关键陷阱：confidence 不是异常分数

后面的异常分析会得到一个反直觉的结果：**异常点的平均 bagging confidence 反而更高（0.91 vs 正常 0.78）**。原因：

- bagging confidence 衡量的是"在 bootstrap 扰动下，这个点是否稳定地被分到同一个簇"；
- 一个极端点（比如 Hamburg 的某个高密度子单元）离所有其他点都很远，每次 bootstrap 它都在同一个极端方向上，KMeans 每次都把它分到同一个簇，所以 confidence 可以接近 1；
- 它**不是**"这个点有多不正常"的度量。要找异常，要看它离簇中心多远、是否被多方法判为 outlier、与全国特征的偏离方向，而不是低 confidence。

同理，**bagging 是对已有划分做稳定性评估，不是一种新的聚类算法**，不能替代 KMeans 或替代"选 k"。

---

## 6. Consensus Clustering：随机子空间 Bootstrap

### 6.1 动机：只扰动样本不够

Bootstrap 只改变"哪些行进入训练集"，特征空间固定。如果 8 簇结构本身依赖于某几个特征，只看行抽样是发现不了的。**Consensus clustering**（Strehl & Ghosh 2002；Monti et al. 2003）进一步同时扰动特征：

- 每一轮 b：bootstrap 抽行（n 个，有放回）；
- 随机抽 **60% 的特征**（20 个里抽 12 个）作为随机子空间（random subspace）；
- 在该子空间上跑 KMeans(k=8)；
- 对全体样本预测标签。

### 6.2 共现矩阵（Co-association Matrix）

B 轮之后，对每对市镇 (i, j) 统计它们被分到同一簇的频率：

\[
P_{ij} = \frac{1}{B}\sum_{b=1}^{B}\mathbf{1}[\text{bag } b \text{ 中 } i,j \text{ 同簇}]
\]

- \(P_{ij}=1\)：每轮都在一起；\(P_{ij}=0\)：从未同簇；0.5 附近：摇摆；
- 矩阵是 \(N\times N\) 对称阵，对角线为 1（自己和自己永远同簇，计算时排除）；
- 它是"**共识相似度**"，不是距离。要做层次聚类，距离定义为 \(D_{ij} = 1 - P_{ij}\)。

### 6.3 从共现矩阵到共识划分

对 \(D=1-P\) 做 **average-linkage（UPGMA）** 层次聚类：两个簇的距离定义为所有跨簇点对 \(D_{ij}\) 的平均（等价于平均共现的补）。切树得到 k 个簇。本项目对 k=2..12 全扫一遍（`consensus_k_sweep`），同时检查最小簇规模 ≥ 50。

为什么用 average linkage 而不是 Ward？Ward 假设欧氏空间中的球形簇；\(1-P\) 是任意相似度转换来的距离，不一定满足欧氏几何，average linkage 只依赖两两距离，更稳健。

### 6.4 诊断指标

#### (a) PAC（Proportion of Ambiguous Clusters，Monti et al. 2003）

\[
\mathrm{PAC} = \frac{1}{\binom{N}{2}}\#\{(i,j): 0.1 < P_{ij} < 0.9\}
\]

即**非对角点对中，共现概率落在模糊带 (0.1, 0.9) 的比例**，越低说明共识越清晰（点对要么几乎总在一起，要么几乎从不在一起），越接近 1 越模糊。本项目 **PAC = 0.460**，也就是说约 46% 的市镇对在"会不会同簇"上是摇摆的——考虑到 silhouette 只有 0.11，这个结果一致：数据不是块状分明，而是连续重叠。

#### (b) CDF（Consensus Cumulative Distribution Function）

把全体 \(P_{ij}\) 排序画经验累积分布。一条"陡峭的 S 形/阶跃"曲线说明 P 集中在 0 和 1（清晰）；一条平缓曲线说明大量 P 在中间（模糊）。`bagging_consensus_cdf.png` 中阴影带就是 (0.1, 0.9) 模糊区；曲线在阴影区上升越平缓，PAC 越大。注意 CDF 形状受 k、B、样本数影响，不能跨数据集硬比。

#### (c) Consensus silhouette

把预计算的距离矩阵 \(D=1-P\) 直接喂给 silhouette（`metric="precomputed"`），对每个 k 的共识划分算轮廓系数。与在 PCA8 上算的 silhouette 不同，它衡量"共识划分在共识距离下是否紧凑分离"。

#### (d) Within / between co-association 与 gap

- within：同一共识簇内的点对平均 \(P\)；
- between：不同共识簇之间的点对平均 \(P\)；
- gap = within − between，越大说明簇内共现高、簇间共现低。

**陷阱**：随着 k 增大，within 天然会上升（簇变小、更同质），between 天然会下降，所以 gap 往往**随 k 单调增**，不能直接用来选 k。本项目只把它作为诊断展示，不以它选择 k。

### 6.5 本项目 200 轮结果

- 共现矩阵来自 200 次 bootstrap × 12/20 特征子空间的 KMeans(k=8)。
- **PAC = 0.460**。
- k=8 的共识划分（与 KMeans 同 k 比较）：

| 指标 | 数值 |
|---|---:|
| ARI vs KMeans | 0.400 |
| NMI vs KMeans | 0.482 |
| PCA8 Silhouette | 0.078 |
| Davies-Bouldin | 2.547 |
| 平均 consensus cohesion | 0.429 |
| cohesion < 0.6 占比 | 92.2% |

- k sweep 中，consensus silhouette 在 **k=12 达到最大（0.279）**，且这正好是扫描上界；k=8 为 0.265，整体从 k=2 的 0.145 上升（k=10 有轻微回落 0.273），没有出现明确拐点。**边界峰值不能当作"最优 k=12"**：它说明在扫描范围内继续细分仍能提高共识轮廓，所以报告中把它标注为 `sweep_peak_k`（扫描峰值），没有把它当作选定的最优 k，k=8 仍然用于和 KMeans 的同 k 对比。
- PCA8 上的 silhouette 在共识划分里 k=2 最高（0.294），此时 94.2% 的市镇落在同一个大簇（最大簇 2,304 个，最小簇 143 个）——再一次说明主流市镇在 PCA 空间里是一个连续大团，只有少数极端点能分出去。

**为什么 consensus k=8 和 KMeans 只有 ARI 0.40？**

- 每次只给 KMeans 12/20 个特征，且样本有放回，簇边界会随特征子集变化；
- KMeans 的 8 簇里有些簇（尤其 C1、C7）本来就靠若干特征边界维持；去掉其中几个特征，边界会移动到别的位置；
- 所以 consensus 得到的是"更保守、更依赖特征稳定信号"的划分——例如它把 KMeans 的 C4 拆成了"农村摩托车"和"农村冬季湿滑"两类，把 C3 的大簇与其他合并。**这不是谁对谁错，而是提醒 8 类结构的边界不是唯一的。**

### 6.6 Consensus cohesion 怎么读

对每个点 i 的共识簇 \(C(i)\)：

\[
\text{cohesion}_i = \frac{1}{|C(i)|-1}\sum_{j \in C(i), j\ne i} P_{ij}
\]

`consensus_margin` 是 own cohesion 减去"与它平均共现最高的另一个簇"的平均 \(P\)。

注意：随机子空间把 20 维降到 12 维后，同一对点同簇的概率被稀释，所以**绝对数值整体偏低**（92% 的点 cohesion < 0.6），但**组间差异仍有意义**：均值约 0.43，高的簇（约 0.70）vs 低的簇（约 0.33）。不要把它和 bootstrap confidence 的 0.6 阈值直接横比。

---

## 7. 异常检测与根因分析

### 7.1 聚类与异常的关系

聚类回答"常见的组合模式有哪几类"，异常检测回答"哪些点不符合任何主流模式"。异常点**不构成一个新簇**，因为它们数量少、方向各异、彼此不相邻——DBSCAN 会把它们标为 noise，KMeans 则会强制把它们塞进最近的簇。所以"某个点聚类不进去"往往就是异常信号本身。

### 7.2 四种互补的异常分数

所有分数都在标准化后的 20 个特征上算（越高越异常）：

#### (a) Isolation Forest（Liu et al., 2008）

随机选一个特征、随机选切分点，递归切分数据。异常点少、离群，通常**被更少的切分就隔离出来**（路径更短）。用路径长度 h(x) 和平均路径长度 c(n) 算异常分：

\[
s(x,n) = 2^{-\frac{\mathbb{E}[h(x)]}{c(n)}}
\]

接近 1 越异常。优点：不假设分布、线性时间、对维度较稳健；缺点：对局部密度不敏感，分数解释性弱。

#### (b) LOF（Local Outlier Factor，Breunig et al., 2000）

比较一个点与其 k 近邻的**局部可达密度**：

\[
\mathrm{LOF}_k(x) = \frac{\frac{1}{|N_k(x)|}\sum_{o \in N_k(x)} \mathrm{lrd}_k(o)}{\mathrm{lrd}_k(x)}
\]

LOF ≈ 1 表示和邻居密度相当，显著大于 1 表示它处在比邻居更稀疏的地方（局部离群）。优点：能发现局部密度异常（比如稀疏农村中的孤立点）；缺点：对 k 敏感，高维下密度估计变差。本项目 `k=25`。

#### (c) Robust Mahalanobis（最小协方差行列式 MCD）

普通马氏距离：

\[
d_M(x) = \sqrt{(x-\mu)^\top \Sigma^{-1} (x-\mu)}
\]

用全体样本估计 \(\mu,\Sigma\) 会被异常点本身拉偏，所以用 `MinCovDet(support_fraction=0.75)`：先找 75% "最一致"的样本估计稳健协方差，再算距离。它衡量"相对整体相关结构有多远"，能捕捉多变量联合异常（单个特征都不极端，但组合不可能）。

#### (d) PCA 重构误差

用 PCA8 把 20 维投影到 8 维再重构：

\[
e_i = \lVert x_i - \hat{x}_i \rVert_2
\]

衡量"8 个主成分解释不了的那部分"有多大。大误差 = 这个点的主要变异方向不在前 8 个主成分里，与主流相关结构不同。

### 7.3 投票与阈值

- 每种方法各标出自己分数最高的 **5%**（123 个市镇）；
- `anomaly_votes` = 被几种方法同时标出；
- **≥2 票 = anomaly**（141 个，5.8%）；**≥3 票 = strong anomaly**（74 个，3.0%）；
- `anomaly_score` = 四种方法百分位排名的均值。
- 与 DBSCAN/HDBSCAN 噪声对照：141 个异常中有 78 个也是密度噪声（DBSCAN 75，HDBSCAN 70），作为佐证，不计入投票。

方法间重叠：robust Mahalanobis 119、Isolation Forest 96、PCA 重构 85、LOF 77。不同方法捕捉不同"异常"（全局距离 vs 局部密度 vs 重构残差），所以多方法投票比单方法稳。

### 7.4 本项目发现：异常点到底"为什么异常"

141 个异常里，真正需要警惕的不是"算法分不进去"，而是**统计假象与真实信号混在一起**：

1. **小分母效应**：123/141 个异常事故数 < 40（门槛是 ≥20）。1 起死亡就能让致死率跳几个百分点；"高致死率"是第一大签名（23 个，平均 23.6 起事故）。这种点不是"行为独特"，而是**率的分母太小、方差太大**。
2. **Hamburg/Berlin 城市州子单元**：141 个异常中有 **50 个在 Hamburg**（占 Hamburg 129 个聚类单元的 38.8%）；35 个带 `shared_name_subunit` 标记（多个 AGS 同名、人口/面积重复）。这些子单元的常住人口可能低估了白天/通勤暴露，人均/每 km² 率被分母扭曲。
3. **真正值得进一步查的构成线索**：事故数 ≥ 40 的异常只有 18 个，其中 14 个仍在 Hamburg/Berlin；**Hamburg/Berlin 之外且 ≥ 40 起事故的只有 4 个**：
   - `Harpstedt, Flecken`（Niedersachsen，41 起，重型货车）
   - `Gruibingen`（Baden-Württemberg，57 起，同向碰撞）
   - `Ingersleben`（Sachsen-Anhalt，42 起，事故率）
   - `Apolda, Stadt`（Thüringen，42 起，行人）
   而且它们都只有 2 票，应作为**待验证假设**而不是"确认异常"。

### 7.5 异常点与 bagging confidence 的交叉验证（200 轮）

| 组 | n | 平均 bagging confidence | 中位数 | 平均 entropy | 平均 consensus cohesion |
|---|---:|---:|---:|---:|---:|
| 正常（非异常） | 2,306 | 0.780 | 0.82 | 0.266 | 0.423 |
| Consensus 异常（≥2 票） | 141 | **0.910** | **0.995** | **0.109** | 0.523 |
| Strong 异常（≥3 票） | 74 | 0.911 | — | — | 0.493 |

这张表最有教学价值：

- 异常点的 **bagging confidence 更高、entropy 更低**，不是更低。因为它们是"稳定的极端点"：每次 bootstrap 都在同一侧，KMeans 每次都把它们分到同一个簇（即便那个簇本身很稀疏）。
- 所以：**低 confidence = 边界不确定（可能属于两簇），高 confidence = 归属稳定（但不代表正常）**。两者是正交的概念，不能互相替代。
- 真正要找"不正常"，应该看 `anomaly_votes`、特征偏离（`top_driver_*`、`cluster_dev_*`）、`context_notes`（小分母/城市州/同名子单元），再回原始事故行验证。

### 7.6 做 root cause analysis 的推荐流程

1. 在 `outputs/tables/anomaly_driver_details.csv` 按 AGS/名称筛出目标市镇，看 top 3 全国 z-score 驱动特征与 top 3 簇内偏离。
2. 先看 `context_notes`：`small_denominator`、`city_state_subunit`、`shared_name_subunit`、`small_population`，排除分母假象后再谈"本地原因"。
3. 回 `data/processed/accidents_2024_clean.csv` 拉原始行，对比严重度、月份/时段、路面、行为、车辆构成与全国/簇均值。
4. 用 `hypothesis_hint` 做检查清单（暴露分母、路面维护、车辆构成、交叉口设计），再用地方官方统计或领域知识交叉验证。

---

## 8. 常见误读与局限清单

1. **轮廓系数不是越高越"正确"**：它偏好凸的、球形的、密度均匀的簇。对长条、环形、密度差很大的簇会低估；k=2 时轮廓系数天然容易高。低 silhouette（本项目 0.11）说明"连续体、弱分离"，不是代码出错。
2. **Calinski-Harabasz 和 Davies-Bouldin 也各自有偏好**，且都会随 k 变化；三者 + 最小簇规模 + 业务可解释性一起看，不要只挑一个。
3. **ARI 对簇数不敏感但会受簇大小不平衡影响**；NMI 对簇数有偏（簇多容易高）。比较不同 k 的划分时尤其要小心。
4. **PAC 依赖 B 和特征子空间比例**：B 越大 P 越连续，PAC 会变；阈值 (0.1, 0.9) 是惯例，不是定律。PAC 0.46 的正确解读是"在这个 B、这个子空间比例下，共识偏模糊"，不能直接说"数据集 46% 是噪声"。
5. **co-association gap 随 k 单调增**，不能拿它选 k；consensus silhouette 如果峰值在扫描上界，只能算"边界诊断"。
6. **consensus cohesion 和 bagging confidence 尺度不同**：前者是随机子空间共现均值（被稀释），后者是 bootstrap 标签占比；不能拿同一个 0.6 阈值横比。
7. **bagging confidence 不是 outlyingness**：见 §7.5。
8. **高维密度聚类会塌缩**：20 维/8 维上欧氏距离区分度差，DBSCAN/HDBSCAN 只有在 2D 才能分出"城市核心 vs 其余"；不要把 2D 的高 silhouette 误读为"发现了 8 类之外的天然 2 类"。
9. **小分母和重复人口/面积是这类比率数据的系统性陷阱**：2,447 个样本仍有 123 个异常 < 40 起事故；任何"率"的结论都要先问分母是否可靠。
10. **聚类是描述性的，不是因果的**：说"农村摩托车簇致死率高"是事故环境画像的关联，不是说"农村 + 摩托车导致死亡"；要做因果需要个体级/面板数据与识别策略。
11. **不要反复调参直到指标好看**：这在无监督学习里尤其容易过拟合"我们想看到的结构"。本项目保留所有 k 的指标、所有替代方法的结果和负面结论（如 8 簇只有 ARI 0.28 一致），就是为了可审计。

---

## 9. 数字速查表（200 次 bagging，seed=42）

| 项目 | 数值 |
|---|---:|
| 聚类框架 | 2,447 市镇 × 20 特征，覆盖 84.3% 事故 |
| PCA8 解释方差 | 66.2% |
| KMeans k=8 | silhouette 0.114；CH 279.1；DB 1.781；最小簇 161 |
| k sweep 的 silhouette 最高点 | k=4（0.158） |
| Ward k=8 | silhouette 0.060；DB 2.187；ARI vs KMeans 0.277 |
| GMM k=8 | silhouette 0.056；DB 2.436；ARI vs KMeans 0.282 |
| DBSCAN 2D | 2 簇 + 8.2% 噪声；silhouette 0.437；ARI 0.006 |
| HDBSCAN 2D | 2 簇 + 7.9% 噪声；silhouette 0.446；ARI 0.008 |
| Bagging B=200 | mean ARI vs KMeans 0.619；mean pairwise ARI 0.547；mean confidence 0.787；confidence<0.6 占 20.8% |
| 最不稳的 KMeans 簇 | C1（mean confidence 0.560；65.9% 低置信） |
| 最稳的 KMeans 簇 | C6（0.912）、C0（0.904） |
| Consensus（B=200，12/20 特征） | PAC 0.460；k=8 vs KMeans ARI 0.400 / NMI 0.482 |
| Consensus k sweep | sweep peak k=12（consensus silhouette 0.279，边界峰值）；k=8 为 0.265；k=2 在 PCA8 上 silhouette 0.294、共享簇 94.2% |
| Anomaly 投票 | ≥2 票 141（5.8%）；≥3 票 74（3.0%）；密度噪声重合 78 |
| 异常结构 | 123/141 事故 <40；50/141 在 Hamburg；35/141 同名子单元；≥40 起且不在 Hamburg/Berlin 仅 4 个 |
| Bagging confidence 对比 | 正常 0.780 vs 异常 0.910（异常反而更"确信"） |

---

## 10. 命令与文件索引

```bash
# 运行主聚类（k=8）
.venv/bin/python -m road_accident_analysis cluster --k 8

# 替代方法与密度参数扫描
.venv/bin/python -m road_accident_analysis alternatives

# 异常检测与投票
.venv/bin/python -m road_accident_analysis anomalies --contamination 0.05

# Bagging + consensus（默认 B=200）
.venv/bin/python -m road_accident_analysis bagging --bagging-iterations 200

# 全流程
.venv/bin/python -m road_accident_analysis all --strict
```

主要产物：

- 聚类：`outputs/tables/cluster_k_evaluation.csv`、`cluster_profiles.csv`、`cluster_profile_zscores.csv`、`cluster_pca_loadings.csv`；图 `cluster_k_evaluation.png`、`cluster_pca_scatter.png`、`cluster_profile_heatmap.png`
- 替代方法：`outputs/tables/clustering_method_comparison.csv`、`clustering_method_sweep.csv`、`alternative_cluster_summary.csv`；图 `clustering_method_comparison.png`、`density_clustering_scatter.png`
- 异常：`outputs/tables/anomaly_*.csv`、`outputs/reports/anomaly_report.md`；图 `anomaly_scores_pca.png`、`anomaly_score_distribution.png`、`anomaly_feature_heatmap.png`
- 稳定性：`outputs/tables/bagging_*.csv`、`outputs/reports/bagging_report.md`、`data/processed/municipality_bagging.csv`、`data/processed/bagging_coassociation.npz`；图 `bagging_coassociation_heatmap.png`、`bagging_confidence.png`、`bagging_consensus_k_evaluation.png`、`bagging_pca_comparison.png`、`bagging_consensus_cdf.png`

---

## 11. 推荐阅读（按主题）

**聚类评估**
- Rousseeuw, P. J. (1987). *Silhouettes: a graphical aid to the interpretation and validation of cluster analysis.* Journal of Computational and Applied Mathematics.
- Caliński, T., & Harabasz, J. (1974). *A dendrite method for cluster analysis.* Communications in Statistics.
- Davies, D. L., & Bouldin, D. W. (1979). *A cluster separation measure.* IEEE TPAMI.
- Hubert, L., & Arabie, P. (1985). *Comparing partitions.* Journal of Classification.
- Vinh, N. X., Epps, J., & Bailey, J. (2010). *Information theoretic measures for clusterings comparison.* JMLR.

**聚类算法**
- Arthur, D., & Vassilvitskii, S. (2007). *k-means++: The advantages of careful seeding.* SODA.
- Ester, M., et al. (1996). *A density-based algorithm for discovering clusters in large spatial databases with noise.* KDD.
- Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). *Density-based clustering based on hierarchical density estimates.* PAKDD.
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, ch. 9 (Mixture Models and EM) & ch. 12 (PCA).
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*, ch. 14 (Cluster Analysis).

**稳定性、Bagging 与 Consensus**
- Breiman, L. (1996). *Bagging predictors.* Machine Learning.
- Strehl, A., & Ghosh, J. (2002). *Cluster ensembles — a knowledge reuse framework for combining multiple partitions.* JMLR.
- Monti, S., Tamayo, P., Mesirov, J., & Golub, T. (2003). *Consensus clustering: a resampling-based method for class discovery and visualization of gene expression microarray data.* Machine Learning.
- Ben-Hur, A., Elisseeff, A., & Guyon, I. (2002). *A stability based method for discovering structure in clustered data.* Pacific Symposium on Biocomputing.
- Hennig, C. (2007). *Cluster-wise assessment of cluster stability.* Computational Statistics & Data Analysis.

**异常检测**
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation Forest.* ICDM.
- Breunig, M. M., Kriegel, H.-P., Ng, R. T., & Sander, J. (2000). *LOF: Identifying density-based local outliers.* SIGMOD.
- Rousseeuw, P. J., & Van Driessen, K. (1999). *A fast algorithm for the minimum covariance determinant estimator.* Technometrics.
- Chandola, V., Banerjee, A., & Kumar, V. (2009). *Anomaly detection: A survey.* ACM Computing Surveys.

---

*本文档只解释方法与本项目结果；原始 notebooks 与数据归属见 `README.md` 和 `NOTICE.md`。*