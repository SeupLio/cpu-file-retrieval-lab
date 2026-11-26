# 智能计算系统编程作业：RAG 文件检索实验报告

- 姓名：李培硕
- 学号：2026104519
- GitHub 分支：[SeupLio/cpu-file-retrieval-lab @ 2026104519](https://github.com/SeupLio/cpu-file-retrieval-lab/tree/2026104519)
- 代码提交号：`ade1d1781f2c8db2818015546a076438b008c95c`（见第 6 节复现说明）

## 1. 任务与实验设置

本实验在 FIRE 2019 AILA（MTEB 英文整理版）法律判决文件库上实现并比较两种近似最近邻（ANN）索引：**HNSW 图索引**（`indexes/graph.py`）与 **IVF-PQ 聚类索引**（`indexes/cluster.py`），二者均为自行编写，仅使用 NumPy 的 CPU 数值运算。RAG 流程由课程提供的 LangGraph 工作流固定：查询与文档共用 all-MiniLM-L6-v2 嵌入（384 维单位向量），ANN 返回至多 50 个片段，按片段排名对文件去重后取前 5 份文件，再由 llama.cpp 运行的 Qwen2.5-0.5B-Instruct（Q4_K_M）基于前 3 份文件的命中原文生成回答。

数据集规模：186 份判决文件，8,045 个片段（平均约 127 词），50 条查询（10 条开发、40 条测试），195 条查询—文件相关性标注。评测口径由课程 benchmark 固定：

| 指标 | 含义 |
|---|---|
| `ann_recall10` | 索引返回前 10 片段与穷举精确前 10 的重合比例，对查询取平均 |
| `file_hit5` | 最终前 5 份文件中至少一份被标注为相关的查询比例 |
| `search_p50_ms` / `search_p95_ms` | 预热后每题 3 次重复的索引调用耗时中位数 / 95 分位 |
| `build_ms` / `doc_embed_s` | 从现成向量建库的耗时 / 整库文档嵌入耗时 |
| `embed_ms` / `search_ms` / `llm_ms` / `workflow_ms` | 在线单查询各阶段耗时 |

## 2. 索引实现

### 2.1 HNSW 图索引（indexes/graph.py）

按 Malkov & Yashunin (2016) 实现：

- **建库**：节点按行号顺序插入，层级 `l = floor(-ln(U) / ln(M))`（固定随机种子 42，保证可复现）。插入时从当前入口点自顶层贪心下降至 `l+1` 层，再自 `min(l, 顶层)` 到 0 层以 `efConstruction` 宽度做束搜索得到候选集；用论文 Algorithm 4 的启发式选择邻居——仅保留"到查询的距离小于到任何已选邻居的距离"的候选，促进边的方向多样性，不足 `M` 时用最近的被剪枝候选补齐。新节点与邻居双向连边；若邻居度数超过上限（0 层 `M0=2M`，其余层 `M`），对该邻居的边表重新做启发式剪枝。
- **查询**：自顶层逐层贪心（ef=1）定位入口，在 0 层以 `ef = max(efSearch, k)` 束搜索，返回相似度最高的 `k` 个互不重复的行号。
- **实现要点**：相似度用单位向量内积；扩展节点时把未访问邻居攒成一批，用一次 `X[neighbors] @ q` 矩阵—向量乘计算全部距离，避免逐边 Python 调用；候选集与结果集分别用最小堆 / 最大堆维护。

### 2.2 IVF-PQ 聚类索引（indexes/cluster.py）

- **建库**：① 球面 k-means（内积分配、均值更新后归一化，k-means++ 初始化，25 轮，种子 42）训练 `nlist` 个粗聚类中心，建立倒排表；② 对残差 `r = x - c` 做乘积量化：384 维切成 `m` 个子空间，每个子空间用欧氏 k-means 训练 `2^nbits` 个子中心，编码为 `uint8` 码字。
- **查询**：取与查询内积最大的 `nprobe` 个簇；对内积度量，`q·x = q·c + q·r`，故 ADC 查找表直接用查询子向量与子中心做内积（`table[j,t] = q_j · book[j,t]`，一次 einsum 算出），每个候选的近似得分为 `q·c + Σ_j table[j, code_j]`，向量化查表求和后取 top-k。
- **一个关键细节**：L2 度量下 IVF-PQ 用查询残差 `q-c` 建表，但内积度量下必须用 `q` 本身建表（推导见上式）。初版误用 `q-c` 时开发集 Recall@10 仅 0.17，修正后恢复正常。这一点在第 4.3 节的量化粒度实验中进一步体现。

## 3. 实验环境

| 项目 | 设置 |
|---|---|
| 宿主机 CPU | 12th Gen Intel Core i9-12900H（14 核 20 线程，P+E 混合架构） |
| 宿主机内存 | 16 GB |
| Docker Desktop | 分配 20 逻辑处理器 / 7.6 GiB 内存；容器配额 4 vCPU（compose `cpus: 4.0`） |
| 容器 | python:3.11.13-slim-bookworm，NumPy 1.26.4，PyTorch 2.9.1+cpu |
| 线程设置 | `LAB_BLAS_THREADS=1`（NumPy/BLAS 单线程，保证单查询计时稳定）；`LAB_MODEL_THREADS=4`（嵌入模型）；llama-server `-t 4 -tb 4`，`-ngl 0`（纯 CPU） |
| 网络 | 容器运行期 `network_mode: none`，模型在镜像构建期固定快照下载 |
| 环境适配 | 本机网络无法稳定访问 Debian HTTP 源、PyTorch 官方 wheel 与 HF CDN，做了三处**只影响下载渠道、不影响内容**的适配（见提交 diff）：① apt 源换阿里云镜像；② pip 换阿里云 PyPI 镜像，torch CPU wheel 用阿里云 pytorch-wheels；③ 模型改为从 ModelScope 预下载到 `models/` 后 COPY 进镜像。两个模型文件均通过 sha256 校验与课程锁定的 HF 快照**字节级一致**（GGUF `74a4da8c…7a9db`，MiniLM 权重 `53aa5117…8d9db`），嵌入与生成行为不受影响 |

## 4. 实验结果

所有原始数据见 `results/*.jsonl`（每行一条 JSON 记录，含 `type=summary` 汇总与 `type=query` 在线逐查询明细）。开发集 10 条查询、测试集 40 条查询；`bench search` 预热后每题重复 3 次。空间口径：图索引按每条有向边 4 字节（int32）+ 每节点层级 4 字节的紧凑序列化估算（`index_bytes()` 实测边数）；聚类索引为中心表 + 码本 + PQ 码 + 倒排表的实际数组字节数（解析公式与实测 `index_bytes()` 核对一致）。原始向量矩阵 8045×384×4 B ≈ 12067.5 KiB，为两索引共享的输入，不计入额外空间。

### 4.1 离线嵌入与参数总表

整库文档嵌入（`bench embed`，batch=32，4 线程）：**doc_embed_s = 155.53 s**。

**开发集（10 查询）**

| 索引 | 构建参数 | 查询参数 | 建库/ms | 空间/KiB | Recall@10 | Hit@5 | P50/ms | P95/ms |
|---|---|---|---|---|---|---|---|---|
| exact | — | — | 0 | — | 1.000 | 0.400 | 1.12 | 1.57 |
| graph | M=8,efConstruction=100 | efSearch=32 | 12425 | 483.3 | 0.980 | 0.300 | 0.68 | 1.23 |
| graph | M=8,efConstruction=100 | efSearch=64 | 12425 | 483.3 | 0.980 | 0.300 | 0.75 | 1.18 |
| graph | M=8,efConstruction=100 | efSearch=128 | 12425 | 483.3 | 1.000 | 0.400 | 1.34 | 2.16 |
| graph | M=8,efConstruction=100 | efSearch=256 | 12425 | 483.3 | 1.000 | 0.400 | 2.30 | 3.15 |
| graph | M=16,efConstruction=100 | efSearch=32 | 21775 | 895.4 | 0.990 | 0.400 | 0.72 | 0.94 |
| graph | M=16,efConstruction=100 | efSearch=64 | 21775 | 895.4 | 0.990 | 0.400 | 0.81 | 1.07 |
| graph | M=16,efConstruction=100 | efSearch=128 | 21775 | 895.4 | 1.000 | 0.400 | 1.42 | 1.90 |
| graph | M=16,efConstruction=100 | efSearch=256 | 21775 | 895.4 | 1.000 | 0.400 | 2.54 | 3.11 |
| graph | M=32,efConstruction=100 | efSearch=32 | 53775 | 1689.9 | 0.990 | 0.400 | 0.97 | 1.36 |
| graph | M=32,efConstruction=100 | efSearch=64 | 53775 | 1689.9 | 0.990 | 0.400 | 1.34 | 2.60 |
| graph | M=32,efConstruction=100 | efSearch=128 | 53775 | 1689.9 | 1.000 | 0.400 | 2.09 | 2.84 |
| graph | M=32,efConstruction=100 | efSearch=256 | 53775 | 1689.9 | 1.000 | 0.400 | 3.51 | 4.70 |
| cluster | m=128,nbits=8,nlist=32 | nprobe=1 | 51059 | 1469.3 | 0.660 | 0.500 | 0.42 | 0.65 |
| cluster | m=128,nbits=8,nlist=32 | nprobe=2 | 51059 | 1469.3 | 0.780 | 0.300 | 0.57 | 0.76 |
| cluster | m=128,nbits=8,nlist=32 | nprobe=4 | 51059 | 1469.3 | 0.870 | 0.300 | 0.85 | 1.32 |
| cluster | m=128,nbits=8,nlist=32 | nprobe=8 | 51059 | 1469.3 | 0.900 | 0.300 | 1.56 | 2.01 |
| cluster | m=128,nbits=8,nlist=64 | nprobe=1 | 54451 | 1517.6 | 0.420 | 0.300 | 0.29 | 0.59 |
| cluster | m=128,nbits=8,nlist=64 | nprobe=2 | 54451 | 1517.6 | 0.690 | 0.500 | 0.39 | 0.76 |
| cluster | m=128,nbits=8,nlist=64 | nprobe=4 | 54451 | 1517.6 | 0.770 | 0.500 | 0.56 | 0.94 |
| cluster | m=128,nbits=8,nlist=64 | nprobe=8 | 54451 | 1517.6 | 0.880 | 0.500 | 0.95 | 1.42 |
| cluster | m=128,nbits=8,nlist=128 | nprobe=1 | 57516 | 1614.1 | 0.270 | 0.500 | 0.31 | 0.49 |
| cluster | m=128,nbits=8,nlist=128 | nprobe=2 | 57516 | 1614.1 | 0.560 | 0.400 | 0.48 | 0.79 |
| cluster | m=128,nbits=8,nlist=128 | nprobe=4 | 57516 | 1614.1 | 0.730 | 0.400 | 0.68 | 1.26 |
| cluster | m=128,nbits=8,nlist=128 | nprobe=8 | 57516 | 1614.1 | 0.800 | 0.400 | 1.03 | 1.54 |

**PQ 粒度补充实验（开发集，nlist=64，nprobe=8）**

| 构建参数 | 建库/ms | 空间/KiB | Recall@10 | Hit@5 | P50/ms | P95/ms |
|---|---|---|---|---|---|---|
| m=16,nbits=4 | 1076 | 277.6 | 0.280 | 0.500 | 0.32 | 0.55 |
| m=48,nbits=4 | 1771 | 529.0 | 0.430 | 0.500 | 0.51 | 0.85 |
| m=96,nbits=4 | 2811 | 906.2 | 0.650 | 0.300 | 0.68 | 1.10 |
| m=128,nbits=4 | 3474 | 1157.6 | 0.720 | 0.400 | 1.07 | 1.47 |
| m=16,nbits=8 | 9192 | 637.6 | 0.430 | 0.300 | 0.39 | 0.82 |
| m=48,nbits=8 | 21142 | 889.0 | 0.630 | 0.400 | 0.55 | 0.73 |
| m=96,nbits=8 | 47099 | 1266.2 | 0.840 | 0.400 | 0.73 | 0.88 |
| m=128,nbits=8 | 56954 | 1517.6 | 0.880 | 0.500 | 1.06 | 1.76 |

**测试集复测（40 查询）**。选定配置：图索引 M=16,efConstruction=100（开发集 efSearch≥128 即满召回，建库成本仅为 M=32 的 40%）；聚类索引 nlist=64,m=128,nbits=8（召回、延迟、空间三者均衡）。

| 索引 | 构建参数 | 查询参数 | 建库/ms | 空间/KiB | Recall@10 | Hit@5 | P50/ms | P95/ms |
|---|---|---|---|---|---|---|---|---|
| exact | — | — | 0 | — | 1.000 | 0.425 | 1.57 | 2.52 |
| graph | M=16,efConstruction=100 | efSearch=64 | 26192 | 895.4 | 0.997 | 0.425 | 1.08 | 1.76 |
| graph | M=16,efConstruction=100 | efSearch=128 | 26192 | 895.4 | 0.997 | 0.425 | 1.95 | 3.42 |
| graph | M=16,efConstruction=100 | efSearch=256 | 26192 | 895.4 | 1.000 | 0.425 | 3.31 | 5.07 |
| cluster | m=128,nbits=8,nlist=64 | nprobe=1 | 62269 | 1517.6 | 0.415 | 0.350 | 0.31 | 0.60 |
| cluster | m=128,nbits=8,nlist=64 | nprobe=4 | 62269 | 1517.6 | 0.790 | 0.400 | 0.64 | 1.15 |
| cluster | m=128,nbits=8,nlist=64 | nprobe=8 | 62269 | 1517.6 | 0.855 | 0.400 | 0.97 | 1.61 |

测试集结论与开发集一致：图索引 efSearch=64 起 Hit@5 已与精确基线持平（0.425）；聚类索引 nprobe=4 起 Hit@5 达 0.400，接近基线。同一配置两次建库耗时略有差异（如图索引 21.8 s vs 26.2 s），来自宿主机调度噪声，不影响召回与延迟口径（延迟为预热后 3 次重复的统计量）。

### 4.2 搜索延迟—片段召回率曲线

![延迟-召回曲线](figures/latency_recall.png)

图索引三条曲线在 Recall@10≈0.98–1.0 处形成高位平台：efSearch 从 32 增到 256，P50 从约 0.7 ms 增到 2.5–3.5 ms，召回最多提升 0.02。聚类索引曲线则随 nprobe 单调爬升（0.27→0.90），同一 nprobe 下 nlist 越小召回越高（簇更粗、覆盖更全），但扫描候选更多、延迟更大。在召回 0.88–0.90 区间，聚类索引 P50 约 0.95–1.56 ms，而图索引在更低延迟（0.72 ms）处已达 0.99——**在本语料规模下 HNSW 占据延迟-召回前沿的左上角**。

### 4.3 问题一：构建参数的影响

**图索引邻居数 M**（固定 efConstruction=100、efSearch=128）：

| M | 建库/ms | 空间/KiB | Recall@10 | Hit@5 | P50/ms |
|---|---|---|---|---|---|
| 8 | 12425 | 483.3 | 1.000 | 0.400 | 1.34 |
| 16 | 21775 | 895.4 | 1.000 | 0.400 | 1.42 |
| 32 | 53775 | 1689.9 | 1.000 | 0.400 | 2.09 |

M 翻倍使边数约翻倍（空间 483→895→1690 KiB），建库时间超线性增长（12.4→21.8→53.8 s，因为每次插入的候选扩展与剪枝都变多），查询 P50 也随每节点出度增大而上升（1.34→2.09 ms）。但在 8k 向量规模上 M=8 已能在 efSearch=128 时达到满召回，M=32 没有带来任何召回或命中收益——**更密的图在这个规模上是纯成本**。M=8 的代价体现在低搜索宽度端：efSearch=32/64 时召回 0.980、Hit@5 掉到 0.30，而 M=16 同条件下为 0.990/0.40，即稀疏图需要更大的 efSearch 补偿。

**聚类索引簇数 nlist**（固定 m=128,nbits=8、nprobe=8）：nlist=32→64→128，建库 51.1→54.5→57.5 s（PQ 训练占主导，粗聚类成本随 k 缓慢上升），空间 1469→1518→1614 KiB（中心表增大），Recall@10 0.900→0.880→0.800。簇越细，真实近邻越分散到更多簇中，固定 nprobe=8 覆盖的库比例从 25% 降到 6.25%，召回随之下降；要维持召回必须同比增大 nprobe，而这会抵消细簇带来的扫描量优势（nlist=128,nprobe=8 的 P50 1.03 ms 并不比 nlist=64 的 0.95 ms 快多少）。

**PQ 粒度 m 与 nbits**（固定 nlist=64、nprobe=8）：这是聚类索引最敏感的构建参数。m=16,nbits=4（README 示例配置）召回仅 0.280；m=128,nbits=8 达 0.880。原因是量化误差与分差尺度的竞争：实测 m=16 时残差相对量化误差约 0.86，而查询的第 10 名与第 100 名候选内积差仅约 0.06，近似得分的噪声完全淹没了真实排序；把子空间从 24 维（384/16）压到 3 维（384/128）、码本从 16 增到 256 个中心后，量化误差大幅下降，排序恢复。代价是建库时间从 1.1 s 涨到 57.0 s（nbits=8 的 k-means 训练量 ×16）、每向量码字从 16 B 涨到 128 B。![PQ 粒度](figures/pq_granularity.png) 中 nbits=8 曲线整体高于 nbits=4，且两者都随 m 单调上升并趋于饱和。**压缩率与召回不可兼得**：m=16,nbits=4 相对原始向量压缩约 43 倍但召回 0.28；m=128,nbits=8 压缩约 8 倍、召回 0.88。

### 4.4 问题二：查询参数的影响

**图索引 efSearch**（M=16 固定）：开发集 efSearch 32→64→128→256，P50 0.72→0.81→1.42→2.54 ms，近似与宽度成正比（束搜索扩展的节点数随 ef 线性增长）；Recall@10 0.990→0.990→1.000→1.000，Hit@5 恒为 0.400。测试集上 64→256 延迟 1.08→3.31 ms（约 3 倍），召回 0.997→1.000，Hit@5 恒为 0.425。**扩大搜索宽度买到的召回增量极小，文件命中率在召回≥0.99 后完全饱和**——因为文件去重按片段排名聚合，前 50 片段里个别名次抖动不改变前 5 文件的构成。

**聚类索引 nprobe**（nlist=64 固定）：开发集 nprobe 1→2→4→8，P50 0.29→0.39→0.56→0.95 ms（扫描候选数∝nprobe，延迟近似线性）；Recall@10 0.420→0.690→0.770→0.880，增益显著；Hit@5 0.30→0.50→0.50→0.50。测试集 nprobe 1→4→8：召回 0.415→0.790→0.855，Hit@5 0.350→0.400→0.400，P50 0.31→0.64→0.97 ms。与图索引不同，**聚类索引在低 nprobe 端召回损失会真实传导到文件命中率**（0.35 vs 0.40），因为漏掉的簇直接丢失相关文件的证据片段；nprobe≥4 后命中率同样饱和。

**相近召回下两类索引对比**：取聚类索引最佳开发配置（nprobe=8，Recall 0.880，P50 0.95 ms）与图索引 efSearch=32（Recall 0.990，P50 0.72 ms）相比，图索引以更低延迟取得更高召回；即使把聚类索引 nprobe 加到 16（开发集补测：Recall 0.900、P50 1.40 ms，见 `results/cluster-dev-nprobe16.jsonl`），在与图索引 efSearch=128（Recall 1.000、P50 1.42 ms）几乎相同的延迟下，召回仍低 0.10。反过来，若把聚类索引量化放粗到 m=16,nbits=4 换取 277.6 KiB 的极小空间（图索引 M=16 的 31%），召回只剩 0.28。结论：**8k 规模下 HNSW 在延迟-召回-空间三维上全面占优；IVF-PQ 的价值在于粗量化时的极致压缩与低 nprobe 时的极低延迟，适合内存受限或库规模远大于本实验的场景**。另需诚实指出：精确穷举在本规模也仅 1.1–1.6 ms（BLAS 矩阵乘），ANN 的延迟优势在 8k 库上并不悬殊，其意义在于规模外推。

### 4.5 问题三：离线与在线的时间分布

**离线**：文档嵌入 155.53 s，是图索引建库（12.4–53.8 s）的 3–12 倍、细粒度聚类索引建库（51–62 s）的 2.5–3 倍；粗量化聚类索引建库仅 1–3.5 s。离线总成本由嵌入主导，索引构建是次要项。

**在线**（`bench online`，固定 3 条测试查询 00049/00026/00001，各阶段中位数）：

| 配置 | embed/ms | search/ms | llm/ms | workflow/ms |
|---|---|---|---|---|
| exact | 54.8 | 2.01 | 2965.0 | 3049.3 |
| graph efSearch=64 | 75.7 | 2.63 | 983.4 | 1066.0 |
| graph efSearch=256 | 43.6 | 4.01 | 872.8 | 922.6 |
| cluster nprobe=1 | 41.4 | 0.48 | 1505.3 | 1542.5 |
| cluster nprobe=8 | 44.5 | 1.42 | 1747.8 | 1785.8 |

![在线阶段拆解](figures/online_breakdown.png)

以 graph efSearch=256 为例：嵌入 43.6 ms（约 4.7%）、检索 4.0 ms（约 0.4%）、生成 872.8 ms（约 94.6%）、框架开销约 2 ms。**在线瓶颈完全在 LLM 生成，检索阶段占比不足 1%**；索引配置间 search 差异（0.48→4.01 ms）对端到端几乎无影响。

同一条查询跨配置的逐查询对照（含输出 token 数）：

| 查询 | 配置 | embed/ms | search/ms | llm/ms | tokens | workflow/ms |
|---|---|---|---|---|---|---|
| 00049 | exact | 68.6 | 10.13 | 2965.0 | 22 | 3049.3 |
| 00049 | graph ef64 | 142.6 | 4.59 | 868.2 | 22 | 1020.4 |
| 00049 | graph ef256 | 55.8 | 4.01 | 573.1 | 22 | 635.6 |
| 00049 | cluster np1 | 49.7 | 0.64 | 593.9 | 22 | 647.2 |
| 00049 | cluster np8 | 81.1 | 1.42 | 662.1 | 22 | 747.8 |
| 00026 | exact | 46.0 | 2.01 | 3397.1 | 29 | 3450.6 |
| 00026 | graph ef64 | 75.7 | 2.63 | 983.4 | 29 | 1066.0 |
| 00026 | graph ef256 | 43.6 | 3.66 | 872.8 | 29 | 922.6 |
| 00026 | cluster np1 | 41.4 | 0.48 | 1767.8 | 16 | 1812.1 |
| 00026 | cluster np8 | 44.5 | 0.91 | 1980.0 | 29 | 2028.0 |
| 00001 | exact | 54.8 | 1.68 | 1101.3 | 37 | 1160.9 |
| 00001 | graph ef64 | 44.6 | 1.17 | 1232.5 | 37 | 1280.4 |
| 00001 | graph ef256 | 43.5 | 5.48 | 1041.3 | 37 | 1093.4 |
| 00001 | cluster np1 | 34.3 | 0.46 | 1505.3 | 64 | 1542.5 |
| 00001 | cluster np8 | 33.2 | 1.65 | 1747.8 | 64 | 1785.8 |

生成耗时的变化主要来自三处，而非索引本身：① **检索到的证据不同 → 提示词长度与回答内容不同**。查询 00026 在 cluster nprobe=1 下文件排名明显偏离精确基线（首位 E4rXLvNMQS 在基线中仅列第 3），证据摘录随之改变，回答仅 16 token、引用 4HZKjht3X1；nprobe=8 时前 3 份文件与基线一致，回答与基线逐字相同（29 token），llm_ms 从 1767.8 变为 1980.0。查询 00001 在聚类索引下命中片段组合不同，回答长达 64 token（graph/exact 为 37 token），生成更慢。② **冷启动**：exact 是当天第一个 online 任务，llama-server 与编码器均冷，00049 的 search 10.13 ms、llm 2965 ms 明显偏高；graph ef64 的首查询 embed 142.6 ms 同样含编码器预热。③ 相同 token 数下 llm_ms 仍有数百毫秒波动（如 00049 的 573–868 ms），对应提示词 prefill 长度差异与 CPU 调度噪声。嵌入阶段稳定在 33–81 ms，检索阶段 0.46–5.48 ms，二者合计不足端到端的 8%。

## 5. 结论

1. 自行实现的 HNSW 与 IVF-PQ 均通过课程接口校验。HNSW 在 8,045 片段库上以 0.7–3.5 ms 的 P50 达到 Recall@10 0.98–1.00，测试集 Hit@5 与精确基线持平（0.425）；IVF-PQ 在细量化（m=128,nbits=8）、nprobe=8 时 Recall@10 0.855、Hit@5 0.400，P50 0.97 ms。
2. 构建参数：图索引 M 增大带来超线性的建库成本与线性空间增长，但在本规模无召回收益，M=16 是性价比拐点；聚类索引 nlist 增大使固定 nprobe 的覆盖率下降、召回降低；PQ 粒度是聚类索引召回的决定性因素，量化误差必须压到候选分差（约 0.06）以下才能保住排序。
3. 查询参数：efSearch/nprobe 与延迟近似线性；图索引召回饱和极快（efSearch≥64 后 Hit@5 不再变化），聚类索引需要 nprobe≥4 才把命中率损失补齐。相近召回下 HNSW 全面优于 IVF-PQ；IVF-PQ 的差异化价值是粗量化时约 43 倍的压缩率。
4. 时间分布：离线以文档嵌入（155.5 s）为主；在线以 LLM 生成（约 95%）为主，检索不足 1%。索引选型对端到端延迟影响可忽略，但通过"检索到哪些证据"影响生成内容与正确性——低召回配置会改变文件排名与证据摘录，进而改变回答（如查询 00026 在 nprobe=1 与 nprobe=8 下回答完全不同）。

## 6. 复现说明

- 代码提交号：`ade1d1781f2c8db2818015546a076438b008c95c`（分支 2026104519；报告在该提交之后的提交中补记提交号，索引代码与结果以该提交为准）。
- 环境：i9-12900H / 16 GB 宿主机，Docker Desktop 7.6 GiB，容器 4 vCPU；NumPy 1.26.4、PyTorch 2.9.1+cpu、transformers 5.3.0；`LAB_BLAS_THREADS=1`、`LAB_MODEL_THREADS=4`、llama-server `-t 4 -tb 4 -ngl 0`；容器运行期断网。
- 与课程仓库的差异（仅下载渠道，模型经 sha256 校验字节级一致）：apt/pip/torch 换阿里云镜像；模型从 ModelScope 预下载后 COPY；llama.cpp 源码包本地化（Dockerfile 保留 codeload 回退）。详见第 3 节与提交 diff。

```sh
git clone https://github.com/SeupLio/cpu-file-retrieval-lab.git
cd cpu-file-retrieval-lab
git switch 2026104519
docker compose up -d --build --wait
docker compose exec lab sh
```

容器内依次执行（与 `results/` 文件一一对应）：

```sh
bench search exact > results/exact-dev.jsonl
bench embed > results/embed.jsonl
bench search graph \
  --build M=8,efConstruction=100 --build M=16,efConstruction=100 --build M=32,efConstruction=100 \
  --search efSearch=32 --search efSearch=64 --search efSearch=128 --search efSearch=256 \
  > results/graph-dev.jsonl
bench search cluster \
  --build nlist=32,m=128,nbits=8 --build nlist=64,m=128,nbits=8 --build nlist=128,m=128,nbits=8 \
  --search nprobe=1 --search nprobe=2 --search nprobe=4 --search nprobe=8 \
  > results/cluster-dev.jsonl
bench search cluster \
  --build nlist=64,m=16,nbits=4 --build nlist=64,m=48,nbits=4 --build nlist=64,m=96,nbits=4 --build nlist=64,m=128,nbits=4 \
  --build nlist=64,m=16,nbits=8 --build nlist=64,m=48,nbits=8 --build nlist=64,m=96,nbits=8 --build nlist=64,m=128,nbits=8 \
  --search nprobe=8 > results/cluster-pq-dev.jsonl
bench search exact --split test > results/exact-test.jsonl
bench search graph --split test --build M=16,efConstruction=100 \
  --search efSearch=64 --search efSearch=128 --search efSearch=256 > results/graph-test.jsonl
bench search cluster --split test --build nlist=64,m=128,nbits=8 \
  --search nprobe=1 --search nprobe=4 --search nprobe=8 > results/cluster-test.jsonl
bench online exact --split test > results/online-exact.jsonl
bench online graph --split test --build M=16,efConstruction=100 \
  --search efSearch=64 --search efSearch=256 > results/online-graph.jsonl
bench online cluster --split test --build nlist=64,m=128,nbits=8 \
  --search nprobe=1 --search nprobe=8 > results/online-cluster.jsonl
```

索引额外空间测量（容器内，输出 `results/index-space.jsonl`）：对图索引实测 `index_bytes()`（边数×4 B + 节点数×4 B），对聚类索引按中心表+码本+码字+倒排表数组字节数解析计算并与实测核对。报告图表由 `results/` 原始 JSONL 汇总绘制（figures/）。