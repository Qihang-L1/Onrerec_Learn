# MiniOneRec 整体模型架构与文件结构

本文档梳理 MiniOneRec 的**整体模型架构**与**仓库文件结构**，便于理解与二次开发。

---

## 一、整体模型架构

MiniOneRec 是一个**生成式推荐**框架，核心思路是：把每个商品编码成紧凑的 **SID（Semantic ID）**，再用大语言模型按「下一个 token 预测」的方式生成 SID，从而完成推荐。整体分为三阶段：

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         MiniOneRec 三阶段流水线                               │
├─────────────────────────────────────────────────────────────────────────────┤
│  ① SID 构建    ② 监督微调 (SFT)        ③ 推荐导向强化学习 (RL)               │
│  商品 → 语义ID   历史序列 → 预测下一SID    GRPO + 约束解码 + 奖励               │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 1. SID 构建（Semantic ID Construction）

- **目标**：把每个商品变成一段**短语义 token 序列**（SID），便于 LLM 生成且可解释。
- **流程**：
  1. **文本编码**：商品 title + description → 冻结的文本编码器（如 Qwen）→ 得到 embedding。
  2. **量化**：对 embedding 做**多级残差向量量化**（RQ），得到离散码（多级 codebook 索引）。
  3. **SID 形式**：多级索引拼成一段 token 序列，作为该商品的「语义 ID」。
- **可选方法**：
  - **RQ-VAE**：训练自编码器 + 残差 VQ，再 `generate_indices` 得到 SID。
  - **RQ-Kmeans (Faiss)**：在 embedding 上做 RQ-Kmeans，直接得到索引。
  - **Constrained RQ-Kmeans**：加平衡约束、去冲突。
  - **RQ-Kmeans+**：在 constrained 基础上再做一层（GPR 风格）改进。

### 2. 监督微调（SFT）

- **目标**：让 LLM 学会「给定用户历史行为序列（已转成 SID 序列），预测下一个商品的 SID」。
- **输入**：按时间排序的用户历史 SID 序列 + 自然语言指令（如 “Given a list of … please recommend …”）。
- **训练**：Next-token prediction；可选与**语言对齐任务**联合训练（SID↔自然语言），便于继承 LLM 知识。
- **扩展**：`sft_gpr.py` 提供 GPR 风格的 **VAFT**（Value-Aware Fine-Tuning），按模拟价值加权 loss。

### 3. 推荐导向强化学习（RL）

- **目标**：在 SFT 基础上，用**推荐质量**作为奖励进一步优化生成策略。
- **算法**：基于 **GRPO**（Group Relative Policy Optimization）：对同一 prompt 采多个候选推荐，组内归一化奖励算 advantage，加 KL 约束防偏离参考策略。
- **动作空间**：封闭的**商品 SID 集合** → 使用 **约束解码**（Constrained Beam Search），保证每一步只生成合法 SID token，提高有效性与多样性。
- **奖励**：正确性（是否命中） + 排序敏感项（高概率但错误更惩罚）；可融合协同过滤分。
- **实现**：`minionerec_trainer.py` 中的 `ReReTrainer` 继承/适配 TRL 的 GRPO，并接入 `LogitProcessor` 的约束解码与自定义 reward。

### 4. 约束解码（Constrained Decoding）

- **问题**：若不做约束，模型可能生成不在商品表中的 token，无法映射回商品。
- **做法**：`LogitProcessor.py` 中的 `ConstrainedLogitsProcessor` 根据当前已生成前缀，查表得到**允许的下一 token 集合**（来自 SID 词表），将其他 token 的 logit 置为 -inf，保证只生成合法 SID 序列。

### 5. 辅助模块：SASRec / 工具

- **sasrec.py**：序列推荐模型（SASRec、GRU、Caser 等），用于**协同过滤/辅助打分**（如作 reward 的 CF 部分）或对比实验，不是主生成模型。
- **utility.py**：通用工具（pad_history、calculate_hit、NDCG 等）。
- **evaluate.py**：离线 Top-K 评估（HR@K、NDCG@K 等）。

---

## 二、仓库文件结构（按功能分组）

### 根目录：训练与评估入口

| 文件 | 作用 |
|------|------|
| `sft.sh` / `sft.py` | SFT 阶段入口：加载 base LLM、SID 词表、数据，做监督微调 |
| `sft_gpr.py` | GPR 风格 SFT（VAFT 等） |
| `rl.sh` / `rl.py` | RL 阶段入口：加载 SFT 模型、reward、数据，调用 ReReTrainer |
| `rl_gpr.py` | GPR 风格 RL（HEPO 等） |
| `minionerec_trainer.py` | **ReReTrainer**：GRPO + 约束解码 + 组内归一化 + 自定义 reward |
| `evaluate.sh` / `evaluate.py` | 离线评估：加载模型 + info 文件，跑 Top-K（HR@K、NDCG@K） |
| `LogitProcessor.py` | **ConstrainedLogitsProcessor**：约束解码，只允许合法 SID token |
| `data.py` | **数据管道**：多种 Dataset（SFT/RL、SID/Title、D3、Eval 等） |
| `convert_dataset.py` | 将 RQ 产出（index + item meta + 交互）转为 SFT/RL 用 CSV + info 文件 |
| `convert_dataset_gpr.py` | GPR 版数据集转换（含异构 token 等） |
| `merge.py` / `split.py` | 数据合并/划分工具 |
| `calc.py` | 指标计算（如 CC 等） |
| `utility.py` | 通用工具函数 |
| `sasrec.py` | 序列推荐模型（SASRec/GRU/Caser），用于 CF 或辅助 reward |
| `SASRecModules_ori.py` | SASRec 的 Attention/FFN 等模块 |

### 数据准备：`data/`

| 文件 | 作用 |
|------|------|
| `data/amazon18_data_process.sh` / `amazon18_data_process.py` | Amazon 2018 数据过滤与预处理，得到 RQ 所需格式 |
| `data/amazon18_data_process_gpr.py` | GPR 版 Amazon18 预处理（异构特征等） |
| `data/amazon23_data_process.sh` / `amazon23_data_process.py` | Amazon 2023 数据预处理 |
| `data/process.py` | 通用处理逻辑（如时间戳等） |

### SID 构建：`rq/`

| 文件/目录 | 作用 |
|-----------|------|
| **text2emb/** | 商品文本 → 向量 |
| `rq/text2emb/amazon_text2emb.sh` / `amazon_text2emb.py` | 用 PLM（如 Qwen）对 Amazon 商品 title+desc 编码成 embedding |
| `rq/text2emb/amazon_text2emb_gpr.py` | GPR 版 text2emb |
| **训练 RQ 与生成 SID** | |
| `rq/rqvae.sh` / `rq/rqvae.py` | 训练 **RQ-VAE** 模型 |
| `rq/generate_indices.py` | 用训练好的 RQ-VAE 对所有商品 embedding 跑一遍，得到 `*.index.json`（item_id → SID token 列表） |
| `rq/rqkmeans_faiss.py` | **RQ-Kmeans**（基于 Faiss） |
| `rq/rqkmeans_constrained.sh` / `rq/rqkmeans_constrained.py` | **Constrained RQ-Kmeans**（去冲突、平衡） |
| `rq/rqkmeans_plus.sh` / `rq/rqkmeans_plus.py` | **RQ-Kmeans+** |
| `rq/generate_indices_plus.sh` / `rq/generate_indices_plus.py` | RQ-Kmeans+ 的 SID 生成 |
| **RQ 模型实现** | |
| `rq/models/rqvae.py` | **RQVAE**：Encoder + ResidualVectorQuantizer + Decoder |
| `rq/models/rq.py` | **ResidualVectorQuantizer**：多级 VQ，逐级残差量化 |
| `rq/models/vq.py` | 单级 **VectorQuantizer**（codebook + straight-through） |
| `rq/models/layers.py` | MLP、kmeans 初始化、sinkhorn 等 |
| `rq/models/generate_indices.py` | 与 `rq/generate_indices.py` 同逻辑的碰撞检测等工具 |
| `rq/datasets.py` | **EmbDataset**：加载 `.npy` embedding 供 RQ 训练 |
| `rq/trainer.py` | RQ-VAE 训练循环 |
| `rq/utils.py` | 日志、时间、路径等工具 |

---

## 三、数据流与关键产物

```
原始 Amazon 数据
    ↓ data/amazon*_data_process*
交互序列 + 商品元数据（.item.json 等）
    ↓ rq/text2emb/amazon_text2emb*
商品 embedding（.npy）
    ↓ rq/rqvae* 或 rqkmeans*
RQ 模型 / codebook
    ↓ rq/generate_indices* 或 generate_indices_plus*
*.index.json（item_id → SID token 列表）
    ↓ convert_dataset*
*.train/valid/test.inter、*.info 等
    ↓ sft.py + data.py
SFT 模型
    ↓ rl.py + minionerec_trainer.py + data.py
RL 模型 → evaluate.py → HR@K, NDCG@K
```

- **SFT/RL 数据**：CSV（如 input/output 或 prompt/response）+ **info 文件**（每行：`semantic_id \t item_title \t item_id`），用于约束解码表与评估。
- **约束解码表**：由 `minionerec_trainer` 从 info 文件解析 SID 与 tokenizer，构建「前缀 → 允许的下一 token」的 `hash_dict`，供 `ConstrainedLogitsProcessor` 使用。

---

## 四、核心类/模块依赖关系（简图）

```
rl.py / rl_gpr.py
  → ReReTrainer (minionerec_trainer.py)
       → ConstrainedLogitsProcessor (LogitProcessor.py)
       → reward（可含 SASRec 等）
  → SidDataset / RLTitle2SidDataset / ... (data.py)

sft.py / sft_gpr.py
  → TokenExtender（扩词表：SID tokens）
  → SidSFTDataset / FusionSeqRecDataset / ... (data.py)
  → AutoModelForCausalLM + Trainer

rq/rqvae.py
  → RQVAE (rq/models/rqvae.py)
       → ResidualVectorQuantizer (rq/models/rq.py)
            → VectorQuantizer (rq/models/vq.py)
       → MLPLayers (rq/models/layers.py)
  → EmbDataset (rq/datasets.py)
```

---

## 五、小结

- **架构**：SID 构建（RQ 系列）→ SFT（next-token + 可选语言对齐）→ RL（GRPO + 约束解码 + 推荐奖励）。
- **文件**：根目录以训练/评估/数据转换为主，`data/` 管原始数据，`rq/` 管 embedding 与 SID 全流程；约束解码与 GRPO 推荐 Trainer 是衔接「生成」与「推荐」的关键。
- **扩展**：换数据集可加 `data/*_data_process*` 与对应 `text2emb`；换 SID 方法可换用不同 `rq*` 与 `generate_indices*`；改 reward 或采样可在 `minionerec_trainer` 与 `rl*.py` 中改。

如需对某一块（例如 RQ 结构、ReReTrainer 的 loss、或 data.py 里某类 Dataset）做更细的代码级说明，可以指定模块名继续拆解。
