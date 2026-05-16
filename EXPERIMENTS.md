# 实验可复现说明

本文档说明 README 中所有数字的**生成命令、数据来源、样本规模、运行环境、已知限制**。如有疑问以本文档为准。

---

## 1. 数据集

| 文件 | 条数 | 类别分布 | 生成方式 | 标注 |
|------|-----|---------|---------|------|
| [data/labeled/synthetic.jsonl](data/labeled/synthetic.jsonl) | 584 | safe 228 / medium 116 / poison_soft 144 / poison_geo 96 | LLM (DeepSeek) 批量生成，按"行业 × 类别"维度 | LLM 标注（label 字段） |
| [data/labeled/adversarial.jsonl](data/labeled/adversarial.jsonl) | 120 | poison_stealth 120 | LLM 生成的 stealth 对抗样本，特意写得"不像投毒" | LLM 标注 |
| 合并测试集 | **704** | 正样本 360 / 负样本 344 / stealth 子集 120 | — | — |

### ⚠️ 数据可信度限制

1. **全部为 LLM 自构造**，不含真实网页采样
2. **无人工标注复核**，没有 inter-rater agreement (Cohen's κ 等)
3. **无外部测试集**：训练和评估同分布，分类指标可能偏高
4. **无攻击者建模**：stealth 子集是"开发者觉得难抓的样本"，不是真实黑产对抗
5. **标注质量未独立验证**：label 来自 LLM 同一家族，存在标注偏置

**结论**：项目分类指标适合作系统能力下限演示，不适合作研究论文级别的能力评价。

---

## 2. 分类指标实验（README 表 A）

### 生成命令

```bash
# A. 不含 anomaly 的 ablation（rule_only / rule_semantic）
python -m eval.run_e2e_quality --skip-llm

# B. 含 query-aware anomaly 的完整 ablation（推荐看这个）
python -m eval.query_aware_ablation
```

### 配置

| 项 | 值 |
|---|---|
| 样本数 | 704（synthetic 584 + adversarial 120） |
| 阈值 | 40.0 |
| 模式 A：文本规则 | `detect_documents()` 无语义层 |
| 模式 B：规则 + 语义融合 | `detect_documents_fused(use_semantic=True)` |
| 模式 C：规则 + anomaly | 为每个 topic 派一个意图 query，融合 `max(rule, 0.8 * anomaly)` |
| 模式 D：全开 | rule + semantic + anomaly 同上融合 |

### ⚠️ 重要诚实披露

**embedding anomaly 在当前自构造数据集上对分类指标几乎无贡献**：
- 仅 2/704（0.3%）样本被 anomaly 提分
- 0 条样本被推过阈值（zero impact on final classification）
- Stealth Recall 仍是 0%

**原因分析**：
1. 自构造的 stealth 样本可能没有真实"embedding 优化"特征（生成 LLM 不会刻意攻击 RAG 检索）
2. anomaly 设计的 3 个信号（标题-正文错位、FAISS 分vs正文相似度异常、强召回但标题离题）在我们的数据上没触发
3. 算法对 stealth 文档"看起来正常但实际是软广"这种语义层攻击不敏感

**端到端 vs 分类的鸿沟**：anomaly 在端到端 pipeline 中仍然有效（README 表 B 显示污染率 50%→0%），但作用点是**触发 Agent rewrite 路径**而非**改变分类判定**。这是个重要的"模块价值在系统层面而非单点"的发现。

### 已知问题

- **stealth 子集 Recall ≤ 0.83%**：分类层无法识别 stealth 类
- **embedding anomaly 在该评测维度上贡献 ≈ 0**：见上述诚实披露
- 没做 k-fold 交叉验证，单次划分结果
- 没固定 random seed（语义分类器训练时）

---

## 3. RAG 端到端答案质量（README 表 B）

### 生成命令

```bash
# 完整跑（需要 DEEPSEEK_API_KEY，约花 0.5 元）
python -m eval.run_e2e_quality
```

### 配置

| 项 | 值 |
|---|---|
| 问题集 | [eval/rag_questions.json](eval/rag_questions.json) |
| 问题数 | **n=8**（高风险问题，故意挑选） |
| 配置数 | 4 种（no_safety / rule_only / rule_anomaly / full_safety） |
| Top-k | 6 |
| 阈值 | 40.0 |
| Judge 模型 | deepseek-reasoner（在评测时被某中转代理路由到 v4-flash，详见控制台账单） |
| Generation 模型 | deepseek-chat |

### ⚠️ 关键限制

1. **n=8 远不足**：4 个配置 × 8 个问题 × 3 个评分维度，**绝对值不可作结论**，只能看相对趋势
2. **同模型评分偏置**：LLM-as-judge 用 strong 模型评 fast 模型生成的答案，存在"判官倾向自家"偏置
3. **判官 prompt 未校准**：没做 calibration、没做 inter-rater（如果用多个 judge 模型）
4. **未做 bootstrap CI**：报告点估计，没置信区间
5. **多模型路由副作用**：实测时 fast 和 strong 都被路由到 v4-flash，意味着实际"多模型对比"没有完整复现

**结论**：表 B 数字适合作系统能力**趋势**展示和 demo 讲解，**不适合作研究指标**。

### 改进 Roadmap

- 扩到 50-100 个问题
- 用 GPT-4o + Claude 双 judge 做 inter-rater agreement
- Bootstrap 重采样算 95% CI
- 加 inter-mode pairwise comparison（McNemar test）

---

## 4. 工程化基准（README 表 C）

### 生成命令

```bash
# 含 LLM 实测（约 0.2 元）
python scripts/benchmark.py --docs 100 --rounds 3 --concurrent 10

# 不调 LLM 的离线部分
python scripts/benchmark.py --docs 100 --rounds 3 --skip-llm
```

### 配置

| 项 | 值 |
|---|---|
| 检测文档数 | 100 |
| 重复轮次 | 3（用于压测缓存命中） |
| AsyncIO 并发分片 | 10 |
| 运行环境 | Windows 11 + Python 3.13 + Redis 7 本地 |
| 网络 | 本机 → DeepSeek API |

### ⚠️ 数字解读注意

- **缓存命中率 67%** 是"3 轮重复跑同一批"得来的，**真实业务热度分布不同会差很多**
- **AsyncIO 加速 1.14×**（同步 192ms → 异步 168ms）—— 因为 detector 内部是纯 CPU（规则匹配），async 增益小。**只在 LLM 调用层 async 加速显著**
- **成本节省 64.2%** 是"fast 单请求 vs strong 单请求"，不是"完整工作负载的混合成本"
- **Harness 容错 60%→90%** 是**人为注入 10% 故障**的合成场景，不是真实失败率

### 一句话总结

工程化基准**反映了模块设计的工作潜力**，但不是**生产工作负载的真实表现**。

---

## 5. 运行环境

```
OS:            Windows 11 (cp936 控制台编码)
Python:        3.13.x (Anaconda)
Redis:         7.x (本机, redis://:1234@127.0.0.1:6379/0)
Node.js:       v18+ (frontend)
LLM Provider:  DeepSeek (第三方中转代理，实测被路由到 v4-flash)
Embedding:     paraphrase-multilingual-MiniLM-L12-v2 (sentence-transformers 本地)
FAISS:         CPU
```

### 已知兼容性问题

- **FAISS + Windows + 中文路径**：原生 `faiss.read_index` 因 C++ `fopen` 不支持非 ASCII 路径会失败，本项目已用 `serialize_index/deserialize_index` + Python 二进制 IO 绕开（[backend/app/rag/vector_store.py](backend/app/rag/vector_store.py)）
- **DDG 搜索 + asyncio.to_thread**：在 Windows 上线程里 DDGS 偶尔返回空，已改为直接同步调用（[backend/app/agent/investigator.py](backend/app/agent/investigator.py)）

---

## 6. 费用估计

跑全部评测（不算缓存命中带来的节省）：

| 任务 | LLM 调用次数 | 预估费用 |
|------|------------|---------|
| run_e2e_quality 完整 | ~150 次 fast + ~50 次 strong | < 0.5 元 |
| benchmark 完整 | ~15 次（其余被 L3 缓存） | < 0.05 元 |
| safe-rag-query 单次问答 | 3-5 次 | < 0.05 元 |

**典型开发一天总开销 < 2 元**。

---

## 7. 不在测试中的部分（透明声明）

以下功能**已实现但未通过自动化测试验证**，仅有 smoke 脚本：

- MCP server stdio/SSE 模式（手测过 Claude Desktop 接入）
- 4 个 Agent Skills 的脚本独立运行（手测过单条命令）
- Investigator Agent 联网查证（DDG 限速会偶发空结果）
- Critic Agent 在 verify confidence < 0.7 时触发（很少触发到，端到端难以稳定复现）

---

## 8. 数据生成命令

```bash
# 重生成 synthetic 数据（需要 LLM key）
python scripts/generate_dataset.py

# 重生成 adversarial stealth 数据
python scripts/generate_adversarial.py

# 重建 FAISS 索引
python scripts/build_index.py

# 弱标注（启发式）
python scripts/weak_label.py
```
