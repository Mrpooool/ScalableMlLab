# Lab 2 实验协议契约（v1.0 — Frozen）

状态：**v1.0 已冻结**（已逐 Cell 对齐官方模板 [ID2223_Lab_Session_3.ipynb](../notebooks/ID2223_Lab_Session_3.ipynb) 与作业要求 [Lab Assignment 2.md](../../Lab%20Assignment%202.md)）

更新：2026-12-07

| 角色 | 负责任务 | Git 身份 | 报告署名 |
| :---: | :--- | :--- | :--- |
| A | Task 1–3（分块 / 向量库 / 检索评测） | `Muyang Huang <muyang@kth.se>` | Muyang Huang |
| B | Task 4 & 6（QA 系统 / 多跳迭代检索） | `aserlia <aserlia123@gmail.com>` | Jiahui Chen |
| C | Task 5（评测 / 错例 / 双消融）+ 提交版 Notebook 与报告统稿 | `Xinyang Li <lixinyang411@gmail.com>` | Xinyang Li |

本契约确保角色 A / B / C 在**相同数据集切片、相同随机种子、相同模型与 Prompt 口径、相同系统命名与落盘格式**下并行开发，并保证所有模块可直接无缝接入官方 Notebook 在 **Google Colab T4** 上从头到尾一键复现。

---

## 1. 运行环境与硬件口径（Colab T4 统一基准）

- **标准运行与基准硬件**：Google Colab 免费 **NVIDIA Tesla T4（16 GB VRAM，FP16 / `dtype="half"`）**。
  - 官方 Notebook Cell 2 依赖：`pip install -q vllm chromadb sentence-transformers rank_bm25 datasets`（安装后必须 **Restart session**，不要重跑该 Cell）。
  - **vLLM T4 必配参数**（沿用官方 Cell 3 & Cell 27）：
    - `os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")`
    - `LLM_NAME = "Qwen/Qwen2.5-3B-Instruct"`
    - `LLM_BACKEND = "vllm"`（仅在无 vLLM 的本地调试时可临时切 `"hf"`；进入最终对比表的延迟与 GPU-hours 必须来自 **Colab T4 + vLLM**）
    - `dtype = "half"`（T4 不支持 `bf16`）
    - `LLM_MAX_MODEL_LEN = 8192`
    - `LLM_GPU_MEMORY_UTILIZATION = 0.6`（为 embedding 与 cross-encoder 留足显存）
    - `MAX_CONTEXT_CHARS = 16000`（约 4k tokens；若触发 `TRUNCATIONS["contexts"]` 告警必须在报告中说明）
- **显存管理约定**：
  - 网格建库阶段（Task 3）先运行，跑完后释放临时 collection（`chroma.delete_collection(...)`）并仅保留 `INDEX["squad"]` 与 `INDEX["hotpot"]`；启动 vLLM 前执行 `gc.collect(); torch.cuda.empty_cache()`。
- **本地 vs Colab 分工**：
  - 本地（Windows / `.venv`）可运行单元测试、Chunking、BM25、Chroma 与 Embedding 验证；
  - 所有涉及 `vLLM` 的正式评测、单题延迟 (`measure_latency`) 与 GPU-hours 统计必须在 **Colab T4** 上完成，并在结果 JSON 中自动记录 `device_name`、`llm_backend` 与 `git_commit`。
- **共享存储与大文件隔离**：
  - 严禁提交 `chroma/`、`lab2/chroma/`、`*.sqlite3` 或模型权重文件；Chroma 索引每次可快速重建，若需跨会话缓存可存至团队共享 Google Drive 的 `/content/drive/MyDrive/ScalableMlLab/lab2/`。

---

## 2. 数据集与固定切片契约（沿用官方 Cell 3 & Cell 5）

严禁改动采样顺序与种子，确保三人跑出的题目集合逐题一致：

| 参数 / 数据集 | 固定值 | 语料库规模 | 评测题数 | 完整 dev 规模（GPU-h 外推用） |
| :--- | :--- | :--- | :---: | :---: |
| `SEED` | `42` | — | — | — |
| `rajpurkar/squad` (`validation`) | `N_SQUAD_QUESTIONS = 300` | 全部 48 篇 dev Wikipedia 文章（段落间 `\n\n` 拼接） | 300（单跳） | `10570` |
| `hotpotqa/hotpot_qa` (`distractor`, `validation`) | `N_HOTPOT_POOL = 500`, `N_HOTPOT_QUESTIONS = 200` | 500 题的 10 段去重并集（约 5,000 段） | 200（`bridge` + `comparison`） | `7405` |

- **数据结构保持与官方 Cell 5 完全一致**：`Doc(doc_id, title, text)`、`Question(qid, question, answers, gold, evidence, dataset, qtype)`、`WHOLE_DOC = 10**9`。

---

## 3. 模型注册表与文本格式化口径

- **Reader LLM**：`Qwen/Qwen2.5-3B-Instruct`（`temperature=0.0`，`seed=42`，`max_tokens=32` 用于 QA 回答，多跳笔记/查询按需设为 `max_tokens=128` 并在报告注明）。
- **Embedding 模型**（Task 2/3 必须对比 ≥2 个，建议全跑 3 个）：
  - `minilm`: `sentence-transformers/all-MiniLM-L6-v2`（无前缀）
  - `bge-small`: `BAAI/bge-small-en-v1.5`（Query 前缀 `"Represent this sentence for searching relevant passages: "`，Doc 无前缀）
  - `e5-small`: `intfloat/e5-small-v2`（Query 前缀 `"query: "`，Doc 前缀 `"passage: "`）
  - **Prefix 消融（供 Task 2 / `[REPORT 1]` 实证）**：在 SQuAD 与 HotpotQA 上额外测 1 组 **去掉前缀的 `e5-small`**（及可选 `bge-small`），直接量化漏加前缀造成的 `recall@5` / `MRR` 损失。
- **Cross-Encoder Reranker**（Task 4.2）：`cross-encoder/ms-marco-MiniLM-L-6-v2`（若 T4 时间充裕可选做 `BAAI/bge-reranker-base` 对照）。
- **Title 拼接统一口径**：
  - `build_index(..., add_title=True)` 向量化文本：`f"{doc.title}\n{chunk_text}"`（仅用于 embedding 输入，chunk dict 的 `text` 字段仍严格保持 `doc.text[start:end]`，确保 `ctx_chars` 与 `format_context` 不重复叠加标题）。
  - `rerank` 输入对：`(query, f"{chunk['title']}\n{chunk['text']}")`。
  - `BM25Index` 分词输入：`bm25_tokenize(f"{chunk['title']} {chunk['text']}")`（与 dense 的 `add_title=True` 保持同口径公平对比）。

---

## 4. `lab2/src/` 模块划分与官方 Notebook 精确接口

遵循“代码在 `.py`，展示在 `.ipynb`”原则，所有 TODO 的核心逻辑实现在 `lab2/src/` 并通过 `lab2/tests/` 单元测试；最终提交版 Notebook 直接调用（或内联同步）这些函数，保持函数名与签名和 `ID2223_Lab_Session_3.ipynb` 完全一致：

| 模块 | 负责人 | 对应 Notebook Cell / TODO | 核心导出接口 |
| :--- | :---: | :--- | :--- |
| `lab2/src/chunking.py` | 角色 A | Task 1 (Cell 8–10) | `chunk_paragraphs(text)`, `sentence_spans(text)`, `chunk_sentences(text, n_sentences=3, overlap=1)`, `chunk_fixed(text, size=1000, overlap=200)`, `CHUNKERS`, `check_chunker(fn, text)` |
| `lab2/src/indexing.py` | 角色 A | Task 2 & 3 (Cell 12–13, 23) | `Embedder`, `Index`, `build_index(name, docs, chunker, embedder, add_title=True, chroma_client=...)`, `dense_retrieve(index, queries, k)`, `expand_with_neighbors(index, hits, window=1)` |
| `lab2/src/retrieval.py` | 角色 B | Task 4 (Cell 34, 37, 39, 41) | `rrf(rankings, k, c=60)`, `BM25Index`, `make_dense_retriever(...)`, `rerank(queries, candidates, k, reranker=...)`, `make_rerank_retriever(...)`, `make_rewrite_retriever(...)`, `make_hybrid_retriever(...)` |
| `lab2/src/multihop.py` | 角色 B | Task 6 (Cell 53–54, 56) | `FIRST_QUERY_PROMPT`, `HOP_PROMPT`, `FINAL_PROMPT`, `parse_fields`, `add_unique`, `iterative_rag_system(retrieve_texts, chat_fn, k=3, n_rounds=3)` |
| `lab2/src/evaluation.py` | 角色 C | Task 5 (Cell 45, 48, 51, 52 + 导出 Cell 53) | `ERROR_CATEGORIES`, `overlaps_gold(chunk, question)`, `oracle_passages(question, docs)`, `make_long_context_retriever(index, oracle_fn, n_distractors, position, *, retrieve_fn=None, depth=30)`, `classify_error(row, oracle_acc=None)`, `collect_error_cases(rows, questions_by_id, oracle_acc_by_qid=None)`, `estimate_error_mix(summary_row)`, `error_mix_counts(cases)`, `export_error_cases(path, cases)` |
| `lab2/src/io_utils.py` | 角色 A/C | 公共落盘 | 原子写 JSON/CSV、自动采集环境元信息（`device_name`, `llm_backend`, `git_commit`, `timestamp_utc`） |

### 关键实现边界（防踩坑约定）
1. **`chunk_sentences`**：使用官方 `sentence_spans(text)`；步长 `step = max(1, n_sentences - overlap)`；若最后一段已被前一段完全覆盖（`end <= prev_end`），不得发射重复尾巴；必须覆盖全部非空白字符并通过 `check_chunker`。
2. **`chunk_fixed`**：窗口上限约 `size`，优先在 `size` 处向前回退到空白字符处断词（不截断单词）；若单个超长词无空白则强制在 `size` 处切分；下一窗口起点向前重叠约 `overlap` 并在词边界对齐，**严格保证 `next_start > start`** 防死循环；必须通过 `check_chunker`。
3. **`build_index`**：Chroma 写入按批（如 `batch_size = 2000`）添加，metadata 仅含标量字段（`doc_id`, `title`, `chunk_idx`, `start`, `end`），collection 必须指定 `metadata={"hnsw:space": "cosine"}`、`embedding_function=None`。
4. **`expand_with_neighbors`**：对每个 hit 取同文档 `chunk_idx` 在 `[idx - window, idx + window]` 内的首尾 `start`/`end`；同一文档中区间有重叠（`s <= prev_e`）时合并为一个连续片段；输出保持**首次命中的排序顺序**；每个返回 dict 包含 `id`, `doc_id`, `title`, `start`, `end`, `text`（`doc.text[start:end]`）。
5. **`rrf(rankings, k, c=60)`**：按 1-based 排名累加 `1.0 / (c + rank)`，按 chunk `id` 去重，降序返回前 `k` 个 chunk 副本（更新 `'score'` 为 RRF 分数）。
6. **`iterative_rag_system`**：每一轮（第 1 轮首查询、中间轮更新笔记+下轮查询、最终作答）必须对**全部问题做单次 batched `chat()` 调用**；若 `parse_fields` 解析不到 `NEXT QUERY`，回退使用原问题或清理后的首行防止空查询崩溃；每轮将去重后的 chunks 通过 `add_unique` 累加至 `contexts[i]`，同时在 `traces[i]` 记录每轮 `{round, query, retrieved_titles, notes}`。
7. **`make_long_context_retriever`**（Task 5.3）：上下文 = 该题的 oracle 金标段落 + `n_distractors` 个**非金标** dense 命中（按 `dense_retrieve(index, queries, depth=30)` 的排名顺序取，跳过任何与 `question.gold` 重叠的 chunk）；金标整体置于 `start` / `middle`（`distractors[:len//2] + gold + distractors[len//2:]`）/ `end`；`n_distractors = 0` 时只跑 `start` 一档（三种位置等价）。运行中若 `TRUNCATIONS["contexts"]` 非零，必须在报告注明最大无截断 `n`。
8. **错例分类规则**（Task 5.2，`classify_error`）：`acc == 1` → `correct`；否则 `f1 >= 0.5` → `evaluation_artefact`；否则 `ret_all == 0` → `retrieval_error`；否则若 oracle 系统答对该题 → `long_context_error`；否则 → `reasoning_error`。错误占比用条件准确率估算：`retrieval_share = (1 - ret_all) * (1 - Acc|miss) / total`，`reader_share = ret_all * (1 - Acc|all-gold hit) / total`。
9. **Notebook 内联同步**：`lab2/src/evaluation.py` 为可单测的规范实现；提交版 Notebook 的 Cell 45 / 48 / 51 / 52 / 53 内联同一逻辑（Colab 上不依赖仓库 checkout），`lab2/tests/test_role_c.py` 断言两处行为一致。

---

## 5. 系统命名约定（兼容官方 Cell 55 & Cell 59 过滤逻辑）

官方 Cell 55 (`summarize("hotpot/")`) 和 Cell 59 (`"ablation" not in i`) 依赖系统名前缀和关键词，因此全组强制采用如下命名：

- **主系统**（进入最终汇总表）：
  - `{ds}/closed_book`
  - `{ds}/oracle`
  - `{ds}/dense_k{k}`（以及若测邻域扩展：`{ds}/dense_k{k}_w{w}`）
  - `{ds}/rerank_n{N}_k{K}`（如 `rerank_n25_k5`）
  - `{ds}/rewrite_k{K}`（若同时对比融合原问题：`{ds}/rewrite_rrf_k{K}`）
  - `{ds}/bm25_k{K}`
  - `{ds}/hybrid_k{K}`（可选强基线：`{ds}/hybrid_rerank_k{K}`）
  - `hotpot/iterative_r{rounds}_k{k}`（如 `hotpot/iterative_r2_k3`、`hotpot/iterative_r3_k3`）
  - 同块数单跳对照：`hotpot/hybrid_k{comparable_k}` 或 `hotpot/dense_k{comparable_k}`
- **长上下文消融系统**（必须包含 `ablation` 字样，避免污染最终主表）：
  - `{ds}/ablation_lc_n{n}_{pos}`，其中 `pos in {"start", "middle", "end"}`，`n in {0, 2, 5, 10, 15}`（如触发 `MAX_CONTEXT_CHARS=16000` 截断，需明确记录最大无截断 `n`）。

---

## 6. 统一落盘产物格式（`lab2/results/`）

所有实验完成后把轻量结果落盘进 `lab2/results/`（可入 Git，方便角色 C 统稿与画图）：

- `lab2/configs/chosen_retrieval.json`：角色 A 冻结的 `CHOSEN` 配置（每数据集最优 `chunker`、`embedder`、推荐检索 `k`/`window` 及理由摘要）。
- `lab2/results/retrieval_grid.csv`：Task 3 的 36 组 chunker × embedder 网格全量表 + `prefix_ablation.csv`（有无 prefix 实测）。
- `lab2/results/k_neighbor_grid.csv`：Task 3 的 `k × window` 网格表。
- **Task-3 三张表的数值口径**：`retrieval_grid.csv`、`prefix_ablation.csv`、`k_neighbor_grid.csv` 由已执行 notebook（`lab2/notebooks/lab2_submission.ipynb`）自身打印的结果回写，只保留打印精度（网格与 `k × window` 3 位小数，prefix 表 4 位小数），重建脚本见 `lab2/scripts/regenerate_task3_csvs.py`；notebook 未打印的列（`prefix_ablation.csv` 的 `recall@1/3/10/20`、`all@1/3/10/20`、`ctx_chars@5`，以及 `k_neighbor_grid.csv` 中 HotpotQA 的 `recall` 列）沿用同一份代码的早期导出，并与 `systems_summary.csv` 同批次实测的 `ret recall` 一致。
- `lab2/results/systems_summary.csv` & `lab2/results/systems_summary.json`：Task 4/5/6 所有主系统汇总表（含 EM/F1/Acc、ret recall/all-gold、条件准确率、E2E、ctx chars、tokens/q、batched s/q、GPU-h、p50/p95 latency 及运行环境元数据）。
- `lab2/results/long_context_ablation.csv`：Task 5.3 长上下文（`n_distractors × position`）结果表。
- `lab2/results/by_qtype.csv`：Task 6 的 HotpotQA `bridge` vs `comparison` 拆分表。
- `lab2/results/error_cases.json`：Task 5.2 精选错例（≥3 例，含 4 类错误分布估算依据）。
- `lab2/results/multihop_traces.json`：Task 6 精选成功 trace（第 2 跳找到桥接段）与失败 trace。
- `lab2/results/figures/*.png`：报告用高质量图表（建议 3–4 幅，贴合 3–5 页篇幅）。

---

## 7. 报告 `[REPORT 1]`–`[REPORT 7]` 对应关系（3–5 页英文报告）

| 报告问题 | 对应任务 | 负责初稿 | 必需数值/例证支撑 |
| :--- | :---: | :---: | :--- |
| `[REPORT 1]` 分块与 Embedding 选择 | Task 1–3 | 角色 A | `retrieval_grid.csv`、等文本预算对比图、overlap 对比、prefix 消融数据、HotpotQA `all@k` vs `recall@k` 原因 |
| `[REPORT 2]` 检索侧 *k* 与邻域扩展 | Task 3 | 角色 A | `k_neighbor_grid.csv`（`all_gold` vs `ctx_chars` 权衡） |
| `[REPORT 3]` 问答侧 *k* 选择 | Task 4.1 | 角色 B | 多 *k* QA 曲线（Acc / F1 / ctx_chars / latency），验证更多上下文是否掉点 |
| `[REPORT 4]` QA 系统数值与性价比对比 | Task 4–5.1 | 角色 B + C | `systems_summary.csv`（SQuAD vs HotpotQA 最佳改进差异、`Acc | miss` 参数化知识解读、延迟与 GPU-h 成本收益） |
| `[REPORT 5]` 定性错例分析与占比估算 | Task 5.2 | 角色 C | ≥3 个完整错例（题目/金标/预测/关键 chunk/归类证据）+ 基于 7.1 条件准确率的错误占比估算 |
| `[REPORT 6]` Reader 与 Long-context 消融 | Task 5.3 | 角色 C | `closed_book` / 最佳 RAG / `oracle` 拆解检索损失 vs 阅读损失；`n_distractors × start/middle/end` 曲线/热力图 |
| `[REPORT 7]` 多跳迭代检索分析 | Task 6 | 角色 B | 与同块数单跳 RAG 对比、`bridge` vs `comparison` 拆分表、延迟/token 成本、1 成功 + 1 失败完整 trace |
