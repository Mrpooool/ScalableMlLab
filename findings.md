# 项目发现与决策依据（Lab 2）

更新：2026-12-02。依据：[Lab Assignment 2.md](Lab%20Assignment%202.md) 与官方模板 [ID2223_Lab_Session_3.ipynb](lab2/notebooks/ID2223_Lab_Session_3.ipynb)。

Lab 1 历史发现已归档至 [docs/planning_archive/lab1_findings.md](docs/planning_archive/lab1_findings.md)。

---

## 1. 官方模板逐 Cell 拆解清单（60 Cells）

| Cell 范围 | 章节 | 已提供内容 | 待实现 TODO / 报告题 |
| :---: | :--- | :--- | :--- |
| 0–3 | 0. Setup | `pip install`、全局超参（`SEED=42`, `N_SQUAD=300`, `N_HOTPOT_POOL=500/200`, `Qwen2.5-3B-Instruct`, `vllm`, 3 embedders, reranker） | 安装后需重启 Colab Runtime |
| 4–6 | 1. Data | `Doc`、`Question`、`load_squad`、`load_hotpot`、`CORPORA`/`EVAL_SETS`/`DOCS`、`gold_text` | 无（严禁修改采样逻辑） |
| 7–10 | 2. Chunking (Task 1) | `chunk_paragraphs`、`sentence_spans`、`CHUNKERS` 6 组 preset、`check_chunker` 校验 | **Cell 9**：`chunk_sentences`、`chunk_fixed` |
| 11–14 | 3. Vector DB (Task 2) | `Embedder`（含 `e5-small`/`bge-small` 前缀）、`get_embedder`、`chromadb.PersistentClient`、`Index`、smoke test | **Cell 13**：`build_index`、`dense_retrieve` |
| 15–25 | 4. Retrieval Eval (Task 3) | `KS=(1,3,5,10,20)`、`span_hit`、`groups_hit`、`retrieval_metrics`、36 组网格循环、邻域扩展评测循环 | **Cell 19** `[REPORT 1]`；**Cell 20** `CHOSEN`；**Cell 23** `expand_with_neighbors`；**Cell 25** `[REPORT 2]` |
| 26–30 | 5. Reader & Harness | `vLLM`/`hf` 初始化、`chat()`、`SYSTEM_QA`、`format_context`、`prompt_*`、`clean_answer`、EM/F1/lenient、`run_system`、`measure_latency`、`summarize` | 无（若修改 harness 须在报告声明） |
| 31–41 | 6. QA Systems (Task 4) | `closed_book_system`、`rag_system`、`CrossEncoder`、`REWRITE_PROMPT`、`clean_line`、`bm25_tokenize` | **Cell 34** `dense_retriever` + 选 `K`；**Cell 35** `[REPORT 3]`；**Cell 37** `rerank` + 运行；**Cell 39** `rrf` + 查询重写运行；**Cell 41** `BM25Index` + BM25/Hybrid 运行 |
| 42–51 | 7. Evaluation (Task 5) | `show_errors`、`oracle_retrieve` + 双数据集 oracle 运行 | **Cell 43** `measure_latency` 全部系统；**Cell 44** `[REPORT 4]`；**Cell 46** 错例检查；**Cell 47** `[REPORT 5]`；**Cell 50** Long-context ablation；**Cell 51** `[REPORT 6]` |
| 52–57 | 8. Multi-hop (Task 6) | `FIRST_QUERY_PROMPT`、`HOP_PROMPT`、`FINAL_PROMPT`、`parse_fields`、`add_unique`、`by_qtype` | **Cell 54** `iterative_rag_system` + 运行/测速/看 trace；**Cell 56** `by_qtype` 对比；**Cell 57** `[REPORT 7]` |
| 58–59 | 10. Final summary | `summarize()` 过滤掉含 `"ablation"` 的系统 | 补全图表并核对所有报告数值 |

---

## 2. 关键技术细节与潜在踩坑点

1. **Colab T4 显存与 vLLM 兼容**：
   - 官方已给出 T4 避坑参数：`VLLM_ENABLE_V1_MULTIPROCESSING=0`、`dtype="half"`、`gpu_memory_utilization=0.6`、`max_model_len=8192`。
   - **风险**：如果先后加载了 3 个 `SentenceTransformer`（`_EMBEDDERS` 缓存都在 GPU 上）再加 `CrossEncoder` 再起 vLLM，T4 16GB 显存可能紧张。建议在 Task 3 网格跑完、建立最终 `INDEX` 后，把未选中的 embedder 从 `_EMBEDDERS` 卸载释放显存再启动 vLLM（或把不用的模型移回 CPU）。
   - **本地开发限制**：Windows 本地无法直接安装运行 `vllm`，本地开发只做算法实现、单元测试与小规模检索验证；凡涉及 `vLLM` 的正式运行与计时统一在 **Colab T4** 执行。
2. **官方 `summarize()` 的过滤规则（必须遵守系统命名）**：
   - Cell 55 (`summ.loc[[i for i in summ.index if not "ablation" in i]]`) 和 Cell 59 (`"ablation" not in i`) 直接靠系统名里是否含 `"ablation"` 区分主系统与消融实验；
   - 因此 Long-context ablation 的系统名必须包含 `ablation`（如 `squad/ablation_lc_n5_middle`），主系统名一律以 `squad/` 或 `hotpot/` 开头且不含 `ablation`。
3. **上下文截断陷阱（`MAX_CONTEXT_CHARS = 16000`）**：
   - `format_context` 超过 16,000 字符时会直接截断后续 chunk 并递增 `TRUNCATIONS["contexts"]`；
   - 在 **Task 5.3 Long-context ablation** 中，如果 `n_distractors` 太大且金标放在 `end`，一旦触发截断就会把金标直接切掉导致伪掉点！设计 `n_distractors` 档位（如 `0, 2, 5, 10, 15`）时必须监控 `WARNING: ... contexts truncated`，保证位置实验在无截断区间内公平对比（或单独讨论截断现象）。
4. **Task 2 Prefix 实证缺口**：
   - 官方 Cell 12 的 `Embedder` 已经默认给 `e5-small` 和 `bge-small` 加了前缀，没有自带“去掉前缀”的对比代码；
   - 但作业 Task 2 明确要求报告解释*为什么需要 `"query:"`/`"passage:"` 前缀以及漏掉会怎样*。在 Task 3 阶段顺手加跑 1 组无前缀 `e5-small`（约 10–20 秒），能让 `[REPORT 1]` 有直接实测数据支撑。
5. **Task 3 等文本量比较与邻域扩展合并**：
   - 作业特别强调“大 chunk 在固定 *k* 下天然 recall 更高”，因此在报告中应画出 `ctx_chars@k` vs `recall@k`（或 `all@k`）曲线，在**相近上下文长度**下比较不同分块策略与邻域扩展。
   - `expand_with_neighbors` 合并同文档重叠区间时，注意保持原始排名优先级（按各组首次出现的最高 rank 排序），不要因为按 `doc_id` 分组打乱检索排名。
6. **Task 6 批量多跳与同块数对比**：
   - 题目明确要求**每一步对全部问题做一次 batched `chat()`**，否则单题串行会慢 10–50 倍；
   - 对比基线时，若多跳设定 `n_rounds=3, k=3`（最多去重 9 个 chunk），除了对比主 `K`（如 `k=5`）外，还应对比同块数单跳 RAG（如 `k=9` 或 `k=10`）以直接回答 `[REPORT 7]`。
7. **报告篇幅约束**：
   - 本次报告严格限制 **[3–5] 页**（比 Lab 1 紧凑很多），因此图表要少而精（建议 3–4 张高信息密度复合图 + 紧凑汇总表），每个 `[REPORT n]` 紧扣问题直接给数字和归因。

---

## 3. 角色 C 实测记录（2026-12-07，Colab Tesla T4）

### 3.1 无浏览器跑 Colab 的可行路径
- `google-colab-cli`（`.venv/bin/colab`）可直接建 T4 会话并执行代码：`colab new --gpu T4 --session <name>` → `colab install <pkgs>` → `colab restart-kernel` → `colab exec --session <name> --timeout <s>`（**默认静默 30 s 即失败，长任务必须显式给 `--timeout`**）→ `colab upload/download`（**只支持单文件**，目录需先在 VM 内 `shutil.make_archive` 再下载）。
- Notebook 端到端执行：在 VM 内用 `nbclient.NotebookClient` 顺序跑全部 code cell（`timeout=14400`），进程用 `subprocess.Popen(..., start_new_session=True)` 脱离 CLI 连接，避免连接中断杀掉任务；进度靠 monkeypatch `NotebookClient.async_execute_cell`（**不是 `execute_cell`**，后者不会被 `execute()` 调用）写入 `/content/run.log`。
- 依赖装好后 Cell 2 的 `!pip install` 会全部报 "already satisfied"，无需中途重启内核，可一次性跑完 37 个 code cell（本轮约 2 h 45 min）。

### 3.2 本轮修掉的两个真 bug（都会污染 Task 5 结论）
1. **`make_long_context_retriever` 的 `n_distractors = 0`**：原实现「先 append 再判断 `len == n`」，`n=0` 时永远不 break，导致 **oracle-only 基线塞进了全部 distractor**。修复为「先判断 `len >= n` 再 append」。`lab2/src/evaluation.py` 与 Notebook Cell 52 两份都改；单测对模块与内联各做了漂移守卫。修复后 `ablation_lc_n0_start` 与 `oracle` 行逐位一致（EM 0.657 / F1 0.795 / Acc 0.740），可作为自检。
2. **导出 Cell 的系统名解析**：`ablation_lc_n{n}_{pos}` 去掉前缀后是 `["n0", "start"]`，原代码取 `parts[1]`/`parts[2]` 会 `IndexError`；改为 `parts[0].lstrip("n")` / `parts[1]`。
3. **Cell 顺序依赖**：Task 5.2 的错例分类需要 oracle 结果，而官方 oracle Cell 排在 7.3（错例分析之后）。把 oracle 的运行与 `measure_latency` 一起放进 Task 5.1（Cell 45，本就需要 oracle 的延迟），Cell 51 改为只展示 oracle 行。

### 3.3 Task 5 实测结论（供报告引用）
- **Reader vs 检索损失**（Acc）：SQuAD `closed_book` 0.107 → 最佳 RAG 0.693 → `oracle` 0.740，即 RAG 相对无检索 +58.6 pp、oracle 相对最佳 RAG 仅 +4.7 pp（检索侧剩余损失）；HotpotQA 0.155 → 0.425 → 0.610，即 +27.0 pp 与 +18.5 pp。多跳数据集的检索侧剩余损失约为单跳的 4 倍。
- **长上下文消融（26 组，0 截断）**：准确率随 `n_distractors` 总体下降（HotpotQA `n=0` 0.610 → `n=15` start/middle/end 0.430/0.380/0.455；SQuAD 0.740 → 0.663/0.640/0.690，仅 `end` 档在 `n=15` 比 `n=10` 回升 0.7 pp）。**`middle` 在 8 个非零档位中有 7 个是最差位置**（HotpotQA 全部 4 档；SQuAD 除 `n=2` 由 `start` 略低 1.0 pp 外），`end` 在全部 8 档都优于 `middle`。结论是「稀释 + lost-in-the-middle」叠加，而非单纯变长。
- **错误占比**：SQuAD 检索侧 8.7% / 阅读侧 91.3%；HotpotQA 检索侧 21.7% / 阅读侧 78.3%。即使 all-gold 命中，HotpotQA 的条件准确率仍明显低于 SQuAD，说明瓶颈在阅读与推理而非检索。
- **复现性**：本次重跑角色 B 的 18 个 Task 4 系统，F1 / Acc / all-gold 与其提交版本最大绝对偏差 0.005（vLLM 批处理非确定性），可接受；报告统一采用本次 Executed Notebook 的数值。
