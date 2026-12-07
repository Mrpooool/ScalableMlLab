# 项目执行方案（Lab 2）

更新：2026-12-02。当前任务依据：[Lab Assignment 2.md](Lab%20Assignment%202.md) 与官方模板 [ID2223_Lab_Session_3.ipynb](lab2/notebooks/ID2223_Lab_Session_3.ipynb)。

目标运行与复现环境：**Google Colab（免费 T4 GPU，vLLM + `Qwen/Qwen2.5-3B-Instruct`）**。Lab 1 规划文档已归档至 [docs/planning_archive/](docs/planning_archive/)。

## 目标与交付范围

基于官方模板实现完整 RAG 问答系统并在 **SQuAD v1.1（300 单跳题 / 48 文章）** 与 **HotpotQA distractor（200 多跳题 / ~5,000 段落）** 上完成 **Task 1–6** 全部组件、评测、消融与多跳迭代检索，最终交付：
1. **完整执行的 Executed Notebook**：保留全部输出，且可在 **Google Colab T4** 上从头到尾无报错运行。
2. **一份 3–5 页英文报告**：回答 `[REPORT 1]`–`[REPORT 7]` 全部问题，包含检索对比表、双数据集最终系统对比表、≥3 个完整错例分析、Reader & Long-context 消融结果，以及多跳结果与正/反例 trace。

---

## 执行阶段

### Phase 0：仓库交接、官方模板拆解与契约对齐
**Status:** `complete`（待三人确认分工并冻结契约 v1.0）

- [x] 归档 Lab 1 规划三文件至 `docs/planning_archive/lab1_*.md`，更新 `.gitignore` 忽略 `chroma/`、`lab2/chroma/`。
- [x] 初始化 `lab2/{configs,src,notebooks,results,docs,tests}/` 目录结构。
- [x] 逐 Cell 解析 [ID2223_Lab_Session_3.ipynb](lab2/notebooks/ID2223_Lab_Session_3.ipynb)（共 60 个 Cell、12 处 TODO、7 个 `[REPORT n]`）。
- [x] 起草 [lab2/docs/experiment_contract.md](lab2/docs/experiment_contract.md) v1.0（接口签名、系统命名、显存与落盘规范）。
- [x] 三人确认角色 A/B/C 分工与姓名，正式冻结契约 v1.0（2026-12-07 冻结：角色 A = Muyang Huang、角色 B = Jiahui Chen（git 身份 `aserlia`）、角色 C = Xinyang Li）。

### Phase 1：底座开发、单元测试与 Colab T4 Smoke Test（角色 A 牵头，全员配合）
**Status:** `in_progress`（本地代码、单测与 Colab 实验本已完成；待 push 后在 Colab T4 实测）

- [x] 实现 `lab2/src/chunking.py`（Task 1：`chunk_sentences`、`chunk_fixed`），全部 6 种 preset 通过官方 `check_chunker` 与本地单元测试 `lab2/tests/test_role_a.py`。
- [x] 将角色 A 的 Task 1–3 全部 TODO（`chunk_sentences`、`chunk_fixed`、`build_index`、`dense_retrieve`、`CHOSEN`、`expand_with_neighbors` + Prefix 消融 + 绘图/导出/显存清理）直接写入官方模板 [ID2223_Lab_Session_3.ipynb](lab2/notebooks/ID2223_Lab_Session_3.ipynb)，并通过 Notebook 单元格 AST 与实跑单测（9/9 通过）。
- [ ] 在 **Colab T4** 上直接上传运行 [ID2223_Lab_Session_3.ipynb](lab2/notebooks/ID2223_Lab_Session_3.ipynb) 的 Section 0–5，完成 Task 1–3 实测与 vLLM 共存验证。

### Phase 2：检索网格、Prefix 消融与邻域扩展（角色 A：Task 1–3）
**Status:** `complete`（Colab Tesla T4 实测完成，配置已冻结并交接给 B/C）

- [x] 在 SQuAD 与 HotpotQA 上跑通 6 chunker × 3 embedder（36 组）检索网格，产出 [lab2/results/retrieval_grid.csv](lab2/results/retrieval_grid.csv)（`e5-small` 双数据集领先：SQuAD `sent3_ov1` `recall@5=0.910`/`MRR=0.818`；HotpotQA `char1000_ov0` `all@5=0.765`/`MRR=0.958`）。
- [x] 补跑 **Prefix 消融**（`e5-small` & `bge-small` 有/无前缀），产出 [lab2/results/prefix_ablation.csv](lab2/results/prefix_ablation.csv)（HotpotQA 漏前缀掉点：`-2.5 pp all@5` / `-1.0 pp MRR`；SQuAD 小语料因高字面重叠略升 `+0.7~2.6 pp`）。
- [x] 选定并冻结 `CHOSEN` 配置写入 [lab2/configs/chosen_retrieval.json](lab2/configs/chosen_retrieval.json) 并固化进 `ID2223_Lab_Session_3.ipynb` Cell 21（SQuAD: `sent3_ov1 + e5-small`；HotpotQA: `char1000_ov0 + e5-small`）。
- [x] 跑通 `k ∈ {1,2,3,5,10,20} × window ∈ {0,1,2}` 邻域扩展评测，产出 [lab2/results/k_neighbor_grid.csv](lab2/results/k_neighbor_grid.csv) 与无重叠报告图 [t3_context_budget_tradeoff.png](lab2/results/figures/t3_context_budget_tradeoff.png)、[t3_k_neighbor_tradeoff.png](lab2/results/figures/t3_k_neighbor_tradeoff.png)。
- [x] 完成 `[REPORT 1]` 与 `[REPORT 2]` 英文初稿（已写入 [lab2/docs/role_a_notes.md](lab2/docs/role_a_notes.md) 并同步填入 `ID2223_Lab_Session_3.ipynb` Cell 20 & Cell 27）。

### Phase 3：并行 QA 系统、消融与多跳开发（角色 B & 角色 C 并行）
**Status:** `complete`（角色 B 于 2026-12-03 合入 `main`；角色 C 于 2026-12-07 在 Colab T4 完成实测）

- [x] **角色 B — Task 4（QA 系统实现与对比）**：
  - 实现 `lab2/src/retrieval.py`：`rrf`、`BM25Index`、`rerank`、`dense_retriever`、`rewrite_retriever`、`hybrid_retriever`（含本地单元测试）。
  - 在双数据集上用 vLLM 跑通 `closed_book`、多组 `dense_k{k}` 选定 `K`、`rerank`（20–30 候选→`K`）、`rewrite`（及可选融合原查询）、`bm25`、`hybrid`（及可选 `hybrid+rerank`）。
  - 完成 `[REPORT 3]` 初稿并输出重写查询样例。
- [x] **角色 B — Task 6（多跳迭代检索）**：
  - 实现 `lab2/src/multihop.py`：`iterative_rag_system`（每步全题单次 batched `chat()`）。
  - 在 HotpotQA 上跑 `n_rounds ∈ {2, 3}`、`k=3`，并与**同等检索块数**单跳 RAG 对比；产出 `by_qtype.csv`（bridge vs comparison）与 `multihop_traces.json`（至少 1 成功 + 1 失败完整 trace）。
  - 完成 `[REPORT 7]` 初稿。
- [x] **角色 C — Task 5（系统评测、错例诊断与双消融）**：
  - [x] 实现 `lab2/src/evaluation.py` 与 `long_context_retriever`（`oracle` + `n_distractors` 非金标高分 chunk，金标置于 `start`/`middle`/`end`），并内联同步进 Notebook Cell 45/48/51/52/53；`lab2/tests/test_role_c.py` 含内联与模块的漂移守卫。
  - [x] 在 T4 跑通 Reader ablation（`closed_book` vs 最佳 RAG vs `oracle`）与 Long-context ablation（`n ∈ {0,2,5,10,15} × {start,middle,end}`，26 组，**全部 0 截断**），产出 [lab2/results/long_context_ablation.csv](lab2/results/long_context_ablation.csv)。
  - [x] 统一在 T4 跑所有主系统的 `measure_latency(..., n=20)`，导出 [lab2/results/systems_summary.csv](lab2/results/systems_summary.csv) 与 [lab2/results/error_cases.json](lab2/results/error_cases.json)（4 类错误全覆盖：artefact 48 / retrieval 30 / long-context 45 / reasoning 84；占比估算 SQuAD 检索 8.7% vs 阅读 91.3%，HotpotQA 检索 21.7% vs 阅读 78.3%）。
  - [x] 完成 `[REPORT 4]`、`[REPORT 5]`、`[REPORT 6]`（连同角色 B 遗留的 `[REPORT 3]`、`[REPORT 7]`）并写入 Notebook。

### Phase 4：统一提交版 Notebook 端到端 T4 复现与报告统稿（角色 C 牵头，全员审校）
**Status:** `complete`

- [x] 将 `lab2/src/` 验证通过的实现整合并同步回官方提交版 Notebook（`lab2/notebooks/lab2_submission.ipynb`），填写全部 `[REPORT 1]`–`[REPORT 7]` 单元。
- [x] 在 **单个全新 Colab T4 会话** 中从头到尾顺序执行提交版 Notebook（`colab` CLI 会话 `lab2rolec`，nbclient 顺序执行 37 个 code cell，约 2 h 45 min）：**0 报错、0 `NotImplementedError`、0 上下文截断**，Executed Notebook 已回收。
- [x] 汇总图表与表格，撰写并打磨 **3–5 页英文报告**（[lab2/docs/lab2_report.md](lab2/docs/lab2_report.md)：1,726 词正文 + 10 张表 + 1 幅长上下文图，全部数值取自 `lab2/results/` 实测产物）。
- [x] 运行 `pytest`（28 passed, 24 subtests passed）与 `git diff --check`（clean），确认无 `chroma/` 或权重误提交；角色 B 的 18.7 MB `role_b_question_results.jsonl` 未入库。

---

## 三人分工结构（已确认）

| 角色 | 成员 | 负责核心任务 | 关键交付与并行边界 |
| :--- | :---: | :--- | :--- |
| **角色 A：分块、向量库与检索评测** | Muyang Huang | Task 1、Task 2、Task 3、Phase 1 底座与 T4 Smoke Test | `chunking.py`、`indexing.py`、`retrieval_grid.csv`、`prefix_ablation.csv`、`k_neighbor_grid.csv`、冻结 `chosen_retrieval.json`；`[REPORT 1-2]` |
| **角色 B：RAG 增强系统与多跳检索** | Jiahui Chen（git 身份 `aserlia`） | Task 4（全部 QA 系统）、Task 6（批量迭代多跳） | `retrieval.py`、`multihop.py`、双数据集 QA 对比、HotpotQA 多跳与 `by_qtype`、正/反例 trace；`[REPORT 3, 4(部分), 7]` |
| **角色 C：评测体系、消融诊断与统稿** | Xinyang Li | Task 5（延迟/成本汇总、错例分析、双消融）、最终 Notebook 复现与 3–5 页报告统稿 | `evaluation.py`、`long_context_ablation.csv`、`systems_summary.csv`、`error_cases.json`、最终 T4 Executed Notebook 与 3–5 页英文报告；`[REPORT 4-6]` |

> 并行节奏：Phase 1–2 极快（检索模型很小，T4 上约几分钟可跑完 36 组网格）。实际上角色 B 可在 Phase 1 同时写 `rrf`/`BM25Index`/`iterative_rag_system` 代码并本地单测，角色 C 可同步写 `long_context_ablation` 并在 T4 先跑 `closed_book`/`oracle` 基线，拿到角色 A 冻结的 `chosen_retrieval.json` 后即可无缝出正式结果。

---

## Errors Encountered

| 日期 | 错误 / 问题 | 尝试次数 | 解决方案 |
| :--- | :--- | :---: | :--- |
| — | 暂无 | — | — |
