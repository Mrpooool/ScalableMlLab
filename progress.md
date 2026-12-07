# 项目进度（Lab 2）

更新：2026-12-07。Lab 1 已合入 `main` 分支，其规划与历史进度已归档至 [docs/planning_archive/lab1_progress.md](docs/planning_archive/lab1_progress.md)。

## 2026-12-07：Phase 3 收口 + Phase 4 端到端 T4 复现 — 角色 C

- **合入角色 B**：`git merge --ff-only origin/feat/lab2-role-b`（`244e5b9`），Task 4 / Task 6 实现、结果与 `role_b_notes.md` 进入 `main`；角色 A 的 `[REPORT 1]`/`[REPORT 2]` 与冻结 `CHOSEN` 保持不变。
- **角色 C 实现**：[lab2/src/evaluation.py](lab2/src/evaluation.py)（`overlaps_gold`、`oracle_passages`、`make_long_context_retriever`、`classify_error`、`collect_error_cases`、`estimate_error_mix`、`error_mix_counts`、`export_error_cases`）并内联进 Notebook Cell 45 / 48 / 51 / 52 + 新增导出 Cell 53；`lab2/tests/test_role_c.py` 断言导出 schema 与「内联 == 模块」漂移守卫，本地 `pytest lab2/tests -q` → **28 passed, 24 subtests passed**。
- **契约冻结**：[lab2/docs/experiment_contract.md](lab2/docs/experiment_contract.md) v1.0 冻结，补齐角色 C 的接口行、long-context 构造规则、错例分类规则与误差占比公式。
- **Colab T4 端到端实测**（`colab` CLI 会话 + nbclient 顺序执行 37 个 code cell，约 2 h 45 min，Tesla T4）：
  - **0 报错 / 0 `NotImplementedError` / 0 上下文截断**；Executed Notebook 回收为 [lab2/notebooks/lab2_submission.ipynb](lab2/notebooks/lab2_submission.ipynb)。
  - **Task 5.1**（[systems_summary.csv](lab2/results/systems_summary.csv)，20 个主系统）：`squad/oracle` F1 **0.795** / Acc **0.740** / p50 **257 ms**；`hotpot/oracle` F1 **0.708** / Acc **0.610** / p50 **285 ms**；最佳主系统 `squad/rerank_n25_k5`（F1 0.734、Acc 0.693、all-gold 0.960、p50 466 ms）与 `hotpot/hybrid_k10`（F1 0.515、Acc 0.425、all-gold 0.840、p50 936 ms）。
  - **Task 5.2**（[error_cases.json](lab2/results/error_cases.json)）：4 类错误全覆盖（artefact 48 / retrieval 30 / long-context 45 / reasoning 84）；占比估算 SQuAD 检索 **8.7%** vs 阅读 **91.3%**，HotpotQA 检索 **21.7%** vs 阅读 **78.3%**。
  - **Task 5.3**（[long_context_ablation.csv](lab2/results/long_context_ablation.csv)，26 组）：`n=0` 与 oracle 逐位一致（验证 `n_distractors=0` 修复）；准确率随 `n` 单调下降且 **`middle` 恒为最差位置**（HotpotQA `n=15`：start 0.430 / middle 0.380 / end 0.455；SQuAD `n=15`：0.663 / 0.640 / 0.690）；最大上下文 8,810 chars，**未触及 `MAX_CONTEXT_CHARS = 16000`**。
- **复现一致性**：本次重跑的角色 B 数字与角色 B 提交版本最大绝对偏差 **0.005**（vLLM 批处理非确定性），报告统一采用本次 Executed Notebook 的数值。
- **验证边界**：本地环境无 torch/chromadb/vllm，仅跑单元测试；所有报告数值均来自上述 T4 实测产物。
- **报告**：[lab2/docs/lab2_report.md](lab2/docs/lab2_report.md)（英文，1,726 词正文 + 10 表 + 1 图，覆盖 `[REPORT 1]`–`[REPORT 7]`）；角色 C 笔记见 [lab2/docs/role_c_notes.md](lab2/docs/role_c_notes.md)。
- **验证**：`pytest lab2/tests -q` → 28 passed, 24 subtests passed；`git diff --check` clean；`lab2/notebooks/lab2_submission.ipynb` 为 T4 端到端执行版（0 报错）。
- **打包**：`python lab2/scripts/package_submission.py` 生成 [submissions/ID2223_Lab2_Huang_Li_Chen/](submissions/ID2223_Lab2_Huang_Li_Chen/)（执行版 Notebook + 5 页报告 PDF/TeX + `lab2/{configs,docs,results,src,tests,scripts}` + README，3.8 MB），脚本内断言 Notebook 0 error output、0 未执行单元、报告 3–5 页。

## 2026-12-02：Phase 2 完成 — 角色 A 在 Colab Tesla T4 实测 Tasks 1–3、冻结配置与初稿

- 在 **Google Colab Tesla T4** 上完成 [ID2223_Lab_Session_3.ipynb](lab2/notebooks/ID2223_Lab_Session_3.ipynb) 的 Section 0–4（Tasks 1–3）全量实验并回收入库：
  - **36 组检索网格**（[lab2/results/retrieval_grid.csv](lab2/results/retrieval_grid.csv)）：
    - **SQuAD**：`e5-small + sent3_ov1` 最优（`recall@5 = 0.910`、`MRR = 0.818`、`ctx_chars@5 = 2,428`、`build_s = 22.5s`）；`char1000_ov200` 相比 `char1000_ov0` 在 3 个模型上全面提升 `+1.3~2.3 pp recall@5` 与 `+1.1~2.0 pp MRR`。
    - **HotpotQA**：`e5-small + char1000_ov0`（与 `paragraph`/`char1000_ov200` 并列最高 `all@5 = 0.765`、`MRR = 0.958`，文本略短 `2,321` vs `2,420` chars、`all@10 = 0.865`、`build_s = 26.5s`）；`e5-small`/`bge-small` 领先 `minilm`（`0.515`）约 25 个百分点。
  - **Prefix 消融**（[lab2/results/prefix_ablation.csv](lab2/results/prefix_ablation.csv)）：在 5,000 段落的 HotpotQA 上去掉前缀明显掉点（`e5-small`: `all@5` `0.765→0.740` `-2.5 pp`、`MRR` `-1.0 pp`；`bge-small`: `MRR` `-0.8~1.2 pp`）；在 48 篇文章的抽取式 SQuAD 上去掉前缀反而小幅提升 `+0.7~2.6 pp recall@5`，已如实分析原因（语料规模与字面重叠差异）。
  - **邻域扩展网格**（[lab2/results/k_neighbor_grid.csv](lab2/results/k_neighbor_grid.csv)）：SQuAD 在等文本预算下 `window=0` 严格优于 `window=1/2`（`k=5, w=0`: `91.3% / 2,428 chars` 胜过 `k=3, w=1`: `89.7% / 2,605 chars`）；HotpotQA 因 ~92% 文档为单段单块，`window=1/2` 零增益（`+0.000`），推荐 `window=0`，候选 `k=5`（`76.5%`）或 `k=10`（`86.5%`）。
- 冻结配置写入 [lab2/configs/chosen_retrieval.json](lab2/configs/chosen_retrieval.json) 并固化在 Notebook Cell 21；修正重影后的两张高质量对比图已归档至 [lab2/results/figures/](lab2/results/figures/)；`[REPORT 1]` 与 `[REPORT 2]` 英文初稿已写入 [lab2/docs/role_a_notes.md](lab2/docs/role_a_notes.md) 及 Notebook Cell 20 / Cell 27。
- **验证边界**：Tasks 1–3 全部检索实测已完成且 9/9 单测通过；**Section 5 的 `vLLM` 在 T4 上的启动/共存与 Tasks 4–6 尚未运行**（留待下一步或角色 B/C 衔接验证）。

## 2026-12-02：Phase 1（本地部分）完成 — 角色 A 核心代码、单元测试与 Colab 实验本

- 在 `main` 上实现角色 A（Tasks 1–3）公共模块，接口签名完全对齐官方模板 [ID2223_Lab_Session_3.ipynb](lab2/notebooks/ID2223_Lab_Session_3.ipynb)：
  - [lab2/src/data.py](lab2/src/data.py)：官方 `Doc`/`Question` 数据结构与 `load_squad`/`load_hotpot` 固定切片加载器（`SEED=42`）。
  - [lab2/src/chunking.py](lab2/src/chunking.py)：实现 `chunk_sentences`（去尾部冗余块）与 `chunk_fixed`（词边界对齐、超长词安全回退、严格推进），支持全部 6 种 preset 与 `check_chunker`。
  - [lab2/src/indexing.py](lab2/src/indexing.py)：实现 `Embedder`（支持 `use_prefix=True/False` 供 Task 2 前缀消融）、`release_embedders`（启动 vLLM 前释放多余模型显存）、`build_index`（cosine 空间 + 分批写入 + `add_title` 仅用于向量化）、`dense_retrieve`（单次批量查询）与 `expand_with_neighbors`（边界裁剪 + 同文档传递性重叠合并 + 严格保持命中排序）。
  - [lab2/src/metrics.py](lab2/src/metrics.py) 与 [lab2/src/io_utils.py](lab2/src/io_utils.py)：检索评测指标、原子 JSON/CSV 落盘、环境信息采集与 `save_chosen_retrieval`。
- 按用户要求改为**直接基于官方模板 [lab2/notebooks/ID2223_Lab_Session_3.ipynb](lab2/notebooks/ID2223_Lab_Session_3.ipynb) 原地修改**（已移除冗余的 `role_a_retrieval.ipynb`），完整填入角色 A 的全部 TODO（Cell 9 `chunk_sentences`/`chunk_fixed`、Cell 13 `build_index`/`dense_retrieve`、Cell 21 `CHOSEN` 自动/手动选择、Cell 24 `expand_with_neighbors`），并补充 Prefix 消融单元（Cell 19）与绘图/CSV 导出/空闲 embedder 显存清理单元（Cell 26）。
- 单元测试 [lab2/tests/test_role_a.py](lab2/tests/test_role_a.py) 扩展至 **9/9 通过**（新增直接校验 `ID2223_Lab_Session_3.ipynb` 全部代码单元 AST 及原地执行 Cell 8/9/13/24 的功能测试）。
- **验证边界**：本地环境仅含 Python 3.14 标准库（无 PyTorch/Chroma/vLLM），已完成全部 `.py` 编译、Notebook 全单元 AST 校验及基于 Mock 的 9/9 逻辑单测；**真实数据集、真实 embedding/Chroma 建库与 Colab T4 上 vLLM 共存尚待上 T4 实测**，下一步直接在 Colab T4 打开 `ID2223_Lab_Session_3.ipynb` 顺序运行 Section 0–5。

## 2026-12-02：Phase 0 完成 — Lab 2 启动、官方模板拆解与契约起草

- 将 Lab 1 规划三文件归档至 `docs/planning_archive/lab1_{task_plan,findings,progress}.md`，并在 [.gitignore](.gitignore) 补充忽略 `chroma/`、`lab2/chroma/`。
- 初始化 `lab2/{configs,src,notebooks,results,docs,tests}/` 目录骨架，接收官方模板 [lab2/notebooks/ID2223_Lab_Session_3.ipynb](lab2/notebooks/ID2223_Lab_Session_3.ipynb)。
- 逐 Cell 解析官方 60 个单元格，完整梳理 12 项代码 TODO、7 个 `[REPORT 1]`–`[REPORT 7]` 报告问题及关键坑点（T4 `dtype="half"` 与显存管理、`ablation` 命名过滤规则、`MAX_CONTEXT_CHARS=16000` 截断风险、Task 2 prefix 实测补充）。
- 产出 Lab 2 版 [task_plan.md](task_plan.md)、[findings.md](findings.md) 与 [lab2/docs/experiment_contract.md](lab2/docs/experiment_contract.md)（v1.0 待三人确认分工后冻结）。
- **验证边界**：仅完成文档、规范与目录搭建，尚未编写 `lab2/src/` 实现代码，也尚未在 Colab T4 上实测 `vLLM + Chroma` 环境。
- **下一步待办**：
  1. 三人确认角色 A/B/C 分工并冻结 `lab2/docs/experiment_contract.md`。
  2. 进入 Phase 1：编写 `lab2/src/chunking.py`、`lab2/src/indexing.py`、`lab2/src/retrieval.py`、`lab2/src/multihop.py`、`lab2/src/evaluation.py` 与本地单元测试，并在 Colab T4 上完成环境 smoke test。
