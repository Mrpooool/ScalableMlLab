# 项目进度（Lab 2）

更新：2026-12-02。Lab 1 已合入 `main` 分支，其规划与历史进度已归档至 [docs/planning_archive/lab1_progress.md](docs/planning_archive/lab1_progress.md)。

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
