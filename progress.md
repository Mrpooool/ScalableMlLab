# 项目进度（Lab 2）

更新：2026-12-02。Lab 1 已合入 `main` 分支，其规划与历史进度已归档至 [docs/planning_archive/lab1_progress.md](docs/planning_archive/lab1_progress.md)。

## 2026-12-02：Phase 1（本地部分）完成 — 角色 A 核心代码、单元测试与 Colab 实验本

- 在 `main` 上实现角色 A（Tasks 1–3）公共模块，接口签名完全对齐官方模板 [ID2223_Lab_Session_3.ipynb](lab2/notebooks/ID2223_Lab_Session_3.ipynb)：
  - [lab2/src/data.py](lab2/src/data.py)：官方 `Doc`/`Question` 数据结构与 `load_squad`/`load_hotpot` 固定切片加载器（`SEED=42`）。
  - [lab2/src/chunking.py](lab2/src/chunking.py)：实现 `chunk_sentences`（去尾部冗余块）与 `chunk_fixed`（词边界对齐、超长词安全回退、严格推进），支持全部 6 种 preset 与 `check_chunker`。
  - [lab2/src/indexing.py](lab2/src/indexing.py)：实现 `Embedder`（支持 `use_prefix=True/False` 供 Task 2 前缀消融）、`release_embedders`（启动 vLLM 前释放多余模型显存）、`build_index`（cosine 空间 + 分批写入 + `add_title` 仅用于向量化）、`dense_retrieve`（单次批量查询）与 `expand_with_neighbors`（边界裁剪 + 同文档传递性重叠合并 + 严格保持命中排序）。
  - [lab2/src/metrics.py](lab2/src/metrics.py) 与 [lab2/src/io_utils.py](lab2/src/io_utils.py)：检索评测指标、原子 JSON/CSV 落盘、环境信息采集与 `save_chosen_retrieval`。
- 新增本地单元测试 [lab2/tests/test_role_a.py](lab2/tests/test_role_a.py)：**8/8 通过**（Python 3.14 标准库 `unittest`，0.21s），覆盖全部 6 种分块边界、Chroma 批量写入/cosine 相似度/副本隔离、邻域传递合并与排名保持、多跳指标和 I/O 落盘。
- 新增 Colab T4 端到端实验本 [lab2/notebooks/role_a_retrieval.ipynb](lab2/notebooks/role_a_retrieval.ipynb)（21 cells，AST 语法校验通过），包含 36 组检索网格、Prefix 消融、自动/手动冻结 `CHOSEN`、`k × window` 邻域网格、2 张报告预览图及 `vLLM + Chroma + CrossEncoder` T4 共存 smoke test。
- **验证边界**：本地环境仅含 Python 3.14 标准库（无 PyTorch/Chroma/vLLM），已完成全部 `.py` 编译检查、AST 检查和基于 Mock 的 8/8 逻辑单测；**真实数据集下载、SentenceTransformer/Chroma 建库与 T4 上 vLLM 共存尚未实测**，下一步需 push 至 GitHub 并在 Colab T4 执行 `role_a_retrieval.ipynb`。

## 2026-12-02：Phase 0 完成 — Lab 2 启动、官方模板拆解与契约起草

- 将 Lab 1 规划三文件归档至 `docs/planning_archive/lab1_{task_plan,findings,progress}.md`，并在 [.gitignore](.gitignore) 补充忽略 `chroma/`、`lab2/chroma/`。
- 初始化 `lab2/{configs,src,notebooks,results,docs,tests}/` 目录骨架，接收官方模板 [lab2/notebooks/ID2223_Lab_Session_3.ipynb](lab2/notebooks/ID2223_Lab_Session_3.ipynb)。
- 逐 Cell 解析官方 60 个单元格，完整梳理 12 项代码 TODO、7 个 `[REPORT 1]`–`[REPORT 7]` 报告问题及关键坑点（T4 `dtype="half"` 与显存管理、`ablation` 命名过滤规则、`MAX_CONTEXT_CHARS=16000` 截断风险、Task 2 prefix 实测补充）。
- 产出 Lab 2 版 [task_plan.md](task_plan.md)、[findings.md](findings.md) 与 [lab2/docs/experiment_contract.md](lab2/docs/experiment_contract.md)（v1.0 待三人确认分工后冻结）。
- **验证边界**：仅完成文档、规范与目录搭建，尚未编写 `lab2/src/` 实现代码，也尚未在 Colab T4 上实测 `vLLM + Chroma` 环境。
- **下一步待办**：
  1. 三人确认角色 A/B/C 分工并冻结 `lab2/docs/experiment_contract.md`。
  2. 进入 Phase 1：编写 `lab2/src/chunking.py`、`lab2/src/indexing.py`、`lab2/src/retrieval.py`、`lab2/src/multihop.py`、`lab2/src/evaluation.py` 与本地单元测试，并在 Colab T4 上完成环境 smoke test。
