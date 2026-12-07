# Role C Notes — Task 5 Evaluation, Error Analysis and Ablations

- **Hardware / reader** — Google Colab Tesla T4, vLLM, `Qwen/Qwen2.5-3B-Instruct`, `temperature = 0.0`, `seed = 42`, `max_model_len = 8192`, `MAX_CONTEXT_CHARS = 16000`.
- **Evaluation sample** — 300 SQuAD v1.1 questions, 200 HotpotQA distractor questions (170 bridge / 30 comparison). Same fixed slices and scoring as Roles A and B.
- **Frozen indexes** — SQuAD `sent3_ov1 + e5-small`, HotpotQA `char1000_ov0 + e5-small` (`lab2/configs/chosen_retrieval.json`).
- **Modules owned by Role C** — `lab2/src/evaluation.py` (`classify_error`, `collect_error_cases`, `estimate_error_mix`, `make_long_context_retriever`, `oracle_passages`, `export_error_cases`), plus notebook cells 45–53 of [ID2223_Lab_Session_3.ipynb](../notebooks/ID2223_Lab_Session_3.ipynb).
- **Report draft** — [lab2_report.md](lab2_report.md). Sections 5–8 of that draft (`[REPORT 4]`–`[REPORT 7]`) are Role C's sections; all their placeholders are now filled from the merged T4 run (see §4 below).

---

## 1. Task 5.1 — latency and cost measurement

### 1.1 How latency is measured

`measure_latency(name, questions, answer_fn, n=20)` (official notebook cell 32) measures the latency a **single user** experiences, not the batched throughput:

1. The system is re-run on the **first 20 questions** of the evaluation slice, **one question at a time** (`answer_fn([q])`), so each call has batch size 1 and no batching amortisation.
2. The reader LLM is already warm in vLLM (the batched `run_system` for the same system has already executed, so the engine is loaded, the KV cache is allocated and the weights are resident). The first timed call therefore measures inference, not model loading.
3. Two wall-clock series are recorded per question: `tot` = total time of the single-question call (retrieval + prompt construction + generation + scoring-free bookkeeping) and `gen` = the generation phase only (`PHASE["generation"]` counter delta).
4. `p50 ms` = `np.median(tot)`, `p95 ms` = `np.percentile(tot, 95)`, `p50 gen ms` = `np.median(gen)`. The generation-only median separates "how long the model thinks" from "how long the whole pipeline takes", so a rewrite/iterative system's overhead is visible as the gap between `p50 ms` and `p50 gen ms`.
5. The measurement writes into `RESULTS[name]["latency"]`, and `summarize()` merges the three columns into the system table. Latency is therefore available for every reported system, including the ones Roles A and B did not time.

### 1.2 How cost is measured

* **tokens/q** — `(prompt_tokens + completion_tokens) / n` from the vLLM token counters accumulated during the **batched** run (`run_system`), i.e. the full prompt (system + context + question) plus the completion. This is the number a hosted API would bill.
* **batched s/q** — wall-clock seconds of the batched run divided by the number of questions; the throughput the T4 actually achieves.
* **GPU-h (run)** — wall-clock seconds of the batched run / 3600 (one GPU).
* **GPU-h (full dev, extrap.)** — `GPU-h (run) × FULL_TEST_SIZE[ds] / n` with `FULL_TEST_SIZE = {"squad": 10570, "hotpot": 7405}` (the full dev-set sizes). This is the "cost of answering the whole dev set with this system" number.
* **truncated contexts** — the count of questions whose context exceeded `MAX_CONTEXT_CHARS = 16000` (`TRUNCATIONS["contexts"]`). Any non-zero value must be reported, because a truncated context silently drops the tail passages and changes the retrieval metrics (they are computed on the **visible** passages).

The Role B T4 run already produced the numbers for all Task 4/6 systems (`lab2/results/role_b_task4_summary.csv`, `lab2/results/role_b_task6_summary.csv`); the merged end-to-end run re-measures them together with the oracle and ablation systems and writes `lab2/results/systems_summary.csv`.

---

## 2. Task 5.2 — error taxonomy and the exact classification rule

### 2.1 The four categories (official notebook cell 47)

1. **Retrieval error** — the evidence was not retrieved (`ret all-gold = 0`).
2. **Reasoning / reading error** — the evidence was retrieved, but the model answered wrongly.
3. **Long-context error** — the evidence was retrieved but buried among many passages; the model gets it right with less context (verified with the oracle ablation of Task 5.3).
4. **Evaluation artefact** — the answer is actually correct but phrased differently.

### 2.2 The classification rule (implemented once, in `lab2/src/evaluation.py::classify_error` and notebook cell 48)

Applied to every row of the best RAG system per dataset, **in this order** — the first matching rule wins:

| Order | Condition | Category |
| ---: | :--- | :--- |
| 0 | `acc == 1` (lenient match succeeded) | `correct` — not an error, excluded from the error set |
| 1 | `f1 >= 0.5` but `acc == 0` | `evaluation_artefact` — the prediction overlaps the gold heavily but does not literally contain it |
| 2 | `ret_all == 0` (no gold group was covered by the visible context) | `retrieval_error` |
| 3 | `ret_all == 1` **and** the oracle run answered this question correctly (`oracle_acc == 1`) | `long_context_error` — the gold was visible but the extra passages cost the answer |
| 4 | otherwise (gold visible, oracle also failed) | `reasoning_error` |

Notes on the rule:

* Rule 1 comes before rule 2 on purpose: an answer that is right but phrased differently is a *metric* artefact, not a retrieval failure, even if the evidence was missing.
* Rule 3 is the only rule that depends on the oracle ablation, so the Task 5.3 runs must be executed **before** the final error classification. Running the ablation first and the error classification second is the required order in the notebook (cell 51 → cell 52 → cell 48).
* `overlaps_gold(chunk, question)` is the shared predicate: a chunk counts as gold when `chunk.doc_id == doc_id and chunk.start < e and chunk.end > s` for any gold span `(doc_id, s, e)` of any evidence group. The same predicate is used for the retrieval metrics (`lab2/src/metrics.py::span_hit`), so "the evidence was retrieved" means exactly the same thing in the error analysis and in the `all-gold` column.

### 2.3 How the error shares are estimated from the conditional accuracies

Two different estimates are produced.

**(a) Retrieval share vs reader share of all errors — analytic, from the conditional accuracies of 7.1.**
With `p = ret all-gold` (share of questions whose evidence was fully retrieved), `h = Acc | all-gold hit` and `m = Acc | miss`:

```
err_miss = (1 - p) * (1 - m)      # questions with missing evidence that were answered wrong
err_hit  = p     * (1 - h)        # questions with complete evidence that were answered wrong
total_err = err_miss + err_hit
retrieval_share = err_miss / total_err
reader_share    = err_hit  / total_err
```

This is `estimate_error_mix()` in `lab2/src/evaluation.py` and notebook cell 48. It is the decomposition the assignment asks for in `[REPORT 5]` ("estimate how often each error type occurs, using the conditional accuracies from 7.1"): the *conditional* accuracies convert the observed all-gold rate into an error mass attributable to each side. It is implemented, not estimated by hand.

**(b) The four-category mix — empirical.**
The four-way mix (retrieval / long-context / reasoning / evaluation-artefact) cannot be recovered from the conditional accuracies alone, because `Acc | miss` mixes retrieval failures with partial-evidence successes and `Acc | hit` mixes reading failures with long-context failures. It is obtained by running the rule in §2.2 over every incorrect answer of the best RAG system per dataset, counting the categories, and dividing by the total number of errors. This is why the merged run must produce `lab2/results/error_cases.json` with `category_counts` and the full `cases` list.

The "best RAG system" per dataset is selected by `best_rag_system(ds)`: the highest mean token F1 among the `{ds}/…` systems, excluding `closed_book`, `oracle` and everything whose name contains `ablation`. On the merged run this selected `squad/rerank_n25_k5` (F1 0.7339) and `hotpot/hybrid_k10` (F1 0.5148, marginally above `hotpot/dense_k10` at 0.5144); the code re-derives it at run time from the merged `RESULTS` dict so the selection cannot drift from the measured table.

For each case the export stores: `qid`, `question`, `gold_answers`, `prediction`, `category`, `em`, `f1`, `ret_all_gold`, `ret_recall`, `oracle_acc`, `n_ctx`, `gold_chunk_positions` (indices of the gold chunks inside the visible context), `extra_context_chunks` and the visible contexts with an `is_gold` flag and a 300-character excerpt. One worked example per category is printed (preferring HotpotQA and, among those, the case with the highest F1, i.e. the most nearly-correct answer) and the whole set is written to `lab2/results/error_cases.json`.

---

## 3. Task 5.3 — the two controlled ablations

### 3.1 Reader ablation (`none` vs `retrieved` vs `oracle`)

The reader LLM, the prompt and the scoring are identical in all three conditions; only the context changes.

| Condition | Context | Notebook source |
| :--- | :--- | :--- |
| `none` | empty | `closed_book_system()` (cell 34), already measured by Role B |
| `retrieved` | the deployed retriever's top-*k* | Role B's Task 4 systems (`squad/dense_k5`, `hotpot/dense_k10`) |
| `oracle` | the gold evidence passages only | `oracle_retrieve(qs)` (cell 51): for SQuAD the answer paragraph, for HotpotQA the two supporting paragraphs, taken from `q.evidence` as raw `(doc_id, start, end)` spans |

The oracle contexts are built with `oracle_passages(question, DOCS)` (`lab2/src/evaluation.py`): one chunk dict per gold span, with `chunk_idx = -1`, `id = "oracle::{doc_id}::{start}"`, `title = DOCS[doc_id].title` and `text = DOCS[doc_id].text[start:end]`. Because the gold evidence is passed verbatim, the oracle condition has `ret all-gold = 1` by construction and no `Acc | miss` stratum.

**Reading of the result.** `retrieved → oracle` is the **retrieval loss**; `oracle → 100 %` is the **reader loss**; `none → oracle` is the total value of evidence. The closed-book condition quantifies how much of the closed-book accuracy is parametric: `Acc | miss` in §2 of the report is the *partial*-evidence version of the same question.

### 3.2 Long-context ablation (`n_distractors` × `position`)

`make_long_context_retriever(index, oracle_fn, n_distractors, position, depth=30)` (`lab2/src/evaluation.py`, notebook cell 52):

1. **Distractors.** For each question the frozen dense index is queried with `depth = 30` candidates. Candidates that overlap the gold evidence are skipped (`overlaps_gold`); the next `n_distractors` non-gold hits are kept **in dense-rank order**. The distractors are therefore the passages the retriever considered most relevant but that do not contain the answer — the hardest kind of noise.
2. **Gold placement.** The gold passages are inserted as a single contiguous block:
   * `start` → `gold + distractors`
   * `end` → `distractors + gold`
   * `middle` → `distractors[:len//2] + gold + distractors[len//2:]`
3. **Grid.** `LC_N_DISTRACTORS = (0, 2, 5, 10, 15)` × `LC_POSITIONS = ("start", "middle", "end")`. For `n = 0` only the `start` position is run, because the context is identical for all three positions — that row *is* the oracle condition and anchors both comparisons.
4. **Naming.** `{ds}/ablation_lc_n{n}_{pos}` (e.g. `squad/ablation_lc_n10_middle`). The `ablation` token keeps these systems out of the final main table, which the notebook's `summarize("hotpot/")` filter relies on.
5. **Truncation watch.** `MAX_CONTEXT_CHARS = 16000` is enforced by `context_prefix()`, which keeps only the *complete* passages that fit and drops the rest, counting each drop in `TRUNCATIONS["contexts"]`. The `truncated contexts` column of the long-context table must be inspected after the run: with 15 distractors plus the gold passages the context can approach the limit (SQuAD `sent3_ov1` chunks are ≈480 chars each, HotpotQA `char1000_ov0` chunks ≈460 chars on average), so a non-zero truncation count would mean the *end* position is systematically disadvantaged not by position but by truncation. If any cell truncates, that must be stated in the report and the affected rows flagged.
6. **Export.** Notebook cell 53 writes `lab2/results/long_context_ablation.csv` with the columns `dataset, n_distractors, position, n, EM, F1, Acc, ctx chars, ctx chunks, truncated contexts, tokens/q`.

**Reading of the result.** Two independent effects must be separated: a decline along the `n` axis (context dilution / distraction) and a decline for the `middle` position relative to `start` and `end` (the "Lost in the Middle" effect of Liu et al., 2023). If the decline is uniform across positions, the reader is hurt by *more context*, not by *where* the evidence sits; if the middle is systematically worst, position matters independently. The report must state which of the two holds for each dataset.

---

## 4. Measured Role C numbers (filled from the merged Colab T4 run)

All placeholders in [lab2_report.md](lab2_report.md) are filled; the values below are what was inserted.

| Report location | Value inserted | Source artefact |
| :--- | :--- | :--- |
| §5, Table 4 (`squad/oracle` row) | EM 65.67 / F1 79.49 / Acc 74.00 / all-gold 100* / Acc\|hit 74.00 / E2E 74.00 / ctx 741 chars / 253.8 tokens/q / p50 257 ms / p95 390 ms / GPU-h 0.0064 run, 0.2242 full dev | `lab2/results/systems_summary.csv` |
| §5, Table 4 (`hotpot/oracle` row) | EM 56.00 / F1 70.75 / Acc 61.00 / all-gold 100* / Acc\|hit 61.00 / E2E 61.00 / ctx 831 chars / 315.4 tokens/q / p50 285 ms / p95 434 ms / GPU-h 0.0067 run, 0.2492 full dev | `lab2/results/systems_summary.csv` |
| §5 prose | Best systems: `squad/rerank_n25_k5` (F1 0.734, Acc 0.693, all-gold 0.960, p50 466 ms) and `hotpot/hybrid_k10` (F1 0.515, Acc 0.425, all-gold 0.840, p50 936 ms). Re-pointed the whole Role B block at the fresh `role_b_task4_summary.csv` / `role_b_task6_summary.csv` / `by_qtype.csv`. | `lab2/results/systems_summary.csv` |
| §6, Table 5 (4 error cases) | retrieval error `5ae361605542994393b9e69b`; reasoning error `5a8753d95542994846c1cd63`; long-context error `5a86769c5542994775f60776`; evaluation artefact `56e127bccd28a01900c6765f` — each with question, gold, prediction, the quoted gold chunk(s) and the per-case evidence | `lab2/results/error_cases.json` → `cases` |
| §6, Table 6 | SQuAD `squad/rerank_n25_k5`: 92 errors = 7 retrieval / 21 long-context / 41 reasoning / 23 artefact; shares 8.7 % / 91.3 %. HotpotQA `hotpot/hybrid_k10`: 115 errors = 23 / 24 / 43 / 25; shares 21.7 % / 78.3 % | `lab2/results/error_cases.json` → `category_counts`, `estimated_mix` |
| §7, Table 7 (`oracle` rows) | SQuAD EM 65.67 / F1 79.49 / Acc 74.00 / 741 chars / 253.8 tokens/q / 257 ms. HotpotQA EM 56.00 / F1 70.75 / Acc 61.00 / 831 chars / 315.4 tokens/q / 285 ms | `lab2/results/systems_summary.csv` |
| §7, Table 8 | 26 measured cells: 2 datasets × *n* ∈ {0, 2, 5, 10, 15} × position ∈ {start, middle, end}. SQuAD Acc at *n*=15: 66.33 / 64.00 / 69.00 %; HotpotQA Acc at *n*=15: 43.00 / 38.00 / 45.50 %. The *n*=0 row equals the oracle row exactly (SQuAD 0.740, HotpotQA 0.610) | `lab2/results/long_context_ablation.csv` |
| §7, Table 8 caption | **Truncation watch passed:** `truncated contexts = 0` in all 26 cells; longest context 8,810 chars (HotpotQA, *n*=15) and 8,070 (SQuAD, *n*=15), both far below `MAX_CONTEXT_CHARS = 16000`. No cell hit the limit, so the position effect is not a truncation artefact | `lab2/results/long_context_ablation.csv` → `truncated contexts` |

### Numbers that are already final (no placeholder needed)

* All Task 4 system metrics, latencies and costs for the 12 Role B systems (SQuAD: closed-book, dense_k5, rerank_n25_k5, rewrite_k5, bm25_k5, hybrid_k5; HotpotQA: closed-book, dense_k10, rerank_n25_k10, rewrite_k10, bm25_k10, hybrid_k10) — `lab2/results/role_b_task4_summary.csv`.
* All Task 6 numbers (iterative_r2_k3, iterative_r3_k3 and their matched dense_k4 / dense_k5 controls, the bridge/comparison breakdown and both traces) — `lab2/results/role_b_task6_summary.csv`, `lab2/results/by_qtype.csv`, `lab2/results/multihop_traces.json`.
* The whole retrieval study (Tasks 1–3) — `lab2/results/retrieval_grid.csv`, `lab2/results/prefix_ablation.csv`, `lab2/results/k_neighbor_grid.csv`.

---

## 5. Handover checklist

- [x] Run the merged notebook end-to-end on Colab T4 (cells 45 → 51 → 52 → 48 → 53 in that order: oracle first, then the long-context grid, then the error classification that depends on the oracle, then the export).
- [x] Confirm `TRUNCATIONS["contexts"] == 0` for the long-context cells, or document the truncated cells in the report — confirmed: 0 truncated contexts in all 26 cells.
- [x] Write `lab2/results/systems_summary.csv`, `lab2/results/long_context_ablation.csv`, `lab2/results/error_cases.json`.
- [x] Fill every measurement placeholder in `lab2/docs/lab2_report.md` (a grep for the placeholder token returns 0 hits in both this file and the report).
- [x] Re-check the report against the page budget (3–5 printed pages) after the tables are filled in.
- [x] Re-run the report's own consistency: every number in the report must be traceable to a file under `lab2/results/`.
- [x] Notebook answers for `[REPORT 3]`, `[REPORT 4]`, `[REPORT 5]`, `[REPORT 6]` and `[REPORT 7]` (cells 37, 46, 49, 54, 60) exported to `/tmp/report_cells.json`.
