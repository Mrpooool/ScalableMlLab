# Retrieval-Augmented Generation for (Multi-hop) Question Answering — Lab 2 Report

## 0. Setup

Google Colab, one **Tesla T4** (16 GB, FP16); **vLLM** serving **Qwen2.5-3B-Instruct** (`temperature = 0`, `seed = 42`, `max_model_len = 8192`, `MAX_CONTEXT_CHARS = 16000`). **SQuAD v1.1** dev: 300 questions over 48 articles; **HotpotQA** distractor dev: 200 questions (170 bridge / 30 comparison) over ≈5,000 paragraphs from a 500-question pool. Metrics: **EM**, token **F1**, lenient **accuracy** (normalised gold inside the prediction), retrieval **recall@k / all@k / MRR**; cost in tokens/question and GPU-hours, measured and extrapolated to the full dev sets (10,570 / 7,405). Frozen indexes: SQuAD `sent3_ov1 + e5-small`, HotpotQA `char1000_ov0 + e5-small`. Latency: `measure_latency` answers **n = 20 questions per system, one at a time**; the p50/p95 columns below are over those 20 runs.

**Harness changes (declared, as the assignment asks).** `run_system` scores the *visible* context via `context_prefix` and records `truncated_contexts`; `summarize` gained `ctx chunks` / `truncated contexts`; `format_context` was refactored around `context_prefix`; `by_qtype` gained `f1` / `n_ctx`. Metric definitions and all prompts are unchanged. (The notebook's vLLM cell asks for a runtime restart after the install; the recorded run did not need one.)

**Task-3 CSVs.** `retrieval_grid.csv`, `prefix_ablation.csv` and `k_neighbor_grid.csv` are regenerated from the executed notebook's own printed outputs (`lab2/scripts/regenerate_task3_csvs.py`), so they carry only the printed precision — 3 decimals for the grid and the *k*×window pivot, 4 for the prefix table. The columns the notebook does not print (`recall@1/3/10/20`, `all@1/3/10/20`, `ctx_chars@5` in `prefix_ablation.csv`; the HotpotQA `recall` column of `k_neighbor_grid.csv`) are carried over unchanged from the earlier export of the same code, and agree with the `ret recall` column of `systems_summary.csv` from the same run.

## 1. Task 1 — chunk boundaries and the role of overlap

Three boundary failure modes: an entity mention split from its attribute, a coreference chain broken ("He" without antecedent), and an answer span cut so neither neighbour matches the query. Fixed character windows ignore sentence structure and are the most exposed; overlap repeats the boundary region so a straddling fact survives in at least one chunk, and `sent3_ov1` does the same at a semantic boundary. Overlap is worth **+1.4 to +2.7 pp recall@5** on SQuAD for every embedder and is neutral on HotpotQA: under `char1000_ov0` the 4,955 HotpotQA documents yield only 5,370 chunks, i.e. **92 % of documents are a single chunk**, so the overlapping variant adds nothing.

## 2. `[REPORT 1]` — chunking, embedding model, prefixes, and `all@k` on HotpotQA

**(a) Chunk size at fixed *k* and at fixed budget.** On SQuAD at *k*=5, `char1000_ov0` retrieves 4,936 chars for 0.870 recall@5, while `sent3_ov1` reaches 0.913 with 2,427 chars and `sent1` 0.900 with 859: 1,000-char windows span unrelated paragraphs and dilute the embedding. HotpotQA inverts this — its documents are cohesive ≈500-char paragraphs, so finer chunkers fragment context (`sent1` 0.655, `char300_ov50` 0.730 all@5 vs 0.765 at paragraph scale). **(b) Overlap** helps on multi-paragraph SQuAD, not on HotpotQA (§1).

**(c) Embedding models, cost, prefixes.** `e5-small` wins on both datasets, `bge-small` close, `minilm` far behind on the larger corpus; the price is a one-time T4 index build of a few tens of seconds (≈1.0–1.9 ms/question). E5 and BGE use asymmetric prefixes: E5 prefixes the query with `query:` and the passage with `passage:`, BGE prefixes only the query with *"Represent this sentence for searching relevant passages: "*. Omitting them puts the query in the wrong region of the embedding space, which is why HotpotQA loses **−2.5 pp all@5 / −1.0 pp MRR** (`e5-small` 0.765/0.958 → 0.740/0.948) and `bge-small` **−1.2 pp MRR** (0.949 → 0.937), while the small 48-article SQuAD pool barely moves (+0.7 to +2.3 pp).

**(d) Why `all@k` ≪ `recall@k` on HotpotQA.** Each question needs two supporting paragraphs, so `all@1 = 0` by construction and `recall@k` gives 0.5 for one hit. With `e5-small + char1000_ov0`, MRR = 0.958 — the first paragraph is almost always rank 1 — yet all@3 = 0.630 vs recall@3 = 0.815 and all@5 = 0.765 vs recall@5 = 0.882. The missing half is the *bridge* paragraph, identifiable only after reading the first.

<!-- sources: retrieval_grid.csv, prefix_ablation.csv -->

| Dataset | Embedder | Best chunker | recall@5 | all@5 | MRR | ctx chars@5 | build s |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| SQuAD | minilm | paragraph | 0.847 | 0.847 | 0.725 | 3,770 | 7.6 |
| SQuAD | bge-small | sent3_ov1 | 0.877 | 0.877 | 0.764 | 2,405 | 22.4 |
| SQuAD | **e5-small** | **sent3_ov1** | **0.913** | **0.913** | **0.819** | 2,427 | 22.2 |
| HotpotQA | minilm | paragraph | 0.745 | 0.515 | 0.901 | 2,395 | 16.5 |
| HotpotQA | bge-small | paragraph | 0.878 | 0.760 | 0.949 | 2,456 | 24.9 |
| HotpotQA | **e5-small** | **char1000_ov0** | **0.882** | **0.765** | **0.958** | 2,322 | 25.4 |

## 3. `[REPORT 2]` — choice of *k* with and without neighbour expansion

On SQuAD, raising *k* with `window = 0` dominates expansion at equal context: *k*=5/w=0 gives 91.3 % all-gold in 2,428 chars, beating *k*=3/w=1 (90.0 % in 2,611); *k*=10/w=0 (94.7 % in 4,885) beats *k*=5/w=1 (92.3 % in 4,179) and w=2 (92.3 % in 5,986) — `sent3_ov1` chunks already carry three overlapping sentences, so widening a hit adds fewer facts per character than fetching another top-ranked chunk. On HotpotQA expansion gives **+0.000 all-gold at every *k*** for ≤3 % more characters (92 % of documents are a single chunk). **Choice: *k*=5 (SQuAD), *k*=10 (HotpotQA), `window = 0`.**

<!-- sources: k_neighbor_grid.csv -->

| Dataset | k | w=0 | w=1 | w=2 |
| :--- | ---: | :--- | :--- | :--- |
| SQuAD | 3 | 89.0/1,447 | 90.0/2,611 | 90.3/3,818 |
| SQuAD | 5 | **91.3/2,428** | 92.3/4,179 | 92.3/5,986 |
| SQuAD | 10 | 94.7/4,885 | 95.0/7,846 | 95.3/10,996 |
| HotpotQA | 3 | 63.0/1,307 | 63.0/1,322 | 63.0/1,322 |
| HotpotQA | 5 | 76.5/2,321 | 76.5/2,369 | 76.5/2,371 |
| HotpotQA | 10 | 86.5/4,993 | 86.5/5,106 | 86.5/5,109 |

*(all-gold % / ctx chars; HotpotQA k=20 reaches 91.0 % at 10,457 chars)*

## 4. `[REPORT 3]` — the dense QA sweep and the QA-side choice of *k*

On SQuAD F1 peaks at *k*=5 and **falls** at *k*=10 although all-gold keeps rising — more context does hurt: the extra evidence is real but the reader cannot exploit it. On HotpotQA F1 and accuracy keep rising to *k*=10, because the second paragraph is genuinely needed. **Choice: *k*=5 (SQuAD), *k*=10 (HotpotQA)** — maximum F1, ties broken by lenient accuracy then smaller *k*; SQuAD *k*=3 (71.74 % F1, 290 ms) is the cheap fallback.

<!-- sources: role_b_task4_summary.csv -->

| System | F1 % | Acc % | all-gold % | ctx chars | p50 ms |
| :--- | ---: | ---: | ---: | ---: | ---: |
| squad/dense_k1 | 65.13 | 60.67 | 75.00 | 479 | 252 |
| squad/dense_k3 | 71.74 | 67.67 | 89.00 | 1,447 | 290 |
| squad/dense_k5 | **72.00** | **68.33** | 91.33 | 2,428 | 334 |
| squad/dense_k10 | 71.38 | 66.00 | 94.67 | 4,885 | 586 |
| hotpot/dense_k1 | 33.50 | 25.50 | 0.00 | 410 | 253 |
| hotpot/dense_k3 | 50.66 | 40.50 | 63.00 | 1,307 | 308 |
| hotpot/dense_k5 | 50.85 | 41.00 | 76.50 | 2,321 | 363 |
| hotpot/dense_k10 | **51.44** | **41.00** | 86.50 | 4,993 | 666 |

## 5. `[REPORT 4]` — numerical results, which improvement helps, and what it costs

**Which improvement helps most?** On **SQuAD**, cross-encoder re-ranking (25 → 5): **+1.39 pp F1**, **+4.67 pp all-gold**, **+1.00 pp accuracy** over dense *k*=5 for +132 ms, because it promotes the passage that literally contains the extractive answer. BM25 (69.63 % F1) and rewriting (70.32 % F1) are *worse* than plain dense — a rewrite's surface form sits further from the answer string than the question. On **HotpotQA**, **hybrid BM25+dense (RRF)**: edges dense *k*=10 on F1 and adds **+1.50 pp** accuracy for +270 ms and −2.50 pp all-gold; the bridge paragraph shares few words with the question (where dense is weak), but lexical overlap with the first hop's entities lets BM25 fuse the two.

**`Acc | miss` and parametric knowledge.** Accuracy without full evidence is 11.54 % (SQuAD dense *k*=5) and 25.93 % (HotpotQA dense *k*=10), but 33.33 % for re-ranked SQuAD and 21.88 % for hybrid HotpotQA: a 3B model answers a quarter of the multi-hop questions without full evidence (pretraining or partial context) but only ≈11 % of SQuAD questions, whose single-hop facts about 48 articles are not in its memory. Re-ranked SQuAD is higher because re-ranking changed *which* questions miss (12 instead of 26).

**Is it worth the cost?** Re-ranking buys +1.39 pp F1 for +40 % latency (334 → 466 ms), no extra LLM tokens (645 → 637 — the extra work is the cross-encoder) and 0.814 → 0.922 GPU-h on the full dev set; hybrid buys +1.50 pp accuracy for +41 % latency (666 → 936 ms) and 1.792 → 1.875 GPU-h. **≈1.4 pp F1 / ≈1.5 pp accuracy for 40 % more latency** — dense *k*=5 / *k*=10 is the default.

<!-- sources: systems_summary.csv, role_b_run.json -->

| System | F1 % | Acc % | all-gold % | Acc\|miss % | tokens/q | p50 ms | GPU-h (full dev) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| squad/closed_book | 15.44 | 10.67 | — | — | 65.8 | 216 | 0.067 |
| squad/dense_k5 | 72.00 | 68.33 | 91.33 | 11.54 | 645.0 | 334 | 0.814 |
| squad/**rerank_n25_k5** | **73.39** | **69.33** | **96.00** | 33.33 | 637.0 | 466 | 0.922 |
| squad/rewrite_k5 | 70.32 | 65.33 | 86.67 | 17.50 | 714.3 | 731 | 0.883 |
| squad/bm25_k5 | 69.63 | 65.33 | 86.33 | 17.07 | 626.6 | 416 | 0.830 |
| squad/hybrid_k5 | 72.33 | 68.33 | 93.00 | 33.33 | 636.3 | 364 | 0.858 |
| squad/oracle | 79.49 | 74.00 | 100* | — | 253.8 | 257 | 0.224 |
| hotpot/closed_book | 19.72 | 15.50 | — | — | 73.6 | 205 | 0.053 |
| hotpot/dense_k10 | 51.44 | 41.00 | 86.50 | 25.93 | 1,403.7 | 666 | 1.792 |
| hotpot/rerank_n25_k10 | 47.83 | 38.00 | 87.00 | 23.08 | 1,403.9 | 965 | 1.890 |
| hotpot/rewrite_k10 | 49.79 | 39.00 | 82.50 | 20.00 | 1,538.9 | 1,532 | 1.946 |
| hotpot/bm25_k10 | 44.41 | 34.50 | 72.50 | 16.36 | 1,426.5 | 979 | 1.888 |
| hotpot/hybrid_k10 | **51.48** | **42.50** | 84.00 | 21.88 | 1,414.1 | 936 | 1.875 |
| hotpot/oracle | 70.75 | 61.00 | 100* | — | 315.4 | 285 | 0.249 |

*\*The oracle context is the gold evidence by construction: all-gold 100 %, no `Acc | miss` stratum.* The Task-6 control `hotpot/dense_k4` is missing from this table because the export cell runs before the Task-6 cells: it is only in `role_b_task6_summary.csv` (§8).

## 6. `[REPORT 5]` — error analysis and estimated error shares

**Rule**, applied in order to every wrong answer of the best system per dataset (`squad/rerank_n25_k5`, `hotpot/hybrid_k10`): `F1 ≥ 0.5` but not leniently correct → **evaluation artefact**; `ret all-gold = 0` → **retrieval error**; evidence retrieved *and* the oracle run answered it → **long-context error**; else → **reasoning error** (`evaluation.py::classify_error`).

**Shares.** With `p` = all-gold, `h` = `Acc | hit`, `m` = `Acc | miss`, retrieval-side error mass is `(1−p)(1−m)` and reader-side `p(1−h)`: **SQuAD 8.7 % / 91.3 %** (30.67 % total error), **HotpotQA 21.7 % / 78.3 %** (57.50 %). The per-question classification gives 7.6 % / 20.0 % retrieval errors, tracking the estimate.

<!-- sources: error_cases.json, systems_summary.csv -->

| # | Category | System / qid | Question | Gold → prediction | Evidence and why it is wrong |
| ---: | :--- | :--- | :--- | :--- | :--- |
| 1 | retrieval error | hotpot / hybrid_k10 / `5ae361605542994393b9e69b` | "The facility where Robert Croft worked as a navy instructor was also known as?" | "Home of the Submarine Force" → US Naval Submarine Base New London | Gold chunk 0 (*Robert Croft (diver)*): "Croft was a US Navy diving instructor in 1962 at the **US Naval Submarine Base New London** submarine school in Groton, Connecticut." The base article carrying the nickname was never retrieved (`ret all-gold = 0`, recall 0.5). |
| 2 | reasoning error | hotpot / hybrid_k10 / `5a8753d95542994846c1cd63` | "Did John Updike and Tom Clancy both publish more than 15 bestselling novels?" | yes → No | Both gold chunks are in context (*John Updike* "…Updike published more tha…", *Tom Clancy* "…Seventeen of his novels were bestsellers…"; excerpts cut at 300 chars), `ret all-gold = 1`, and the oracle run also failed — the reader had the evidence and still said "No". |
| 3 | long-context error | hotpot / hybrid_k10 / `5a86769c5542994775f60776` | "Armageddon in Retrospect was written by the author who was best known for what 1969 satire novel?" | Slaughterhouse-Five → Kurt Vonnegut | Both gold chunks are present but buried among 8 distractors: *Armageddon in Retrospect* ("…written by **Kurt Vonnegut**…") and *Kurt Vonnegut* ("…best-selling novel **"Slaughterhouse-Fi**…", excerpt cut). The oracle run answered correctly, so the distractors caused it. |
| 4 | evaluation artefact | squad / rerank_n25_k5 / `56e127bccd28a01900c6765f` | "How many other important people sent letters?" | more than 70 → 70 | Gold chunk 0 (*Nikola Tesla*): "He received congratulatory letters from **more than 70** pioneers in science and engineering…". Right answer, qualifier dropped: EM = 0, F1 = 0.5, so the artefact rule fires first. |

| Dataset | Best system | Errors | retrieval | long-context | reasoning | artefact | retrieval / reader share |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| SQuAD | `squad/rerank_n25_k5` | 92 | 7 (7.6 %) | 21 (22.8 %) | 41 (44.6 %) | 23 (25.0 %) | 8.7 % / 91.3 % |
| HotpotQA | `hotpot/hybrid_k10` | 115 | 23 (20.0 %) | 24 (20.9 %) | 43 (37.4 %) | 25 (21.7 %) | 21.7 % / 78.3 % |

A fifth to a quarter of all "errors" are scoring artefacts, not wrong answers.

## 7. `[REPORT 6]` — reader ablation and long-context ablation

**(a) Retrieval vs reader loss.** Holding the LLM fixed and varying only the context, `oracle − retrieved` is accuracy lost to **retrieval** and the rest to the **reader**. SQuAD: 10.67 % (closed book) → 69.33 % (best RAG) → 74.00 % (oracle), so of the 30.67 pp error **4.67 pp is retrieval, 26.00 pp is reader**. HotpotQA: 15.50 % → 42.50 % → 61.00 %, so of 57.50 pp **18.50 pp is retrieval, 39.00 pp is reader** — multi-hop loses ≈4× more to retrieval.

**(b) More context, or position?** The gold passages are placed among *n* non-overlapping top dense hits at the **start**, **middle** or **end**, *n* ∈ {0, 2, 5, 10, 15}; *n* measures dilution, position tests "Lost in the Middle". *n*=0 reproduces the oracle condition.

![Long-context ablation](../results/figures/t5_long_context_position.png)

<!-- sources: long_context_ablation.csv, systems_summary.csv, t5_long_context_position.png -->

| Condition | SQuAD Acc % | ctx chars | HotpotQA Acc % | ctx chars |
| :--- | ---: | ---: | ---: | ---: |
| closed book | 10.67 | 0 | 15.50 | 0 |
| retrieved (best system) | 69.33 | 2,379 | 42.50 | 5,064 |
| oracle (gold passages) | 74.00 | 741 | 61.00 | 831 |

| n | SQuAD start / middle / end (Acc %) | HotpotQA start / middle / end (Acc %) |
| ---: | :--- | :--- |
| 0 | 74.00 | 61.00 |
| 2 | 68.67 / 69.67 / 72.33 | 50.50 / 50.00 / 52.50 |
| 5 | 68.67 / 68.67 / 69.33 | 46.50 / 42.00 / 53.00 |
| 10 | 66.67 / 65.33 / 68.33 | 44.50 / 38.50 / 49.00 |
| 15 | 66.33 / 64.00 / 69.00 | 43.00 / 38.00 / 45.50 |

Dilution dominates: −7.6 pp (SQuAD) and −18.8 pp (HotpotQA) from *n*=0 to *n*=15 — the multi-hop reader loses ≈2.5× more under the same noise. Position is a second, smaller effect: `middle` is lowest or joint-lowest in **7 of the 8** non-zero cells and `end` beats `middle` in **all 8** (exception: SQuAD *n*=2, where `start` is 1.0 pp lower). **No cell truncated** (`truncated contexts = 0` in all 26, longest context 8,810 chars), so the position effect is not a truncation artefact.

## 8. `[REPORT 7]` — iterative retrieval for multi-hop questions

**Does iteration help?** Yes, at matched chunk budgets: `iterative_r2_k3` (4.32 visible chunks) beats `dense_k4` (4.00) by **+7.0 pp all-gold** and **+5.0 pp accuracy**; `iterative_r3_k3` (4.90) beats `dense_k5` (5.00) by **+6.5 pp** and **+4.0 pp** — iteration spends its budget on the second hop instead of repeating the first.

**Bridge vs comparison.** Gains concentrate in **bridge** questions: all-gold +9.41 pp (two rounds) and +8.24 pp (three), bridge accuracy +5.88 and +4.12 pp. On the 30 **comparison** questions all-gold *fell* by 6.67 and 3.33 pp with accuracy flat or +3.33 pp — they name both entities, so single-shot dense already retrieves both and the loop's rewording can displace a correct passage.

**Cost.** Latency 419 → **3,924 ms** (9.4×) and 363 → **6,696 ms** (18.4×); tokens/question 571 → **1,304** and 707 → **1,992**; full-dev GPU-h 0.520 → 1.302 and 0.682 → 2.055. A third round costs +71 % latency and +53 % tokens while *losing* 0.15 pp F1 and 2.0 pp accuracy — **two rounds is the operating point**.

**Success trace** (`iterative_r3_k3`, qid `5ac3e0f7554299194317388b`, bridge): *"Which actor does American Beauty and American Beauty have in common?"*, gold *Kevin Spacey*. Round 1 retrieved *American Beauty (1999 film)*, *American Beauty (1927 film)*, *List of accolades…* — 1 of 2 evidence groups, notes already mentioning Kevin Spacey. Round 2 asked for the film's other actors and retrieved the soundtrack, completing **both** groups → *Kevin Spacey*.

**Failure trace** (`iterative_r3_k3`, qid `5ae382ee5542992e3233c430`, bridge): *"The Prussian General Carl von Clausewitz is associated with what type of realism?"*, gold answer *"Modern thinkers associated with classical realism are Carl von Clausewitz"*, prediction *"Political-military realism"*. The two gold passages are the articles *Carl von Clausewitz* and *Classical realism (international relations)*; round 1 retrieved *Carl von Clausewitz*, *Absolute war*, *On War*, so the article *Classical realism (international relations)* was never fetched (1/2 groups throughout). The notes committed to political-military realism and rounds 2–3 re-retrieved the same titles under narrower questions: the loop amplified its own first-hop commitment.

<!-- sources: role_b_task6_summary.csv, by_qtype.csv, multihop_traces.json -->

| System | Chunks | all-gold % | Acc % | F1 % | p50 ms | tokens/q | GPU-h (full dev) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense_k4 (control) | 4.00 | 71.0 | 42.0 | 52.68 | 419 | 571 | 0.520 |
| **iterative_r2_k3** | 4.32 | **78.0** | **47.0** | **55.24** | 3,924 | 1,304 | 1.302 |
| dense_k5 (control) | 5.00 | 76.5 | 41.0 | 50.85 | 363 | 707 | 0.682 |
| **iterative_r3_k3** | 4.90 | **83.0** | 45.0 | 55.09 | 6,696 | 1,992 | 2.055 |

| System | bridge acc % | bridge all-gold % | comparison acc % | comparison all-gold % |
| :--- | ---: | ---: | ---: | ---: |
| dense_k4 | 38.82 | 66.47 | 60.00 | 96.67 |
| **iterative_r2_k3** | **44.71** | 75.88 | 60.00 | 90.00 |
| dense_k5 | 38.24 | 72.94 | 56.67 | 96.67 |
| **iterative_r3_k3** | 42.35 | **81.18** | **60.00** | 93.33 |

## 9. Conclusion

Dense `e5-small` retrieval over sentence chunks (SQuAD) and paragraph chunks (HotpotQA) is the strongest, cheapest base system; re-ranking adds ≈1.4 pp F1 on SQuAD and hybrid RRF ≈1.5 pp accuracy on HotpotQA at ≈40 % higher latency, so plain dense *k*=5 / *k*=10 is the default. The remaining headroom is mostly a *reader* problem (26.0 / 39.0 pp of error) rather than retrieval (4.7 / 18.5 pp), and context dilution alone costs the reader 7.6 / 18.8 pp. Iterative retrieval is the only technique that clearly helps multi-hop questions (+5.0 pp accuracy, +7.0 pp all-gold), worth its 9.4× latency only when multi-hop accuracy dominates.
