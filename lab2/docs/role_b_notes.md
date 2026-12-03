# Role B Notes — Tasks 4 & 6 QA Experiments and Handover
- **Hardware and reader** — Google Colab Tesla T4, vLLM, Qwen2.5-3B-Instruct, seed 42.
- **Fixed evaluation sample** — 300 SQuAD v1.1 questions and 200 HotpotQA distractor questions (170 bridge, 30 comparison).
- **Frozen indexes** — SQuAD sent3_ov1 + e5-small. HotpotQA char1000_ov0 + e5-small.
- **Notebook** — [Task 4 and Task 6 code and measured outputs](../notebooks/ID2223_Lab_Session_3.ipynb). The B run rebuilt the frozen indexes.
- **Result files** — [Task 4 system summary](../results/role_b_task4_summary.csv), [Task 6 system summary](../results/role_b_task6_summary.csv), [question-type breakdown](../results/by_qtype.csv), [trace examples](../results/multihop_traces.json), [query rewrites](../results/query_rewrites.csv), and [run metadata](../results/role_b_run.json).

## 1. Key Numbers Summary

### 1.1 Task 4 system comparison

F1, lenient accuracy and all-gold evidence rates are percentages. Latency is the median for single-question calls. The complete system tables also include exact match, p95 latency, token usage and GPU-hour estimates.

| Dataset | System | F1 | Accuracy | All-gold | p50 |
| --- | --- | --- | --- | --- | --- |
| SQuAD | Closed-book | 15.44 | 10.67 | — | 230 ms |
| SQuAD | Dense k=5 | 71.89 | 68.00 | 91.33 | 333 ms |
| SQuAD | Rerank 25→5 | 73.50 | 69.67 | 95.67 | 464 ms |
| SQuAD | Query rewrite k=5 | 69.81 | 65.00 | 86.33 | 796 ms |
| SQuAD | BM25 k=5 | 69.63 | 65.33 | 86.33 | 433 ms |
| SQuAD | Hybrid k=5 | 71.82 | 68.33 | 92.67 | 370 ms |
| HotpotQA | Closed-book | 19.72 | 15.50 | — | 210 ms |
| HotpotQA | Dense k=10 | 51.94 | 41.50 | 86.50 | 677 ms |
| HotpotQA | Rerank 25→10 | 47.83 | 38.00 | 87.00 | 999 ms |
| HotpotQA | Query rewrite k=10 | 49.54 | 39.00 | 82.00 | 1,584 ms |
| HotpotQA | BM25 k=10 | 44.41 | 34.50 | 72.50 | 1,005 ms |
| HotpotQA | Hybrid k=10 | 51.23 | 42.00 | 84.00 | 954 ms |

### 1.2 Task 6 results at comparable chunk budgets

| System | Chunks | All-gold | Accuracy | F1 | p50 | Tokens/q |
| --- | --- | --- | --- | --- | --- | --- |
| Dense k=4 | 4.00 | 71.0% | 42.0% | 52.68% | 439 ms | 571 |
| 2 rounds × k=3 | 4.32 | 78.5% | 47.0% | 55.24% | 4,160 ms | 1,303 |
| Dense k=5 | 5.00 | 76.5% | 41.0% | 50.85% | 374 ms | 706 |
| 3 rounds × k=3 | 4.88 | 83.0% | 46.0% | 56.22% | 7,266 ms | 1,990 |

## 2. Draft Report Answers

### [REPORT 3] Dense retrieval depth and context

Choose k=5 for SQuAD and k=10 for HotpotQA by token F1 across k=1, 3, 5 and 10. For SQuAD, moving from k=5 to k=10 raised all-gold coverage from 91.33% to 94.33% while F1 fell from 71.89% to 71.19%. Mean context grew from 2,428 to 4,885 characters and median latency rose from 333 to 617 ms. SQuAD k=3 is a practical budget option with 71.74% F1 at 292 ms.

For HotpotQA, k=10 improved F1 by 1.09 percentage points over k=5 and raised all-gold coverage from 76.50% to 86.50%, while median latency rose from 374 to 677 ms. The F1 values describe the fixed sample used to select k.

### [REPORT 4] What enhanced retrieval changed

Cross-encoder reranking helped SQuAD most. It added 1.61 points of F1 and 4.34 points of all-gold coverage relative to dense k=5, with a 131 ms median latency increase. The reranker can promote candidate passages that directly support an extractive answer.

On HotpotQA, hybrid was the highest-F1 enhancement and reached the highest lenient accuracy in Task 4. Its accuracy gain was 0.50 points relative to dense k=10, with F1 0.71 points lower and median latency 278 ms higher. Reranking slightly increased all-gold coverage to 87.00% while F1 fell to 47.83%. Retrieving both labeled passages alone does not establish that the reader used them correctly.

SQuAD reranking used 0.0265 GPU-hours on the evaluation sample versus 0.0235 for dense, or 0.933 versus 0.827 GPU-hours extrapolated to the full dev set. The F1 gain may justify that extra work when answer quality matters. For HotpotQA, dense k=10 is a reasonable default when F1 and latency matter most. Its 25.93% lenient accuracy when all-gold retrieval missed shows that some questions can be answered from partial evidence or model knowledge. The metric alone cannot separate those explanations.

### [REPORT 7] Does iterative retrieval help?

Both iterative variants improved overall lenient accuracy by 5.0 points over their matched dense controls. The two-round variant improved all-gold coverage by 7.5 points and the three-round variant by 6.5 points. The two-round run used 4.32 visible chunks on average against 4.00 for its control. The three-round run used 4.88 against 5.00.

Bridge questions accounted for the clearest retrieval gains. All-gold coverage improved by 10.00 points in two rounds and 8.24 points in three. The corresponding bridge answer gains were 5.88 and 5.29 points. On the 30 comparison questions, all-gold coverage fell by 6.67 and 3.33 points. Comparison accuracy stayed flat in two rounds and rose by 3.33 points in three. Relative to their own controls, median latency rose to 4.16 s from 0.44 s and to 7.27 s from 0.37 s. Tokens per question rose from 571 to 1,303 and from 706 to 1,990.

Success — For the American Beauty question, round 1 found the 1999 film and covered one evidence group. The second query focused on the cast and retrieved American Beauty (soundtrack), completing both evidence groups. The final answer was Kevin Spacey.

Failure — For the Clausewitz question, the first round found his biography. Later queries followed the notes toward On War and political-military analysis and missed Classical realism (international relations). Evidence remained at one of two groups through all three rounds. The model answered “Political-military realism” while the reference identified classical realism.

## 3. Handover Checklist for Role C
- Use role_b_task4_summary.csv and role_b_task6_summary.csv for the system tables and latency/cost comparisons.
- Use by_qtype.csv for bridge/comparison results and multihop_traces.json for the full selected queries, titles, notes and evidence flags.
- The evaluation harness scores complete passages visible to the reader after the context limit is applied. The model, questions and final-answer scoring are shared across systems.
