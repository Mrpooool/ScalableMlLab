# Role A Notes — Tasks 1–3 Retrieval Experiments & Handover

- **Hardware**: Google Colab `Tesla T4`
- **Frozen Configs** ([lab2/configs/chosen_retrieval.json](../configs/chosen_retrieval.json)):
  - **SQuAD v1.1 (300 Q / 48 articles)**: `chunker = "sent3_ov1"`, `embedder = "e5-small"` (`recall@5 = 0.910`, `MRR = 0.818`, `ctx_chars@5 = 2,428`)
  - **HotpotQA distractor (200 Q / ~5k paragraphs)**: `chunker = "char1000_ov0"`, `embedder = "e5-small"` (`recall@5 = 0.883`, `all@5 = 0.765`, `all@10 = 0.865`, `MRR = 0.958`, `ctx_chars@5 = 2,321`)
- **Result Artifacts**:
  - [retrieval_grid.csv](../results/retrieval_grid.csv) (36 configs: 2 datasets × 6 chunkers × 3 embedders)
  - [prefix_ablation.csv](../results/prefix_ablation.csv) (16 configs: `e5-small` & `bge-small`, `use_prefix ∈ {True, False}`)
  - [k_neighbor_grid.csv](../results/k_neighbor_grid.csv) (36 configs: 2 datasets × `k ∈ {1,2,3,5,10,20}` × `window ∈ {0,1,2}`)
  - [t3_context_budget_tradeoff.png](../results/figures/t3_context_budget_tradeoff.png)
  - [t3_k_neighbor_tradeoff.png](../results/figures/t3_k_neighbor_tradeoff.png)

---

## 1. Key Numbers Summary (for Report Tables)

### 1.1 Best Configs per Embedder (from `retrieval_grid.csv`)

| Dataset | Embedder | Best Chunker (`all@5`) | `n_chunks` | `build_s` (T4) | `recall@5` | `all@5` | `all@10` | `MRR` | `ctx_chars@5` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SQuAD | `minilm` | `paragraph` | 2,067 | 7.5s | 0.843 | 0.843 | 0.910 | 0.724 | 3,769 |
| SQuAD | `bge-small` | `sent3_ov1` | 5,098 | 21.5s | 0.877 | 0.877 | 0.903 | 0.764 | 2,406 |
| **SQuAD** | **`e5-small`** | **`sent3_ov1`** | **5,098** | **22.5s** | **0.910** | **0.910** | **0.940** | **0.818** | **2,428** |
| HotpotQA | `minilm` | `paragraph` | 4,955 | 17.1s | 0.745 | 0.515 | 0.665 | 0.901 | 2,395 |
| HotpotQA | `bge-small` | `paragraph` | 4,955 | 24.7s | 0.878 | 0.760 | 0.855 | 0.949 | 2,456 |
| **HotpotQA** | **`e5-small`** | **`char1000_ov0`** | **5,370** | **26.5s** | **0.883** | **0.765** | **0.865** | **0.958** | **2,321** |

*(Note: On HotpotQA with `e5-small`, `paragraph`, `char1000_ov0`, and `char1000_ov200` all tie at `all@5 = 0.765` and `MRR = 0.958` because ~92% of HotpotQA documents are single short paragraphs under 1,000 chars; `char1000_ov0` wins the tie-break on slightly smaller `ctx_chars@5` (2,321 vs 2,420) and higher `all@10` (0.865 vs 0.860).)*

### 1.2 Overlap Effect on Fixed-Window Chunking (`char1000_ov0` vs `char1000_ov200`)

| Dataset | Embedder | `char1000_ov0` (`all@5` / `MRR`) | `char1000_ov200` (`all@5` / `MRR`) | Delta |
| :--- | :--- | :---: | :---: | :---: |
| SQuAD | `minilm` | 0.783 / 0.644 | 0.803 / 0.655 | +2.0 pp / +1.1 pp |
| SQuAD | `bge-small` | 0.793 / 0.644 | 0.807 / 0.664 | +1.3 pp / +2.0 pp |
| SQuAD | `e5-small` | 0.870 / 0.745 | 0.893 / 0.764 | +2.3 pp / +1.9 pp |
| HotpotQA | `e5-small` | 0.765 / 0.958 | 0.765 / 0.958 | 0.0 pp / 0.0 pp |

### 1.3 Prefix Ablation (`prefix_ablation.csv`)

| Dataset | Embedder | Chunker | With Prefix (`all@5` / `MRR`) | Without Prefix (`all@5` / `MRR`) | Delta (No Prefix − Prefix) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| HotpotQA | `e5-small` | `paragraph` | **0.765 / 0.958** | 0.740 / 0.948 | **-2.5 pp / -1.0 pp** |
| HotpotQA | `e5-small` | `char1000_ov200` | **0.765 / 0.958** | 0.740 / 0.948 | **-2.5 pp / -1.0 pp** |
| HotpotQA | `bge-small` | `paragraph` | 0.760 / **0.949** | 0.760 / 0.937 | 0.0 pp / **-1.2 pp** |
| HotpotQA | `bge-small` | `char1000_ov200` | 0.755 / **0.944** | 0.765 / 0.936 | +1.0 pp / **-0.8 pp** |
| SQuAD | `e5-small` | `paragraph` | 0.900 / 0.791 | 0.920 / 0.814 | +2.0 pp / +2.3 pp |
| SQuAD | `e5-small` | `char1000_ov200` | 0.893 / 0.764 | 0.900 / 0.791 | +0.7 pp / +2.7 pp |
| SQuAD | `bge-small` | `paragraph` | 0.867 / 0.775 | 0.877 / 0.775 | +1.0 pp / 0.0 pp |
| SQuAD | `bge-small` | `char1000_ov200` | 0.807 / 0.664 | 0.833 / 0.694 | +2.6 pp / +3.0 pp |

*(Note: Minor 0.33 pp differences between `retrieval_grid.csv` and `prefix_ablation.csv` on the same config, e.g., `0.9033` vs `0.9000` on SQuAD `e5-small + paragraph`, reflect Chroma's approximate HNSW graph construction variance across rebuilds.)*

---

## 2. Draft Report Answers (English, Ready for Report & Notebook)

### Task 1 — Chunk Boundary Risks & Role of Overlap
Splitting long documents into chunks can sever an entity mention from its attribute, break coreference chains (e.g., splitting a pronoun *"He"* from the subject named in the previous sentence), or cut an answer span/evidence sentence across two neighbouring windows so neither chunk alone has sufficient semantic signal to match the query. Fixed-size character windows without overlap are especially vulnerable because boundaries ignore sentence and paragraph structure. Adding overlap (e.g., `overlap=200` chars or `1` shared sentence) repeats the boundary context in both adjacent chunks, ensuring boundary-straddling facts remain intact in at least one chunk. Empirically on SQuAD (long multi-paragraph Wikipedia articles), `char1000_ov200` consistently outperforms `char1000_ov0` across all three embedding models by **+1.3 to +2.3 pp in `recall@5`** and **+1.1 to +2.0 pp in `MRR`** (e.g., `e5-small`: `0.870 → 0.893` `recall@5`, `0.745 → 0.764` `MRR`) at virtually identical retrieved text volume (~4,940 chars). On HotpotQA, where ~92% of documents are single paragraphs shorter than 1,000 characters, `char1000_ov0` and `char1000_ov200` produce nearly identical chunk sets (5,370 vs 5,386 chunks) and identical retrieval scores (`all@5 = 0.765`).

### `[REPORT 1]` — Best Chunking Strategy, Embedding Model, Context Budget, Prefixes & HotpotQA `all@k`
- **Best configurations**: `e5-small` is the strongest embedding model on both datasets. On **SQuAD**, `e5-small + sent3_ov1` achieves the highest `recall@5` (**0.910**) and `MRR` (**0.818**). On **HotpotQA**, `e5-small + char1000_ov0` (tied with `paragraph` and `char1000_ov200`) achieves the highest `all@5` (**0.765**) and `MRR` (**0.958**), with slightly smaller context (`2,321` vs `2,420` chars) and higher `all@10` (**0.865** vs `0.860`).
- **(a) Fixed `k` vs equal context budget**: Larger chunks do *not* automatically win on long documents once embedding dilution sets in. On SQuAD at fixed `k=5`, `char1000_ov0` retrieves `4,939` chars yet gets lower `recall@5` (`0.870`) than `sent3_ov1` (`0.910` at `2,428` chars) and even `sent1` (`0.903` at just `857` chars), because 1,000-char windows span multiple paragraphs/topics and blur the chunk embedding. On HotpotQA, where each document is already a single cohesive paragraph (~500 chars), finer splitting (`sent1`: `0.645` `all@5`, `char300_ov50`: `0.730`) fragments facts across chunks and hurts `all@5`, so paragraph-scale chunking (`char1000_ov0` / `paragraph`) is Pareto-optimal.
- **(b) Does overlap help?** Yes on long-document SQuAD: `char1000_ov200` improves `recall@5` by `+1.3` to `+2.3 pp` and `MRR` by `+1.1` to `+2.0 pp` over `char1000_ov0` across all three models, and `sent3_ov1` delivers the best overall SQuAD trade-off. On HotpotQA, overlap has negligible impact at `size=1000` because most documents are single chunks.
- **(c) Embedding models, cost, and prefixes**: `e5-small` outperforms `bge-small` slightly on HotpotQA (`0.765` vs `0.760` `all@5`) and clearly on SQuAD (`0.910` vs `0.877` `recall@5`), while both crush `minilm` on HotpotQA (`0.765/0.760` vs `0.515` `all@5`, a ~25 pp gap). On a T4, `e5-small` and `bge-small` take ~1.5–1.9× longer to index than `minilm` (22–27s vs 8–18s), a negligible one-time cost for a massive accuracy gain. Models like E5 (`"query: "` / `"passage: "`) and BGE (`"Represent this sentence..."`) are trained with asymmetric prefixes so short questions and longer passages map into compatible retrieval subspaces. In our prefix ablation (`prefix_ablation.csv`), omitting prefixes degrades retrieval on the harder 5,000-paragraph **HotpotQA** corpus (`e5-small`: `-2.5 pp` `all@5` and `-1.0 pp` `MRR`; `bge-small`: `-0.8` to `-1.2 pp` `MRR`). Interestingly, on the small 48-article **SQuAD** corpus, omitting prefixes slightly *increased* `recall@5` (`+0.7` to `+2.6 pp`), likely because SQuAD's extractive questions share high surface/lexical overlap with their target paragraphs, which symmetric text-similarity matching rewards in a small corpus—demonstrating that prefix sensitivity depends on corpus size and query–passage asymmetry.
- **(d) Why `all@k` is much lower than `recall@k` on HotpotQA**: Every HotpotQA question requires two supporting paragraphs. `recall@k` awards `0.5` credit when one paragraph is retrieved, whereas `all@k` requires *both* (`all@1 = 0.0` by definition). At `k=3` and `k=5` (`e5-small + char1000_ov0`), `MRR` is already `0.958`—meaning the first paragraph is almost always ranked #1—yet `all@3 = 0.630` vs `recall@3 = 0.815` (`-18.5 pp`) and `all@5 = 0.765` vs `recall@5 = 0.883` (`-11.8 pp`), because the second *bridge* paragraph often shares few words with the original question and cannot be easily found in a single retrieval step.

### `[REPORT 2]` — Choice of `k` With and Without Neighbour Expansion
- **SQuAD (`sent3_ov1 + e5-small`)**: At equal retrieved text volume, increasing `k` with `window=0` strictly dominates neighbour expansion (`window=1` or `2`). For example, `k=5, window=0` achieves **91.3% `all_gold` in `2,428` chars**, outperforming `k=3, window=1` (`89.7%` in `2,605` chars); likewise `k=10, window=0` (`94.3%` in `4,895` chars) beats `k=5, window=1` (`92.3%` in `4,172` chars) and `k=5, window=2` (`92.3%` in `5,980` chars). Because `sent3_ov1` chunks already cover 3 sentences with overlap, fetching additional distinct top-ranked chunks adds more recall per character than widening already-retrieved chunks. **Choice**: `k=5` without expansion (`91.3%`, `2,428` chars; sweet spot before diminishing returns), or `k=3` with `window=1` (`89.7%`, `2,605` chars) if we want comparable context length with broader local context.
- **HotpotQA (`char1000_ov0 + e5-small`)**: Neighbour expansion (`window=1, 2`) yields **zero gain (`+0.000` `all_gold` across all `k`)** while adding only 2–3% extra characters, because ~92% of HotpotQA documents are single paragraphs (<1,000 chars) that consist of a single chunk (`chunk_idx=0`) with no intra-document neighbours. Therefore, **`window=0`** is preferred. For `k`, `all_gold` rises sharply from `k=3` (`63.0%`, `1,307` chars) to `k=5` (`76.5%`, `2,322` chars) and `k=10` (`86.5%`, `4,988` chars), before flattening toward `k=20` (`91.0%`, `10,451` chars). Based on retrieval alone, **`k=5` (compact) or `k=10` (high-recall, +10 pp all-gold while staying well below the 16k-char context limit)** are the top candidates to test with the 3B reader LLM in Task 4.

---

## 3. Handover Checklist for Roles B & C
- Frozen `CHOSEN` in [lab2/configs/chosen_retrieval.json](../configs/chosen_retrieval.json) and pinned in Cell 21 (`MANUAL_CHOSEN`) of [ID2223_Lab_Session_3.ipynb](../notebooks/ID2223_Lab_Session_3.ipynb).
- **Pending from Phase 1**: confirm Section 5 (`vLLM` Cell 29) runs cleanly on Colab T4 after Cell 26 frees unchosen embedders.
