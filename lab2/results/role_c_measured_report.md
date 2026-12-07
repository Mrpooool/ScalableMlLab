# Lab 2 Role C results

## Task 5.1 systems

- **squad/closed_book**: EM 0.067, F1 0.154, Acc 0.107, ret all-gold nan, ctx 0 chars, p50 216 ms, 66 tokens/q.
- **hotpot/closed_book**: EM 0.125, F1 0.197, Acc 0.155, ret all-gold nan, ctx 0 chars, p50 205 ms, 74 tokens/q.
- **squad/dense_k1**: EM 0.523, F1 0.651, Acc 0.607, ret all-gold 0.750, ctx 479 chars, p50 252 ms, 197 tokens/q.
- **squad/dense_k3**: EM 0.610, F1 0.717, Acc 0.677, ret all-gold 0.890, ctx 1447 chars, p50 290 ms, 419 tokens/q.
- **squad/dense_k5**: EM 0.617, F1 0.720, Acc 0.683, ret all-gold 0.913, ctx 2428 chars, p50 334 ms, 645 tokens/q.
- **squad/dense_k10**: EM 0.607, F1 0.714, Acc 0.660, ret all-gold 0.947, ctx 4885 chars, p50 586 ms, 1210 tokens/q.
- **hotpot/dense_k1**: EM 0.240, F1 0.335, Acc 0.255, ret all-gold 0.000, ctx 410 chars, p50 253 ms, 204 tokens/q.
- **hotpot/dense_k3**: EM 0.375, F1 0.507, Acc 0.405, ret all-gold 0.630, ctx 1307 chars, p50 308 ms, 441 tokens/q.
- **hotpot/dense_k5**: EM 0.385, F1 0.508, Acc 0.410, ret all-gold 0.765, ctx 2321 chars, p50 363 ms, 707 tokens/q.
- **hotpot/dense_k10**: EM 0.380, F1 0.514, Acc 0.410, ret all-gold 0.865, ctx 4993 chars, p50 666 ms, 1404 tokens/q.
- **squad/rerank_n25_k5**: EM 0.627, F1 0.734, Acc 0.693, ret all-gold 0.960, ctx 2379 chars, p50 466 ms, 637 tokens/q.
- **hotpot/rerank_n25_k10**: EM 0.335, F1 0.478, Acc 0.380, ret all-gold 0.870, ctx 4981 chars, p50 965 ms, 1404 tokens/q.
- **squad/rewrite_k5**: EM 0.590, F1 0.703, Acc 0.653, ret all-gold 0.867, ctx 2329 chars, p50 731 ms, 714 tokens/q.
- **hotpot/rewrite_k10**: EM 0.360, F1 0.498, Acc 0.390, ret all-gold 0.825, ctx 5171 chars, p50 1532 ms, 1539 tokens/q.
- **squad/bm25_k5**: EM 0.583, F1 0.696, Acc 0.653, ret all-gold 0.863, ctx 2370 chars, p50 416 ms, 627 tokens/q.
- **squad/hybrid_k5**: EM 0.610, F1 0.723, Acc 0.683, ret all-gold 0.930, ctx 2400 chars, p50 364 ms, 636 tokens/q.
- **hotpot/bm25_k10**: EM 0.300, F1 0.444, Acc 0.345, ret all-gold 0.725, ctx 5139 chars, p50 979 ms, 1427 tokens/q.
- **hotpot/hybrid_k10**: EM 0.390, F1 0.515, Acc 0.425, ret all-gold 0.840, ctx 5064 chars, p50 936 ms, 1414 tokens/q.
- **squad/oracle**: EM 0.657, F1 0.795, Acc 0.740, ret all-gold 1.000, ctx 741 chars, p50 257 ms, 254 tokens/q.
- **hotpot/oracle**: EM 0.560, F1 0.708, Acc 0.610, ret all-gold 1.000, ctx 831 chars, p50 285 ms, 315 tokens/q.

## Task 5.2 errors

Best systems: {'squad': 'squad/rerank_n25_k5', 'hotpot': 'hotpot/hybrid_k10'}. Category counts: {'evaluation_artefact': 48, 'retrieval_error': 30, 'long_context_error': 45, 'reasoning_error': 84}.
- squad: estimated retrieval share 0.087, reader share 0.913.
- hotpot: estimated retrieval share 0.217, reader share 0.783.

## Task 5.3 long-context ablation

- squad n=0 start: Acc 0.740, F1 0.795, ctx 741 chars, truncated 0.
- squad n=2 start: Acc 0.687, F1 0.740, ctx 1690 chars, truncated 0.
- squad n=2 middle: Acc 0.697, F1 0.743, ctx 1690 chars, truncated 0.
- squad n=2 end: Acc 0.723, F1 0.761, ctx 1690 chars, truncated 0.
- squad n=5 start: Acc 0.687, F1 0.738, ctx 3151 chars, truncated 0.
- squad n=5 middle: Acc 0.687, F1 0.725, ctx 3151 chars, truncated 0.
- squad n=5 end: Acc 0.693, F1 0.743, ctx 3151 chars, truncated 0.
- squad n=10 start: Acc 0.667, F1 0.720, ctx 5632 chars, truncated 0.
- squad n=10 middle: Acc 0.653, F1 0.699, ctx 5632 chars, truncated 0.
- squad n=10 end: Acc 0.683, F1 0.724, ctx 5632 chars, truncated 0.
- squad n=15 start: Acc 0.663, F1 0.711, ctx 8070 chars, truncated 0.
- squad n=15 middle: Acc 0.640, F1 0.669, ctx 8070 chars, truncated 0.
- squad n=15 end: Acc 0.690, F1 0.730, ctx 8070 chars, truncated 0.
- hotpot n=0 start: Acc 0.610, F1 0.708, ctx 831 chars, truncated 0.
- hotpot n=2 start: Acc 0.505, F1 0.617, ctx 1775 chars, truncated 0.
- hotpot n=2 middle: Acc 0.500, F1 0.592, ctx 1775 chars, truncated 0.
- hotpot n=2 end: Acc 0.525, F1 0.613, ctx 1775 chars, truncated 0.
- hotpot n=5 start: Acc 0.465, F1 0.569, ctx 3348 chars, truncated 0.
- hotpot n=5 middle: Acc 0.420, F1 0.512, ctx 3348 chars, truncated 0.
- hotpot n=5 end: Acc 0.530, F1 0.613, ctx 3348 chars, truncated 0.
- hotpot n=10 start: Acc 0.445, F1 0.532, ctx 6098 chars, truncated 0.
- hotpot n=10 middle: Acc 0.385, F1 0.494, ctx 6098 chars, truncated 0.
- hotpot n=10 end: Acc 0.490, F1 0.575, ctx 6098 chars, truncated 0.
- hotpot n=15 start: Acc 0.430, F1 0.523, ctx 8810 chars, truncated 0.
- hotpot n=15 middle: Acc 0.380, F1 0.495, ctx 8810 chars, truncated 0.
- hotpot n=15 end: Acc 0.455, F1 0.557, ctx 8810 chars, truncated 0.
