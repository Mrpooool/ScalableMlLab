# Lab 2 Role B results

Full fixed evaluation sample.

## Report 3 and Task 4

- **squad** selected dense k=5 (F1 0.720, accuracy 0.683, 2428 context characters per question, median latency 334 ms).
  - k=1: F1 -0.069, context characters -1949, median latency -82 ms versus selected k.
  - k=3: F1 -0.003, context characters -981, median latency -44 ms versus selected k.
  - k=10: F1 -0.006, context characters +2457, median latency +252 ms versus selected k.
  - Highest-F1 enhancement: rerank_n25_k5, F1 +0.014 versus selected dense.
- **hotpot** selected dense k=10 (F1 0.514, accuracy 0.410, 4993 context characters per question, median latency 666 ms).
  - k=1: F1 -0.179, context characters -4583, median latency -412 ms versus selected k.
  - k=3: F1 -0.008, context characters -3686, median latency -357 ms versus selected k.
  - k=5: F1 -0.006, context characters -2673, median latency -303 ms versus selected k.
  - Highest-F1 enhancement: hybrid_k10, F1 +0.000 versus selected dense.

## Report 7

- **hotpot/iterative_r2_k3 vs hotpot/dense_k4**: all-gold +0.070, accuracy +0.050, mean chunks 4.32 vs 4.00, median latency 3924 vs 419 ms, tokens/question 1304 vs 571.
  - bridge (n=170): all-gold +0.094, accuracy +0.059.
  - comparison (n=30): all-gold -0.067, accuracy +0.000.
- **hotpot/iterative_r3_k3 vs hotpot/dense_k5**: all-gold +0.065, accuracy +0.040, mean chunks 4.90 vs 5.00, median latency 6696 vs 363 ms, tokens/question 1992 vs 707.
  - bridge (n=170): all-gold +0.082, accuracy +0.041.
  - comparison (n=30): all-gold -0.033, accuracy +0.033.
- **Success** (5ac3e0f7554299194317388b): Which actor does American Beauty and American Beauty have in common? Prediction: Kevin Spacey. Gold: Kevin Spacey.
  - Round 1 query: What is the first actor that American Beauty and American Beauty (2005 film) have in common?. Retrieved: American Beauty (1999 film), American Beauty (1927 film), List of accolades received by American Beauty. Gold groups visible through this round: 1/2.
  - Round 2 query: Who are the other actors in the 1999 film "American Beauty"?. Retrieved: American Beauty (1999 film), List of accolades received by American Beauty, American Beauty (soundtrack). Gold groups visible through this round: 2/2.
  - Round 3 query: Who else appears in both "American Beauty" (1999 film) and "American Beauty" (1999 film)?. Retrieved: American Beauty (1999 film), American Beauty (soundtrack), List of accolades received by American Beauty. Gold groups visible through this round: 2/2.
- **Failure** (5ae382ee5542992e3233c430): The Prussian General Carl von Clausewitz is associated with what type of realism? Prediction: Political-military realism. Gold: Modern thinkers associated with classical realism are Carl von Clausewitz.
  - Round 1 query: What type of realism is associated with Prussian General Carl von Clausewitz?. Retrieved: Carl von Clausewitz, Absolute war, On War. Gold groups visible through this round: 1/2.
  - Round 2 query: What type of realism is associated with Carl von Clausewitz's political-military analysis in "On War"?. Retrieved: On War, Carl von Clausewitz, Absolute war. Gold groups visible through this round: 1/2.
  - Round 3 query: What specific type of realism is associated with Clausewitz's work "On War"?. Retrieved: On War, Absolute war, Carl von Clausewitz. Gold groups visible through this round: 1/2.
