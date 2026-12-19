# Pseudo-AI exhaustive sweep (2026-12-18)

Question: is Pseudo-AI as good as it gets software-wise, checked against
every AI/adjacent technology that does not need LLM-scale training?

Answer: no — three full modules added. Everything below is wired into
cascade + API Tier::Pseudo, so every answer still passes the CfC+DEQ
brain finalize bottleneck with attribution. Dense matvecs dispatch
through gpu_pseudo wgpu kernels (explicit GPU / Auto-physical, dims
<=128) with exact f64 CPU reference otherwise; symbolic/text paths are
CPU by nature (same split as GGUF/Seed tiers' host logic).

## Already present (audit, not duplicated)
Symbolic math/units/dates, BM25/TF-IDF/FM-index/Random Indexing/HDC,
e-graphs/CEGIS/Datalog/ATN/AIML, SAT/SMT/CSP/Bayes/congruence/interval/
abstract interpretation, ID3, k-means/PCA/LDA/PageRank/PPM/genetic
programming, anomaly/forecast/collaborative filtering/language ID,
MCTS/minimax/HTN/A*/expert systems/case-based, Titans/ESN-RLS/CfC/DEQ/
hypernetwork/JEPA/TTT/ROSA brain, long-form/opinion/creative/multi-hop,
fluency/persona/discourse/style/calibration, MCP/tool routing, CV/audio
fingerprint/music/chemistry/physics/data-cleaning/charts, code oracles/
transforms/templates 22 tasks x3 languages.

## Added: pseudo_sweep_ml (44 mechanisms)
Online logistic/perceptron/Passive-Aggressive/FTRL/Pegasos SVM, kNN,
Gaussian+multinomial naive Bayes, CART, random forest, GBDT, GMM EM,
DBSCAN, spectral clustering, label propagation, isolation forest,
kernel ridge, GP regression, split-conformal, isotonic PAVA, Platt,
Mahalanobis OOD, drift PSI/KL/JS, HMM forward/backward/Viterbi/
Baum-Welch, Kalman+RTS+CV-2D, particle filter, Beta/Dirichlet
posteriors, LinUCB, tabular Q-learning, simulated annealing, tabu,
PSO, differential evolution, sep-CMA-ES, LP simplex, sparse symbolic
regression, Bloom, Count-Min, HyperLogLog, MinHash+LSH, t-digest,
reservoir/weighted sampling, FFT/IFFT, DCT, Haar wavelet, autocorr/PACF.
Prefixes documented in module header (kalman:, conformal:, hmm:, ...).

## Added: pseudo_sweep_reason (33 mechanisms)
Dung argumentation, AGM belief revision, LTL finite-trace, EL
description logic, Horn, 2-SAT, MaxSAT WalkSAT, ILP branch-and-bound,
causal d-separation, linear SCM intervention/counterfactual, Nash 2x2,
Shapley, Borda/IRV/Condorcet voting, Gale-Shapley, Vickrey auction,
adjusted-winner fair division, Dinic max-flow, Hungarian, Hopcroft-Karp
+ König cover, SCC, Prim MST, Brandes centrality, community label
propagation, link prediction, DSATUR coloring + exact chromatic number,
max clique, vertex cover, set cover, Bellman-Ford, Floyd-Warshall,
cron next-fire, haversine/bearing/destination, RRULE subset.

## Added: pseudo_sweep_nlp
Porter stemmer, syllable/readability suite, POS tagger, NER, chunking
relations, NLI heuristic, stance/claim scoring, Plutchik emotion,
rhyme/meter, thesaurus, EN->ES/FR/DE dictionary translation, cloze QA,
cyclomatic complexity, clone hash/Jaccard, dead-code, Big-O estimator,
API diff + semver, license scan, secret scan (redacted), SQL explain,
regex explain, JSONPath subset, CSV profiler, image histogram/dominant
colour/aHash/dHash, pitch/VAD/tempo, palette harmony/WCAG, ReAct/
Tree-of-Thoughts/debate planners, PII redaction, fairness metrics,
Laplace differential-privacy noise.

## Honest remaining limits
Heuristic NLP (POS/NER/NLI/translation) is lexicon/rule bounded, not
learned; exact searches decline or label not-proven-optimal over budget;
DL is EL fragment; SCM linear; fair division 2-agent. No LLM parity
claim: novel factual invention still escalates to Seed/GGUF tiers.
Resident: ml ~8.9 KiB + reason ~8.9 KiB + nlp ~54 KiB tables.
