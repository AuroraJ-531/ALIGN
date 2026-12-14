# Prompt 3 protocol

All new files reside in this directory. The frozen Prompt 2 TEST manifest
uses SHA-256 0175fce7f226b15850cdd537382ca602104dbe7fb20da56a45b03457fb955137.

## TRAIN motivation study

The TRAIN input projection and label-free history loader from Prompt 2
reconstruct the T1 candidate graph using K_R=5 and K_T=1. First-ranked edges
use the immutable teacher cache or archived fallback, and remaining edges
use the original Uncertain vector. Percentages are pooled over the stated
unit. Atom and statement denominators include isolated nodes. Entropy uses
natural logarithms and only the three semantic probabilities. A positive
edge prior in a CONFORM program is a program-level noise proxy. The labels
do not adjudicate individual edges. The median and maximum-Macro-F1 cutoffs
are fit once on pooled TRAIN and applied to all source subsets. They are
in-sample diagnostics. Histogram standard deviations are sample estimates.

## External adaptations

- HANTracer and HGNNLink use
  `experiments/phase6t_full_framework_final_v1/full_model.py` and the
  registered adaptation described in `baseline_adaptation_details.md`.
  HANTracer retains relation-specific attention and mean atom/code pooling
  with the archived MLP. HGNNLink retains type-specific mean propagation,
  the archived four-way candidate risk head and normalized LogMeanExp MIL.
  The shared T1 input adds observed CFG and forward/reverse def-use edges
  alongside AST and the bidirectional BM25 candidates. Per-destination
  aggregation is vectorized. The adaptation heads retain their archived
  masking of Q0, which is available on the shared input graphs. No semantic
  channels or alignment losses are added to these structural comparators.
- The trained baselines use the same T1 CodeT5+ snapshot, LoRA rank, target
  modules, type projections and text limits. Training follows the T1
  family-batched BCE and ranking objective, learning rates, optimizer,
  schedule, clipping, three epochs and seeds. Three epochs per full TRAIN
  fit are accompanied by five family-grouped OOF fits per seed and arm.
  Comparators are scored from the final checkpoint. Platt calibration and
  the threshold use TRAIN OOF only. The compact CoCo-only exposure plan is
  replaced by complete cross-source family exposure.
- LiSSA uses the archived prompt, ranked statement deduplication,
  truncation, JSON schema and parser from
  `experiments/phase6t_full_framework_final_v1/run_llm_baselines.py`.
  The archived mount path is unavailable. The local Qwen3-4B snapshot at
  the local Qwen3-4B snapshot is recorded by file SHA-256
  in LISSA_PROVENANCE.json. Inference uses the same greedy protocol and
  context/completion caps, through the local vLLM BF16 runtime. User-approved
  program probability inference is separate from Q0, which is never regenerated.
  Invalid or abstaining outputs use the archived score 0.50. LiSSA is
  deterministic with no fitted parameters, so TRAIN is out-of-fit by design.
  Its TRAIN threshold uses those scores once, and its reported seed is 20261020.
- T1 references the existing locked blind TEST predictions and the archived
  Dev predictions at the original fixed threshold. AUROC uses raw
  probabilities and PR-AUC is average precision. The single joint scorer
  requires audited rosters and hashes in PROMPT3_LOCK_BEFORE_TEST.json before
  opening either evaluation-label source. The exclusive score marker
  prevents repeated TEST scoring.
