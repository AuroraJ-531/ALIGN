# Prompt 2 frozen evaluation

Hypothesis. A frozen code-specific decoder improves requirement-conditioned
classification. Compare the Qwen backbone upgrade against the archival T1
configuration and compare the new graph head with an LR control using the
same frozen vector cache. The old and new ALIGN configurations also differ
in retrieval budget and training objective, so their difference measures
the whole configuration change. The primary metric is full-roster Macro-F1.

- TRAIN only fits feature-dependent transformations, LR, graph weights and
  calibration. The graph uses fixed three epochs, three specified seeds and
  five family-grouped TRAIN OOF splits. It uses AdamW with a fixed cosine
  schedule, four equally weighted families per step, program BCE and 0.05
  relation consistency. It uses a fixed Q0 and no manually verified training
  relations or adaptive teacher targets. The two-layer HGT and hierarchical
  EdgeMIL retain the archived relation mixture, verifier validity mask and
  log-mean-exp pooling. The typed node projections and direct program residual
  are trained. Calibration fits a scalar Platt map and selects a Macro-F1
  cutoff on TRAIN out-of-fold logits, separately for each seed.
  Training reads each cached vector file once per worker and uses PyTorch
  high-precision float32 matmul mode on the shared GPU.
- BF16 Qwen node encoding uses masked mean last-layer states, atom prefixes
  of 128 and statement prefixes of 192 tokens. It pools up to four evenly
  spaced 256-token chunks per requirement and program code for the shared
  program-level representation. Cached vectors are float16. LR considers
  program vectors, optional atom and statement averages, optional scaling,
  and five C values on the same TRAIN OOF assignment. Its classifier is
  refitted on all 1162 TRAIN rows using the chosen configuration.
- The archived LR protocols and checkpoints are reproduced where binaries are
  unavailable. DEV replay agreements are recorded. Dev-323 labels are loaded
  once to measure the frozen runs and determine the strongest linear and judge
  comparators by Macro-F1. Common-262 uses the archived membership file.
- Judges use the archived prompts, parser and token budgets with greedy
  decoding and each snapshot's native chat template and context capacity.
  Judge runs and the teacher try the locally available vLLM BF16 runtime
  in batches of 24 and 32, respectively, keeping the same prompt token IDs,
  greedy protocol and limits. If startup cannot allocate the required
  context, the controller uses HF. Each accelerated row records its backend.
  Initial Coder HF outputs are archived if that arm restarts on vLLM, and are
  excluded from its final ledger to keep its latency measurements consistent.
  Latency is amortized batch wall time and includes both CodeJudge calls. The coverage
  denominator includes all roster rows, and failures map to CONFORM in the
  full-roster metrics. Valid-only Macro-F1 is reported separately. Judge
  AUROC uses discrete scores and is equivalent to balanced accuracy.
- TEST graph construction receives only requirement and candidate code, with
  the archived atomizer, BM25, AST, CFG and DFG construction. New inputs do not
  have historical candidate-cache matches. New Q0 uses the archived Qwen3-8B
  family-batch prompt, K_T=1 singleton packing, schema and soft relations.
  Up to three attempts precede the archived Uncertain fallback. Both ALIGN
  graphs share the identical top-one teacher jobs on TEST, with K_R=5 for
  T1 and K_R=3 for the new graph.
- TEST-200 labels and provenance do not enter any model worker. Blind files
  carry row ID, requirement and candidate code only. All prediction files,
  configurations, checkpoint inventory and the frozen manifest are committed
  by LOCK_BEFORE_TEST.json ahead of label access. A one-time marker prevents
  duplicate scoring. Significance uses 10,000 paired source-stratified
  family-block draws, two-sided centered bootstrap p values, percentile 95%
  intervals and Holm over four prespecified Macro-F1 contrasts. The contrasts
  average the three seed metrics within each resample for ALIGN-Qwen7B.
- GPU stages use a shared-memory admission floor of 6144 MiB, increased to
  17000 or 18000 MiB when materializing a BF16 Qwen snapshot. A per-GPU local
  advisory lock coordinates this experiment's workers. Stage and per-row
  progress survive nohup/setsid and the installed reboot hook.
