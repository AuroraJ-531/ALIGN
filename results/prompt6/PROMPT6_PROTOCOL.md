# Prompt 6 protocol

The primary hypothesis is that operating-point differences explain part of the
locked single-seed versus repeated-seed gap. Family-disjoint TRAIN-OOF
threshold selection allows this hypothesis to be checked at equal protocol.
Mechanism arms isolate the specified archived components. Under the coupling
hypothesis, the HGT effect should be greater among programs with a larger
fraction of shared candidate statements.

## Split and measurement

- Fixed family folds come from the archived `train_folds` implementation. Each
  fold model fits only its training families and supplies the holdout score for
  its excluded families. Three epochs, seeds 20261020–20261022.
- `ALIGN-Compact` reduces K_R to 3 using the archive's `kr3` configuration.
  The archived `compact` configuration also changes evidence fusion, so it is
  excluded from this candidate-count contrast. `ALIGN-Cross` uses the archived
  `cross_on_kr3` configuration. The archived `cross_cv` checkpoints include
  compact fusion, rank gating, source weighting and a margin loss, and cannot
  supply fold predictions for the requested cross-only variant.
- The reduced schedule requires 30 five-fold fits for ALIGN and ALIGN-Cross,
  plus 18 three-seed full-TRAIN mechanism fits. ALIGN-Compact and the mechanism
  arms use fixed 0.50 decisions. The nine main full-TRAIN checkpoints are reused.
- Score raw probabilities at 0.50. Independently fit the same positive-slope
  logit Platt procedure and max-Macro-F1 threshold rule used in Prompt 3, with
  ties nearest logit 0, then the larger threshold. Freeze parameters from TRAIN
  before loading evaluation labels. No new test tuning.
- Linear baselines preserve the archived full models, feature recipes and
  settings. Fitted vectorizers and scalers are refit within each fold. Qwen7B
  uses the same cached vectors and previously TRAIN-selected configuration.
  Where CodeBERT and CodeT5+ TRAIN vector files are unavailable, reproduce their
  original frozen encoder extraction locally with no encoder fitting.
- Adapted graph baselines reuse their documented 5-fold holdout scores and
  full models. The deterministic LiSSA scorer's archived TRAIN scores are
  out-of-fit since the model does not fit TRAIN labels.
- Each new TEST score carries `exploratory_post_unsealing`. Stratified paired
  resampling draws whole families within source, and permutation exchanges
  the two models' predictions for each entire family block. Both
  operate on the mean across matched seeds, repeating deterministic LR scores
  over the three seeds. Report two-sided Monte Carlo p values plus 95% intervals.
- AP uses sklearn's average precision. Computations use unrounded scores and
  three-seed sample SD. CF consistency uses 40 archived paraphrase comparisons.

## Mechanism treatments

Unconditioned HGT uses the same local K/V modulation mask intervention as
Prompt 4. No HGT uses the archived bypass with unchanged candidate/verifier
coverage. Mean and Max replace the same edge-level peak slot. The no-residual
arm drops only the additive global readout term. Rewiring uses the archived
degree-preserving random-rewire arm; as in the original control, edge-specific
cached semantics and verifier evidence are disabled after rewiring. This
control jointly changes candidate endpoints and removes provenance-specific
signals, so it does not independently identify the effect of either.
Prompt 5 polarity rows are archived fixed-0.50 Dev/Common evaluations and have
no Train-OOF or TEST score in that archive.
Coupling and the fixed-code mechanism contrasts use the same 0.50 threshold.

For the coupling median, the denominator is the count of distinct candidate
statements with at least one incident edge. A numerator statement has at least
two distinct incident requirement atoms. Programs at the median go to the high
group. Empty strata are explicitly reported.

SWE localization reuses Prompt 1 ranks and verifies representative old-file
patch lines against the frozen source. Pure insertion cases are misses in the
101 denominator and are excluded from the 80-case denominator. Conditional
ranks are evaluated on shared candidate coverage. Cache request and effective
throughput statistics are historical and estimates are explicitly marked.
