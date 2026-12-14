# Prompt 4 protocol

- Unconditioned HGT isolates the query-independent candidate key/value
  modulation at both HGT layers and in both candidate directions. It sets
  the HGT-local evaluated mask to zero. The candidate and structural topology,
  all per-relation transformations, original priors for other branches,
  EdgeMIL readout, and losses remain those of the archived full model.
- Mean-only replaces the edge-level LogMeanExp peak term with the unweighted
  arithmetic mean, in the same slot that the archived Max arm replaces.
  Learned attention and the higher-level peak terms remain intact.
- Training calls the archived trainer with the locked TRAIN roster and its
  original order, the archived Q0, the configured LoRA encoder, seed 20261020
  and three epochs. DEV labels are excluded from fits. The fixed third-epoch
  checkpoint supplies blind DEV scores and the fixed 0.50 decisions for
  Dev-323 and frozen Common-262. References are the archived checkpoints
  and fresh predictions from the archived Max and w/o HGT epoch-3
  checkpoints. The historical best-checkpoint prediction ledgers are excluded.
- The 20 historical fixed-code families and 40 paraphrase counterparts
  are joined by the archived row IDs and exact code digests. Only visible
  text is fed to each locked model. Classification change means crossing
  0.50; any numerical change and strict positive direction are separate.
  The archived probes remain a retrospective mechanism check.
- Uncached inference reconstructs graphs and tokenization for every sample,
  with raw atomization, AST/BM25, all-Uncertain teacher priors and the exact
  T1 checkpoint. The immutable teacher is replaced with a fail-on-access
  stub and historical graph data is absent. The first warmup is excluded.
  Every measurement includes CUDA synchronization and the complete graph
  and neural path after weights are resident. Timing aggregates only the
  Common-262 samples; remaining DEV scores supply the full-cohort metric.
  GPU memory reports peak PyTorch allocation for this process.
