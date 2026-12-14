# Prompt 5 protocol

## Low alert budgets

Each split uses its own roster. An alert budget of b% is floor(b × n / 100).
Ranking is descending VIOLATE probability. Ties use ascending archived row ID.
The adapted graph baselines rank the arithmetic mean of their three aligned
per-row seed probabilities. Dev ALIGN scores come from the Prompt 4 locked T1
replay and test scores from the Prompt 2 locked ledger. All other scores come
from the Prompt 2 linear or Prompt 3 adapted model ledgers. Test analyses are
post hoc and do not select thresholds, checkpoints, or models.

## Polarity controls

Hypothesis: real polarity improves fixed-threshold classification and positive
ranking margins in the fixed-code probes relative to swapped and uniform Q0.
All nine fits use the archived T1 configuration with K_R=5, K_T=1, the same
CodeT5+ LoRA encoder, TRAIN roster and fit order, relation-conditioned HGT,
EdgeMIL, optimizer, losses, and EMA. Score the final epoch at threshold 0.50.
The intervention acts after teacher lookup, before learned mixtures and
training EMA initialization. Swapping selects edges whose original Q0 argmax
is Support or Contradict, then swaps only those two coordinates. Uniform Q0
changes all three semantic coordinates on all candidate edges. It retains the
fourth coordinate, reliability and the normal learned relation pathway.
No cached graph, retrieval score, teacher entry, or original lock is changed.

Train-only fits do not see DEV labels or CF probe mappings. Dev and the 40
archived canonical probe inputs are predicted after fitting. CF direction is
strictly p(VIOLATE requirement) > p(CONFORM requirement) on byte-identical
code, with probe mappings used only to form evaluation pairs. Std is the
sample standard deviation across the three seeds. No new test inference.

## Equation (6)

Count groups eligible for requirement-level aggregation, meaning a group has
at least one atom incident on a candidate edge. The released model does not
pass requirement_index into EdgeMIL. EdgeMIL therefore assigns all atoms of
a candidate to group 0. Count only the resulting 0 or 1 eligible groups using
the archived label-blind candidate graph protocol for each split.
