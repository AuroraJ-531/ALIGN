# ALIGN: Atom-Level Linkage and Inference via Graph-Based Neural Networks for Requirement Conformance

This repository contains the anonymized replication package for **ALIGN**, a heterogeneous evidence-graph framework for weakly supervised requirement--code conformance review and statement-level evidence localization.

## Repository Structure

```text
ALIGN/
├── align_core/             # Archived ALIGN model, graph construction, and training/evaluation source
├── configs/                # Locked YAML experiment configurations
├── scripts/
│   ├── evaluation/         # Blind-test, calibration, and queue evaluation scripts
│   └── figures/            # Scripts reproducing paper figures from verified CSV artifacts
├── results/                # Verified evaluation tables (CSVs, summaries, and SHA-256 checksums)
│   ├── TEST_METRICS_MEAN_STD.csv
│   ├── TEST_BY_SOURCE.csv
│   ├── TEST_SIGNIFICANCE.csv
│   ├── prompt3/            # Training-corpus pre-study (Fig. 2) & adapted traceability baselines
│   ├── prompt4/            # Mechanism isolation, counterfactual direction, and uncached cold-start timing
│   ├── prompt5/            # Low alert-budget triage, parameter-matched polarity controls, and group counts
│   └── prompt6/            # Unified 3-seed TRAIN-OOF calibration, k_T=1 ablations, and SWE localization breakdown
├── requirements.txt        # Python dependencies
└── LICENSE                 # MIT License
```

## Environment Setup

```bash
conda create -n align python=3.10 -y
conda activate align
pip install -r requirements.txt
```

## Datasets and Pretrained Backbones

Experiments use three public benchmarks with family-disjoint (and project-disjoint on SWE) partitions:
- **SWE-bench Verified**: https://www.swebench.com/
- **CoCoClaNeL**: https://github.com/msv-lab/CoCoClaNeL
- **CodeContests / Specine**: https://huggingface.co/datasets/deepmind/code_contests

Pretrained backbones and local judges used in the experiments:
- `Salesforce/codet5p-220m` (primary node encoder with LoRA)
- `microsoft/codebert-base` (linear baseline)
- `Qwen/Qwen3-8B`, `Qwen/Qwen3-4B`, `Qwen/Qwen2.5-Coder-7B-Instruct` (offline teacher priors and local LLM baselines)

> Large pretrained checkpoints and raw cached model weights are excluded from git history due to file-size limits and can be attached via GitHub Releases or regenerated using the locked scripts in `configs/` and `scripts/evaluation/`.

## Reproducing Paper Figures and Tables

1. **Main cross-source, blind-test, and calibrated tables (Tables 2–3)**:
   See `results/TEST_METRICS_MEAN_STD.csv`, `results/TEST_SIGNIFICANCE.csv`, and `results/prompt6/UNIFIED_MAIN_CALIBRATED.csv`.
2. **Component ablations and mechanism controls (Table 4, Fig. 4)**:
   See `results/prompt4/ABLATION_MECHANISM_ISOLATION.csv`, `results/prompt5/POLARITY_CONTROL_K1.csv`, and `results/prompt6/ABLATION_K1_MULTISEED.csv`.
3. **Training-corpus pre-study (Fig. 2)**:
   See `results/prompt3/MOTIVATION_OBS1_STRUCTURE.csv` and `results/prompt3/MOTIVATION_OBS2_PRIOR_AND_POOLING.csv`.
4. **SWE statement localization and uncached inference timing (Table 6, §8)**:
   See `results/prompt4/UNCACHED_FALLBACK_TIMING.csv`, `results/prompt6/LOCALIZATION_DECOMPOSITION.csv`, and `results/prompt6/LOCALIZATION_CASES.json`.

## License

This replication package is released under the MIT License for double-blind peer review and academic research.

The core source is in `align_core/`. Historical reproduction scripts require the
original data, frozen caches and model snapshots in the expected relative layout.
Set `QWEN_CODER_MODEL` to a locally cached model ID or snapshot directory, and
optionally set `QWEN_PYTHON` to the accelerator interpreter.
