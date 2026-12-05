# Compute budget

All training and inference ran on AWS SageMaker, us-west-2, one GPU instance per job (NVIDIA A10G, 24 GB):
`ml.g5.xlarge` for training, `ml.g5.2xlarge` for most inference jobs. Prices are SageMaker **training** on-demand
prices from the AWS Price List API (queried 2026-12-04): ml.g5.xlarge **$1.408/h**, ml.g5.2xlarge **$1.515/h**.

| file | content |
|---|---|
| `compute_jobs.csv` | every SageMaker job: instance, billable seconds, cost, start/end (UTC), purpose, where it is reported |
| `compute_runs.csv` | every deep-model run: training seconds (`train_sec`, measured by `run_all.py`), parameter count, best epoch, max epochs |

Sources: `aws sagemaker describe-training-job` (billable time, instance) and `results.jsonl` in
`s3://<bucket>/runs/{full,labelsv4}/ckpt/` (per-run `train_sec`, `n_params`, `best_epoch`; the trimmed copy in
`results/results.jsonl` does not keep these fields). M0 baselines (CPU, seconds) have no recorded training time.

## Totals

| | GPU-hours | cost |
|---|---|---|
| All 12 SageMaker jobs (incl. 1 failed smoke test and 5 jobs not yet in the README) | 10.57 | $15.09 |
| Jobs behind the results reported in the README (§4, §4b, §4d, §5b; 6 jobs) | 5.89 | $8.32 |
| Main ladder `full-1109-190021` (11 models × 3 seeds) | 5.07 | $7.14 |

## Training time per model (v3 labels, mean of 3 seeds, one A10G)

| Model | Parameters | Max epochs | Train time / seed | Mean best epoch |
|---|---|---|---|---|
| `M1_gru`, `M1_gru_delta` | 0.56 M | 60 | 18–19 s | 30 |
| `M2_cnn_k1`, `M2_cnn_k1_delta` | 0.74 M | 40 | 221–226 s | 28–30 |
| `M2_cnn_k3_delta` | 0.74 M | 30 | 687 s | 21 |
| `M2_cnn_k5_delta` | 0.74 M | 30 | 2744 s (46 min) | 21 |
| `R18_scratch_delta`, `R18_ssl4eo_delta` | 11.7 M | 25 | 812–813 s | 18–19 |
| `Presto_scratch`, `Presto_pretrained` | 1.0 M | 30 | 211 s | 18–21 |

One seed of all 10 deep models = 5963 s = **1.66 GPU-h**; three seeds = 4.97 GPU-h (the main job's billable time,
5.07 h, adds data loading, M0 and evaluation). The 5×5 context model alone is 46 % of the ladder.

## What hyperparameter tuning would have cost

Hyperparameters were fixed per model family (`EXPS` in `src/run_all.py`) and not tuned; no SageMaker job varied
learning rate, epochs, batch size or weight decay (see `compute_jobs.csv`). Estimated cost of a grid over all 10
deep models, from the measured times above (serial on one A10G):

| Grid | 1 seed | 3 seeds |
|---|---|---|
| 6 configurations | 9.9 GPU-h, ≈ $14 | 29.8 GPU-h, ≈ $42 |
| 9 configurations (e.g. 3 learning rates × 3 epoch budgets) | 14.9 GPU-h, ≈ $21 | 44.7 GPU-h, ≈ $63 |
| 12 configurations | 19.9 GPU-h, ≈ $28 | 59.6 GPU-h, ≈ $84 |

The dollar cost is small; the constraint was wall-clock time (a 9-config grid with 3 seeds is ~9× the main ladder,
roughly two days of serial GPU time) and, more importantly, the lack of a tuning target: the validation set carries
the same weak labels as training (see the Training paragraph in the main README).

Jobs marked "not yet in README" in `compute_jobs.csv` (`hlw5`, `hlseq`, `vtseed*`, Dec 4–5) were launched after the
gold-set analysis; their code and results are not in this repo yet, and their purpose is inferred from the job
hyperparameters only.
