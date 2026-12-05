# Vientiane cross-city test, 3 seeds (2026-12-05)

Extends [`../vientiane/`](../vientiane/README.md) (seed 0 only) to seeds 0, 1, 2 for all 12 models, to put
seed + spatial uncertainty on the cross-city comparison. Results: [`METRICS.md`](METRICS.md).

## How it was produced

- **Training (seeds 1, 2):** SageMaker jobs `vtseed1-1205-052428` (ml.g5.xlarge) and `vtseed2-1205-052448`
  (ml.g5.2xlarge, same A10G GPU; account quota allows one g5.xlarge), entry point `src/vt_seeds.py`, same data
  channel as §4 (`raw/`: Phnom Penh zips + v3 `labels.csv`), same split, hyper-parameters and code as `run_all.py`.
  The only code change: `run_all.py` saves weights for every seed (and the fitted M0 models) when
  `SAVE_ALL_SEEDS=1` (previously only seed 0 weights were kept, which is why seeds 1–2 had to be retrained).
  Weak-label test F1 of the new seeds (0.962–0.981) matches §4. GPU non-determinism means seeds 1–2 are not
  bit-identical to the seed-1/2 runs in `results/results.jsonl`.
- **Scoring:** for each seed, `src/predict.py predict` on the same Vientiane export as §4b (`vientiane_gold.csv`,
  285 QC patches; 3×3 / 5×5 neighbours zero-filled). Seed 0 was re-scored with the same pipeline and reproduces
  `results/vientiane/` exactly.
- **Metrics:** `python scripts/vientiane_multiseed_eval.py results/vientiane/vientiane_qc_labels.csv
  results/vientiane_multiseed results/vientiane_multiseed/preds_s0 results/vientiane_multiseed/preds_s1
  results/vientiane_multiseed/preds_s2`
- `M0_hgb` gives identical predictions for every seed (HistGradientBoosting without subsampling is deterministic;
  its in-domain sd is also 0.000).

## Files

- `METRICS.md` — main table (per-seed, mean ± sd, ensemble with block-bootstrap CI, seed-mix CI, agreement on
  rule-vs-human disagreements) and paired differences.
- `vientiane_multiseed.csv`, `vientiane_paired_diffs.csv` — the same numbers as CSV.
- `preds_s{0,1,2}/preds_<model>.csv` — per-patch class probabilities; `metrics.json` / `METRICS.md` per seed
  (patch-level CIs from `predict.py`).
- `train_s{1,2}_results.jsonl` — Phnom Penh weak-label val/test metrics of the retrained seeds.

Weights of seeds 1–2: `s3://<bucket>/runs/vtseed{1,2}/ckpt/train/*_s{1,2}.pt` (not in git, ~200 MB per seed).
