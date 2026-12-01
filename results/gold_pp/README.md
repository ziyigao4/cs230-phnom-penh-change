# Phnom Penh gold set (human labels on the test split)

All numbers here are produced by [`scripts/gold_eval.py`](../../scripts/gold_eval.py) → [`METRICS.md`](METRICS.md).

## Sample

- **150 patches, all in the test split** (`results/split.csv`), drawn from **15 spatial blocks**.
- **Stratified** on the v3 weak label × boundary/interior (6 strata × 25). `N_h` = stratum size in the 614-patch
  test split, `weight` = 1 / inclusion probability (`gold_pp150_sampling_key.csv`).
- Drawn only from the 3731 patches the rule did **not** drop, so the hard cases the rule abstains on are not
  represented → scores are optimistic for the full city.
- One annotator, **blind to the weak label** (the annotation sheet `gold_pp150_labels.csv` does not contain it),
  Google Earth historical imagery.
- Human label ∈ stable / seasonal / urban / drop. **4 drops** (reasons in `drop_reason` / `notes`):
  2 low visibility, 1 out of taxonomy (artificial sand infill = land reclamation), 1 sub-threshold mixed change.
  **146 scored patches.** After a double-check, Q020 and Q022 were relabelled stable → urban (noted in `notes`).

Class definitions used for annotation: `stable` includes "already built-up in 2016, no new construction" and
permanent water; `urban` = new buildings that appear 2016–2021 on previously open / agricultural land;
`seasonal` = recurring wet-season water that dries out, in most years.

## Files

| file | content |
|---|---|
| `gold_pp150_labels.csv` | human labels (final) |
| `gold_pp150_sampling_key.csv` | stratum, weight, block, v3 weak label, rule reason, onset year |
| `gold_pp150_rule_features_v3.csv` | per-patch summaries of the rule inputs (Open Buildings fraction, JRC monthly water fraction) |
| `gold_pp150_preds_labelsv3.csv` | class probabilities of all 12 models × 3 seeds trained on **v3** labels (subset of `results/preds/`) |
| `gold_pp150_preds_labelsv4.csv` | same for 3 models × 3 seeds retrained on **v4** labels (SageMaker job `labelsv4-1130-220049`) |
| `gold_main_table.csv`, `gold_v3_vs_v4.csv`, `METRICS.md` | outputs of `scripts/gold_eval.py` |
| `fig_rule_errors_v3.png` | monthly water / yearly building curves of the rule's error groups |

## Main findings

1. **No model beats the rule it was trained on.** Rule v3 vs human: macro-F1 **0.853** [0.717, 0.927]. All 12
   models: 0.820–0.840, CIs (block bootstrap) fully overlap. In-domain weak-label F1 was 0.95–0.98.
2. **Models reproduce the rule's errors.** On the 21 patches where rule and human disagree, every model's 3-seed
   ensemble agrees with the rule on 19–21 and with the human on ≤ 1. Same pattern as Vientiane (§4b).
3. **Rule errors are systematic** (confusion, by-stratum and by-reason tables in `METRICS.md`):
   - *"Permanent water" that is actually seasonal* (6): the v3 rule calls a patch permanent if ≥ 10 % of it is
     wet in ≥ 90 % of months, so large water bodies with strong seasonal amplitude become `stable`. Rule
     accuracy for reason "permanent water" is 0.57 vs 0.82–0.96 for all other reasons.
   - *Land reclamation / lake infill* (~7): yearly water extent shrinks while Open Buildings shows no new
     buildings yet; neither rule source captures it and it is not one of our classes.
   - *Small new construction missed by Open Buildings* (5): building fraction +1–3 pp, below the 10 pp urban threshold.
   - Errors are spatially clustered: blocks 604 and 605 hold 9 of the 21.
4. **Spatial CNNs are less confident where the rule is wrong.** AUC of (1 − p(rule label)) for detecting rule
   errors: M2_cnn_k1(_delta) 0.71, R18_scratch 0.70, M0 / Presto 0.54–0.57 (21 positives; preliminary).

## Label-cleaning experiment (v4 labels)

`labels/02_make_labels_v4.py`: permanent water = 10th percentile of monthly water fraction ≥ 0.7 (was: ≥ 10 %
wet in ≥ 90 % of months) and a lake-infill check (yearly peak water still shrinking after removing the
city-wide hydrological signal → drop). Effect on the labels: **no kept patch changes class; 360 more patches
are dropped** (3731 → 3371; list in `labels/v4_drop_ids.txt`). Test blocks are unchanged.

Disclosure: the 0.7 threshold was chosen after inspecting rule errors on this gold set; the train-split
distribution has no natural break there. The lake-infill threshold (−0.08 / year) is reproduced from the
train split alone.

| | rule | M0_hgb | M2_cnn_k1_delta | Presto_pretrained |
|---|---|---|---|---|
| trained on v3 (146 patches) | 0.853 | 0.834 | 0.840 | 0.840 |
| trained on v4 (146 patches) | 0.923 on the 130 it keeps (coverage 89 %) | 0.840 | 0.839 | 0.846 |
| Δ v4 − v3 [paired block-bootstrap 95 % CI] | – | +0.006 [−0.028, 0.041] | −0.001 [−0.025, 0.022] | +0.006 [−0.021, 0.034] |
| F1 on the 16 gold patches v4 drops (v3 → v4) | – | 0.23 → 0.20 | 0.23 → 0.17 | 0.23 → 0.19 |

**No detectable effect.** Removing the noisy patches from training does not teach the models to handle them:
on the patches v4 drops, the models still predict what the v3 rule would have said. Abstaining is not
correcting; fixing the model needs *correct* labels for these cases (human labels or a rule that outputs the
right class), not a cleaner-but-smaller training set. The rule's 0.923 is coverage-reduced, not more accurate.
