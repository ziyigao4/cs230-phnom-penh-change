# Phnom Penh gold set (human labels on the test split)

All numbers here are produced by [`scripts/gold_eval.py`](../../scripts/gold_eval.py) → [`METRICS.md`](METRICS.md).
Class names: `seasonal` in files and code = **seasonal water** (recurrent wet-season inundation, defined from JRC
monthly water only; vegetation phenology is not part of this class).

## Sample

- **150 patches, all in the test split** (`results/split.csv`), drawn from **15 spatial blocks**.
- **Stratified** on the v3 weak label × boundary/interior (6 strata × 25). `N_h` = stratum size in the 614-patch
  test split, `weight` = 1 / inclusion probability (`gold_pp150_sampling_key.csv`).
- Drawn only from the 3731 patches the rule did **not** drop, so the hard cases the rule abstains on (2669
  patches, 42 % of the city) are not represented.

## Labelling protocol (two annotators)

1. **Annotator 1** labelled all 150 patches **blind to the rule label** (Google Earth historical imagery) →
   `label_annotator1`.
2. **Annotator 2** re-labelled the **23 patches where annotator 1 chose a different class from the rule** → `label_final` on those
   23 (`reviewed_by_annotator2 = True`), annotator 1 elsewhere. Annotator 2 was **not blind** to the rule label.
   Outcome: 17 changed to the rule's label, 2 changed to `drop` (land reclamation), 1 changed to a third class,
   3 kept. The 4 patches annotator 1 marked `drop` were not reviewed.
3. Agreements between annotator 1 and the rule (123 patches) were **not** re-reviewed. Errors shared by the rule
   and annotator 1 cannot be found this way, so rule accuracy under `label_final` may be **overestimated**.
   `label_annotator1` is reported as a sensitivity analysis (METRICS.md §3).

Class definitions: `stable` = no lasting change (already built-up in 2016 and permanent water both count);
`seasonal` (seasonal water) = wet in the wet season and dry in the dry season in most years (flooded rice included);
`urban` = new buildings 2016–2021 on land that was open / agricultural / water in 2016; `drop` = cannot be judged
or not one of the three. **6 drops** in `label_final` (`drop_reason`): 2 low visibility, 3 land reclamation / sand
infill without buildings (out of taxonomy), 1 sub-threshold mixed change. **144 scored patches.**

Rule `reason` values (Chinese, from the label script): 无明显变化 = no change; 永久水体 = permanent water;
N 年有涨有落 = wet and dry within the year in N of 6 years; 建筑占比持续上升 = building fraction rises and persists.

## Files

| file | content |
|---|---|
| `gold_pp150_labels.csv` | `label_final` (primary), `label_annotator1`, `reviewed_by_annotator2`, `drop_reason`, `notes` |
| `gold_pp150_sampling_key.csv` | stratum, weight, block, v3 weak label, rule reason, onset year |
| `gold_pp150_rule_features_v3.csv` | per-patch summaries of the rule inputs (Open Buildings fraction, JRC monthly water fraction), with `label_annotator1` and `label_final` |
| `gold_pp150_preds_labelsv3.csv` | class probabilities of all 12 models × 3 seeds trained on **v3** labels (subset of `results/preds/`) |
| `gold_pp150_preds_labelsv4.csv` | same for 3 models × 3 seeds retrained on **v4** labels (SageMaker job `labelsv4-1130-220049`) |
| `gold_main_table.csv`, `gold_annotator1_sensitivity.csv`, `gold_v3_vs_v4.csv`, `METRICS.md` | outputs of `scripts/gold_eval.py` |
| `fig_rule_errors_v3.png` | water / building curves of the patches where the rule and **annotator 1** disagreed (first-pass analysis; 17 of 23 were later resolved to the rule by annotator 2) |

## Main findings (label_final, 144 patches; CI = cluster bootstrap over blocks)

1. **The rule is accurate on the patches it keeps.** Rule v3 vs label_final: macro-F1 **0.972** [0.936, 0.993] (may be optimistic: only rule-vs-annotator-1 disagreements were re-reviewed, by an annotator not blind to the rule);
   only 4 disagreements (Q010, Q037, Q046, Q101). Weighted to the whole test split: 0.962.
2. **No model beats the rule it was trained on.** Models 0.930–0.958 (best: M2_cnn_k1, M2_cnn_k1_delta,
   R18_scratch_delta, Presto_pretrained at 0.958); CIs overlap with each other and with the rule. On the 4
   rule ≠ human patches, every model's 3-seed ensemble agrees with the rule on 3–4 and with the human on 0–1.
3. **The first blind pass disagreed with the rule much more** (annotator 1: rule 0.841, models 0.807–0.827, 23
   disagreements). Annotator 2 (not blind to the rule) sided with the rule on 17 of 23, which accounts for the
   ~0.13 difference. The rule stays above every model under both label sets.
4. **What the rule (and the class set) cannot represent:** land reclamation / lake and river-bank infill. Three
   gold patches are dropped for this reason, one reclaimed patch is now built up (Q101, rule: seasonal water), and
   two remaining disagreements are shoreline / small water changes (Q010, Q037).

## Label-cleaning experiment (v4 labels)

`labels/02_make_labels_v4.py`: permanent water = 10th percentile of monthly water fraction ≥ 0.7 (was: ≥ 10 %
wet in ≥ 90 % of months) and a lake-infill check (yearly peak water still shrinking after removing the
city-wide hydrological signal → drop). Effect on the labels (checked on the full feature export): **no kept patch changes class; 360 more patches
are dropped** (3731 → 3371; list in `labels/v4_drop_ids.txt`). Test blocks are unchanged.

Disclosure: the 0.7 threshold was chosen after inspecting first-pass (annotator 1) disagreements on this gold set;
the train-split distribution has no natural break there. The lake-infill threshold (−0.08 / year) is reproduced
from the train split alone.

| label_final, 144 patches | rule | M0_hgb | M2_cnn_k1_delta | Presto_pretrained |
|---|---|---|---|---|
| trained on v3 | 0.972 | 0.944 | 0.958 | 0.958 |
| trained on v4 | 0.984 on the 130 it keeps (90 % coverage) | 0.944 | 0.936 | 0.943 |
| Δ v4 − v3 [paired block-bootstrap 95 % CI] | – | +0.000 [−0.030, 0.032] | −0.022 [−0.057, 0.000] | −0.014 [−0.054, 0.016] |
| F1 on the 14 gold patches v4 drops (v3 → v4) | – | 0.59 → 0.54 | 0.59 → 0.44 | 0.59 → 0.49 |

**No gain; if anything slightly worse.** Removing these patches from training did not improve the models; on the
patches v4 drops, the v4-trained models do worse than the v3-trained ones. The v3 label of those 14 matches label_final on
12 but annotator 1 on only 5, so whether v4 removed noise or useful examples cannot be settled here. Abstaining is not correcting. The
rule's 0.984 is on a reduced set (coverage), not evidence of better labels.
