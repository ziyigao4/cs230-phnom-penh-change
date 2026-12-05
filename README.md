# Land-cover change in Phnom Penh from monthly Sentinel-1/2 time series

CS230 (Stanford, Autumn 2026) team project. Given 72 months (Jan 2017 – Dec 2022) of Sentinel-2 + Sentinel-1
imagery for a 320 m × 320 m patch, classify what happened to it:

| Class | Meaning |
|---|---|
| `stable` | no lasting change (includes "always built-up" and permanent water) |
| **seasonal water** (`seasonal` in code) | recurring wet-season inundation that dries out, in most years, no permanent conversion. Defined from JRC monthly water only (flooded rice included; vegetation phenology is not part of this class) |
| `urban` | new built-up area that persists |

**Status (2026-12-05):** the full experiment ladder (12 models × 3 seeds) is trained on weak labels (§4) and
evaluated on human labels in Phnom Penh (gold set, two annotators, §4c) and Vientiane (§4b). Headline: on the
patches the rule keeps, the weak-label rule agrees with the final human labels at macro-F1 0.972
(may be optimistic: only rule-vs-annotator-1 disagreements were re-reviewed, by an annotator not blind to the rule); no model beats
the rule (0.930–0.958), and on the 4 patches where the rule and the final labels disagree the models side with the rule on 3–4. Retraining on
cleaner-but-smaller labels (v4, §4d) gives no gain. What remains unmeasured is the 42 % of patches the rule drops,
and land reclamation, which the class set cannot represent. On Vientiane (§4b, now 3 seeds) spatial CNNs transfer best (0.805 ensemble) but still below the rule; the earlier single-seed pretraining advantage does not hold. A self-checked inference bundle is in
[`artifacts/`](artifacts/), see §5b.

---

## 1. Data

Not included in the repo (≈2.5 GB, owned by the team's Google Drive: `patches/s2`, plus `labels.csv`).

| Item | Details |
|---|---|
| Grid | 80 × 80 patches over Phnom Penh, id `phnom_penh_{col}_{row}` (col 1499–1578, row 3954–4033). Row `r+1` is north of row `r`; col `c+1` is east of col `c` (verified from image-seam continuity). |
| Patch file | `int16` array `(72, 8, 32, 32)` = months × channels × 10 m pixels |
| Channels | 0–3: S2 B2, B3, B4, B8 (reflectance × 1e4, 0 = no clear obs) · 4–5: S1 VV, VH (dB × 100) · 6: S2 obs count · 7: S1 obs count |
| Labels | `labels.csv`, 6400 patches. Rule-based **weak labels** for our own 3-class definition (not Dynamic World classes), generated with [`labels/02_make_labels_v3.py`](labels/02_make_labels_v3.py) from Open Buildings Temporal and JRC GSW (see *Label construction* below; the rule that fired is in the `reason` column). 2669 ambiguous `drop` patches are excluded, leaving **3731** labelled patches (1710 stable / 1069 seasonal / 952 urban). |
| Pre-processing | Cloudy S2 months forward/backward filled per pixel; NDVI and NDWI added → 10 channels; per-channel z-score from training patches. |

Note: the Drive export only contains the 3731 labelled patches, so in the context-window models (§3) neighbours
that are `drop` patches are zero-filled.

### Label construction (weak labels)

The labels are **not** Dynamic World labels and not human ground truth. They are weak labels for the stable / seasonal / urban definition above. Per-patch features are exported from Google Earth Engine with [`labels/01_label_features.js`](labels/01_label_features.js) (`label_features_phnom_penh.csv`, 186 columns: yearly building fraction, monthly JRC water / valid fraction, tree-loss features), then labelled by `02_make_labels_v3.py`. All thresholds are in its `CFG` dict.

**Sources**

- **Buildings:** [Open Buildings 2.5D Temporal](https://sites.research.google/gr/open-buildings/temporal/), yearly building fraction for 2016–2023. A year counts only if ≥ 50 % of the patch's pixels have data.
- **Water:** [JRC Global Surface Water Monthly History](https://global-surface-water.appspot.com/), 2016–2021. A month counts only if ≥ 50 % of pixels are observed. Water fraction = water pixels / *observed* pixels, so cloud or no-data gaps do not count as dry.

**Rules** (checked in this order; first match wins)

| Label | Rule |
|---|---|
| **urban** | Building fraction rises by ≥ 10 pp from 2016 to the 2022–2023 mean, and stays above the half-way point from some onset year in 2017–2021 onward (`onset_year` column). |
| *(drop)* | Building data missing in any year, or building change is ambiguous (smaller growth, demolition, onset outside 2017–2021, or partial reversal). |
| **seasonal water** | Building fraction is flat (see stable), not permanent water, and in ≥ 4 of the 6 years at least one month is wet (≥ 10 % water) **and** one month is dry (≤ 2 % water). |
| **stable** | All conditions hold: building fraction is flat (2016→2022/23 change ≤ 3 pp and year-to-year range ≤ 6 pp), **and** the patch is either permanent water (≥ 90 % of valid months wet) or never noticeably wet (0 wet years). |
| *(drop)* | Everything else: no valid water observations, or water appeared in some years but too few to be seasonal (likely a one-off flood or floodplain). |

So **stable is a confirmed class, not a residual**: a patch must positively pass the "no change" test on buildings and water. Patches that fail every rule are dropped, which is why 2669 of 6400 patches are excluded.

The v3 script also defines a `tree_cover_loss` class (Hansen lossyear + GLCLU forest baseline, checked between urban and seasonal) and adds a tree-loss condition to stable. The Phnom Penh `labels.csv` used here contains only stable / seasonal / urban. Re-running `02_make_labels_v3.py` on the feature export reproduces `labels.csv` exactly (6400 / 6400 labels and reasons).

**Known sources of label noise**

- Both sources are model outputs, so their errors propagate into the labels.
- Resolution: JRC is 30 m (Landsat) while our inputs are 10 m, so seasonal labels at water edges are coarse.
- Time windows differ: the water rule uses 2016–2021, the building rule 2016–2023, and model inputs 2017–2022.
- Thresholds set the class boundaries. Dropping ambiguous patches makes the kept set "easy" (clear-cut cases), which inflates scores and explains the high in-domain F1.
- The gold set (§4c) shows the rule is accurate on the patches it keeps (0.972 vs final human labels; may be optimistic, see §4c). The remaining failure mode is land reclamation / lake and river-bank infill, which neither source captures and which is not one of our classes.

## 2. Evaluation protocol

- **Spatial block split**: 8 × 8-patch blocks, randomly assigned 70 / 15 / 15 % to train / val / test (seed 0).
- **Buffer**: train/val patches within 1 patch of any test patch are removed (229 patches) to avoid
  spatial-adjacency leakage. Final sizes: train 2389, val 499, test 614.
- Model selection (best epoch) on **val** macro-F1; test is evaluated once.
- Metrics: test macro-F1 with 1000× bootstrap 95 % CI; per-class F1; macro-F1 on **interior** patches (all 8 neighbours
  share the label) vs **boundary** patches (≥ 50 % of neighbours differ). The error analysis showed that most errors
  happen on boundaries (city fringe, river banks), so this split is reported separately.
- 3 seeds per model (seed-0 pass runs first for every model, then seeds 1, 2).
- `results/preds/*.csv` stores class probabilities for **every** patch, so the gold set can be scored later without
  retraining.
- Gold-set metrics (§4c, §4d) use a **cluster bootstrap over spatial blocks** (the 150 gold patches come from only 15
  blocks), so their CIs are wider than the patch-level CIs in §4.

The exact split is in `results/split.csv` (`split` ∈ train / val / test / buffer, plus `nb_diff` = fraction of
neighbours with a different label).

## 3. Models

| Name | Input | Model | Question it answers |
|---|---|---|---|
| `M0_rf`, `M0_hgb` | patch-mean series → 150 hand-crafted stats (annual means, first/last year, trend, seasonality) | Random Forest / Gradient Boosting | strong non-deep baseline |
| `M1_gru` (`_delta`) | patch-mean series 72 × 10 (+ difference from first-year mean) | 2-layer BiGRU + attention pooling | does a learned temporal model beat hand-crafted stats? |
| `M2_cnn_k1` (`_delta`) | full 72 × 10 × 32 × 32 cube | per-frame 6-layer CNN → temporal Transformer (2 layers, d=128, month + position embeddings) | does spatial structure inside the patch help? |
| `M2_cnn_k3_delta`, `M2_cnn_k5_delta` | 3 × 3 / 5 × 5 neighbourhood window (96 / 160 px) | same, features pooled globally + over the centre patch | does surrounding context help? |
| `R18_scratch_delta` vs `R18_ssl4eo_delta` | 32 × 32 frames upsampled × 2 | ResNet-18 frame encoder (random init vs **SSL4EO-S12 MoCo** Sentinel-2 weights; B2/B3/B4/B8 conv1 filters copied) → temporal Transformer | does remote-sensing pretraining help? |
| `Presto_scratch` vs `Presto_pretrained` | 16 sub-patch (8 × 8 px) mean series, 72 months = 3 × 24-month chunks; missing bands masked | **Presto** encoder (pretrained S1/S2 pixel-time-series foundation model) + MLP head on mean/std of embeddings | does a time-series foundation model help? |

`_delta` = 8 extra channels: value minus the patch's first-year mean (targets the "always built-up patch predicted as
urban" error found in the milestone error analysis).

Training: AdamW (wd 0.05), one-cycle LR, label smoothing 0.1, √-inverse-frequency class weights, mixed precision,
random flips / 90° rotations for image models. Hyper-parameters per model are in the `EXPS` list in
[`src/run_all.py`](src/run_all.py).

**Hyper-parameters were fixed per model family, not tuned.** Each model has one configuration and all 36 runs in
`results.jsonl` use it; no SageMaker job varied learning rate, epochs, batch size or weight decay
([`results/compute/compute_jobs.csv`](results/compute/compute_jobs.csv)). Learning rate 2e-3 (GRU), 1e-3 (CNN),
5e-4 (ResNet-18, Presto), with a 0.2× encoder learning-rate multiplier for pretrained encoders; 25–60 epochs; batch
size reduced for larger inputs (64 GRU, 16 for the 3 × 3 window, 8 for 5 × 5). M0: RF 500 trees, min_samples_leaf 2;
HGB 400 iterations, learning rate 0.05; both class-balanced. The only selection is the best epoch on validation
macro-F1. Reasons: (i) the validation set carries the same weak labels as training, so tuning would optimise
agreement with the rule (already 0.95–0.98) rather than real accuracy; (ii) on human labels the models are within
0.03 macro-F1 of each other with overlapping block-bootstrap CIs (§4c), below what tuning could be shown to improve;
(iii) time: one seed of the 10 deep models takes 1.66 GPU-h on one A10G, so even a 9-configuration grid with 3 seeds
is ≈ 45 GPU-h (≈ $63), ~9× the main ladder. Measured times and costs: [`results/compute/`](results/compute/README.md)
(whole project: 10.6 GPU-h, ≈ $15).

## 4. Results (weak-label test set, mean ± sd over 3 seeds)

Test macro-F1 is mean ± sd over seeds 0, 1, 2; the CI column is the mean of the per-seed 95 % bootstrap CIs; interior / boundary F1 are seed means. *Seed ens.* = test macro-F1 of the 3-seed averaged probabilities. Per-class F1 and confusion matrices: [`results/RESULTS.md`](results/RESULTS.md).

| Model | Test macro-F1 | 95 % CI (mean) | Interior F1 | Boundary F1 | Seed ens. |
|---|---|---|---|---|---|
| `M0_rf` | 0.958 ± 0.002 | [0.940, 0.974] | 0.970 | 0.814 | 0.958 |
| `M0_hgb` | 0.963 ± 0.000 | [0.948, 0.977] | 0.974 | 0.809 | 0.963 |
| `M1_gru` | 0.961 ± 0.001 | [0.943, 0.976] | 0.967 | 0.846 | 0.967 |
| `M1_gru_delta` | 0.953 ± 0.001 | [0.933, 0.970] | 0.957 | 0.840 | 0.959 |
| `M2_cnn_k1` | 0.977 ± 0.003 | [0.962, 0.990] | 0.980 | 0.945 | 0.985 |
| `M2_cnn_k1_delta` | 0.980 ± 0.003 | [0.968, 0.991] | 0.987 | 0.908 | 0.980 |
| `M2_cnn_k3_delta` | 0.971 ± 0.005 | [0.956, 0.984] | 0.989 | 0.830 | 0.976 |
| `M2_cnn_k5_delta` | 0.974 ± 0.004 | [0.960, 0.985] | 0.990 | 0.832 | 0.978 |
| `R18_scratch_delta` | 0.972 ± 0.006 | [0.956, 0.986] | 0.984 | 0.881 | 0.986 |
| `R18_ssl4eo_delta` | 0.969 ± 0.006 | [0.953, 0.983] | 0.981 | 0.845 | 0.978 |
| `Presto_scratch` | 0.957 ± 0.004 | [0.938, 0.974] | 0.965 | 0.866 | 0.963 |
| `Presto_pretrained` | 0.970 ± 0.004 | [0.954, 0.984] | 0.981 | 0.900 | 0.973 |

Observations (only from the numbers above):

1. **M0 vs M1 vs M2.** The frame-CNN M2 family (0.971-0.980) is ~1.5-2.5 points above the hand-crafted M0 baselines (0.958 / 0.963) and the patch-mean BiGRU M1 (0.961 / 0.953). M0 and M1 are indistinguishable. The M2 vs M0 gap is several seed-sd, but the bootstrap CIs still overlap (e.g. M2_cnn_k1_delta [0.968, 0.991] vs M0_hgb [0.948, 0.977]), so it is a consistent trend on this test set rather than a proven gap.
2. **Context windows did not help.** 3x3 (0.971 ± 0.005) and 5x5 (0.974 ± 0.004) are not better than the single-patch M2_cnn_k1_delta (0.980 ± 0.003). Interior F1 is marginally higher (0.989 / 0.990 vs 0.987) but boundary F1 drops (0.830 / 0.832 vs 0.908), which is consistent with neighbouring "drop" patches being zero-filled; the overall differences are within ~1-2 seed sd.
3. **ResNet18: SSL4EO pretraining gave no gain** (0.969 ± 0.006 vs 0.972 ± 0.006 from scratch; within seed sd).
4. **Presto: pretraining helps** (0.970 ± 0.004 vs 0.957 ± 0.004, ~3 sd), the only clear pretraining effect here, but CIs overlap ([0.954, 0.984] vs [0.938, 0.974]) and pretrained Presto does not beat the scratch M2 CNNs. This is in-domain only; on Vientiane pretraining gives no gain (§4b).
5. **Difference-from-first-year inputs: no consistent effect.** M2: 0.980 vs 0.977 (within sd); M1: 0.953 vs 0.961 (lower).
6. **Interior vs boundary.** All models score 0.957-0.990 on interior patches but 0.80-0.95 on boundary patches (n ~ 62, so this column is noisy; one patch moves it by ~1-2 points). Best boundary F1: M2_cnn_k1 (0.945). Seed ensembling adds 0-1.4 points for the deep models (best: R18_scratch_delta 0.986, M2_cnn_k1 0.985).
7. These are rule-based weak labels (Open Buildings Temporal + JRC GSW, see §1), not Dynamic World classes; a high score shows agreement with the rule, not necessarily correct change detection. §4c answers that with human labels.

Milestone numbers are **not** directly comparable: this repo uses a new split with a leakage buffer.

## 4b. Cross-city test: Vientiane, human labels (3 seeds)

Phnom Penh-trained models (no Vientiane training data) on **285 human-labelled Vientiane patches**, now with **3 seeds per model** (seed 0 from `artifacts/`, seeds 1–2 retrained 2026-12-05 with identical code and data, weights of every seed saved). Details and all numbers: [`results/vientiane_multiseed/README.md`](results/vientiane_multiseed/README.md), [`results/vientiane_multiseed/METRICS.md`](results/vientiane_multiseed/METRICS.md); the original single-seed analysis (rule-vs-human QC) stays in [`results/vientiane/README.md`](results/vientiane/README.md). CI = 95 % cluster bootstrap over 95 spatial blocks (8 × 8 patches), as in §4c.

| Model | F1 per seed (s0 / s1 / s2) | Mean ± sd | 3-seed ens. F1 [95 % CI] | Ens. F1 vs weak rule |
|---|---|---|---|---|
| weak-label rule itself | – | – | 0.862 [0.814, 0.905] | – |
| `M2_cnn_k3_delta` | 0.759 / 0.775 / 0.759 | 0.764 ± 0.009 | **0.805** [0.746, 0.853] | 0.897 |
| `M2_cnn_k5_delta` | 0.769 / 0.763 / 0.804 | 0.779 ± 0.022 | 0.797 [0.739, 0.846] | 0.896 |
| `R18_scratch_delta` | 0.722 / 0.777 / 0.755 | 0.751 ± 0.028 | 0.787 [0.729, 0.836] | 0.819 |
| `M2_cnn_k1_delta` | 0.669 / 0.760 / 0.776 | 0.735 ± 0.057 | 0.760 [0.696, 0.815] | 0.801 |
| `R18_ssl4eo_delta` | 0.785 / 0.734 / 0.714 | 0.744 ± 0.037 | 0.752 [0.689, 0.803] | 0.836 |
| `Presto_scratch` | 0.616 / 0.714 / 0.743 | 0.691 ± 0.067 | 0.707 [0.647, 0.757] | 0.765 |
| `M2_cnn_k1` | 0.752 / 0.688 / 0.672 | 0.704 ± 0.042 | 0.693 [0.625, 0.753] | 0.760 |
| `Presto_pretrained` | 0.707 / 0.684 / 0.685 | 0.692 ± 0.013 | 0.689 [0.613, 0.755] | 0.754 |
| `M1_gru` | 0.701 / 0.533 / 0.542 | 0.592 ± 0.094 | 0.609 [0.535, 0.675] | 0.661 |
| `M0_hgb` | 0.574 / 0.574 / 0.574 | 0.574 ± 0.000 | 0.574 [0.514, 0.630] | 0.624 |
| `M1_gru_delta` | 0.511 / 0.648 / 0.512 | 0.557 ± 0.079 | 0.547 [0.470, 0.617] | 0.602 |
| `M0_rf` | 0.472 / 0.491 / 0.499 | 0.487 ± 0.014 | 0.488 [0.415, 0.555] | 0.538 |

- **Seed variance is large across cities.** In-domain the seed sd is ≤ 0.006 (§4); on Vientiane it reaches 0.094 (`M1_gru`, seed range 0.168). Single-seed rankings in the earlier version of this section were therefore not reliable; comparisons below use 3-seed ensembles with paired block bootstrap.
- **Spatial CNNs transfer better than hand-crafted features and the temporal-only GRU** (robust): `M2_cnn_k1` − `M0_hgb` +0.119 [+0.045, +0.192], `M2_cnn_k1` − `M1_gru` +0.084 [+0.020, +0.154]; `M1_gru` − `M0_hgb` +0.036 [-0.037, +0.109] is not significant.
- **Pretraining does not help transfer** (revises the single-seed claim 0.785 vs 0.722): R18 SSL4EO − scratch -0.035 [-0.087, +0.015]; Presto pretrained − scratch -0.018 [-0.081, +0.042]. The seed-0 SSL4EO run was the luckiest of its three seeds.
- **Difference-from-first-year inputs: model-dependent** (revises "delta hurts transfer"): helps the CNN, `M2_cnn_k1_delta` − `M2_cnn_k1` +0.067 [+0.019, +0.122]; borderline harmful for the GRU, `M1_gru_delta` − `M1_gru` -0.062 [-0.119, +0.001].
- Context windows: `M2_cnn_k3_delta` − `M2_cnn_k1_delta` +0.045 [-0.006, +0.097], `M2_cnn_k5_delta` − `M2_cnn_k1_delta` +0.037 [-0.013, +0.090] (not significant / not significant; neighbours are zero-filled because the Vientiane export holds only the 285 QC patches).
- **No model beats the rule** (best ensemble `M2_cnn_k3_delta` 0.805 vs rule 0.862). On the rule-vs-human disagreements the ensembles side with the rule 24–34 times vs with the human 5–15 times: they learned the rule. For `M2_cnn_k3_delta` the gap splits into domain shift (PP weak ≈ 0.97 → Vientiane weak 0.897) and rule-vs-human label gap (→ 0.805 vs human).
- QC sample is stratified on the rule label and excludes 15 `unsure` patches; one annotator, blind to the rule label, **not adjudicated**. In Phnom Penh a second annotator resolved 17 of 23 first-pass rule-vs-human disagreements in favour of the rule (§4c, not blind), so the Vientiane rule-vs-human gap (0.862) may be partly annotation noise.

## 4c. In-domain test: Phnom Penh gold set, human labels

150 test-split patches, stratified on weak label × boundary/interior, from 15 spatial blocks. **Two annotators:**
annotator 1 labelled all 150 blind to the rule; annotator 2 re-labelled the 23 patches where annotator 1 disagreed
with the rule, i.e. chose a different class (not blind to the rule; 17 changed to the rule label, 2 to `drop`, 1 to a
third class, 3 kept). The 4 patches annotator 1 marked `drop` were not reviewed.
`label_final` = annotator 2 on those 23, annotator 1 elsewhere; 144 scored (6 `drop`). Details, files and all
tables: [`results/gold_pp/README.md`](results/gold_pp/README.md), [`results/gold_pp/METRICS.md`](results/gold_pp/METRICS.md);
reproduce with `python scripts/gold_eval.py`. CI = 95 % cluster bootstrap over blocks. In the gold set, *boundary* =
at least one of the 8 neighbours has a different label (stratification flag), not the ≥ 50 % definition of §2.

| Model (3-seed ensemble) | Macro-F1 vs `label_final` [95 % CI] | Interior / boundary | On the 4 rule ≠ human patches: agrees with rule / human |
|---|---|---|---|
| **weak-label rule (v3)** | **0.972** [0.936, 0.993] | 0.972 / 0.972 | – |
| `M2_cnn_k1`, `M2_cnn_k1_delta`, `R18_scratch_delta`, `Presto_pretrained` | 0.958 (CIs ≈ [0.92, 0.99]) | 0.97–0.99 / 0.93–0.94 | 3–4 / 0–1 |
| `M1_gru`, `M2_cnn_k3_delta`, `R18_ssl4eo_delta` | 0.950–0.951 | 0.97–0.99 / 0.92–0.93 | 3 / 1 |
| `M0_hgb` | 0.944 [0.901, 0.969] | 0.99 / 0.90 | 3 / 1 |
| `M2_cnn_k5_delta`, `Presto_scratch`, `M0_rf`, `M1_gru_delta` | 0.930–0.937 | 0.96–0.97 / 0.90 | 3–4 / 0–1 |

- **The rule is accurate on the patches it keeps** (4 disagreements in 144). Weak-label test F1 (0.95–0.98, §4)
  is therefore a reasonable proxy for human-label F1 on this subset.
- **No model beats the rule**, and in-domain the models are statistically indistinguishable (overlapping CIs).
  On the 4 patches where rule and final label disagree, the models agree with the rule on 3–4 (small n).
- **Sensitivity (annotator 1 only, blind, single annotator):** rule 0.841, models 0.807–0.827, 23 disagreements
  (METRICS.md §3; 146 scored patches vs 144). The rule stays above every model. Annotator 2 (not blind to the
  rule) sided with the rule on 17 of the 23 first-pass disagreements, which is where the ~0.13 difference comes from.
- **Caveat:** only disagreements were re-reviewed, so errors shared by the rule and annotator 1 would not be found;
  the 0.972 may be optimistic. The sample excludes the 42 % of patches the rule drops.
- **Remaining failure mode:** land reclamation / lake and river-bank infill (3 gold patches dropped as out of
  taxonomy; Q101 reclaimed then built, rule: seasonal water), small shoreline / water changes (Q010, Q037), and one
  new-construction patch the rule calls stable (Q046).

## 4d. Label-cleaning retrain (v4 labels)

[`labels/02_make_labels_v4.py`](labels/02_make_labels_v4.py) tightens the permanent-water test and drops suspected
lake infill. Result (checked on the full feature export): no kept patch changes class, **360 more patches are dropped** (3731 → 3371,
[`labels/v4_drop_ids.txt`](labels/v4_drop_ids.txt)); test blocks unchanged (v4 split: train 2202 / val 452 /
test 519 / buffer 198). Retrained M0_hgb, M2_cnn_k1_delta, Presto_pretrained × 3 seeds (SageMaker job
`labelsv4-1130-220049`, data channel `raw_v4/`).

| On the 144 gold patches (`label_final`) | M0_hgb | M2_cnn_k1_delta | Presto_pretrained |
|---|---|---|---|
| trained on v3 | 0.944 | 0.958 | 0.958 |
| trained on v4 | 0.944 | 0.936 | 0.943 |
| Δ [paired block-bootstrap 95 % CI] | +0.000 [−0.030, 0.032] | −0.022 [−0.057, 0.000] | −0.014 [−0.054, 0.016] |

**No gain, if anything slightly worse.** On the 14 gold patches that v4 drops, the v4-trained models score lower
than the v3-trained ones (0.59 → 0.44–0.54). The v3 label of these 14 matches label_final on 12 but annotator 1
on only 5 (7 were resolved to the rule by the non-blind annotator 2), so whether v4 removed noise or useful
examples cannot be settled here; what is clear is that it brought no gain. The v4 rule's own 0.984 is on the 130 patches it keeps (90 % coverage), i.e.
abstention, not better labels. Disclosure: the v4 permanent-water threshold (0.7) was chosen after inspecting
first-pass gold-set disagreements. Weak-label test scores of v4 runs (0.97–0.99) are on a smaller test set (519)
and are not comparable to §4.

## 5. Reproduce

### Option A — any machine with a GPU

```bash
pip install torch torchvision scikit-learn pandas einops
# put the s2 zips (or loose .npy files) and labels.csv in data/raw/
python src/run_all.py --raw data/raw --out runs/local --work /tmp/work            # everything, 3 seeds
python src/run_all.py --raw data/raw --out runs/local --only M2_cnn_k1 --seeds 0   # a single model
python src/run_all.py --raw data/raw --out runs/smoke --smoke 1                    # 400 patches, 1 epoch
python scripts/summarize.py runs/local
python scripts/gold_eval.py                                                        # gold-set tables (§4c, §4d)
```

Runs are resumable: anything already in `<out>/results.jsonl` is skipped. Needs ≈ 8 GB RAM (all 3731 patches are held
in memory). The SSL4EO weights are downloaded from Hugging Face on first use; Presto weights ship in
`src/presto_default_model.pt` (MIT licence, from [nasaharvest/presto](https://github.com/nasaharvest/presto)).

v4 labels = v3 `labels.csv` with the ids in `labels/v4_drop_ids.txt` set to `drop` (identical to running
`labels/02_make_labels_v4.py` on the feature export).

### Option B — AWS SageMaker (what we used)

One `ml.g5.xlarge` (A10G 24 GB), PyTorch 2.5.1 DLC, on-demand ≈ $1.41/h.

```bash
# in AWS CloudShell (us-west-2)
aws s3 cp <zips + labels.csv> s3://<bucket>/raw/
tar czf cs230_code.tar.gz -C src . && aws s3 cp cs230_code.tar.gz s3://<bucket>/code/
python3 aws/launch.py full 20 seeds=0,1,2      # job name prefix, max hours, hyper-parameters → run_all.py args
aws/mon.sh <job-name> 40                       # status + last log lines
aws s3 sync s3://<bucket>/runs/full/ckpt/ results/   # results are checkpointed to S3 continuously
```

Edit the bucket / role ARN at the top of `aws/launch.py`. A role with `AmazonSageMakerFullAccess` and S3 access is
required. The v4 run used a copy of `launch.py` whose data channel points at `s3://<bucket>/raw_v4/` (same zips,
v4 `labels.csv`); its outputs are in `s3://<bucket>/runs/labelsv4/ckpt/`.

## 5b. Evaluate on a new, human-labelled dataset

`artifacts/` holds everything needed for inference: `norm_stats.json` (the exact normalisation used in
training), seed-0 weights of every deep model (`*_s0.pt`), the refitted M0 baselines (`M0_*.joblib`) and
`export_selfcheck.json` (re-predicting the original test split with these files reproduces the training-time
probabilities).

New data must use the same export: `<prefix>_{col}_{row}.npy`, `int16 (72, 8, 32, 32)`, same channels and
scaling, 72 monthly composites starting in **January**. The 3 × 3 / 5 × 5 models also need the neighbouring
patches in the same folder (missing neighbours are zero-filled).

```bash
# gold.csv: patch_id,label[,lat,lon]   label ∈ stable|seasonal|urban (other values, e.g. uncertain, are not scored)
python src/predict.py predict --data new_patches/ --labels gold.csv --artifacts artifacts --out eval_gold
# -> eval_gold/METRICS.md (macro-F1 + bootstrap CI, per-class F1, confusion), preds_<model>.csv

# or on SageMaker (upload new_patches/ incl. gold.csv to s3://<bucket>/gold/)
python3 aws/launch_any.py gold 1 predict.py ml.g5.2xlarge \
    new=s3://<bucket>/gold/ artifacts=s3://<bucket>/runs/export/ckpt/ -- mode=predict labels=gold.csv out=/opt/ml/checkpoints
```

If the gold patches are a subset of the original 3731, no inference is needed: join `gold.csv` with
`results/preds/<run>.csv` on `patch_id` (this also gives all 3 seeds). Only patches in the **test** split
(`results/split.csv`) give an unbiased score.

`artifacts/` is regenerated with `python src/predict.py export --raw data/raw --weights results/checkpoints
--out artifacts`.

## 6. Repository layout

```
src/
  run_all.py          experiment runner (data → split → all models → metrics → summary)
  predict.py          export inference artifacts / evaluate saved models on new labelled patches
  vt_seeds.py         SageMaker wrapper: train extra seeds (all weights saved) + score Vientiane per seed (§4b)
  data.py             patch loading, cloud filling, neighbour windows, spatial split, M0 features
  models.py           GRU, CNN + temporal Transformer, ResNet-18 (SSL4EO), Presto classifier
  presto_vendor.py    single-file Presto (MIT, nasaharvest/presto)
  presto_default_model.pt
labels/
  01_label_features.js    GEE export of per-patch rule features (Open Buildings, JRC, Hansen/GLCLU)
  02_make_labels_v3.py    weak-label rule used for every run in §4 / §4b / §4c
  02_make_labels_v4.py    revised rule (§4d)
  v4_drop_ids.txt         the 360 patches v4 drops in addition to v3
aws/                  SageMaker launch + monitor scripts
scripts/
  summarize.py        results.jsonl → summary.csv + RESULTS.md
  gold_eval.py        gold-set evaluation → results/gold_pp/METRICS.md
  vientiane_multiseed_eval.py  3-seed Vientiane tables, block-bootstrap CIs, paired diffs (§4b)
sync_results.sh      pull latest results/logs/weights from S3 and rebuild RESULTS.md
results/
  results.jsonl       one line per run: config, val/test metrics, confusion matrix
  summary.csv         per-model aggregates over seeds
  RESULTS.md          human-readable table
  split.csv           exact train/val/test/buffer assignment
  preds/<run>.csv     class probabilities for every patch
  log.txt             training log (per-epoch loss / val F1)
  checkpoints/        seed-0 model weights (.pt)
  vientiane/          cross-city human-label test, seed 0 + rule-vs-human QC analysis
  vientiane_multiseed/  3-seed Vientiane results: per-seed predictions, METRICS.md, tables (§4b)
  gold_pp/            Phnom Penh gold set: labels, sampling key, predictions (v3 / v4), metrics (§4c, §4d)
  compute/            GPU time and cost per SageMaker job and per run; cost of a tuning grid
artifacts/            inference bundle: norm_stats.json, *_s0.pt, M0_*.joblib, export_selfcheck.json
```

## 7. Known limitations / next steps

- **Coverage, not accuracy, is the main gap.** The rule is accurate on the patches it keeps (0.972), but it drops
  42 % of the city (2669 patches), and neither the gold set nor the test metrics cover them. Next: human labels on a
  sample of rule-`drop` patches, to measure how the models behave where no weak label exists.
- Land reclamation / lake and river-bank infill is common along Phnom Penh's water bodies but has no class; a fourth
  class (or explicit exclusion) is needed.
- Gold set: 150 patches from 15 blocks; annotator 2 reviewed only the 23 rule-vs-annotator-1 disagreements and was
  not blind to the rule, so rule accuracy may be overestimated. A blind second pass on a sample of agreements would
  bound this.
- Vientiane (§4b): single annotator, not adjudicated. Cross-city seed variance is large (sd up to 0.09), so 3 seeds is a minimum; more seeds would tighten the model comparisons.
- Dropping suspicious patches with the v4 rule brought no gain (3 models, 144 gold patches); improving the model
  likely needs correct labels for the hard cases rather than fewer labels.
- Context-window models see zero-filled `drop` neighbours; exporting all 6400 patches would fix this.
- Single spatial split; block-level cross-validation would give tighter uncertainty.
- Year range (2017–2022) inferred from `onset_year` and the export file names; confirm with the data owner.
