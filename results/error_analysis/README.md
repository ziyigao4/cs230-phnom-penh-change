# Error analysis

All numbers come from [`scripts/error_analysis.py`](../../scripts/error_analysis.py) → [`TABLES.md`](TABLES.md)
(run from the repo root, ~10 s, no raw imagery needed). `seasonal` = seasonal water.

**Question.** §4–4d report *how well* each model does. This section asks *where and why* the models are wrong,
on all three evaluation sets, and what that implies for the next step:

| Set | n | Labels | Predictions used |
|---|---|---|---|
| PP test split | 614 | weak (rule v3) | 12 models × 3-seed ensemble (`results/preds/`) |
| PP gold set | 144 | human (`label_final`) | 12 models × 3-seed ensemble |
| Vientiane | 285 | human (1 annotator) | 12 models, seed 0 |

Conventions: an error is counted per model ensemble; "pooled" = summed over the 12 models (203 errors on the test
split). A patch is **hard** if ≥ 6 of 12 ensembles get it wrong. `n_drop_nb` = how many of a patch's 8 grid
neighbours the rule dropped (not among the 3731 labelled patches). Note that `nb_diff` (the §2 boundary measure)
ignores drop neighbours, so a patch surrounded by drops counts as *interior* there.

---

## 1. Where the gaps are (bias / variance / label gap / domain shift)

Macro-F1, condensed from TABLES.md §1. Reference: rule vs human = 0.972 (PP gold), 0.862 (Vientiane).

| Model | train | val | test (ens) | PP gold | VT weak | VT human | train − val | PP → VT (weak) | VT weak → human |
|---|---|---|---|---|---|---|---|---|---|
| `M0_hgb` | 1.000 | 0.955 | 0.963 | 0.944 | 0.624 | 0.574 | 0.045 | 0.339 | 0.050 |
| `M1_gru` | 0.990 | 0.943 | 0.967 | 0.951 | 0.762 | 0.701 | 0.047 | 0.198 | 0.062 |
| `M2_cnn_k1` | 0.987 | 0.975 | 0.985 | 0.958 | 0.825 | 0.752 | 0.012 | 0.155 | 0.073 |
| `R18_ssl4eo_delta` | 0.987 | 0.964 | 0.978 | 0.950 | 0.867 | 0.785 | 0.023 | 0.107 | 0.081 |
| `Presto_pretrained` | 0.993 | 0.971 | 0.973 | 0.958 | 0.801 | 0.707 | 0.021 | 0.167 | 0.094 |

- **Variance is small for the deep models** (train − val 0.002–0.023 for M2 / R18 / Presto) and larger for
  M0 / M1 (0.036–0.050; M0 train is an in-sample fit). More capacity or regularisation is not where the gains are.
- **In Phnom Penh the models are already close to the rule** (gold 0.930–0.958 vs rule 0.972), and the gold
  errors split about half / half into errors inherited from the rule and the models' own errors (§3).
- **Across cities the domain-shift term is the largest** (PP → VT on weak labels: 0.10–0.44), followed by the
  rule-vs-human gap (up to 0.097). For the best transfer models the two are about the same size (§4).

---

## 2. Phnom Penh test split (weak labels)

### 2.1 Errors are few, shared, and concentrated

- 557 of 614 test patches are right for **all 12 models**; 57 are wrong for at least one.
- **12 hard patches carry 56 % of all 203 model errors**; 2 are wrong for all 12 models.
- Errors are spatially clustered: block 201 (23 patches) alone has 28 % of all errors; three blocks (201, 700,
  803; 86 patches = 14 % of the test split) have 54 %; three blocks have none
  ([`fig_test_error_map.png`](fig_test_error_map.png)).
- **Confusions are only ever with `stable`**: seasonal → stable 36 %, stable → seasonal 34 %,
  urban → stable 20 %, stable → urban 9 %; seasonal ↔ urban never happens (0 of 203).

![error map](fig_test_error_map.png)

### 2.2 Errors sit at the rule's decision thresholds

![slices](fig_test_error_slices.png)

| Weak label / rule reason | n | error rate (mean of 12) | share of errors |
|---|---|---|---|
| seasonal, wet + dry in **6 of 6** years | 142 | **0.0 %** | 0 % |
| seasonal, 5 of 6 years | 55 | 3.5 % | 11 % |
| seasonal, **4 of 6** years (the rule's minimum) | 52 | **8.2 %** | 25 % |
| stable, permanent water | 153 | 3.5 % | 32 % |
| stable, no change | 126 | 1.7 % | 12 % |
| urban | 86 | 3.9 % | 20 % |

No model makes a single error on 6-of-6-year seasonal water, while the 4-of-6-year patches (exactly at the
`≥ 4 years` threshold) have the highest error rate. The same pattern shows on the gold set, where the rule
features are available: the urban patches the models miss have a building increase right at the 10 pp threshold
(Q128: +10.1 pp, Q024: +11.0 pp; §3). Urban onset year shows no clear trend (n = 2–33 per year).

### 2.3 "Isolated" patches, not only boundary patches

| | n | error rate | share of errors |
|---|---|---|---|
| neither boundary nor isolated | 481 | **0.7 %** | 21 % |
| isolated only (≥ 5 of 8 neighbours dropped, `nb_diff` < 0.5) | 71 | 8.7 % | 36 % |
| boundary only (`nb_diff` ≥ 0.5) | 39 | 11.3 % | 26 % |
| both | 23 | 12.0 % | 16 % |

- Error rate rises with the number of dropped neighbours: 0.2 % with none, 9.5 % with 5–8 (TABLES.md).
- The §2 boundary flag misses half of this: **4 of the 12 hard patches have `nb_diff` = 0 and count as
  interior**, because all their labelled neighbours agree although most neighbours were dropped (50 of the 429
  "interior" patches have ≥ 5 dropped neighbours).
- With a drop-aware definition (*hard context* = boundary **or** isolated: 133 patches, 22 %), these patches hold
  **79 % of all errors**. On the other 481 patches every deep model scores 0.977–1.000, and fixing only the
  hard-context errors would lift M2_cnn_k1_delta from 0.980 to 0.996.

Interpretation: a dropped neighbour means the rule found that area ambiguous (partial growth, one-off flood). The
model sees part of that ambiguous surrounding inside its own 320 m patch, while the rule, for the patch itself,
only just cleared a threshold. These errors are where the weak label is least trustworthy, not necessarily where
the model is wrong (see Q046 in §3).

### 2.4 Error categories and ceiling

Fix one category at a time and recompute test macro-F1 (TABLES.md §2):

| Category (weak label of the misclassified patch) | pooled errors | M0_hgb | M2_cnn_k1_delta | Presto_pretrained |
|---|---|---|---|---|
| current F1 | 203 | 0.963 | 0.980 | 0.973 |
| A. weak seasonal water (4–5 of 6 yrs) → stable | 74 (36 %) | 0.976 | 0.987 | 0.978 |
| B. permanent water → seasonal | 64 (32 %) | 0.973 | 0.982 | 0.981 |
| D. new urban → stable | 40 (20 %) | 0.973 | 0.982 | 0.984 |
| C. no-change land → seasonal / urban | 25 (12 %) | 0.967 | 0.987 | 0.977 |
| *(overlaps all)* any error on a hard-context patch | 160 (79 %) | 0.987 | 0.996 | 0.994 |

No single category is worth more than ~1 point for the best models; the shared factor is context (isolated /
boundary), not class.

### 2.5 What the 12 hard patches are

| Patch | Weak label (reason) | Models say | Block | Gold set | Likely cause |
|---|---|---|---|---|---|
| 1515_3965, 1516_3965, 1517_3966, 1522_3966 | seasonal (4–5 / 6 yrs) | stable | 201 | 1517_3966 = Q045: **seasonal** (rule right) | weak seasonal water, isolated (5–6 drop nb) → **model error** |
| 1567_3979 | seasonal (4 / 6) | stable | 803 | Q014: **seasonal** (rule right) | same → **model error** |
| 1523_4004 | urban (onset 2019) | stable | 306 | Q128: **urban** (rule right) | densification of an already built patch (34 % → 44 % building fraction, just over the 10 pp threshold), all 8 neighbours dropped → **model error** |
| 1538_3988 | stable (no change) | urban | 404 | Q046: **urban** (rule wrong) | new buildings below the rule's threshold → **weak-label error, models right** |
| 1557_3954 | seasonal (4 / 6) | stable | 700 | Q148: **drop** (sub-threshold mixed change) | ambiguous, not scorable |
| 1570_4022, 1569_4023 | stable (permanent water) | seasonal | 808 | not in gold; 2–3 patches north are Q101 (reclaimed, now built) and Q031 (annotators split urban / seasonal) | suspected reclamation / shoreline → **check, possibly label noise** |
| 1559_3960 | stable (permanent water) | seasonal | 700 | not in gold; same block as reclamation patch Q146 | suspected reclamation → **check** |
| 1556_3955 | urban (onset 2021) | stable | 700 | not in gold | late onset, boundary → **check** |

Of the 6 hard patches that have a human label, **3 are model errors, 1 is a weak-label error the models fix, 1 is
unscorable**; the 3 permanent-water ones without a label sit in the same blocks as known reclamation patches. The 4 unlabelled
hard patches are the best candidates for the next labelling batch (full list:
[`test_patch_errors.csv`](test_patch_errors.csv)).

**Hypothesis for category A (untested, needs the raw patches):** the rule gets seasonal water from JRC monthly
water (Landsat), while our S2 input forward/backward-fills cloudy months. Short wet-season inundation falls in
the cloudiest months, so the fill may erase it, leaving only S1. Check: S2 observation count (channel 6) and
S1 VV in Aug–Oct for the category-A patches vs 6-of-6-year patches; if S2 is mostly filled there, weight S1 more
or mask filled months instead of filling them.

### 2.6 Seed instability and confidence

- **Deep-model errors are largely seed noise.** For M2 / R18, 42–68 % of per-seed errors fall on patches
  where the 3 seeds disagree, and only 4–10 patches are wrong for all 3 seeds. For M0 / M1 the share is 0–36 %
  and 16–24 patches are wrong on every seed (systematic). This is why seed ensembling helps the deep models
  (§4: +0–1.4 points) and not M0.
- **In Phnom Penh the models know when they are unsure.** ECE 0.03–0.08; the median confidence of an error is
  0.61–0.85 for every model except M0_hgb (0.96). Abstaining on the 10 % least confident patches lifts
  test F1 to 0.986–0.999 and gold F1 to 0.961–0.984.

![confidence](fig_confidence.png)

---

## 3. Phnom Penh gold set (human labels)

Each model error vs `label_final` is either **inherited** (the rule is wrong and the model agrees with the rule)
or **own** (the rule is right, the model is wrong):

| | errors | inherited | own | F1 if own errors fixed | F1 if inherited fixed |
|---|---|---|---|---|---|
| best 4 (M2_cnn_k1, M2_cnn_k1_delta, R18_scratch_delta, Presto_pretrained) | 6 each | 3–4 | 2–3 | 0.972–0.979 | 0.979–0.986 |
| all 12 pooled | 91 | 39 (43 %) | 52 (57 %) | – | – |

![gold](fig_gold_feature_space.png)

- **Inherited** (39): Q010, Q037, Q101 (all 12 models follow the rule) and Q046 (3 models). Two of these are
  water-edge cases the class set handles poorly (Q037 shoreline, Q101 reclaimed then built), so this part cannot
  be fixed with more weak-label training.
- **Own** (52): 44 of them on six patches, and these match the test-split categories exactly: weak seasonal
  water on isolated / boundary patches (Q045, Q014, Q062; all 4-of-6-year) and urban growth near the 10 pp threshold (Q128 densification of a 34 %
  built patch, Q024, Q150). Q128 and Q045 have 8 and 6 dropped neighbours.
- **Q046 is the one case where the models beat the rule**: 9 of 12 ensembles say urban (new buildings that the
  rule's +2.9 pp misses), and the human agrees.

---

## 4. Vientiane (cross-city, human labels)

![vientiane](fig_vientiane_decomposition.png)

| Model | F1 vs human | errors | inherited (rule wrong, model = rule) | transfer (rule right, model wrong) | F1 if transfer fixed |
|---|---|---|---|---|---|
| `R18_ssl4eo_delta` | 0.785 | 61 | 30 | 29 | 0.888 |
| `M2_cnn_k5_delta` | 0.769 | 67 | 33 | 34 | 0.884 |
| `M2_cnn_k1` | 0.752 | 72 | 30 | 42 | 0.894 |
| `Presto_pretrained` | 0.707 | 85 | 33 | 51 | 0.880 |
| `M1_gru` | 0.701 | 87 | 28 | 58 | 0.898 |
| `M2_cnn_k1_delta` | 0.669 | 90 | 18 | 71 | 0.934 |
| `M0_hgb` | 0.574 | 122 | 26 | 92 | 0.894 |

- **The inherited part is nearly constant (18–33 errors) across models; the transfer part is what separates
  them** (29–123). For the best three models the two are about equal, so beyond this point better *labels*
  matter as much as better *transfer*.
- **Transfer errors are mostly missed change:** urban → stable and seasonal → stable dominate for the deep
  models (e.g. Presto_pretrained: 38 urban → stable; M2_cnn_k1: 25). M0_hgb instead over-calls seasonal water
  (47 stable → seasonal).
- **The delta inputs and Presto_scratch collapse to `stable`**: they predict stable for 184 / 179 of 285 patches
  (human: 110). Their higher "agrees with the human where the rule is wrong" counts in the Vientiane README (20 / 16)
  come almost entirely from this bias: 15 of those patches are rule-seasonal / human-stable for each, i.e. the
  model says stable everywhere, not that it judges better. This is consistent with the README hypothesis that the
  first-year baseline differs between cities (untested).
- **Under shift the models are confidently wrong.** ECE 0.09–0.35 (PP: 0.03–0.08); the median confidence of
  an error is 0.75–0.97 for every model except M0_rf; dropping the 10 % least confident patches changes F1 by
  −0.002 to +0.046. Confidence-based abstention, which works well in Phnom Penh, does not carry over.

---

## 5. Summary and what to do next

1. **In-domain, the remaining errors are concentrated, not random**: 12 patches hold 56 % of errors, and
   22 % of the test split (boundary or isolated by dropped neighbours) holds 79 %. They are near the rule's
   thresholds (4-of-6-year seasonal water, +10 pp buildings) and next to areas the rule dropped.
2. **About half of the human-label errors in Phnom Penh are inherited from the rule** and cannot be fixed by
   fitting the weak labels better; the other half is weak seasonal water and threshold urban growth.
3. **Cross-city, transfer errors dominate for most models**, and the models are overconfident there.
4. Concrete next steps, in order of expected value:
   - Label the 4 unlabelled hard patches and a sample of isolated / boundary patches (they are both the
     models' and the rule's weak spot).
   - Report test F1 with a drop-aware boundary definition (`n_drop_nb ≥ 5` or `nb_diff ≥ 0.5`); the current
     interior / boundary split understates where errors are.
   - Check the cloud-fill hypothesis for weak seasonal water (§2.5).
   - Use confidence-based abstention in Phnom Penh (calibrated), but not as a safeguard for new cities.
   - Prefer seed ensembles for deep models (their errors are mostly seed noise).

**Limitations.** Test-split errors are against weak labels, so an "error" may be a label error (Q046 shows
this happens). Gold: 144 patches from 15 blocks, only disagreements re-reviewed (see §4c). Vientiane: single
seed, one annotator, stratified on the rule label. The hypotheses in §2.5 and §4 need the raw patches to test.
