"""Evaluate the weak-label rule and all models on the Phnom Penh gold set (human labels).

Run from the repo root:   python scripts/gold_eval.py
Writes results/gold_pp/METRICS.md, gold_main_table.csv, gold_v3_vs_v4.csv, gold_annotator1_sensitivity.csv

Class names: `seasonal` in code/files = "seasonal water" (recurrent wet-season inundation, from JRC monthly water).

Inputs (all in the repo):
  results/gold_pp/gold_pp150_labels.csv          label_final (primary) and label_annotator1 (first pass)
  results/gold_pp/gold_pp150_sampling_key.csv    stratum, inclusion weight, spatial block, v3 weak label + reason
  results/gold_pp/gold_pp150_preds_labelsv3.csv  class probabilities, 12 models x 3 seeds, trained on v3 labels
  results/gold_pp/gold_pp150_preds_labelsv4.csv  same, 3 models x 3 seeds, trained on v4 labels
  labels/v4_drop_ids.txt                         the 360 patches that v4 drops in addition to v3

Labelling protocol
  * Annotator 1 labelled all 150 patches blind to the rule label (label_annotator1).
  * Annotator 2 re-labelled every patch where annotator 1 disagreed with the rule (23 patches), not blind to the
    rule label. label_final = annotator 2 on those 23, annotator 1 elsewhere. Agreements were not re-reviewed,
    so rule accuracy under label_final may be overestimated; label_annotator1 is reported as a sensitivity check.

Protocol
  * Scored set: gold patches whose label is not 'drop' (144 for label_final). Models cannot abstain, so every
    model comparison uses all scored patches.
  * macro-F1 over the 3 classes. 'F1_w' re-weights each patch by 1 / inclusion probability (stratified sample
    -> estimate for the whole 614-patch test split).
  * 95% CI: cluster bootstrap over the 15 spatial blocks (2000 resamples, seed 0). Differences between two
    prediction sets use the same resamples (paired).
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(ROOT, "results", "gold_pp")
C = ["stable", "seasonal", "urban"]
ORDER = ["M0_rf", "M0_hgb", "M1_gru", "M1_gru_delta", "M2_cnn_k1", "M2_cnn_k1_delta", "M2_cnn_k3_delta",
         "M2_cnn_k5_delta", "R18_scratch_delta", "R18_ssl4eo_delta", "Presto_scratch", "Presto_pretrained"]

gold = pd.read_csv(f"{G}/gold_pp150_labels.csv")
key = pd.read_csv(f"{G}/gold_pp150_sampling_key.csv")
v4_drop = set(open(os.path.join(ROOT, "labels", "v4_drop_ids.txt")).read().split())
ALL = key.merge(gold[["qc_id", "label_final", "label_annotator1", "reviewed_by_annotator2"]], on="qc_id")
ALL["rule_v4"] = np.where(ALL.patch_id.isin(v4_drop), "drop", ALL.weak_label)


def f1(yy, pp, ww=None):
    ww = np.ones(len(yy)) if ww is None else ww
    s = 0.0
    for c in range(3):
        tp = ww[(pp == c) & (yy == c)].sum(); fp = ww[(pp == c) & (yy != c)].sum(); fn = ww[(pp != c) & (yy == c)].sum()
        s += 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0
    return s / 3


def setup(label_col):
    d = ALL[ALL[label_col] != "drop"].reset_index(drop=True)
    rng = np.random.default_rng(0)
    blk = d.block.values
    ub = np.unique(blk)
    idx = {b: np.where(blk == b)[0] for b in ub}
    boot = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(2000)]
    return d, d[label_col].map(C.index).values, boot


def ci(boot, fn):
    v = np.array([fn(ii) for ii in boot])
    return f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"


def load(path, d):
    P = pd.read_csv(path)
    out = {}
    for m in P.model.unique():
        q = P[P.model == m]
        seeds, acc = [], 0
        for s in sorted(q.seed.unique()):
            x = q[q.seed == s].set_index("patch_id").loc[d.patch_id, ["p_stable", "p_seasonal", "p_urban"]].values
            seeds.append(x.argmax(1)); acc = acc + x
        out[m] = dict(seeds=seeds, ens=(acc / len(seeds)).argmax(1))
    return out


def main_table(label_col):
    d, y, boot = setup(label_col)
    w = d.weight.values; bd = d.boundary.astype(bool).values
    r3 = d.weak_label.map(C.index).values; err = r3 != y
    P3 = load(f"{G}/gold_pp150_preds_labelsv3.csv", d)
    rows = [dict(model="weak-label rule (v3)", F1=f1(y, r3), F1_w=f1(y, r3, w), CI=ci(boot, lambda ii: f1(y[ii], r3[ii])),
                 interior=f1(y[~bd], r3[~bd]), boundary=f1(y[bd], r3[bd]), seeds="", follows_rule="", follows_gold="")]
    for m in ORDER:
        e = P3[m]["ens"]; sf = [f1(y, s) for s in P3[m]["seeds"]]
        rows.append(dict(model=m, F1=f1(y, e), F1_w=f1(y, e, w), CI=ci(boot, lambda ii: f1(y[ii], e[ii])),
                         interior=f1(y[~bd], e[~bd]), boundary=f1(y[bd], e[bd]),
                         seeds=f"{np.mean(sf):.3f} ± {np.std(sf, ddof=1):.3f}",
                         follows_rule=str(int(((e == r3) & err).sum())), follows_gold=str(int(((e == y) & err).sum()))))
    return d, y, boot, r3, err, P3, pd.DataFrame(rows)


# ---------------------------------------------------------------- 1. main table on label_final
d, y, boot, r3, err, P3, main = main_table("label_final")
main.round(4).to_csv(f"{G}/gold_main_table.csv", index=False)

# ---------------------------------------------------------------- 2. labelling: annotator 1 vs annotator 2 vs rule
rev = ALL[ALL.reviewed_by_annotator2]
def change(r):
    if r.label_final == r.label_annotator1: return "kept annotator-1 label"
    if r.label_final == "drop": return "changed to drop"
    if r.label_final == r.weak_label: return "changed to the rule label"
    return "changed to a third class"
review = rev.apply(change, axis=1).value_counts().rename_axis("annotator 2 decision").reset_index(name="n")
confusion = pd.crosstab(d.weak_label.rename("rule v3"), d.label_final.rename("label_final"))
by_stratum = d.assign(ok=r3 == y).groupby("stratum").ok.agg(n="size", agreement="mean").round(3)
by_reason = d.assign(ok=r3 == y).groupby("reason").ok.agg(n="size", agreement="mean").round(3)
remaining = d[err][["qc_id", "patch_id", "weak_label", "reason", "label_final", "block"]]

# ---------------------------------------------------------------- 3. sensitivity: annotator-1 labels only
_, _, _, _, err1, _, sens = main_table("label_annotator1")
sens.round(4).to_csv(f"{G}/gold_annotator1_sensitivity.csv", index=False)

# ---------------------------------------------------------------- 4. v3 vs v4 labels (on label_final)
kept4 = (d.rule_v4 != "drop").values
r4 = np.where(kept4, d.rule_v4.map({c: i for i, c in enumerate(C)}).fillna(-1), -1).astype(int)
P4 = load(f"{G}/gold_pp150_preds_labelsv4.csv", d)
rows = [dict(model="rule v3", labels="v3", n=len(y), F1=f1(y, r3), CI=ci(boot, lambda ii: f1(y[ii], r3[ii]))),
        dict(model="rule v4 (abstains on its drops)", labels="v4", n=int(kept4.sum()), F1=f1(y[kept4], r4[kept4]),
             CI=ci(boot, lambda ii: f1(y[ii][kept4[ii]], r4[ii][kept4[ii]])))]
for m in sorted(P4):
    for tag, P in [("v3", P3), ("v4", P4)]:
        e = P[m]["ens"]; sf = [f1(y, s) for s in P[m]["seeds"]]
        rows.append(dict(model=m, labels=tag, n=len(y), F1=f1(y, e), CI=ci(boot, lambda ii: f1(y[ii], e[ii])),
                         seeds=f"{np.mean(sf):.3f} ± {np.std(sf, ddof=1):.3f}",
                         F1_on_v4_kept=f1(y[kept4], e[kept4]), F1_on_v4_dropped=f1(y[~kept4], e[~kept4]),
                         n_v4_dropped=int((~kept4).sum())))
    e3, e4 = P3[m]["ens"], P4[m]["ens"]
    rows.append(dict(model=m, labels="delta v4-v3", n=len(y), F1=f1(y, e4) - f1(y, e3),
                     CI=ci(boot, lambda ii: f1(y[ii], e4[ii]) - f1(y[ii], e3[ii]))))
v34 = pd.DataFrame(rows)
v34["n_v4_dropped"] = v34["n_v4_dropped"].map(lambda v: "" if pd.isna(v) else str(int(v))).astype(object)
v34.round(4).to_csv(f"{G}/gold_v3_vs_v4.csv", index=False)


# ---------------------------------------------------------------- write METRICS.md
def md(df):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |"
              for r in df.itertuples(index=False)]
    return "\n".join(lines)


n_a1 = int((ALL.label_annotator1 != "drop").sum())
out = [
    "# Phnom Penh gold set: metrics (generated by scripts/gold_eval.py)", "",
    "`seasonal` = seasonal water (recurrent wet-season inundation). CI = 95% cluster bootstrap over the 15 spatial blocks.",
    "F1_w = inclusion-weighted (estimate for the whole 614-patch test split).", "",
    f"Primary labels: `label_final` ({len(y)} scored, {150 - len(y)} drop). Rule v3 disagrees with label_final on {int(err.sum())} patches.",
    f"Sensitivity: `label_annotator1` ({n_a1} scored), rule disagrees on {int(err1.sum())}.", "",
    "## 1. Rule and models (trained on v3 weak labels) vs label_final", "",
    "`follows_rule / follows_gold`: on the patches where rule v3 and label_final disagree, how often the 3-seed ensemble agrees with each.", "",
    md(main), "",
    "## 2. Labelling", "",
    f"Annotator 1 labelled all 150 blind. Annotator 2 re-labelled the {len(rev)} patches where annotator 1 disagreed with the rule "
    "(not blind to the rule label). Agreements between annotator 1 and the rule were not re-reviewed.", "",
    md(review), "",
    "### Confusion (rows = rule v3, columns = label_final)", "", md(confusion.reset_index()), "",
    "### Rule agreement with label_final by stratum", "", md(by_stratum.reset_index()), "",
    "### Rule agreement with label_final by rule reason", "", md(by_reason.reset_index()), "",
    "### Remaining rule vs label_final disagreements", "", md(remaining), "",
    "## 3. Sensitivity: annotator-1 labels only (blind, single annotator)", "", md(sens), "",
    "## 4. Retraining on v4 labels (scored on label_final)", "",
    "v4 only drops 360 extra patches (no kept patch changes class). `F1_on_v4_dropped` = gold patches that v4 drops.", "",
    md(v34), "",
]
open(f"{G}/METRICS.md", "w").write("\n".join(out))
print("\n".join(out))
