"""Evaluate the weak-label rule and all models on the Phnom Penh gold set (human labels).

Run from the repo root:   python scripts/gold_eval.py
Writes results/gold_pp/METRICS.md and results/gold_pp/*.csv

Inputs (all in the repo):
  results/gold_pp/gold_pp150_labels.csv          human labels (stable / seasonal / urban / drop)
  results/gold_pp/gold_pp150_sampling_key.csv    stratum, inclusion weight, spatial block, v3 weak label + reason
  results/gold_pp/gold_pp150_preds_labelsv3.csv  class probabilities, 12 models x 3 seeds, trained on v3 labels
  results/gold_pp/gold_pp150_preds_labelsv4.csv  same, 3 models x 3 seeds, trained on v4 labels
  labels/v4_drop_ids.txt                         the 360 patches that v4 drops in addition to v3

Protocol
  * Scored set: the 146 gold patches whose human label is not 'drop'. Models cannot abstain, so every
    model comparison uses all 146.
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

gold = pd.read_csv(f"{G}/gold_pp150_labels.csv")
key = pd.read_csv(f"{G}/gold_pp150_sampling_key.csv")
v4_drop = set(open(os.path.join(ROOT, "labels", "v4_drop_ids.txt")).read().split())
d = key.merge(gold[["qc_id", "true_label"]], on="qc_id")
d["rule_v4"] = np.where(d.patch_id.isin(v4_drop), "drop", d.weak_label)
d = d[d.true_label != "drop"].reset_index(drop=True)

y = d.true_label.map(C.index).values
w = d.weight.values
bd = d.boundary.astype(bool).values
blk = d.block.values
r3 = d.weak_label.map(C.index).values
kept4 = (d.rule_v4 != "drop").values
r4 = np.where(kept4, d.rule_v4.map({c: i for i, c in enumerate(C)}).fillna(-1), -1).astype(int)
rule_err = r3 != y


def f1(yy, pp, ww=None):
    ww = np.ones(len(yy)) if ww is None else ww
    s = 0.0
    for c in range(3):
        tp = ww[(pp == c) & (yy == c)].sum(); fp = ww[(pp == c) & (yy != c)].sum(); fn = ww[(pp != c) & (yy == c)].sum()
        s += 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0
    return s / 3


rng = np.random.default_rng(0)
ub = np.unique(blk)
idx = {b: np.where(blk == b)[0] for b in ub}
BOOT = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(2000)]


def ci(fn):
    v = np.array([fn(ii) for ii in BOOT])
    return f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"


def auc(pos_mask, score):
    pos, neg = score[pos_mask], score[~pos_mask]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def load(path):
    P = pd.read_csv(path)
    out = {}
    for m in P.model.unique():
        q = P[P.model == m]
        seeds, acc = [], 0
        for s in sorted(q.seed.unique()):
            x = q[q.seed == s].set_index("patch_id").loc[d.patch_id, ["p_stable", "p_seasonal", "p_urban"]].values
            seeds.append(x.argmax(1)); acc = acc + x
        out[m] = dict(seeds=seeds, prob=acc / len(seeds), ens=(acc / len(seeds)).argmax(1))
    return out


P3 = load(f"{G}/gold_pp150_preds_labelsv3.csv")
P4 = load(f"{G}/gold_pp150_preds_labelsv4.csv")
ORDER = ["M0_rf", "M0_hgb", "M1_gru", "M1_gru_delta", "M2_cnn_k1", "M2_cnn_k1_delta", "M2_cnn_k3_delta",
         "M2_cnn_k5_delta", "R18_scratch_delta", "R18_ssl4eo_delta", "Presto_scratch", "Presto_pretrained"]

# ---------------------------------------------------------------- 1. main table (v3-trained models)
rows = [dict(model="weak-label rule (v3)", F1=f1(y, r3), F1_w=f1(y, r3, w), CI=ci(lambda ii: f1(y[ii], r3[ii])),
             interior=f1(y[~bd], r3[~bd]), boundary=f1(y[bd], r3[bd]), seeds="", follows_rule="", follows_gold="")]
for m in ORDER:
    e = P3[m]["ens"]; sf = [f1(y, s) for s in P3[m]["seeds"]]
    rows.append(dict(model=m, F1=f1(y, e), F1_w=f1(y, e, w), CI=ci(lambda ii: f1(y[ii], e[ii])),
                     interior=f1(y[~bd], e[~bd]), boundary=f1(y[bd], e[bd]),
                     seeds=f"{np.mean(sf):.3f} ± {np.std(sf, ddof=1):.3f}",
                     follows_rule=int(((e == r3) & rule_err).sum()), follows_gold=int(((e == y) & rule_err).sum())))
main = pd.DataFrame(rows)
main.round(4).to_csv(f"{G}/gold_main_table.csv", index=False)

# ---------------------------------------------------------------- 2. rule audit
d["rule_ok"] = d.weak_label == d.true_label
by_stratum = d.groupby("stratum").rule_ok.agg(n="size", agreement="mean").round(3)
by_reason = d.groupby("reason").rule_ok.agg(n="size", agreement="mean").round(3)
confusion = pd.crosstab(d.weak_label.rename("rule v3"), d.true_label.rename("human"))
by_block = d[~d.rule_ok].block.value_counts().rename("rule errors")

# ---------------------------------------------------------------- 3. can model confidence flag rule errors?
flag = {m: auc(rule_err, 1 - P3[m]["prob"][np.arange(len(y)), r3]) for m in ORDER}

# ---------------------------------------------------------------- 4. v3 vs v4 labels
rows = [dict(model="rule v3", labels="v3", n=len(y), F1=f1(y, r3), CI=ci(lambda ii: f1(y[ii], r3[ii]))),
        dict(model="rule v4 (abstains on its drops)", labels="v4", n=int(kept4.sum()), F1=f1(y[kept4], r4[kept4]),
             CI=ci(lambda ii: f1(y[ii][kept4[ii]], r4[ii][kept4[ii]])))]
for m in sorted(P4):
    for tag, P in [("v3", P3), ("v4", P4)]:
        e = P[m]["ens"]; sf = [f1(y, s) for s in P[m]["seeds"]]
        rows.append(dict(model=m, labels=tag, n=len(y), F1=f1(y, e), CI=ci(lambda ii: f1(y[ii], e[ii])),
                         seeds=f"{np.mean(sf):.3f} ± {np.std(sf, ddof=1):.3f}",
                         F1_on_v4_kept=f1(y[kept4], e[kept4]), F1_on_v4_dropped=f1(y[~kept4], e[~kept4]),
                         follows_rule=int(((e == r3) & rule_err).sum()), follows_gold=int(((e == y) & rule_err).sum())))
    e3, e4 = P3[m]["ens"], P4[m]["ens"]
    rows.append(dict(model=m, labels="delta v4-v3", n=len(y), F1=f1(y, e4) - f1(y, e3),
                     CI=ci(lambda ii: f1(y[ii], e4[ii]) - f1(y[ii], e3[ii]))))
v34 = pd.DataFrame(rows)
for c in ["follows_rule", "follows_gold"]:
    v34[c] = v34[c].map(lambda v: "" if pd.isna(v) else str(int(v))).astype(object)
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


out = [
    "# Phnom Penh gold set: metrics (generated by scripts/gold_eval.py)", "",
    f"Scored patches: {len(y)} (150 sampled, {150 - len(y)} human 'drop'). Rule v3 disagrees with human on {int(rule_err.sum())}.",
    "CI = 95% cluster bootstrap over the 15 spatial blocks. F1_w = inclusion-weighted (estimate for the whole test split).", "",
    "## 1. Rule and models (trained on v3 weak labels) vs human labels", "",
    "`follows_rule / follows_gold`: on the patches where rule v3 and human disagree, how often the 3-seed ensemble agrees with each.", "",
    md(main), "",
    "## 2. Rule audit", "", "### Confusion (rows = rule v3, columns = human)", "", md(confusion.reset_index()), "",
    "### Agreement by stratum", "", md(by_stratum.reset_index()), "",
    "### Agreement by rule reason", "", md(by_reason.reset_index()), "",
    "### Rule errors by spatial block", "", md(by_block.reset_index().rename(columns={"index": "block"})), "",
    "## 3. Does low model confidence in the rule label flag rule errors? (AUC, 3-seed ensemble)", "",
    md(pd.DataFrame({"model": list(flag), "AUC": list(flag.values())})), "",
    f"Only {int(rule_err.sum())} positives: treat as preliminary.", "",
    "## 4. Retraining on v4 labels", "",
    "v4 only drops 360 extra patches (no kept patch changes class). `F1_on_v4_dropped` = gold patches that v4 drops.", "",
    md(v34), "",
]
open(f"{G}/METRICS.md", "w").write("\n".join(out))
print("\n".join(out))
