"""Error analysis for all 12 models on the three evaluation sets (weak-label test, PP gold set, Vientiane).

Run from the repo root:   python scripts/error_analysis.py
Writes results/error_analysis/: TABLES.md, *.csv, fig_*.png   (narrative: results/error_analysis/README.md)

Everything is computed from files already in the repo; no raw imagery or retraining is needed:
  results/split.csv, results/preds/<model>_s<seed>.csv          weak labels, split, probabilities for every patch
  results/gold_pp/*                                              gold labels, rule features, gold predictions
  results/vientiane/*                                            Vientiane human labels and seed-0 predictions

Conventions
  * "ensemble" = mean of the 3 seeds' probabilities (as in gold_eval.py); Vientiane has seed 0 only.
  * Test-set error rates are pooled over the 12 model ensembles (error rate = mean over models), so a slice's
    rate is "how often a typical model is wrong there"; `hard` = patches that >= 6 of 12 ensembles get wrong.
  * n_drop_nb = number of the 8 grid neighbours that the rule dropped (not in the 3731 labelled patches).
    nb_diff (from split.csv) ignores drop neighbours, so a patch surrounded by drops counts as "interior" there.
  * `seasonal` = seasonal water.
"""
import os
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "error_analysis")
os.makedirs(OUT, exist_ok=True)
C = ["stable", "seasonal", "urban"]
ORDER = ["M0_rf", "M0_hgb", "M1_gru", "M1_gru_delta", "M2_cnn_k1", "M2_cnn_k1_delta", "M2_cnn_k3_delta",
         "M2_cnn_k5_delta", "R18_scratch_delta", "R18_ssl4eo_delta", "Presto_scratch", "Presto_pretrained"]
PC = ["p_stable", "p_seasonal", "p_urban"]
REASON_EN = {"无明显变化": "no change", "永久水体": "permanent water", "建筑占比持续上升": "buildings rise",
             "4 年有涨有落": "wet+dry 4/6 yrs", "5 年有涨有落": "wet+dry 5/6 yrs", "6 年有涨有落": "wet+dry 6/6 yrs"}


def f1(y, p):
    s = 0.0
    for c in range(3):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        s += 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0
    return s / 3


def ece(prob, y, bins=10):
    conf, pred = prob.max(1), prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def selective_f1(prob, y, cov):
    """macro-F1 on the `cov` fraction of patches with the highest max-probability."""
    k = int(round(cov * len(y)))
    keep = np.argsort(-prob.max(1), kind="stable")[:k]
    return f1(y[keep], prob[keep].argmax(1))


def md(df, floatfmt="{:.3f}"):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


# =============================================================== load
S = pd.read_csv(os.path.join(RES, "split.csv"))
S["y"] = S.label.map(C.index)
labelled = {(a, b) for a, b in S[["gc", "gr"]].values}


def n_drop(gc, gr):
    return sum(1 for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b)
               and 0 <= gc + a < 80 and 0 <= gr + b < 80 and (gc + a, gr + b) not in labelled)


S["n_drop_nb"] = [n_drop(a, b) for a, b in S[["gc", "gr"]].values]
S["reason_en"] = S.reason.map(REASON_EN)

prob = {}  # prob[m][s] -> (3731, 3) aligned with S
for m in ORDER:
    prob[m] = [pd.read_csv(os.path.join(RES, "preds", f"{m}_s{s}.csv")).set_index("patch_id")
               .loc[S.patch_id, PC].values for s in range(3)]

gold_lab = pd.read_csv(os.path.join(RES, "gold_pp", "gold_pp150_labels.csv"))
gold_feat = pd.read_csv(os.path.join(RES, "gold_pp", "gold_pp150_rule_features_v3.csv"))
gold_key = pd.read_csv(os.path.join(RES, "gold_pp", "gold_pp150_sampling_key.csv"))
GOLD = gold_feat.merge(gold_lab[["qc_id", "notes", "drop_reason"]], on="qc_id") \
                .merge(gold_key[["qc_id", "nb_diff", "n_drop"]], on="qc_id")
gp = pd.read_csv(os.path.join(RES, "gold_pp", "gold_pp150_preds_labelsv3.csv"))
gold_prob = {m: np.mean([gp[(gp.model == m) & (gp.seed == s)].set_index("patch_id").loc[GOLD.patch_id, PC].values
                         for s in range(3)], 0) for m in ORDER}

VQ = pd.read_csv(os.path.join(RES, "vientiane", "vientiane_qc_labels.csv"))
VQ = VQ[VQ.human_label != "unsure"].reset_index(drop=True)
VQ["human"] = VQ.human_label.replace({"persistent": "urban"})
vy, vr = VQ.human.map(C.index).values, VQ.weak_label.map(C.index).values
vprob = {m: pd.read_csv(os.path.join(RES, "vientiane", f"preds_{m}.csv")).set_index("patch_id")
         .loc[VQ.patch_id, PC].values for m in ORDER}

T = S[S.split == "test"].reset_index(drop=True)
tmask = (S.split == "test").values
ty = T.y.values
tens = {m: np.mean(prob[m], 0)[tmask] for m in ORDER}
tpred = {m: tens[m].argmax(1) for m in ORDER}

# =============================================================== 1. bias / variance / shift ladder
rows = []
gold_scored = GOLD.label_final != "drop"
gy = GOLD.label_final[gold_scored].map(C.index).values
for m in ORDER:
    sp = {k: np.mean([f1(S.y.values[(S.split == k).values], prob[m][s][(S.split == k).values].argmax(1))
                      for s in range(3)]) for k in ["train", "val", "test"]}
    rows.append(dict(model=m, train=sp["train"], val=sp["val"], test=sp["test"],
                     test_ens=f1(ty, tens[m].argmax(1)),
                     test_s0=f1(ty, prob[m][0][tmask].argmax(1)),
                     gold_final=f1(gy, gold_prob[m][gold_scored.values].argmax(1)),
                     vientiane_weak=f1(vr, vprob[m].argmax(1)), vientiane_human=f1(vy, vprob[m].argmax(1))))
ladder = pd.DataFrame(rows)
ladder["train-val"] = ladder.train - ladder.val
ladder["weak->human (PP)"] = ladder.test_ens - ladder.gold_final      # both 3-seed ensembles
ladder["PP->VT (weak)"] = ladder.test_s0 - ladder.vientiane_weak     # both seed 0
ladder["VT weak->human"] = ladder.vientiane_weak - ladder.vientiane_human
ladder.to_csv(os.path.join(OUT, "ladder.csv"), index=False)
rule_ref = dict(gold=f1(gy, GOLD.weak_label[gold_scored].map(C.index).values), vientiane=f1(vy, vr))

# =============================================================== 2. test-set error inventory
W = np.array([tpred[m] != ty for m in ORDER]).T            # (614, 12)
T["n_wrong"] = W.sum(1)
T["err_rate"] = W.mean(1)
T["best_wrong"] = tpred["M2_cnn_k1_delta"] != ty
maj_wrong = []
for i in range(len(T)):
    w = [C[tpred[m][i]] for m in ORDER if tpred[m][i] != ty[i]]
    maj_wrong.append(Counter(w).most_common(1)[0][0] if w else "")
T["models_say"] = maj_wrong
gmap = GOLD.set_index("patch_id")
T["gold_qc"] = T.patch_id.map(gmap.qc_id).fillna("")
T["gold_label"] = T.patch_id.map(gmap.label_final).fillna("")
inv_cols = ["patch_id", "label", "reason_en", "onset_year", "nb_diff", "n_drop_nb", "block", "n_wrong", "models_say",
            "gold_qc", "gold_label", "lon", "lat"]
T.sort_values(["n_wrong", "patch_id"], ascending=[False, True])[inv_cols + ["err_rate"]] \
    .to_csv(os.path.join(OUT, "test_patch_errors.csv"), index=False)
hard = T[T.n_wrong >= 6].sort_values("n_wrong", ascending=False)
n_err_total = int(W.sum())
inventory = dict(n_test=len(T), any_wrong=int((T.n_wrong > 0).sum()), hard=len(hard), all12=int((T.n_wrong == 12).sum()),
                 total_errors=n_err_total, share_hard=W[T.n_wrong >= 6].sum() / n_err_total,
                 nwrong_hist=T.n_wrong.value_counts().sort_index().to_dict())

pairs = Counter()
for m in ORDER:
    for t, p in zip(ty, tpred[m]):
        if t != p:
            pairs[(C[t], C[p])] += 1
pair_df = pd.DataFrame([dict(true=a, predicted=b, n=n, share=n / n_err_total) for (a, b), n in pairs.most_common()])


def slice_table(df, col, order=None):
    g = df.groupby(col, observed=True).agg(n=("n_wrong", "size"), err_rate=("err_rate", "mean"),
                                           best_model_errors=("best_wrong", "sum"),
                                           hard=("n_wrong", lambda x: int((x >= 6).sum())))
    g["share_of_all_errors"] = df.groupby(col, observed=True).n_wrong.sum() / n_err_total
    return g.reset_index()


T["class / reason"] = T.label + " / " + T.reason_en
sl_reason = slice_table(T, "class / reason")
T["n_drop_nb_bin"] = pd.cut(T.n_drop_nb, [-1, 0, 2, 4, 8], labels=["0", "1-2", "3-4", "5-8"])
sl_drop = slice_table(T, "n_drop_nb_bin")
T["nb_diff_bin"] = pd.cut(T.nb_diff.fillna(-1), [-1.5, -0.5, 0, 0.25, 0.49, 1.0],
                          labels=["no labelled nb", "0 (interior)", "(0, 0.25]", "(0.25, 0.5)", ">= 0.5 (boundary)"])
sl_nb = slice_table(T, "nb_diff_bin")
U = T[T.label == "urban"].copy(); U["onset_year"] = U.onset_year.astype(int)
sl_onset = slice_table(U, "onset_year")
sl_block = slice_table(T, "block").sort_values("err_rate", ascending=False)
T["boundary (nb_diff>=0.5)"] = T.nb_diff >= 0.5
T["isolated (n_drop_nb>=5)"] = T.n_drop_nb >= 5
two_way = T.groupby(["boundary (nb_diff>=0.5)", "isolated (n_drop_nb>=5)"]).agg(
    n=("n_wrong", "size"), err_rate=("err_rate", "mean"), hard=("n_wrong", lambda x: int((x >= 6).sum())),
    errors=("n_wrong", "sum")).reset_index()
two_way["share_of_all_errors"] = two_way.errors / n_err_total
two_way = two_way.drop(columns="errors")

# F1 per model on "hard context" vs rest, with the README boundary definition vs the drop-aware one
hc = (T.nb_diff >= 0.5).values | (T.n_drop_nb >= 5).values
ctx_rows = []
for m in ORDER:
    p = tpred[m]
    ctx_rows.append(dict(model=m, all=f1(ty, p), interior_readme=f1(ty[(T.nb_diff == 0).values], p[(T.nb_diff == 0).values]),
                         interior_and_not_isolated=f1(ty[(T.nb_diff == 0).values & ~hc], p[(T.nb_diff == 0).values & ~hc]),
                         hard_context=f1(ty[hc], p[hc]), rest=f1(ty[~hc], p[~hc])))
ctx = pd.DataFrame(ctx_rows)
n_ctx = dict(hard_context=int(hc.sum()), interior=int((T.nb_diff == 0).sum()),
             interior_isolated=int(((T.nb_diff == 0) & (T.n_drop_nb >= 5)).sum()))

# =============================================================== 3. seed instability + confidence
stab_rows = []
for m in ORDER:
    sp = np.array([prob[m][s][tmask].argmax(1) for s in range(3)])
    unstable = (sp != sp[0]).any(0)
    seed_err = (sp != ty).sum()
    stab_rows.append(dict(model=m, unstable_patches=int(unstable.sum()), seed_errors=int(seed_err),
                          seed_errors_on_unstable=int((sp != ty)[:, unstable].sum()),
                          errors_all3_seeds=int(((sp != ty).all(0)).sum())))
stab = pd.DataFrame(stab_rows)
stab["share_errors_unstable"] = stab.seed_errors_on_unstable / stab.seed_errors

conf_rows = []
for m in ORDER:
    for name, P, yy in [("PP test (weak)", tens[m], ty), ("PP gold (final)", gold_prob[m][gold_scored.values], gy),
                        ("Vientiane (human)", vprob[m], vy)]:
        pr = P.argmax(1); wrong = pr != yy
        conf_rows.append(dict(model=m, set=name, n=len(yy), errors=int(wrong.sum()), ECE=ece(P, yy),
                              median_conf_errors=float(np.median(P.max(1)[wrong])) if wrong.any() else np.nan,
                              errors_conf_gt_0_9=int((wrong & (P.max(1) > 0.9)).sum()),
                              F1_cov100=f1(yy, pr), F1_cov90=selective_f1(P, yy, 0.9), F1_cov80=selective_f1(P, yy, 0.8)))
conf = pd.DataFrame(conf_rows)
conf.to_csv(os.path.join(OUT, "confidence.csv"), index=False)

# =============================================================== 4. gold set: inherited vs own errors
G = GOLD[gold_scored].reset_index(drop=True)
gpred = {m: gold_prob[m][gold_scored.values].argmax(1) for m in ORDER}
grule = G.weak_label.map(C.index).values
rule_ok = grule == gy
gold_rows = []
for m in ORDER:
    p = gpred[m]; wrong = p != gy
    gold_rows.append(dict(model=m, F1=f1(gy, p), errors=int(wrong.sum()),
                          inherited=int((wrong & ~rule_ok & (p == grule)).sum()),
                          own=int((wrong & rule_ok).sum()), other=int((wrong & ~rule_ok & (p != grule)).sum()),
                          F1_if_own_fixed=f1(gy, np.where(rule_ok, gy, p)),
                          F1_if_inherited_fixed=f1(gy, np.where(~rule_ok & (p == grule), gy, p))))
gold_dec = pd.DataFrame(gold_rows)
G["n_wrong"] = sum((gpred[m] != gy).astype(int) for m in ORDER)
G["models_say"] = [Counter([C[gpred[m][i]] for m in ORDER]).most_common(1)[0][0] for i in range(len(G))]
G["rule_ok"] = rule_ok
G["reason_en"] = G.reason.map(REASON_EN)
gold_cases = G[G.n_wrong >= 3].sort_values("n_wrong", ascending=False)[
    ["qc_id", "stratum", "reason_en", "weak_label", "label_annotator1", "label_final", "models_say", "n_wrong",
     "b16", "b_inc", "w_max", "w_amp", "wet_share", "n_drop", "notes"]]
gold_cases.to_csv(os.path.join(OUT, "gold_error_cases.csv"), index=False)

# =============================================================== 5. Vientiane: transfer vs inherited
v_rows, v_pairs = [], {}
for m in ORDER:
    p = vprob[m].argmax(1); wrong = p != vy; rok = vr == vy
    v_rows.append(dict(model=m, F1_human=f1(vy, p), errors=int(wrong.sum()),
                       transfer=int((wrong & rok).sum()), inherited=int((wrong & ~rok & (p == vr)).sum()),
                       other=int((wrong & ~rok & (p != vr)).sum()),
                       F1_if_transfer_fixed=f1(vy, np.where(rok, vy, p)),
                       F1_if_inherited_fixed=f1(vy, np.where(~rok & (p == vr), vy, p)),
                       pred_stable=int((p == 0).sum()), pred_seasonal=int((p == 1).sum()), pred_urban=int((p == 2).sum())))
    v_pairs[m] = Counter((C[a], C[b]) for a, b, w in zip(vy, p, wrong & rok) if w)
vdec = pd.DataFrame(v_rows)
# where the model sides with the human against the rule: which rule errors are these?
vh_rows = []
for m in ORDER:
    p = vprob[m].argmax(1); w = (vr != vy) & (p == vy)
    cnt = Counter((C[a], C[b]) for a, b in zip(vr[w], vy[w]))
    vh_rows.append({"model": m, "n": int(w.sum()), **{f"rule {a} / human {b}": cnt.get((a, b), 0)
                                                      for a, b in [("seasonal", "stable"), ("urban", "stable"),
                                                                   ("stable", "seasonal"), ("stable", "urban")]}})
vh = pd.DataFrame(vh_rows)
rule_err = Counter((C[a], C[b]) for a, b in zip(vr[vr != vy], vy[vr != vy]))

# =============================================================== 5b. error categories + ceiling (test split)
def category(label, reason_en, pred):
    if label == "seasonal" and reason_en in ("wet+dry 4/6 yrs", "wet+dry 5/6 yrs"):
        return "A. weak seasonal water (4-5 of 6 yrs) missed"
    if label == "seasonal":
        return "A'. strong seasonal water (6/6 yrs) missed"
    if label == "stable" and reason_en == "permanent water":
        return "B. permanent water called seasonal/urban"
    if label == "stable":
        return "C. no-change land called seasonal/urban"
    return "D. new urban missed"


cat = np.array([[category(l, r, C[p]) if p != t else "" for l, r, p, t in zip(T.label, T.reason_en, tpred[m], ty)]
                for m in ORDER]).T                                    # (614, 12)
CATS = sorted({c for c in cat.ravel() if c})
ceil_rows = []
for cname in CATS:
    row = {"category": cname, "errors (12 models pooled)": int((cat == cname).sum()),
           "share": (cat == cname).sum() / n_err_total}
    for m in ["M0_hgb", "M2_cnn_k1_delta", "Presto_pretrained"]:
        j = ORDER.index(m); p = tpred[m].copy(); fix = cat[:, j] == cname
        p[fix] = ty[fix]
        row[f"{m}: errors"] = int(fix.sum()); row[f"{m}: F1 if fixed"] = f1(ty, p)
    ceil_rows.append(row)
ctx_row = {"category": "(overlapping) any error on a hard-context patch"}
for m in ["M0_hgb", "M2_cnn_k1_delta", "Presto_pretrained"]:
    fix = hc & (tpred[m] != ty); p = tpred[m].copy(); p[fix] = ty[fix]
    ctx_row[f"{m}: errors"] = int(fix.sum()); ctx_row[f"{m}: F1 if fixed"] = f1(ty, p)
ctx_row["errors (12 models pooled)"] = int(W[hc].sum()); ctx_row["share"] = W[hc].sum() / n_err_total
ceil = pd.concat([pd.DataFrame(ceil_rows), pd.DataFrame([ctx_row])], ignore_index=True)
base_row = {"category": "(current)", **{f"{m}: errors": int((tpred[m] != ty).sum()) for m in
                                        ["M0_hgb", "M2_cnn_k1_delta", "Presto_pretrained"]},
            **{f"{m}: F1 if fixed": f1(ty, tpred[m]) for m in ["M0_hgb", "M2_cnn_k1_delta", "Presto_pretrained"]},
            "errors (12 models pooled)": n_err_total, "share": 1.0}
ceil = pd.concat([pd.DataFrame([base_row]), ceil], ignore_index=True)[list(base_row.keys())]
ceil.to_csv(os.path.join(OUT, "test_error_categories_ceiling.csv"), index=False)
vpair_df = pd.DataFrame([{"model": m, **{f"{a}->{b}": v_pairs[m].get((a, b), 0) for a in C for b in C if a != b}}
                         for m in ORDER])
human_counts = VQ.human.value_counts().reindex(C).to_dict()

# =============================================================== 6. figures
# fig 1: map of test errors on the grid
fig, ax = plt.subplots(figsize=(7.2, 6.6))
grid = np.full((80, 80), np.nan)
for gc, gr, y in S[["gc", "gr", "y"]].values:
    grid[gr, gc] = y
ax.imshow(grid, origin="lower", cmap=ListedColormap(["#d9d9d9", "#a6cee3", "#fdbf6f"]), alpha=0.55,
          interpolation="nearest")
for b in T.block.unique():
    bc, br = (b // 100) * 8, (b % 100) * 8
    ax.add_patch(plt.Rectangle((bc - .5, br - .5), 8, 8, fill=False, lw=0.8, ec="k"))
sc = ax.scatter(T.gc[T.n_wrong > 0], T.gr[T.n_wrong > 0], c=T.n_wrong[T.n_wrong > 0], cmap="Reds", vmin=0, vmax=12,
                s=14 + 4 * T.n_wrong[T.n_wrong > 0], edgecolor="k", lw=0.3)
plt.colorbar(sc, ax=ax, fraction=0.04, label="# of 12 model ensembles wrong")
ax.set_title("Test-split errors (boxes = test blocks; white = rule 'drop')\nbackground: grey stable, blue seasonal water, orange urban",
             fontsize=9)
ax.set_xlabel("grid col (east →)"); ax.set_ylabel("grid row (north →)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_test_error_map.png"), dpi=160); plt.close(fig)

# fig 2: error rate by slices
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw=dict(width_ratios=[1.6, 1, 1.2]))
for ax, tab, col, title in [(axs[0], sl_reason, "class / reason", "by weak label / rule reason"),
                            (axs[1], sl_drop, "n_drop_nb_bin", "by # dropped neighbours (of 8)"),
                            (axs[2], sl_nb, "nb_diff_bin", "by nb_diff (README boundary measure)")]:
    ax.bar(range(len(tab)), 100 * tab.err_rate, color="#cb181d")
    for i, (r, n) in enumerate(zip(tab.err_rate, tab.n)):
        ax.text(i, 100 * r + 0.2, f"n={n}", ha="center", fontsize=7)
    ax.set_xticks(range(len(tab))); ax.set_xticklabels(tab[col].astype(str), rotation=35, ha="right", fontsize=7)
    ax.set_title(title, fontsize=9); ax.set_ylabel("error rate, % (mean of 12 models)", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_test_error_slices.png"), dpi=160); plt.close(fig)

# fig 3: confidence of correct vs wrong predictions, PP test vs Vientiane (all 12 models pooled)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=False)
for ax, (name, P, yy) in zip(axs, [("Phnom Penh test (weak labels), 3-seed ensembles", tens, ty),
                                   ("Vientiane (human labels), seed 0", vprob, vy)]):
    cc = np.concatenate([P[m].max(1)[P[m].argmax(1) == yy] for m in ORDER])
    ww = np.concatenate([P[m].max(1)[P[m].argmax(1) != yy] for m in ORDER])
    bins = np.linspace(1 / 3, 1, 21)
    ax.hist(cc, bins, density=True, alpha=0.5, label=f"correct (n={len(cc)})", color="#2171b5")
    ax.hist(ww, bins, density=True, alpha=0.6, label=f"wrong (n={len(ww)})", color="#cb181d")
    ax.set_title(name, fontsize=9); ax.set_xlabel("max class probability"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_confidence.png"), dpi=160); plt.close(fig)

# fig 4: Vientiane error decomposition per model
vd = vdec.sort_values("F1_human", ascending=True)
fig, ax = plt.subplots(figsize=(7, 4.2))
yy_ = np.arange(len(vd))
ax.barh(yy_, vd.inherited, color="#6a51a3", label="inherited: rule wrong, model = rule")
ax.barh(yy_, vd.transfer, left=vd.inherited, color="#ef6548", label="transfer: rule right, model wrong")
ax.barh(yy_, vd.other, left=vd.inherited + vd.transfer, color="#bdbdbd", label="other")
ax.set_yticks(yy_); ax.set_yticklabels([f"{m} ({f:.2f})" for m, f in zip(vd.model, vd.F1_human)], fontsize=8)
ax.set_xlabel("# errors vs human labels (n = 285)"); ax.legend(fontsize=7, loc="upper right")
ax.set_title("Vientiane: where the errors come from (macro-F1 in brackets)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_vientiane_decomposition.png"), dpi=160); plt.close(fig)

# fig 5: gold set in rule-feature space, model errors marked
fig, ax = plt.subplots(figsize=(6.4, 4.6))
col = {"stable": "#737373", "seasonal": "#2171b5", "urban": "#e6550d"}
for lab_ in C:
    q = G[G.label_final == lab_]
    ax.scatter(q.b_inc, q.w_max, s=18, c=col[lab_], alpha=0.6, label=f"label_final = {lab_}")
for _, r in G[G.n_wrong >= 6].iterrows():
    ax.scatter(r.b_inc, r.w_max, s=140, facecolor="none", edgecolor="k" if r.rule_ok else "#d62728", lw=1.4)
    off = {"Q037": (-30, -14), "Q101": (8, -14)}.get(r.qc_id, (5, 4))
    ax.annotate(r.qc_id, (r.b_inc, r.w_max), xytext=off, textcoords="offset points", fontsize=7)
ax.axvline(0.10, ls="--", c="#e6550d", lw=0.8); ax.axvline(0.03, ls=":", c="k", lw=0.8)
ax.set_xlabel("building fraction increase 2016 → 2022/23 (b_inc)"); ax.set_ylabel("max monthly JRC water fraction (w_max)")
ax.set_title("Gold set: circles = >= 6 of 12 models wrong\n(black: rule right → model's own error; red: rule wrong → inherited)",
             fontsize=8.5)
ax.legend(fontsize=7, loc="center right")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_gold_feature_space.png"), dpi=160); plt.close(fig)

# =============================================================== 7. TABLES.md
out = ["# Error analysis tables (generated by scripts/error_analysis.py)", "",
       "Narrative and interpretation: [README.md](README.md). `seasonal` = seasonal water.", "",
       "## 1. Bias / variance / label gap / domain shift ladder (macro-F1)", "",
       "train / val / test: seed mean, weak labels; test_ens: 3-seed ensemble; test_s0: seed 0. "
       "gold_final: 3-seed ensemble vs label_final (144). vientiane_*: seed 0 (285). "
       "Gaps: train-val (seed means), weak->human = test_ens - gold_final, PP->VT = test_s0 - vientiane_weak, "
       "VT weak->human = vientiane_weak - vientiane_human. M0 train scores are in-sample fits. Reference: rule vs label_final = "
       f"{rule_ref['gold']:.3f}, rule vs Vientiane human = {rule_ref['vientiane']:.3f}.", "",
       md(ladder), "",
       "## 2. Phnom Penh weak-label test split (614 patches): error inventory", "",
       f"- Patches wrong for at least one of the 12 ensembles: {inventory['any_wrong']} of {inventory['n_test']}; "
       f"wrong for >= 6 models (`hard`): {inventory['hard']}; wrong for all 12: {inventory['all12']}.",
       f"- Total model errors (12 ensembles): {inventory['total_errors']}; share on the {inventory['hard']} hard patches: "
       f"{inventory['share_hard']:.0%}.",
       f"- Histogram of # models wrong: {inventory['nwrong_hist']}", "",
       "### Confusion pairs (all 12 ensembles pooled)", "", md(pair_df), "",
       "### Error categories and ceiling (fix one category at a time, F1 recomputed)", "",
       "Categories are by weak label + rule reason of the misclassified patch; hard-context overlaps all of them.", "",
       md(ceil), "",
       "### Hard patches (>= 6 of 12 ensembles wrong)", "", md(hard[inv_cols]), "",
       "### Error rate by weak label / rule reason", "", md(sl_reason), "",
       "### Error rate by number of dropped neighbours", "", md(sl_drop), "",
       "### Error rate by nb_diff (the README boundary measure; ignores drop neighbours)", "", md(sl_nb), "",
       "### Boundary x isolation", "", md(two_way), "",
       f"### Per-model F1 by context (hard_context = nb_diff >= 0.5 or n_drop_nb >= 5, n = {n_ctx['hard_context']}; "
       f"README interior n = {n_ctx['interior']}, of which {n_ctx['interior_isolated']} have >= 5 drop neighbours)", "",
       md(ctx), "",
       "### Urban: error rate by onset year", "", md(sl_onset), "",
       "### Error rate by spatial block", "", md(sl_block), "",
       "## 3. Seed instability (test split, per seed)", "", md(stab), "",
       "## 4. Confidence and selective prediction", "",
       "ECE: 10 bins. F1_cov90 / F1_cov80: macro-F1 on the 90 % / 80 % most confident patches.", "",
       md(conf), "",
       "## 5. Gold set (label_final, 144): inherited vs own errors", "",
       "inherited = rule wrong and model = rule; own = rule right, model wrong.", "", md(gold_dec), "",
       "### Gold patches wrong for >= 3 of 12 models", "", md(gold_cases), "",
       "## 6. Vientiane (human, 285): transfer vs inherited errors", "",
       f"Human class counts: {human_counts}. transfer = rule right, model wrong; inherited = rule wrong, model = rule.", "",
       md(vdec), "",
       "### Transfer errors by confusion pair (human -> model)", "", md(vpair_df), "",
       f"### Patches where the model sides with the human against the rule (rule errors: {dict(rule_err)})", "",
       md(vh), ""]
open(os.path.join(OUT, "TABLES.md"), "w").write("\n".join(out))
print("\n".join(out))
