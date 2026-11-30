"""
第 1 步（续）：读入 GEE 导出的特征 CSV（01_label_features.js v3），按规则打标签。
所有阈值都在 CFG 里。改完阈值重跑这个脚本即可，不需要重跑 GEE。

四个类别（优先级从高到低）：
    urban            Persistent Urban Change      ← Open Buildings Temporal
    tree_cover_loss  Tree Cover Loss              ← GLCLU 2015 森林基准 + Hansen lossyear
    seasonal         Seasonal Water Fluctuation   ← JRC Monthly History
    stable           三者都确认没有变化
其余一律 drop。

与旧版的区别：
    - 去掉 transient 和 Global Flood Database / Sentinel-1 确认
    - 新增 tree_cover_loss，并给出置信度 tcl_confidence：
        high   = Hansen（过滤后）+ Landsat NDVI 确认 + GLCLU 2020 非森林   → 训练 + 测试
        medium = Hansen（过滤后）+ 其中一项确认                            → 训练
        low    = 只有 Hansen（过滤后）                                      → 只用于训练
    - stable 的水体条件更严格：没有 GFD 后，任何一个月出现过明显积水（且不是永久水体）
      都不能算 stable，由此自动排除一次性洪水
    - stable 还要求没有树木损失，并且没有 Hansen 无法追踪的“重新长起来的树”

用法：
    python 02_make_labels.py label_features_phnom_penh.csv label_features_asuncion.csv
输出：
    labels.csv（patch_id, area, lon, lat, label, onset_year, tcl_confidence,
                ndvi_ok, glclu_ok, reason）
"""
import sys
import numpy as np
import pandas as pd

CFG = {
    # ---- urban（建筑）：沿用旧阈值 ----
    "build_min_increase": 0.10,   # 建筑占比至少增加 10 个百分点
    "build_flat_change": 0.03,    # stable：首尾变化不超过 3 个百分点
    "build_flat_range": 0.06,     # stable：逐年抖动幅度（max - min）上限
    "bld_min_valid": 0.5,         # 一年至少一半像素有 Open Buildings 数据，这一年才可用
    "urban_onset_years": (2017, 2021),
    # ---- seasonal（水体）：沿用旧阈值 ----
    "min_valid": 0.5,             # 一个月至少一半像素有观测，这个月才用
    "wet": 0.10,                  # 水体占比 ≥ 10% 算“有水”
    "dry": 0.02,                  # 水体占比 ≤ 2% 算“没水”
    "seasonal_min_years": 4,      # 6 年里至少 4 年“有涨有落”
    "perm_frac": 0.9,             # 90% 有效月份都有水 → 永久水体（算 stable）
    "stable_max_wet_years": 0,    # 非永久水体的 stable：有水的年份数上限（0 = 从未明显积水）
    # ---- tree cover loss ----
    "loss_years": (2017, 2020),   # 可作为 onset 的年份
    "tcl_min_loss": 0.20,         # 过滤后的损失面积 ≥ 20%
    "tcl_min_concentration": 0.6, # ≥ 60% 的损失集中在同一年，onset 才可信
    "ndvi_min_drop": 0.15,        # NDVI：onset 前一年 − onset 后两年均值
    "glclu_min_nonforest": 0.5,   # 损失像素中 ≥ 50% 在 GLCLU 2020 已不是森林
    # ---- stable（树木） ----
    "stable_max_loss": 0.02,      # 2016–2021 年原始（未过滤）损失总比例上限
    "stable_max_untracked": 0.05, # Hansen 无法追踪的像素比例上限
}
YEARS = range(2016, 2022)
BUILD_YEARS = list(range(2016, 2024))


def val(row, col):
    v = row.get(col, np.nan)
    return float(v) if pd.notna(v) else np.nan


# ------------------------------------------------------------------ urban
def building_rule(row):
    """返回 ('persistent', 起始年) / ('flat', None) / ('ambiguous', None) / ('nodata', None)"""
    b = []
    for y in BUILD_YEARS:
        f, v = val(row, f"bld_frac_{y}"), val(row, f"bld_valid_{y}")
        b.append(f / v if pd.notna(f) and pd.notna(v) and v >= CFG["bld_min_valid"] else np.nan)
    b = np.array(b)
    if np.isnan(b).any():
        return "nodata", None
    base = b[0]
    end = b[-2:].mean()           # 用 2022–2023 确认变化保持住了
    inc = end - base
    lo, hi = CFG["urban_onset_years"]
    if inc >= CFG["build_min_increase"]:
        thr = base + inc / 2      # 越过“一半增量”的那一年算起始
        for i, y in enumerate(BUILD_YEARS):
            if lo <= y <= hi and (b[i:] >= thr).all():
                return "persistent", y
        return "ambiguous", None  # 变化发生在 onset 窗口之外，或中途回落
    if abs(inc) <= CFG["build_flat_change"] and np.ptp(b) <= CFG["build_flat_range"]:
        return "flat", None
    return "ambiguous", None      # 小幅增长、拆除、抖动大


# ------------------------------------------------------------------ water
def water_rule(row):
    wet_years = seasonal_years = wet_months = valid_months = 0
    for y in YEARS:
        fr = []
        for m in range(1, 13):
            w, v = val(row, f"jrc_water_{y}{m:02d}"), val(row, f"jrc_valid_{y}{m:02d}")
            if pd.notna(v) and pd.notna(w) and v >= CFG["min_valid"]:
                fr.append(w / v)  # 有观测像素中的水体占比
        if not fr:
            continue
        fr = np.array(fr)
        valid_months += len(fr)
        wet_months += int((fr >= CFG["wet"]).sum())
        has_wet = (fr >= CFG["wet"]).any()
        has_dry = (fr <= CFG["dry"]).any()
        wet_years += int(has_wet)
        seasonal_years += int(has_wet and has_dry)
    permanent = valid_months > 0 and wet_months / valid_months >= CFG["perm_frac"]
    return {"wet_years": wet_years, "seasonal_years": seasonal_years,
            "permanent": permanent, "valid_months": valid_months}


# ------------------------------------------------------------------ tree cover loss
def ndvi_check(row, onset):
    pre = val(row, f"ndvi_{onset - 1}")
    post = np.array([val(row, f"ndvi_{onset + 1}"), val(row, f"ndvi_{onset + 2}")])
    if np.isnan(pre) or np.isnan(post).all():
        return False                      # 缺少观测 → 不能算作确认
    return bool(pre - np.nanmean(post) >= CFG["ndvi_min_drop"])


def tree_rule(row):
    """返回 dict(status='loss'|'flat'|'ambiguous', onset, confidence, ndvi_ok, glclu_ok, reason)"""
    lo, hi = CFG["loss_years"]
    clean = val(row, "lossclean_frac")
    raw_total = np.nansum([val(row, f"loss_frac_{y}") for y in YEARS])
    untracked = val(row, "untracked_frac")
    untracked = 0.0 if np.isnan(untracked) else untracked

    if pd.notna(clean) and clean >= CFG["tcl_min_loss"]:
        years = list(range(lo, hi + 1))
        per = np.nan_to_num(np.array([val(row, f"lossclean_frac_{y}") for y in years]))
        onset = years[int(per.argmax())]
        if per.max() / clean < CFG["tcl_min_concentration"]:
            return {"status": "ambiguous", "reason": "树木损失分散在多年，onset 不明确"}
        ndvi_ok = ndvi_check(row, onset)
        gl = val(row, "glclu_nonforest2020_frac")
        glclu_ok = bool(onset < 2020 and pd.notna(gl) and gl / clean >= CFG["glclu_min_nonforest"])
        n = int(ndvi_ok) + int(glclu_ok)
        conf = {2: "high", 1: "medium", 0: "low"}[n]
        return {"status": "loss", "onset": onset, "confidence": conf,
                "ndvi_ok": ndvi_ok, "glclu_ok": glclu_ok,
                "reason": f"树木损失 {clean:.0%}（{conf}）"}

    if raw_total <= CFG["stable_max_loss"] and untracked <= CFG["stable_max_untracked"]:
        return {"status": "flat"}
    if untracked > CFG["stable_max_untracked"]:
        return {"status": "ambiguous", "reason": "有 Hansen 无法追踪的再生林，无法确认无损失"}
    return {"status": "ambiguous", "reason": "有少量或窗口外的树木损失"}


# ------------------------------------------------------------------ combine
def label_row(row):
    """返回 (label, onset_year, tcl_confidence, ndvi_ok, glclu_ok, reason)"""
    none = (None, None, None)

    # 优先级：urban > tree_cover_loss > seasonal > stable，其余丢弃
    b, onset = building_rule(row)
    if b == "nodata":
        return ("drop", None, *none, "缺少建筑数据")
    if b == "persistent":
        return ("urban", onset, *none, "建筑占比持续上升")
    if b == "ambiguous":
        return ("drop", None, *none, "建筑变化不明确")

    t = tree_rule(row)
    if t["status"] == "loss":
        return ("tree_cover_loss", t["onset"], t["confidence"],
                t["ndvi_ok"], t["glclu_ok"], t["reason"])
    if t["status"] == "ambiguous":
        return ("drop", None, *none, t["reason"])

    w = water_rule(row)
    if w["valid_months"] == 0:
        return ("drop", None, *none, "没有有效的水体观测")
    if not w["permanent"] and w["seasonal_years"] >= CFG["seasonal_min_years"]:
        return ("seasonal", None, *none, f"{w['seasonal_years']} 年有涨有落")
    if w["permanent"]:
        return ("stable", None, *none, "永久水体")
    if w["wet_years"] <= CFG["stable_max_wet_years"]:
        return ("stable", None, *none, "无明显变化")
    return ("drop", None, *none,
            f"水体信号不明确（{w['wet_years']} 年见过水：可能是一次性洪水或河漫滩）")


def main(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if "area" not in df.columns:   # 兼容没有 area 列的 CSV：从 patch_id 前缀推出
        df["area"] = df["patch_id"].str.rsplit("_", n=2).str[0]
    print(f"读入 {len(df)} 个 patch")

    out = df.apply(label_row, axis=1, result_type="expand")
    out.columns = ["label", "onset_year", "tcl_confidence", "ndvi_ok", "glclu_ok", "reason"]
    df = pd.concat([df, out], axis=1)
    df["onset_year"] = df["onset_year"].astype("Int64")

    keep = ["patch_id", "area", "lon", "lat", "label", "onset_year",
            "tcl_confidence", "ndvi_ok", "glclu_ok", "reason"]
    df[keep].to_csv("labels.csv", index=False)

    print("\n各区各类数量：")
    print(pd.crosstab(df["area"], df["label"], margins=True))
    print("\n各区各类占比（不含 drop）：")
    kept = df[df["label"] != "drop"]
    print(pd.crosstab(kept["area"], kept["label"], normalize="index").round(3))
    print("\nonset 年份分布：")
    print(pd.crosstab(kept["label"], kept["onset_year"]))
    tcl = df[df["label"] == "tree_cover_loss"]
    if len(tcl):
        print("\ntree_cover_loss 置信度（high 用于测试；全部用于训练）：")
        print(pd.crosstab(tcl["area"], tcl["tcl_confidence"], margins=True))
    print("\n被丢弃的原因：")
    print(df.loc[df["label"] == "drop", "reason"].value_counts())


if __name__ == "__main__":
    paths = sys.argv[1:]
    if not paths:   # 直接点 VS Code 的运行按钮时没有参数：自动找脚本所在文件夹里的特征 CSV
        from pathlib import Path
        here = Path(__file__).resolve().parent
        paths = sorted(str(p) for p in here.glob("label_features_*.csv"))
        if not paths:
            sys.exit(f"在 {here} 里没有找到 label_features_*.csv。\n"
                     "请把 01 导出的 CSV 放进这个文件夹，或运行：\n"
                     "  python 02_make_labels.py label_features_santa_cruz.csv")
        print("自动读取：", *[Path(p).name for p in paths])
    main(paths)
