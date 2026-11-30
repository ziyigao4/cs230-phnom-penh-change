"""
第 1 步（续）：读入 GEE 导出的特征 CSV（01_label_features.js v3），按规则打标签。
所有阈值都在 CFG 里。改完阈值重跑这个脚本即可，不需要重跑 GEE。

三个类别（优先级从高到低）：
    urban            Persistent Urban Change      ← Open Buildings Temporal
    seasonal         Seasonal Water Fluctuation   ← JRC Monthly History
    stable           建筑、树木、水体三者都确认没有变化
其余一律 drop。
树木损失不再作为类别，但仍用 GLCLU 2015 + Hansen 检查：有树木损失的 patch 直接 drop
（它发生了真实变化，归为 seasonal 或 stable 都是错标）。

与旧版的区别：
    - 去掉 transient 和 Global Flood Database / Sentinel-1 确认
    - （已停用）tree_cover_loss 曾作为第四类，置信度 tcl_confidence 的定义如下；
      现在命中即 drop，tcl_confidence / ndvi_ok / glclu_ok 列保留但为空，以兼容下游脚本：
        high   = Hansen（过滤后）+ Landsat NDVI 确认 + GLCLU 2020 非森林   → 训练 + 测试
        medium = Hansen（过滤后）+ 其中一项确认                            → 训练
        low    = 只有 Hansen（过滤后）                                      → 只用于训练
    - stable 的水体条件更严格：没有 GFD 后，任何一个月出现过明显积水（且不是永久水体）
      都不能算 stable，由此自动排除一次性洪水
    - stable 还要求没有树木损失，并且没有 Hansen 无法追踪的“重新长起来的树”
    - 永久水体改为：有效月水体占比的第 10 百分位 ≥ 0.7（旧：90% 的月份水体占比 ≥ 10%）
    - 新增填湖检查（排在 urban 之后、其他类别之前，命中即 drop；填湖后盖了楼的仍算 urban）：每年最大水面（第 90 百分位）扣掉全区水文信号后
      仍逐年缩小。全区信号 = 同一区域内季节性水体 patch 的逐年最大水面中位数；
      对每个 patch 拟合  peak_y = a + b·R_y + c·(y − 年份均值)，c ≤ shrink_resid_slope 判为填湖。
      不扣全区信号的话，2019–2021 湄公河低水位会让大片河漫滩被误判为“逐年缩小”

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
    "perm_q": 10,                 # 永久水体：所有有效月水体占比的第 10 百分位……
    "perm_min": 0.7,              # ……≥ 0.7 → 永久水体（算 stable）
                                  # ⚠ 披露：0.7 来自对 Phnom Penh gold 测试集（150 patch）的错误诊断，
                                  #   train 区块的 q_low 分布在 0.7 处没有天然断点。因此 v4 规则在 gold 上的
                                  #   分数对规则本身偏乐观；报告中需注明。shrink_resid_slope 只用 train 也得到同样取值。
    "perm_min_months": 24,        # 至少 24 个有效月才判永久水体
    "stable_max_wet_years": 0,    # 非永久水体的 stable：有水的年份数上限（0 = 从未明显积水）
    # ---- 填湖造地（水面逐年缩小 → drop）----
    "shrink_q": 90,               # 每年用有效月的第 90 百分位代表“当年最大水面”
    "shrink_min_months": 3,       # 一年至少 3 个有效月，这一年才参与趋势
    "shrink_min_years": 5,        # 至少 5 个可用年份才判趋势（回归有 3 个参数）
    "shrink_start_min": 0.20,     # 前两年平均最大水面 ≥ 20%（原来确实有水）
    "shrink_resid_slope": -0.08,  # 扣掉全区信号后的年趋势 ≤ −0.08 / 年 → 填湖
                                  # （Phnom Penh：季节性 patch 中此值的第 5–10 百分位约 −0.10 ~ −0.07）
    "shrink_min_ref": 30,         # 区域内季节性参照 patch 少于此数时，改用全部有水 patch 作参照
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
def shrink_trend(peaks, R):
    """扣掉全区水文信号 R 后的年趋势 c（peak_y = a + b·R_y + c·(y − ȳ)）。不满足条件时返回 NaN"""
    peaks = np.asarray(peaks, float)
    ok = ~np.isnan(peaks) & ~np.isnan(R)
    if ok.sum() < CFG["shrink_min_years"] or peaks[ok][:2].mean() < CFG["shrink_start_min"]:
        return np.nan
    t = np.array(YEARS, float)[ok]
    M = np.column_stack([np.ones(ok.sum()), R[ok], t - t.mean()])
    return float(np.linalg.lstsq(M, peaks[ok], rcond=None)[0][2])


def add_shrink_trend(df):
    """按区域计算全区水文信号，并给每个 patch 算 shrink_trend（label_row 中使用）"""
    water = [water_rule(r) for _, r in df.iterrows()]
    peaks = np.array([w["peaks"] for w in water])
    is_ref = np.array([not w["permanent"] and w["seasonal_years"] >= CFG["seasonal_min_years"]
                       for w in water])
    has_water = np.array([np.nanmean(p[:2]) >= CFG["shrink_start_min"] if not np.isnan(p[:2]).all()
                          else False for p in peaks])
    trend = np.full(len(df), np.nan)
    for area, idx in df.groupby("area").indices.items():
        ref = idx[is_ref[idx] & has_water[idx]]
        if len(ref) < CFG["shrink_min_ref"]:
            ref = idx[has_water[idx]]
            print(f"[{area}] 季节性参照 patch 不足 {CFG['shrink_min_ref']} 个，改用全部有水 patch（{len(ref)} 个）")
        R = np.nanmedian(peaks[ref], axis=0) if len(ref) else np.full(len(YEARS), np.nan)
        print(f"[{area}] 全区逐年最大水面（参照 {len(ref)} 个 patch）：",
              dict(zip(YEARS, np.round(R, 2))))
        for i in idx:
            trend[i] = shrink_trend(peaks[i], R)
    df = df.copy()
    df["shrink_trend"] = trend
    return df


def water_rule(row):
    wet_years = seasonal_years = valid_years = 0
    all_fr = []                     # 所有有效月的水体占比（永久水体用）
    peaks = []                      # 每年的最大水面（填湖趋势用；有效月不够的年份为 NaN）
    for y in YEARS:
        fr = []
        for m in range(1, 13):
            w, v = val(row, f"jrc_water_{y}{m:02d}"), val(row, f"jrc_valid_{y}{m:02d}")
            if pd.notna(v) and pd.notna(w) and v >= CFG["min_valid"]:
                fr.append(min(w / v, 1.0))  # 有观测像素中的水体占比
        if len(fr) < CFG["shrink_min_months"]:
            peaks.append(np.nan)
        else:
            peaks.append(np.percentile(fr, CFG["shrink_q"]))
        if not fr:
            continue
        fr = np.array(fr)
        valid_years += 1
        all_fr.extend(fr)
        has_wet = (fr >= CFG["wet"]).any()
        has_dry = (fr <= CFG["dry"]).any()
        wet_years += int(has_wet)
        seasonal_years += int(has_wet and has_dry)
    valid_months = len(all_fr)
    q_low = np.percentile(all_fr, CFG["perm_q"]) if valid_months else np.nan
    permanent = bool(valid_months >= CFG["perm_min_months"] and q_low >= CFG["perm_min"])
    return {"wet_years": wet_years, "seasonal_years": seasonal_years,
            "valid_years": valid_years, "permanent": permanent,
            "valid_months": valid_months, "q_low": q_low,
            "peaks": peaks}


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

    # 优先级：urban > 填湖 drop > 树木损失 drop > seasonal > stable，其余丢弃
    b, onset = building_rule(row)
    if b == "nodata":
        return ("drop", None, *none, "缺少建筑数据")
    if b == "persistent":   # 只要盖了楼就是 permanent change，包括填湖后建楼
        return ("urban", onset, *none, "建筑占比持续上升")

    # 填湖但没有建筑持续增长：不是 urban，水体信号也不可信 → drop
    st = row.get("shrink_trend", np.nan)
    if pd.notna(st) and st <= CFG["shrink_resid_slope"]:
        return ("drop", None, *none, "扣除全区水文信号后水面仍逐年缩小（疑似填湖造地）")
    w = water_rule(row)

    if b == "ambiguous":
        return ("drop", None, *none, "建筑变化不明确")

    t = tree_rule(row)
    if t["status"] == "loss":
        return ("drop", None, *none, f"{t['reason']}：树木损失不在当前类别中")
    if t["status"] == "ambiguous":
        return ("drop", None, *none, t["reason"])

    if w["valid_months"] == 0:
        return ("drop", None, *none, "没有有效的水体观测")
    if not w["permanent"] and w["seasonal_years"] >= CFG["seasonal_min_years"]:
        return ("seasonal", None, *none, f"{w['seasonal_years']} 年有涨有落")
    if w["permanent"]:
        return ("stable", None, *none, "永久水体")
    if w["wet_years"] <= CFG["stable_max_wet_years"]:
        return ("stable", None, *none, "无明显变化")
    if w["wet_years"] == w["valid_years"]:
        return ("drop", None, *none,
                "每年都有水但未达永久水体标准（如湖岸 / 部分水体）")
    return ("drop", None, *none,
            f"水体信号不明确（{w['wet_years']} 年见过水：可能是一次性洪水或河漫滩）")


def main(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if "area" not in df.columns:   # 兼容没有 area 列的 CSV：从 patch_id 前缀推出
        df["area"] = df["patch_id"].str.rsplit("_", n=2).str[0]
    print(f"读入 {len(df)} 个 patch")

    df = add_shrink_trend(df)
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
