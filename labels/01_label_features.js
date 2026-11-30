/**** 01_label_features.js  (v3) ***********************************************
 * 每个 320 m patch 的标签特征 → 导出 CSV，交给 02_make_labels.py 按规则打标签
 *
 * 四个标签所需的数据源：
 *   Urban Change        ← Open Buildings Temporal（逐年建筑比例）
 *   Seasonal Water      ← JRC Monthly History v1.4（逐月水体 / 有效观测比例）
 *   Tree Cover Loss     ← 森林基准：GLAD GLCLU 2015（树高 ≥ 5 m）
 *                         损失年份：Hansen GFC v1.13 lossyear
 *   Stable              ← 以上三者共同判定（在 02 中完成）
 *
 * v2 改动：
 *   - 删除 Global Flood Database（一次性洪水由 JRC 逐月规则自动排除）
 *   - 删除 transient 用的 Sentinel-1 确认步骤
 *   - 新增树木损失特征，森林基准用 2015 年（而不是 Hansen 的 2000 年）
 * v3 改动：
 *   - 新增 Tree Cover Loss 置信度证据：① 连通性过滤 ② Landsat NDVI ③ GLCLU 2020
 *
 * 输出列（全部是 patch 内像素的均值，范围 0–1）：
 *   patch_id, area, lon, lat
 *   bld_frac_YYYY    建筑像素比例（building_presence ≥ 阈值），分母为全部像素
 *   bld_valid_YYYY   当年有 Open Buildings 数据的像素比例
 *                    （年份 2016–OBT_END_YEAR：2022–2023 只用来确认建筑变化是否保持住）
 *   jrc_water_YYYYMM 被判为水体的像素比例，分母为全部像素
 *   jrc_valid_YYYYMM 当月有有效观测的像素比例
 *   forest2015_frac  2015 年为森林（GLCLU 树高 ≥ 5 m）的像素比例
 *   loss_frac_YYYY   2015 年为森林、且 Hansen 记录在 YYYY 年发生损失的像素比例
 *   untracked_frac   2015 年为森林、但 Hansen 已在 2001–2015 年记录过损失的像素比例
 *                    （Hansen 只记录第一次损失，这些重新长起来的树如果再被砍，
 *                      不会出现在 loss_frac 中 → 02 中该比例高的 patch 应丢弃）
 *
 *   —— Tree Cover Loss 置信度证据（只针对 LOSS_START–LOSS_END 年的损失）——
 *   ① lossclean_frac        过滤后（连成片 ≥ MIN_CONNECTED_PIXELS 个 30 m 像素）的损失比例
 *      lossclean_frac_YYYY  过滤后、在 YYYY 年发生的损失比例（用来判断 onset 与年份集中度）
 *   ② ndvi_YYYY             Landsat 7/8/9 年度 NDVI 中位数，只在“过滤后的损失像素”上取平均
 *                           （patch 内没有过滤后损失像素时为空值）；年份 NDVI_START–NDVI_END
 *   ③ glclu_nonforest2020_frac  过滤后的损失像素中，GLCLU 2020 已不是森林的部分（分母为全部像素）
 *
 * 在 02 中（建议规则，阈值可调）：
 *   hansen_ok = lossclean_frac ≥ 0.20 且 max(lossclean_frac_YYYY) / lossclean_frac ≥ 0.6
 *   onset Y   = argmax(lossclean_frac_YYYY)
 *   ndvi_ok   = ndvi_(Y-1) − mean(ndvi_(Y+1), ndvi_(Y+2)) ≥ 0.15
 *   glclu_ok  = glclu_nonforest2020_frac / lossclean_frac ≥ 0.5   （onset = 2020 时不适用）
 *   high = hansen_ok & ndvi_ok & glclu_ok；medium = hansen_ok & 恰好一项确认；其余丢弃
 *
 * 在 02 中：水体比例 = jrc_water / jrc_valid；建筑比例 = bld_frac / bld_valid
 *******************************************************************************/

// ============================ 配置 ============================
var CONFIG = {
  AREA_NAME: 'phnom_penh',

  // ↓↓↓ 研究区与网格：01 / 04 / 08 三个脚本必须完全一致 ↓↓↓
  // Phnom Penh：80 × 80 个 patch（25.6 km × 25.6 km），UTM 48N 中与 320 m 网格对齐
  // 范围约 104.81–105.05°E，11.45–11.68°N；向内缩 1 m，避免多出一圈边缘格子
  REGION: ee.Geometry.Rectangle({coords: [479681, 1265281, 505279, 1290879], proj: 'EPSG:32648', geodesic: false}),
  CRS: 'EPSG:32648',
  CRS_TRANSFORM: [10, 0, 479680, 0, -10, 1290880],
  EXPECTED_PATCHES: 6400,

  PATCH: 320,
  START_YEAR: 2016,
  END_YEAR: 2021,

  OBT_PRESENCE_THRESHOLD: 0.41,   // 东南亚阈值（依据 Open Buildings 技术报告）
  OBT_SCALE: 4,                   // Open Buildings 有效分辨率约 4 m
  OBT_END_YEAR: 2023,             // 比影像多两年，用于确认建筑增长是持续的
  // 森林基准：GLAD GLCLU v2 2015 年土地覆盖图（30 m，与 Hansen 同一实验室、同一“树”定义）
  GLCLU_2015: 'projects/glad/GLCLU2020/v2/LCLUC_2015',
  // 图例中“树高 ≥ 5 m”的取值区间（陆地 / 湿地两段）。
  // ⚠ 请对照官方图例确认：
  //   https://storage.googleapis.com/earthenginepartners-hansen/GLCLU2000-2020/v2/legend.xlsx
  TREE_RANGES: [[27, 48], [127, 148]],
  GLCLU_2020: 'projects/glad/GLCLU2020/v2/LCLUC_2020',   // ③ 损失后是否仍为森林

  // Tree Cover Loss 置信度证据
  LOSS_START: 2017,               // 可作为 onset 的年份（2016 无变化前基准，2021 无足够变化后观测）
  LOSS_END: 2020,
  MIN_CONNECTED_PIXELS: 5,        // ① 连通性过滤：至少 5 个相连的 30 m 像素（约 0.45 ha）
  NDVI_START: 2015,               // ② NDVI 年份：onset 前一年 … onset 后两年
  NDVI_END: 2022,

  DRIVE_FOLDER: 'cs230_labels'
};
// =============================================================

var YEARS = [];
for (var yy = CONFIG.START_YEAR; yy <= CONFIG.END_YEAR; yy++) { YEARS.push(yy); }
var OBT_YEARS = [];
for (var oy = CONFIG.START_YEAR; oy <= CONFIG.OBT_END_YEAR; oy++) { OBT_YEARS.push(oy); }
var proj = ee.Projection(CONFIG.CRS);

// ---------------- 1. patch 网格（与原 01 相同的 coveringGrid） ----------------
var grid = CONFIG.REGION.coveringGrid(proj, CONFIG.PATCH).map(function(f) {
  var c = f.geometry().centroid(1, proj).coordinates();            // UTM 米坐标
  var col = ee.Number(c.get(0)).divide(CONFIG.PATCH).floor().int();
  var row = ee.Number(c.get(1)).divide(CONFIG.PATCH).floor().int();
  var ll = f.geometry().centroid(1).coordinates();                 // 经纬度，用于 QC
  return f.set({
    patch_id: ee.String(CONFIG.AREA_NAME + '_')
      .cat(col.format('%d')).cat('_').cat(row.format('%d')),
    area: CONFIG.AREA_NAME,
    lon: ll.get(0),
    lat: ll.get(1)
  });
});

// 不做任何抽样：研究区内的每一个 patch 都计算特征并导出
var patches = grid;

// ---------------- 2. Open Buildings Temporal：逐年建筑比例 ----------------
var OBT = ee.ImageCollection('GOOGLE/Research/open-buildings-temporal/v1');
var obtBands = [];
var obtNames = [];

OBT_YEARS.forEach(function(y) {
  var s = ee.Date.fromYMD(y, 1, 1).millis().divide(1000);
  var e = ee.Date.fromYMD(y + 1, 1, 1).millis().divide(1000);
  var col = OBT.filterBounds(CONFIG.REGION)
    .filter(ee.Filter.gte('inference_time_epoch_s', s))
    .filter(ee.Filter.lt('inference_time_epoch_s', e))
    .select('building_presence');

  var mos = ee.Image(ee.Algorithms.If(col.size().gt(0),
    col.mosaic(),
    ee.Image.constant(0).rename('building_presence').selfMask()));

  obtBands.push(mos.gte(CONFIG.OBT_PRESENCE_THRESHOLD).unmask(0).rename('bld_frac_' + y));
  obtBands.push(mos.mask().gt(0).unmask(0).rename('bld_valid_' + y));
  obtNames.push('bld_frac_' + y, 'bld_valid_' + y);
});
var obtImg = ee.Image.cat(obtBands);

// ---------------- 3. JRC Monthly History：逐月水体与有效观测 ----------------
// 编码：0 = 无观测，1 = 非水体，2 = 水体
var jrcBands = [];
var jrcNames = [];

YEARS.forEach(function(y) {
  for (var m = 1; m <= 12; m++) {
    var mm = (m < 10 ? '0' : '') + m;
    var tag = y + mm;
    var w = ee.Image('JRC/GSW1_4/MonthlyHistory/' + y + '_' + mm).select('water').unmask(0);
    jrcBands.push(w.eq(2).rename('jrc_water_' + tag));
    jrcBands.push(w.gt(0).rename('jrc_valid_' + tag));
    jrcNames.push('jrc_water_' + tag, 'jrc_valid_' + tag);
  }
});

// ---------------- 4. 树木损失：2015 年森林基准 + Hansen 损失年份 ----------------
function forestMask(lc) {                                          // GLCLU 取值 → 树高 ≥ 5 m
  var f = ee.Image(0);
  CONFIG.TREE_RANGES.forEach(function(r) { f = f.or(lc.gte(r[0]).and(lc.lte(r[1]))); });
  return f.unmask(0);
}
var lc2015 = ee.Image(CONFIG.GLCLU_2015).select(0);
var lc2020 = ee.Image(CONFIG.GLCLU_2020).select(0);
var forest2015 = forestMask(lc2015);
var forest2020 = forestMask(lc2020);

var gfc = ee.Image('UMD/hansen/global_forest_change_2025_v1_13');
var lossyear = gfc.select('lossyear').unmask(0);                    // 1–25 = 2001–2025，0 = 无损失

var hBands = [
  forest2015.rename('forest2015_frac'),
  // 2015 年有树，但 Hansen 在 2001–2015 已记录过损失：之后再砍也检测不到
  forest2015.and(lossyear.gt(0)).and(lossyear.lte(15)).rename('untracked_frac')
];
var hNames = ['forest2015_frac', 'untracked_frac'];

YEARS.forEach(function(y) {
  hBands.push(forest2015.and(lossyear.eq(y - 2000)).rename('loss_frac_' + y));
  hNames.push('loss_frac_' + y);
});

// ---------------- 4b. Tree Cover Loss 置信度证据 ----------------
// ① 连通性过滤：在 Hansen 原生 30 m 网格上计算连通像素数，去掉零星的单个 / 边缘像素
var lossWin = forest2015
  .and(lossyear.gte(CONFIG.LOSS_START - 2000))
  .and(lossyear.lte(CONFIG.LOSS_END - 2000));
var lossClean = lossWin.selfMask()
  .reproject(gfc.projection())
  .connectedPixelCount(50, true)
  .gte(CONFIG.MIN_CONNECTED_PIXELS)
  .unmask(0);

hBands.push(lossClean.rename('lossclean_frac'));
hNames.push('lossclean_frac');
for (var ly = CONFIG.LOSS_START; ly <= CONFIG.LOSS_END; ly++) {
  hBands.push(lossClean.and(lossyear.eq(ly - 2000)).rename('lossclean_frac_' + ly));
  hNames.push('lossclean_frac_' + ly);
}

// ③ GLCLU 2020：过滤后的损失像素中，2020 年已不再是森林的部分
hBands.push(lossClean.and(forest2020.not()).rename('glclu_nonforest2020_frac'));
hNames.push('glclu_nonforest2020_frac');

// ② Landsat 年度 NDVI（独立于 Sentinel-2 的传感器），只在过滤后的损失像素上取值
function landsatNdvi(nir, red) {
  return function(img) {
    var qa = img.select('QA_PIXEL');
    var clear = qa.bitwiseAnd(1 << 1).eq(0)          // dilated cloud
      .and(qa.bitwiseAnd(1 << 3).eq(0))              // cloud
      .and(qa.bitwiseAnd(1 << 4).eq(0));             // cloud shadow
    var sr = img.select([nir, red]).multiply(0.0000275).add(-0.2);
    return sr.normalizedDifference([nir, red]).rename('ndvi')
      .updateMask(clear)
      .copyProperties(img, ['system:time_start']);
  };
}
var lsStart = ee.Date.fromYMD(CONFIG.NDVI_START, 1, 1);
var lsEnd = ee.Date.fromYMD(CONFIG.NDVI_END + 1, 1, 1);
function lsCol(id, nir, red) {
  return ee.ImageCollection(id).filterBounds(CONFIG.REGION)
    .filterDate(lsStart, lsEnd).map(landsatNdvi(nir, red));
}
var landsat = lsCol('LANDSAT/LE07/C02/T1_L2', 'SR_B4', 'SR_B3')
  .merge(lsCol('LANDSAT/LC08/C02/T1_L2', 'SR_B5', 'SR_B4'))
  .merge(lsCol('LANDSAT/LC09/C02/T1_L2', 'SR_B5', 'SR_B4'));

var ndviBands = [];
var ndviNames = [];
for (var ny = CONFIG.NDVI_START; ny <= CONFIG.NDVI_END; ny++) {
  var yrCol = landsat.filterDate(ee.Date.fromYMD(ny, 1, 1), ee.Date.fromYMD(ny + 1, 1, 1));
  var med = ee.Image(ee.Algorithms.If(yrCol.size().gt(0),
    yrCol.median(), ee.Image.constant(0).rename('ndvi').selfMask()));
  ndviBands.push(med.updateMask(lossClean).rename('ndvi_' + ny));   // 掩膜外的像素不参与平均
  ndviNames.push('ndvi_' + ny);
}

// ---------------- 5. 按 patch 统计 ----------------
// Open Buildings 用 4 m 统计；JRC 与 Hansen 采样到与 S2 / DW 相同的 10 m 网格
var stats = obtImg.reduceRegions({
  collection: patches,
  reducer: ee.Reducer.mean(),
  crs: CONFIG.CRS,
  scale: CONFIG.OBT_SCALE,
  tileScale: 4
});

// NDVI 波段带掩膜：均值只在过滤后的损失像素上计算，无此类像素时为空值
stats = ee.Image.cat(jrcBands.concat(hBands, ndviBands)).reduceRegions({
  collection: stats,
  reducer: ee.Reducer.mean(),
  crs: CONFIG.CRS,
  crsTransform: CONFIG.CRS_TRANSFORM,
  tileScale: 4
});

// ---------------- 6. 导出 ----------------
var selectors = ['patch_id', 'area', 'lon', 'lat'].concat(obtNames, jrcNames, hNames, ndviNames);

Export.table.toDrive({
  collection: stats,
  description: 'label_features_' + CONFIG.AREA_NAME,
  folder: CONFIG.DRIVE_FOLDER,
  fileFormat: 'CSV',
  selectors: selectors
});

// ---------------- 7. 诊断与可视化 ----------------
print('patch 总数（应为 ' + CONFIG.EXPECTED_PATCHES + '）', grid.size());
print('导出列数', selectors.length);

Map.centerObject(CONFIG.REGION, 12);
Map.addLayer(ee.Image().paint(grid, 0, 1), {palette: 'white'}, 'patch grid', false);
Map.addLayer(obtBands[obtBands.length - 2].selfMask(), {palette: 'c4281b'},
  'buildings ' + CONFIG.OBT_END_YEAR);
Map.addLayer(ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('seasonality').selfMask(),
  {min: 1, max: 12, palette: ['d4f1ff', '0000ff']}, 'JRC seasonality (months)', false);
Map.addLayer(forest2015.selfMask(), {palette: '397d49'}, 'forest 2015 (GLCLU, ≥5 m)');
Map.addLayer(lossWin.selfMask(), {palette: 'ffcc00'},
  'tree loss ' + CONFIG.LOSS_START + '–' + CONFIG.LOSS_END + '（过滤前）', false);
Map.addLayer(lossClean.selfMask(), {palette: 'ff4400'},
  'tree loss ' + CONFIG.LOSS_START + '–' + CONFIG.LOSS_END + '（过滤后）');
Map.addLayer(forest2020.selfMask(), {palette: '1f5f2e'}, 'forest 2020 (GLCLU)', false);
print('每年 Landsat 景数（NDVI 用）', ee.List.sequence(CONFIG.NDVI_START, CONFIG.NDVI_END).map(function(y) {
  y = ee.Number(y);
  return ee.List([y, landsat.filterDate(ee.Date.fromYMD(y, 1, 1), ee.Date.fromYMD(y.add(1), 1, 1)).size()]);
}));

// 图例检查：研究区内 GLCLU 2015 各取值的像素数。
// 对照 legend.xlsx 确认 TREE_RANGES 覆盖了“树高 ≥ 5 m”的全部取值；
// 并在地图上点几处已知的林地 / 农田，用 Inspector 查看其取值。
print('GLCLU 2015 取值直方图（研究区）', lc2015.reduceRegion({
  reducer: ee.Reducer.frequencyHistogram(),
  geometry: CONFIG.REGION, scale: 30, maxPixels: 1e9
}));
Map.addLayer(lc2015, {min: 0, max: 255}, 'GLCLU 2015 raw (Inspector 查值)', false);
Map.addLayer(ee.Image().paint(CONFIG.REGION, 0, 2), {palette: 'yellow'}, 'study region');