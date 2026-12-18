# 数据说明书 v2（USDA FoodData Central + 手工菜谱）

课程：《人工智能》课程项目 · 题目方向「基于群智能优化的智能饮食规划系统」
数据集版本：v2 · 2026-12-17

---

## 1. 数据来源与许可

| 项目 | 内容 |
|---|---|
| 来源 | USDA FoodData Central（美国农业部食物成分数据库） |
| 子库 | SR Legacy 2018-04（约 7,800 条基础食材）、Foundation Foods 2025-04-24（约 2,000 条实测） |
| 下载页 | https://fdc.nal.usda.gov/download-datasets.html |
| 直接下载 | `https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip`（6.07 MB）<br>`https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_foundation_food_csv_2025-04-24.zip`（3.42 MB） |
| 许可 | 美国联邦政府作品，属公有领域，可自由使用与再分发 |
| 下载日期 | 2026-12-17 |

原始压缩包保存在 `data/raw/` 下（`fdc_sr_legacy_2018-04.zip`、`fdc_foundation_2025-04-24.zip`，**未做任何改动**），
解压后由 `extract_raw.py` 展开到 `data/raw/`；五个业务 CSV 由 `build_dataset.py` 重建到 `data/processed/`，可完整复现。

## 2. 处理流程

```
raw/ 原始 CSV（food.csv、food_nutrient.csv、nutrient.csv …）
  ↓ 按 fdc_id 抽取 24 项营养素
  ↓ 中文食材名映射（80 项，逐条人工核对英文描述）
  ↓ 手工菜谱（86 道，逐项标克数）
  ↓ 按克数加权累加
├─ ingredients_zh.csv   食材营养表（每 100 g）
├─ recipes.csv          菜谱主表
├─ recipe_items.csv     菜谱—食材明细
├─ recipe_nutrition.csv 逐菜营养汇总 + 覆盖率
└─ dri_targets.csv      每日营养约束基准
  ↓
validate_dataset.py → validation_report.txt
```

## 3. 文件清单

| 文件 | 行数 | 说明 |
|---|---|---|
| `ingredients_zh.csv` | 80 | 食材主表，含 `is_proxy` 与缺失字段标注 |
| `recipes.csv` | 86 | 菜谱主表，7 个类别 |
| `recipe_items.csv` | 356 | 菜谱—食材明细（克数） |
| `recipe_nutrition.csv` | 86 | 逐菜营养汇总（含覆盖率与成本） |
| `dri_targets.csv` | 24 | 每日营养约束（下限/上限/约束类型/依据） |
| `build_dataset.py` | — | 一键重建全部业务表 |
| `validate_dataset.py` | — | 质量校验 + 组菜可行性试算 |
| `validation_report.txt` | — | 校验输出 |

菜谱类别分布：**荤菜 25、素菜 15、主食 11、早餐 10、加餐 10、汤 9、饮品 6**（共 86 道）。
七天菜单按每日 7 个坑位（早/主食/荤/素/汤/加餐/饮品）需 49 道，余量 37 道，不重样可行。

## 4. 营养素字段（24 项）

| 字段 | 中文 | 单位 | FDC nutrient_id |
|---|---|---|---|
| `kcal` | 能量 | kcal | 1008 |
| `protein_g` | 蛋白质 | g | 1003 |
| `fat_g` | 脂肪 | g | 1004 |
| `carb_g` | 碳水化合物 | g | 1005 |
| `fiber_g` | 膳食纤维 | g | 1079 |
| `sodium_mg` | 钠 | mg | 1093 |
| `potassium_mg` | 钾 | mg | 1092 |
| `calcium_mg` | 钙 | mg | 1087 |
| `iron_mg` | 铁 | mg | 1089 |
| `zinc_mg` | 锌 | mg | 1095 |
| `selenium_ug` | 硒 | μg | 1103 |
| `magnesium_mg` | 镁 | mg | 1090 |
| `phosphorus_mg` | 磷 | mg | 1091 |
| `va_rae_ug` | 维生素 A | μg RAE | 1106 |
| `ve_mg` | 维生素 E | mg α-TE | 1109 |
| `vc_mg` | 维生素 C | mg | 1162 |
| `b1_mg` | 维生素 B1（硫胺素） | mg | 1165 |
| `b2_mg` | 维生素 B2（核黄素） | mg | 1166 |
| `b3_mg` | 烟酸 | mg | 1167 |
| `b6_mg` | 维生素 B6 | mg | 1175 |
| `folate_ug` | 叶酸 | μg | 1177 |
| `b12_ug` | 维生素 B12 | μg | 1178 |
| `vk_ug` | 维生素 K | μg | 1185 |
| `chol_mg` | 胆固醇 | mg | 1253 |

> 约束实际使用 20 项（供能四项 + 纤维、钠、钾、钙、铁、锌、硒、镁、磷、VA、VE、VC、B1、B2、烟酸、B6、叶酸）；B12、VK、胆固醇（及能量四项中的部分）主要作展示与讨论。

## 5. 替代食材（`is_proxy = 1`，共 14 项）

FDC 以美式食物为主，部分中式食材无对应条目，只能用化学组成最接近的食物近似。**这些替代会系统性影响钠与糖的估值，论文中必须显式说明。**

| 中文名 | FDC 条目 | 偏差方向 |
|---|---|---|
| 挂面（干） | Pasta, dry, enriched | 蛋白略高、钠偏低 |
| 馒头 | Bread, white, toasted | 能量与脂肪偏高（实际约 220 kcal/100 g） |
| 鸡腿肉 | Chicken, thigh, meat and skin | 脂肪偏高 |
| 豆干 | Tofu, firm | 能量低估约 40%、蛋白偏低 |
| 韭菜 | Chives, raw | 粗纤维略低 |
| 茼蒿 | Chrysanthemum, garland, raw | 品种不同，维生素偏高 |
| 老抽 | Soy sauce, tamari | 钠更高、糖更低 |
| 豆瓣酱 | Miso | 钠与糖均偏低，发酵风味不同 |
| 番茄酱 | Tomato paste | 不含添加糖，能量偏低 |
| 香醋 | Vinegar, distilled | 无糖、无氨基酸 |
| 料酒 | Alcoholic beverage, wine, cooking | 酒精与糖含量不同 |
| 花椒 | Pepper, black | 用量 <1 g，影响可忽略 |
| 干辣椒 | Pepper, cayenne | 用量 2–3 g，影响可忽略 |
| 紫菜（干） | Seaweed, laver, raw | 干重按鲜重计，能量与碘严重低估 |

未采用的中式食材：蚝油、榨菜、腐乳、火腿、皮蛋（FDC 均无可用条目，已从菜谱中剔除或改用同类食材）。

## 6. 缺失值处理（v2 重要变更）

旧版把未检出的营养素填 0 并加标注列，这会直接污染"达标率"——0 与"未测"在约束求解里是两回事。v2 改为：

1. **食材层**：未检出即为空值（CSV 留空，Python 读入为 `NaN`），另设 `缺失字段` 列列出该食材缺哪几项。
2. **菜品层**：按克数加权求和时只累加有数据的部分，同时输出 `cover_<营养素>` 覆盖率（有数据的克重占比）与 `最低覆盖率_%`。
3. **校验器**：覆盖率 <95% 的（菜, 营养素）单元格判为"不可信"，求值与达标率统计时**跳过**，不按 0 计入。

当前 86 道菜中，16 道存在低覆盖单元格（共 80 个），主要是香菇缺 VA/VE/VC/VK/B12/胆固醇、虾仁缺纤维/硒/VA/VE/VC/B1。24 项营养素的平均覆盖率：VE 92.9%、VK 94.0%、VA 95.1%，其余均 ≥96%，能量与三大营养素 100%。

## 7. 校验结果（`validation_report.txt`）

- 356 条明细食材引用完整，无重复行，克数均在 (0, 500]
- `is_proxy` 与 `匹配等级` 完全一致，proxy 共 14 项
- 曾被填 0 的 5 处（虾仁纤维、香菇 B12、金针菇/北豆腐/南豆腐 VA）现已为空值
- 能量与"蛋白×4 + 脂肪×9 + 碳水×4"的最大偏差 29.5 kcal（<5%，属正常）
- 单日组菜试算（随机搜索）：**找到 0 违规菜单**，1792 kcal / 蛋白 101 g / 钠 1368 mg / 钙 1452 mg / 铁 21.1 mg / 纤维 23.2 g

## 8. 已知局限

1. 价格为示例估价（元/100 g），非真实市价，成本结论只能作相对比较。
2. 替代食材 14 项带来的偏差未做区间修正，只做方向性说明。
3. 菜谱克数为 2 人份的典型家常做法，个体差异未建模，也未考虑烹饪损失（维生素 C 与 B 族在加热后普遍下降 20%–50%）。
4. 数据是美式食物成分，中式烹饪用油量、酱油钠含量与美式差异较大，钠估值可能偏低（中式生抽钠约 5500 mg/100 g，与 FDC 接近，但实际用量常高于菜谱标称）。
5. 未覆盖碘、胆碱、生物素等无 DRI 硬约束的微量营养素。

## 9. 复现

```powershell
# 在仓库根目录执行（diet-planner/）
python data/reference/extract_raw.py   # 解压 data/raw/*.zip 到 data/raw/ 下的同名目录
python data/reference/build_dataset.py # 生成 5 张 CSV 到 data/processed/
python data/reference/validate_dataset.py  # 校验 + 生成 data/reference/validation_report.txt
```

依赖：`pandas`（`numpy` 随 pandas 安装）。原始 CSV 需保持 `data/raw/` 下目录结构不变。
