# 数据溯源与复算

`data/processed/` 的五张 CSV 是**冻结资产**（入库、只读，md5 记录在 `docs/schema.md` §1.1）。
本目录不修改它们，只回答两个问题：**这些数字从哪来**、**怎么证明它们没算错**。

## 1. 原始数据

| 项目 | 内容 |
|---|---|
| 来源 | USDA FoodData Central |
| 子库 | SR Legacy 2018-04（约 7,800 条）、Foundation Foods 2025-04-24（约 2,000 条） |
| 下载页 | https://fdc.nal.usda.gov/download-datasets.html |
| 文件 | `FoodData_Central_sr_legacy_food_csv_2018-04.zip`（6.07 MB）、`FoodData_Central_foundation_food_csv_2025-04-24.zip`（3.42 MB） |
| 许可 | 美国联邦政府作品，公有领域 |

原始包**不入库**（解压后约 50 MB）。需要复算时自行下载解压，用 `--raw` 指向 SR Legacy 解压目录。

## 2. 五张表怎么来的

```
food.csv + food_nutrient.csv（USDA 原始）
  ↓ 按 fdc_id 取 24 项营养素（nutrient_id 见下表）
ingredients_zh.csv   每 100 g 可食部生重 + is_proxy 标记
  × recipe_items.csv 手工整理的菜品用料克数（2 人份）
recipe_nutrition.csv 逐菜 24 项营养合计 + cover_* 覆盖率
  ↔ evaluator.py --check 做表内算术自洽
dri_targets.csv      每日约束（轻体力成年女性 1800 kcal）
```

### 24 项营养素与 FDC nutrient_id

| 字段 | nutrient_id | 字段 | nutrient_id | 字段 | nutrient_id |
|---|---|---|---|---|---|
| kcal | 1008 | potassium_mg | 1092 | b2_mg | 1166 |
| protein_g | 1003 | calcium_mg | 1087 | b3_mg | 1167 |
| fat_g | 1004 | iron_mg | 1089 | b6_mg | 1175 |
| carb_g | 1005 | zinc_mg | 1095 | folate_ug | 1177 |
| fiber_g | 1079 | selenium_ug | 1103 | b12_ug | 1178 |
| sodium_mg | 1093 | magnesium_mg | 1090 | vk_ug | 1185 |
| va_rae_ug | 1106 | phosphorus_mg | 1091 | chol_mg | 1253 |
| ve_mg | 1109 | vc_mg | 1162 | b1_mg | 1165 |

### 两条不可省略的口径

1. **每人份 vs 每份菜**：`recipe_nutrition.csv` 是 2 人份合计，评估器一律除以 `份数` 再判定，
   否则会把「一盘菜的总量」当成「一个人吃的量」。
2. **缺失 ≠ 0**：USDA 未检出的营养素在 `ingredients_zh.csv` 留空（不是填 0），另用 `缺失字段`
   列声明；菜品层只累加有数据的部分并输出 `cover_<字段>` 覆盖率，覆盖率 <95% 的单元格在求值时
   判为「覆盖不足」并跳过。把缺失当 0 会系统性拉低达标率，是把「不知道」误当成「没有」。

## 3. 复算（证明数字来自 USDA）

```bash
# 只校验食材表：把 ingredients_zh.csv 的每 100 g 数值与原始 food_nutrient.csv 逐格比对
python data/build/verify_frozen.py --raw "D:\path\to\FoodData_Central_sr_legacy_food_csv_2018-04"

# 再加一层：菜品营养 = 明细 × 食材系数（等价于 src/constraints/evaluator.py --check）
python data/build/verify_frozen.py --raw "D:\path\to\...\2018-04" --with-recipes
```

期望输出 `一致`。若报 `不一致`，说明要么原始包版本不对，要么有人改过冻结表。
