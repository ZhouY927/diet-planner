# 营养知识图谱 Schema（第一版）

本文件定义 NutriPlan 营养知识图谱第一版的实体、关系、ID 规则、单位口径，以及图谱与
`data/processed/` 下五个 CSV 的字段映射。实现见 [`src/kg/loader.py`](../src/kg/loader.py)。

## 1. 数据来源与冻结约定

五个 CSV 由 `期末报告/data/build_dataset.py` 从 USDA FoodData Central 原始数据生成，
属**已冻结的派生数据**：

| 文件 | 内容 |
|---|---|
| `ingredients_zh.csv` | 食材主表，24 项营养素按**每 100 g 可食部生重**给出 |
| `recipes.csv` | 菜谱主表（菜名、类别、份数、烹饪方式、口味等） |
| `recipe_items.csv` | 菜谱—食材明细，克数为**整道菜（2 人份）生重** |
| `recipe_nutrition.csv` | 逐菜营养汇总（整道菜总量 + 每份派生列 + 覆盖率 + 成本） |
| `dri_targets.csv` | 每日膳食目标（人均，轻体力活动成年女性基准） |

仓库内副本位于 `data/processed/`，与源文件逐字节一致；**任何环节都不得修改它们**，
需要不同口径时在图谱层折算（见 §4），不回写 CSV。

## 2. 实体（Entity）

| 实体 | ID 规则 | 关键属性 | 数据来源 |
|---|---|---|---|
| 食材 Ingredient | `I###`，沿用 CSV 的 `ingredient_id`（如 `I001`） | `name_zh`、`aliases`、`category`、`fdc_id`、`name_en`、`match_level`、`is_proxy`、`price_per_100g`、`missing_fields`、`nutrients`（每 100 g 非空营养值） | `ingredients_zh.csv` |
| 菜品 Recipe | `R##`，沿用 CSV 的 `recipe_id`（如 `R29`） | `name_zh`、`category`、`servings`、`taste`、`prep_minutes`、`ingredient_count`、`note`、`total_weight_g`、`min_coverage_pct`、`per_serving`（每份热量/蛋白/钠/脂肪供能比/成本） | `recipes.csv` + `recipe_nutrition.csv` |
| 营养素 Nutrient | `NUT_<CSV 字段名>`（如 `NUT_sodium_mg`） | `name_zh`、`unit`、`field` | 由 24 个营养列派生 |
| 膳食目标 DietaryTarget | `DRI_<CSV 字段名>`（如 `DRI_sodium_mg`） | `name_zh`、`unit`、`lower`、`upper`、`constraint_type`、`basis` | `dri_targets.csv` |
| 人群约束 Population | `POP_<代码>`（见 §3.1） | `name_zh`、`description`、`rule`、`threshold` | 基准人群取自 `dri_targets.csv`；细分人群为文档化派生规则 |
| 烹饪方式 CookingMethod | `COOK_<中文名>`（如 `COOK_炒`） | `name_zh` | `recipes.csv` 的 `烹饪方式` 去重 |

说明：

- 食材类别（谷薯/蔬菜/蛋白/水果/调味）与菜品类别（早餐/主食/荤菜/素菜/汤/加餐/饮品）
  作为节点属性保存，不在第一版单独建节点。
- 口味（麻辣/咸鲜/…）为自由文本，第一版仅作属性，供后续检索使用。

## 3. 关系（Relation）

| 头实体 | 关系 | 尾实体 | 边属性 | 来源 |
|---|---|---|---|---|
| 菜品 | `USES`（使用） | 食材 | `grams`（整道菜生重）、`unit="g"`、`per_recipe_servings` | `recipe_items.csv` |
| 菜品 | `HAS_METHOD`（烹饪方式） | 烹饪方式 | — | `recipes.csv`.`烹饪方式` |
| 菜品 | `CONTAINS`（含） | 营养素 | `amount_per_serving`、`amount_total`、`unit`、`coverage_pct` | `recipe_nutrition.csv` ÷ 份数 |
| 食材 | `CONTAINS`（含） | 营养素 | `amount_per_100g`、`unit` | `ingredients_zh.csv` |
| 膳食目标 | `TARGETS`（约束） | 营养素 | `lower`、`upper`、`constraint_type`、`basis` | `dri_targets.csv` |
| 膳食目标 | `FOR_POPULATION`（适用人群） | 人群约束 | `role="基准"` | 基准人群绑定 |
| 菜品 | `SUITABLE_FOR`（适宜） | 人群约束 | `rule`、`observed`、`threshold` | 派生规则，见 §3.1 |

### 3.1 人群与 `SUITABLE_FOR` 派生规则

`dri_targets.csv` 只给出一套人均目标（轻体力活动成年女性，`POP_BASE`）。第一版在
`POP_BASE` 之上定义三个细分人群，按**单份（每人）**营养值判定菜品是否适宜，
阈值全部写在 `src/kg/loader.py` 顶部常量中，可审计、可调整：

| 人群 ID | 名称 | 判定规则 | 阈值 |
|---|---|---|---|
| `POP_BASE` | 轻体力活动成年女性（DRI 基准） | 仅承载 `DRI_*` 目标，不直接连菜品 | — |
| `POP_LOW_SODIUM` | 低钠饮食人群 | 每份钠 ≤ 阈值 | 600 mg（≈ 2000 mg 上限的 1/3） |
| `POP_LOW_FAT` | 低脂饮食人群 | 每份脂肪供能比 ≤ 阈值 | 30%（DRI 脂肪供能比上限） |
| `POP_HIGH_PROTEIN` | 高蛋白需求人群 | 每份蛋白质 ≥ 阈值 | 18.3 g（≈ RNI 55 g 的 1/3） |

这三个规则是"单餐占日目标 1/3"的通俗折算，仅用于图谱中的适宜性标注，**不替代**
后续约束求解（`src/constraints/`）里的整日组合校验。

## 4. 单位口径

| 口径 | 含义 | 适用范围 |
|---|---|---|
| 每 100 g 可食部生重 | USDA 原始口径，不含烹饪损失 | 食材节点全部营养属性、`INGREDIENT—CONTAINS—NUTRIENT` |
| 整道菜总量 | `recipe_items.克数` 之和；营养值为按克数加权累加 | `RECIPE—CONTAINS—NUTRIENT` 的 `amount_total`、`recipe_nutrition` 的总量列 |
| 每人份 | 整道菜总量 ÷ `份数`（本数据集全部 `份数 = 2`） | `RECIPE—CONTAINS—NUTRIENT` 的 `amount_per_serving`；`每份*` 派生列 |
| 每人每日 | `dri_targets` 的下限/上限 | `DRI_*` 节点与约束求解 |

补充约定：

- `recipe_nutrition` 的 `每份kcal`、`每份蛋白_g`、`每份钠_mg` 为四舍五入到整数的展示列，
  校验时应与 `总量 ÷ 份数` 对比，允许由舍入带来的 ≤ 0.5 单位偏差。
- `cover_<营养>` 为有数据克重占比，`缺失字段` 列出缺失项；**缺失按"无数据"处理，
  绝不按 0 参与累加或达标率统计**。缺失的营养素不建 `CONTAINS` 边。
- 价格 `价格_元每100g` 为示例估价，只用于相对成本比较。

## 5. CSV 字段映射

### 5.1 `ingredients_zh.csv` → 食材节点 + `INGREDIENT—CONTAINS—NUTRIENT`

| CSV 字段 | 去向 |
|---|---|
| `ingredient_id` | 节点 ID |
| `中文名` | `name_zh` |
| `别名` | `aliases`（按 `;` 切分） |
| `类别` | `category` |
| `fdc_id`、`英文名`、`匹配等级`、`is_proxy` | 同名/对应属性（`is_proxy` 转 bool） |
| `价格_元每100g` | `price_per_100g` |
| `缺失字段` | `missing_fields`（按 `;`、`、` 切分） |
| `kcal`、`protein_g`…`chol_mg`（24 列） | `nutrients[字段]` = 每 100 g 值；同时建 `CONTAINS` 边 |

### 5.2 `recipes.csv` → 菜品节点 + `HAS_METHOD`

| CSV 字段 | 去向 |
|---|---|
| `recipe_id` | 节点 ID |
| `菜名` | `name_zh` |
| `类别`、`份数`、`口味`、`准备时间_分钟`、`食材数`、`备注` | 同名属性 |
| `烹饪方式` | 建 `COOK_<值>` 节点 + `HAS_METHOD` 边 |

### 5.3 `recipe_items.csv` → `RECIPE—USES—INGREDIENT`

| CSV 字段 | 去向 |
|---|---|
| `recipe_id` → `ingredient_id` | 边的两端 |
| `克数` | 边属性 `grams`（整道菜 2 人份生重） |
| `菜名`、`中文名` | 仅作校验用冗余列，不重复存储 |

### 5.4 `recipe_nutrition.csv` → 菜品营养属性 + `RECIPE—CONTAINS—NUTRIENT`

| CSV 字段 | 去向 |
|---|---|
| `总重_g` | 菜品节点 `total_weight_g` |
| 24 个营养列（如 `sodium_mg`） | `CONTAINS` 边 `amount_total`；÷ `份数` 得 `amount_per_serving` |
| `cover_<营养>` | 同一条边的 `coverage_pct` |
| `最低覆盖率_%` | 菜品节点 `min_coverage_pct` |
| `每份kcal`、`每份蛋白_g`、`每份钠_mg`、`脂肪供能比_%`、`成本_元` | 菜品节点 `per_serving` 子字典 |
| `低覆盖字段` | 菜品节点 `low_coverage_fields` |

### 5.5 `dri_targets.csv` → 膳食目标节点 + `TARGETS` / `FOR_POPULATION`

| CSV 字段 | 去向 |
|---|---|
| `营养素` | 经 §5.6 映射到营养列名，生成 `DRI_<字段名>` 并连 `TARGETS` 边 |
| `单位` | `unit` |
| `下限`、`上限` | `lower`、`upper`（0 表示该方向不设限） |
| `约束类型` | `constraint_type`（区间 / ≥ / ≤） |
| `依据` | `basis`（如 RNI、AI、UL 及折算说明） |

### 5.6 营养列 ↔ 中文名 ↔ 单位（24 项）

| 列名 | 中文名 | 单位 | 列名 | 中文名 | 单位 |
|---|---|---|---|---|---|
| `kcal` | 能量 | kcal | `va_rae_ug` | 维生素A | μg RAE |
| `protein_g` | 蛋白质 | g | `ve_mg` | 维生素E | mg α-TE |
| `fat_g` | 脂肪 | g | `vc_mg` | 维生素C | mg |
| `carb_g` | 碳水化合物 | g | `b1_mg` | 维生素B1 | mg |
| `fiber_g` | 膳食纤维 | g | `b2_mg` | 维生素B2 | mg |
| `sodium_mg` | 钠 | mg | `b3_mg` | 烟酸 | mg |
| `potassium_mg` | 钾 | mg | `b6_mg` | 维生素B6 | mg |
| `calcium_mg` | 钙 | mg | `folate_ug` | 叶酸 | μg DFE |
| `iron_mg` | 铁 | mg | `b12_ug` | 维生素B12 | μg |
| `zinc_mg` | 锌 | mg | `vk_ug` | 维生素K | μg |
| `selenium_ug` | 硒 | μg | `chol_mg` | 胆固醇 | mg |
| `magnesium_mg` | 镁 | mg | | | |
| `phosphorus_mg` | 磷 | mg | | | |

`dri_targets.csv` 使用的中文名（能量、蛋白质、脂肪、碳水化合物、膳食纤维、钠、钾、
钙、铁、锌、硒、镁、磷、维生素A、维生素E、维生素C、维生素B1、维生素B2、烟酸、
维生素B6、叶酸、维生素B12、维生素K、胆固醇）通过该表反查营养列名。

## 6. 图规模与查询接口

第一版由 loader 构建 `networkx.MultiDiGraph`：6 类节点、边表见 §3。
主要接口：

- `NutritionKG.load()`：读取五个 CSV 并建图。
- `NutritionKG.recipe_nutrient_sources(recipe_name, nutrient)`：把某道菜某营养素的贡献
  按食材分解，返回按贡献降序的明细，含整道菜总量与每人份折算。
- `verify_recipe_nutrient(recipe_name, nutrient)`：把分解结果与 `recipe_nutrition.csv`
  中的总量/每份值对照，校验换算口径。

示例（`python src/kg/loader.py`）：查询"麻婆豆腐的钠来自哪些食材"，应与
`recipe_nutrition.csv` 中 `sodium_mg = 1064.29`（2 人份）、`每份钠_mg = 532` 一致。

## 7. 第一版不做的事

- 不引入向量检索、菜谱文本段落或食材替代推理。
- 不建模烹饪损失（维生素 C、B 族加热损失 20%–50% 未计入）。
- 不把 `is_proxy` 食材的偏差写成区间，仅保留 `is_proxy` 标记供讨论与敏感性分析。
- 不修改任何冻结 CSV；口径差异一律在图谱层折算。
