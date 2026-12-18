# 营养知识图谱 Schema（第一版）

本文件定义 NutriPlan 营养知识图谱第一版的实体、关系、ID 规则、单位口径，以及图谱与
`data/processed/` 下五个 CSV 的字段映射。实现见 [`src/kg/loader.py`](../src/kg/loader.py)。

## 1. 数据来源与冻结约定

五个 CSV 源自 USDA FoodData Central（SR Legacy 2018-04 + Foundation Foods 2025-04-24），经中文食材
映射与手工菜谱加工后成为**已冻结的派生数据**，是项目唯一的数据依赖：

| 文件 | 内容 |
|---|---|
| `ingredients_zh.csv` | 食材主表，24 项营养素按**每 100 g 可食部生重**给出 |
| `recipes.csv` | 菜谱主表（菜名、类别、份数、烹饪方式、口味等） |
| `recipe_items.csv` | 菜谱—食材明细，克数为**整道菜（2 人份）生重** |
| `recipe_nutrition.csv` | 逐菜营养汇总（整道菜总量 + 每份派生列 + 覆盖率 + 成本） |
| `dri_targets.csv` | 每日膳食目标（人均，轻体力活动成年女性基准） |

`data/processed/` 是仓库内唯一副本；**任何环节都不得修改它们**，需要不同口径时在图谱层折算
（见 §4），不回写 CSV。版本与自洽性见 §1.1。

### 1.1 冻结版本（行数与 md5）

| 文件 | 行数 | 列数 | md5 |
|---|---|---|---|
| `ingredients_zh.csv` | 86 | 34 | `c1c9e9de0c24c4d2397775c16d4a8564` |
| `recipes.csv` | 108 | 9 | `a1ab91464e69f308a802f4a8c0fb8070` |
| `recipe_items.csv` | 443 | 5 | `8cdda3d025f7e14a62b5ae0cdad4b94d` |
| `recipe_nutrition.csv` | 108 | 65 | `00a7ca074d9e23d313f8f656bdea226d` |
| `dri_targets.csv` | 24 | 6 | `c14ab8ed122e71a6d3c896e85d8e944d` |

自洽性检查（不依赖任何外部脚本）：`python src/constraints/evaluator.py --check` 用 `recipe_items.csv`
的克数乘 `ingredients_zh.csv` 的每 100 g 系数重算 108 道菜的 24 项营养与覆盖率，再与
`recipe_nutrition.csv` 的 2590 个单元格逐项比对——最大偏差 0.005（表内 2 位小数的四舍五入），
覆盖率偏差 0.0，结论「一致」。`python src/constraints/evaluator.py` 另打印固定 7 天对照菜单的评估表。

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

## 8. 规则层与多跳推理（第二版）

第二版在 §3 的实体之上叠加**规则层**，把「人群/健康状况 → 受限或需加强的营养素 →
适用/排除的食材与菜品」显式建成图上的节点与边：

- 规则表（纯数据，便于论文附录逐行列表）：[`src/kg/rules.py`](../src/kg/rules.py)
- 建图、多跳遍历、打分与证据生成：[`src/kg/reasoning.py`](../src/kg/reasoning.py)

### 8.1 新增实体

| 实体 | ID 规则 | 关键属性 |
|---|---|---|
| 饮食规则 DietRule | `RULE_<大写>`（如 `RULE_HBP_SODIUM`） | `kind`、`name_zh`、`field`、`op`、`threshold`、`scope`、`unit`、`tags`、`weight`、`basis` |
| 食材标签 IngredientTag | `TAG_<大写>`（如 `TAG_NUT`） | `name_zh`、`description`、`usage` |
| 食材类别 IngredientCategory | `CAT_<类别>`（如 `CAT_蔬菜`） | `name_zh` |
| 派生指标 Indicator | `IND_<字段>`（如 `IND_fat_energy_ratio_pct`） | `name_zh`、`unit`、`note` |

`kind` 四种取值：`nutrient_cap`（营养素上限，超出即硬性排除）、`nutrient_boost`
（需加强，只参与打分）、`tag_exclusion`（标签命中即硬性排除）、`tag_penalty`
（标签命中只扣分，用于数据缺字段时的替代判据）。

### 8.2 新增关系

| 头实体 | 关系 | 尾实体 | 边属性 |
|---|---|---|---|
| 人群 | `EXTENDS` | 人群 | —（纯素 ⊂ 素食） |
| 人群 | `HAS_RULE` | 饮食规则 | — |
| 饮食规则 | `RESTRICTS` | 营养素 / 派生指标 | `op`、`threshold`、`scope`、`unit` |
| 饮食规则 | `EXCLUDES` / `PENALIZES` | 食材标签 | `weight` |
| 食材 | `TAGGED_AS` | 食材标签 | `declared_by` |
| 食材 | `BELONGS_TO` | 食材类别 | — |

一次推荐的多跳路径（示例）：

```
POP_HYPERTENSION --HAS_RULE--> RULE_HBP_SODIUM --RESTRICTS--> NUT_sodium_mg
                                     └-- 反向：R29 麻婆豆腐 --USES--> I065 豆瓣酱 --CONTAINS--> NUT_sodium_mg
POP_VEGETARIAN --HAS_RULE--> RULE_VEG_MEAT_FISH --EXCLUDES--> TAG_MEAT
                                     └-- R29 麻婆豆腐 --USES--> I014 猪里脊 --TAGGED_AS--> TAG_MEAT
```

### 8.3 人群表

| 人群 ID | 名称 | 触发字段（画像） |
|---|---|---|
| `POP_BASE_DIET` | 一般平衡膳食（DRI 基准人群） | 所有画像共享 |
| `POP_HYPERTENSION` | 高血压（DASH 型低钠高钾） | `conditions=("hypertension",)` |
| `POP_DIABETES` | 糖尿病 / 血糖管理 | `conditions=("diabetes",)` |
| `POP_PREGNANCY` | 孕期 | `conditions=("pregnancy",)` |
| `POP_WEIGHT_LOSS` | 减脂 | `conditions=("weight_loss",)` |
| `POP_VEGETARIAN` | 素食（蛋奶素） | `diet="vegetarian"` |
| `POP_VEGAN` | 纯素（`EXTENDS POP_VEGETARIAN`） | `diet="vegan"` |
| `POP_LACTOSE_INTOLERANT` | 乳糖不耐 | `lactose_intolerant=True` |
| `POP_NUT_ALLERGY` | 坚果 / 籽类过敏 | `allergies=("nut",)` |
| `POP_SEAFOOD_ALLERGY` | 水产过敏 | `allergies=("seafood",)` |
| `POP_SOY_ALLERGY` | 大豆过敏 | `allergies=("soy",)` |
| `POP_GLUTEN_AVOID` | 麸质规避 | `allergies=("gluten",)` |
| `POP_SESAME_ALLERGY` | 芝麻过敏 | `allergies=("sesame",)` |

### 8.4 规则表

阈值按**日目标**给出（与 `dri_targets.csv` 同口径），单餐阈值 = `threshold × 1/3`
（`rules.MEAL_SHARE`）；`scope="serving"` 的规则天然按每份判定，不做折算。

| 规则 ID | 人群 | 类型 | 目标 | 依据 |
|---|---|---|---|---|
| `RULE_BASE_FIBER` | `POP_BASE_DIET` | boost | 膳食纤维 ≥ 25 g/日 | 膳食指南 25–30 g/d |
| `RULE_BASE_PROTEIN` | `POP_BASE_DIET` | boost | 蛋白质 ≥ 55 g/日 | RNI 55 g/d |
| `RULE_HBP_SODIUM` | `POP_HYPERTENSION` | cap | 钠 ≤ 2000 mg/日 | 食盐 < 5 g/d 折合钠 2000 mg |
| `RULE_HBP_POTASSIUM` | `POP_HYPERTENSION` | boost | 钾 ≥ 2000 mg/日 | PI 2000 mg/d |
| `RULE_DM_CARB` | `POP_DIABETES` | cap | 碳水 ≤ 225 g/日 | 碳水供能 50%；无 GI 数据，以碳水负荷代替 |
| `RULE_DM_ADDED_SUGAR` | `POP_DIABETES` | penalty | 含添加糖食材 −0.10 分 | 无添加糖字段，用标签代替 GI 判据 |
| `RULE_PREG_FOLATE` | `POP_PREGNANCY` | boost | 叶酸 ≥ 400 μg/日 | 孕期 RNI |
| `RULE_PREG_IRON` | `POP_PREGNANCY` | boost | 铁 ≥ 20 mg/日 | 育龄女性 RNI |
| `RULE_PREG_CALCIUM` | `POP_PREGNANCY` | boost | 钙 ≥ 800 mg/日 | 成人 RNI |
| `RULE_WL_FAT_RATIO` | `POP_WEIGHT_LOSS` | cap（每份） | 脂肪供能比 ≤ 30 %E | 脂肪供能 20%–30% |
| `RULE_VEG_IRON` | `POP_VEGETARIAN` | boost | 铁 ≥ 20 mg/日 | 非血红素铁吸收率低 |
| `RULE_VEG_CALCIUM` | `POP_VEGETARIAN` | boost | 钙 ≥ 800 mg/日 | 不饮奶者易缺钙 |
| `RULE_VEGAN_B12` | `POP_VEGAN` | boost | 维生素B12 ≥ 2.4 μg/日 | B12 仅动物性食物含有 |
| `RULE_VEG_MEAT_FISH` | `POP_VEGETARIAN` | exclusion | `TAG_MEAT`、`TAG_FISH` | 蛋奶素不含畜禽肉与水产 |
| `RULE_VEGAN_ANIMAL` | `POP_VEGAN` | exclusion | `TAG_EGG`、`TAG_DAIRY`、`TAG_ANIMAL_OTHER` | 纯素不含任何动物来源 |
| `RULE_LACTOSE_DAIRY` | `POP_LACTOSE_INTOLERANT` | exclusion | `TAG_DAIRY` | 乳糖不耐 |
| `RULE_NUT_ALLERGY` | `POP_NUT_ALLERGY` | exclusion | `TAG_NUT`、`TAG_SEED` | 花生/坚果/籽类保守合并 |
| `RULE_SEAFOOD_ALLERGY` | `POP_SEAFOOD_ALLERGY` | exclusion | `TAG_FISH` | 甲壳类与鱼类致敏原 |
| `RULE_SOY_ALLERGY` | `POP_SOY_ALLERGY` | exclusion | `TAG_SOY` | 大豆球蛋白；含酱油 |
| `RULE_GLUTEN_AVOID` | `POP_GLUTEN_AVOID` | exclusion | `TAG_GLUTEN` | 小麦麸质 |
| `RULE_SESAME_ALLERGY` | `POP_SESAME_ALLERGY` | exclusion | `TAG_SESAME` | 芝麻致敏原 |

### 8.5 食材标签表

标签逐食材声明（`rules.INGREDIENT_TAGS`），**不按菜名关键词判断**，因此新增菜品自动继承判定：

| 标签 | 含义 | 覆盖食材 |
|---|---|---|
| `TAG_MEAT` | 畜禽肉 | 鸡胸肉、鸡腿肉、鸡翅、猪里脊、五花肉、牛肉（瘦）、猪排骨 |
| `TAG_FISH` | 水产 | 虾仁、鲈鱼、草鱼 |
| `TAG_EGG` | 蛋类 | 鸡蛋 |
| `TAG_DAIRY` | 乳制品 | 牛奶、酸奶 |
| `TAG_ANIMAL_OTHER` | 其它动物来源 | 蜂蜜 |
| `TAG_NUT` | 坚果与花生 | 花生米、花生酱、混合坚果 |
| `TAG_SEED` | 籽类 | 南瓜子仁 |
| `TAG_SESAME` | 芝麻 | 白芝麻、香油 |
| `TAG_SOY` | 大豆及其制品 | 北豆腐、南豆腐、豆干、黄豆（干）、生抽、老抽 |
| `TAG_GLUTEN` | 含麸质谷物 | 面粉、挂面、馒头、吐司面包、全麦面包 |
| `TAG_ADDED_SUGAR` | 添加糖 | 白砂糖、蜂蜜 |
| `TAG_HIGH_SODIUM_CONDIMENT` | 高钠调味料（仅解释用） | 食盐、生抽、老抽、豆瓣酱 |

### 8.6 判定与打分

- **硬性排除**三类，任何一类成立即不进入推荐：①`tag_exclusion` 命中（走
  菜品 → 食材 → 标签/类别 路径）；②`nutrient_cap` 超出单餐阈值；③上限所依赖的营养素
  覆盖率 < 95%（无法证明达标，按不推荐处理）。
- **打分**（`[0, 1]`）：`0.45 × 上限余量 + 0.35 × 需加强营养素达成率 + 0.10 × 成本 + 0.10 × 数据可信度 − 扣分项命中`；
  上限余量取 `1 − 每份值 / 单餐阈值`，达成率取 `min(1, 每份值 / 单餐阈值)`。
- **覆盖不足**的加强类营养素养项按中性分 0.5 计（既不当 0 也不当满分），与
  §4 "缺失按无数据处理" 一致。
- 候选排序按 `(−得分, 菜名)` 稳定排序，同一画像重复调用结果完全一致。

### 8.7 命令

```bash
python src/kg/reasoning.py                      # 高血压 / 素食 / 坚果过敏 三个画像演示
python src/kg/reasoning.py --profile 孕期 --top 5
python src/kg/reasoning.py --explain 麻婆豆腐 --profile 素食
python src/kg/reasoning.py --selftest           # 硬性排除不漏检 + 重复调用稳定
```

`reasoning.py` 同时提供模块级 `recommend(profile, top_k)` 与 `explain(dish, profile)`。
输出中每道菜都附证据路径文本（如
`高血压 → 钠每日上限 → 木耳豆腐汤 → 食盐 → 钠`）与关键食材句子
（如 `麻婆豆腐的钠 532 mg/份中 52.5% 来自豆瓣酱（15 g 生重｜调味｜高钠调味料）`）。

### 8.8 第二版不做的事

- 数据集没有升糖指数（GI）、添加糖含量、烹饪损失字段，相关规则只用**替代判据**，
  不编造数值；`is_proxy` 食材偏差仍未建模。
- 打分权重（0.45/0.35/0.10/0.10）是工程设定而非领域知识，不写入规则表。
- 单菜推荐不考虑同餐组合（整日/整周组合仍由 `src/search/mcts.py` 与
  `src/constraints/evaluator.py` 负责）。

