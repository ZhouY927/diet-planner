"""NutriPlan 规则表：人群 / 健康状况 → 营养素限制 → 食材属性 → 菜品。

本模块**只装领域知识，不含任何遍历与打分逻辑**（遍历见 ``src/kg/reasoning.py``），
所有内容是可直接誊入论文附录的纯数据表：

===================  ==========================================================
表                  作用
===================  ==========================================================
``POPULATIONS``      人群 / 健康状况节点（图上 ``type="Population"``）
``POPULATION_PARENTS``  人群继承关系（纯素 ⊂ 素食），在图上表现为 ``EXTENDS`` 边
``NUTRIENT_RULES``   受限（``nutrient_cap``）或需加强（``nutrient_boost``）的营养素
``TAG_DEFINITIONS``  食材属性标签的语义
``INGREDIENT_TAGS``  逐食材声明标签（**不按菜名关键词猜**，新增菜品自动继承判定）
``EXCLUSION_RULES``  硬性排除：命中任一标签即排除整道菜
``PENALTY_RULES``    扣分型规则（数据缺字段时的替代判据）
``INDICATORS``       非营养素派生指标（脂肪供能比）
``PROFILE_PRESETS``  CLI 演示用画像预设与触发条件
===================  ==========================================================

口径约定
--------
- 规则的 ``threshold`` 按**日目标**给出（便于与 ``data/processed/dri_targets.csv`` 对齐），
  单餐阈值由 ``MEAL_SHARE`` 折算：``threshold * MEAL_SHARE``。少数天然按"每份"表述的
  指标（脂肪供能比）用 ``scope="serving"`` 标记，不做折算。
- ``MIN_COVERAGE`` 与 ``src/constraints/evaluator.py`` 保持同一口径：覆盖率不足的单元格
  既不算达标也不算违规，由推理层单列为"数据不足"。
- **数据集没有升糖指数（GI）与添加糖字段**：糖尿病规则因此用"每份碳水上限 + 膳食纤维
  达标 + 含添加糖食材标签扣分"三件套作替代判据（见 ``RULE_DM_CARB`` / ``RULE_DM_ADDED_SUGAR``），
  不在代码或论文里编造 GI 数值。
- 数据集也没有钠/糖的"添加量"字段、没有烹饪损失，规则只能基于每 100 g 生重折算的
  营养值，这一点与 ``docs/schema.md`` §4 的口径一致。
"""

from __future__ import annotations

from dataclasses import dataclass

# 单餐按日目标的三分之一折算（早/午/晚均分，与 loader 里 POP_LOW_SODIUM 的 600 mg 口径一致）
MEAL_SHARE = 1.0 / 3.0

# 与 src/constraints/evaluator.py 的 MIN_COVERAGE 一致：覆盖率低于该值即视为"数据不足"
MIN_COVERAGE = 95.0

# 所有画像共享的底线人群（纤维、蛋白质两项基础目标，见 NUTRIENT_RULES）
BASE_POPULATION = "POP_BASE_DIET"


# ---------------------------------------------------------------------- 数据结构
@dataclass(frozen=True)
class Population:
    """人群 / 健康状况节点。"""

    pop_id: str
    name_zh: str
    description: str
    basis: str


@dataclass(frozen=True)
class Rule:
    """一条饮食规则。

    ``kind`` 取值：

    - ``nutrient_cap``：营养素上限，**超出即硬性排除**；
    - ``nutrient_boost``：需加强的营养素，只参与打分（缺口不算违规）；
    - ``tag_exclusion``：食材属性标签命中即硬性排除；
    - ``tag_penalty``：食材属性标签命中只扣分（用于数据缺字段时的替代判据）。
    """

    rule_id: str
    pop_id: str
    kind: str
    name_zh: str
    basis: str
    field: str | None = None
    op: str | None = None
    threshold: float | None = None
    scope: str | None = None  # "day"（按日目标，单餐 ÷ 3）或 "serving"（天然按每份）
    unit: str | None = None
    tags: tuple[str, ...] = ()
    weight: float = 0.0  # 仅 tag_penalty 使用：命中一次扣多少分


@dataclass(frozen=True)
class TagDefinition:
    """食材属性标签语义。"""

    tag_id: str
    name_zh: str
    description: str
    usage: str  # 被哪些规则使用


@dataclass(frozen=True)
class Indicator:
    """非营养素派生指标（由其他营养值折算，不单独出现在 24 项营养列里）。"""

    name_zh: str
    unit: str
    components: tuple[str, ...]
    note: str


@dataclass(frozen=True)
class ProfilePreset:
    """CLI 演示画像：把自然语言画像翻译成规则表里的触发条件。"""

    key: str
    name_zh: str
    description: str
    conditions: tuple[str, ...] = ()
    diet: str = "omnivore"
    allergies: tuple[str, ...] = ()
    lactose_intolerant: bool = False
    highlights: tuple[str, ...] = ()


# ---------------------------------------------------------------------- 人群节点
POPULATIONS: tuple[Population, ...] = (
    Population(
        pop_id=BASE_POPULATION,
        name_zh="一般平衡膳食（DRI 基准人群）",
        description="所有画像共享的底线目标，避免「排除型画像」退化成没有营养依据的排序",
        basis="data/processed/dri_targets.csv（轻体力活动成年女性，每日目标）",
    ),
    Population(
        pop_id="POP_HYPERTENSION",
        name_zh="高血压（DASH 型低钠高钾）",
        description="限制钠、加强钾，优先高钾低钠的蔬菜豆类与清淡烹调菜品",
        basis="DASH 饮食模式；钠上限取 dri_targets.csv 的 2000 mg/d，钾目标取 PI 2000 mg/d",
    ),
    Population(
        pop_id="POP_DIABETES",
        name_zh="糖尿病 / 血糖管理",
        description="控制每餐碳水负荷、提高膳食纤维、避免添加糖食材（数据无 GI，用替代判据）",
        basis="碳水占总能 50%（dri_targets.csv 225 g/d）；GI 无数据，改用碳水+纤维+添加糖",
    ),
    Population(
        pop_id="POP_PREGNANCY",
        name_zh="孕期（备孕 / 妊娠期）",
        description="加强叶酸、铁、钙三项，按 RNI 每日目标折算单餐",
        basis="中国居民膳食指南孕期 RNI：叶酸 400 μg DFE、铁 20 mg、钙 800 mg",
    ),
    Population(
        pop_id="POP_WEIGHT_LOSS",
        name_zh="减脂（控制脂肪供能比）",
        description="每份脂肪供能比不超过 30%，避免油炸与高脂荤菜",
        basis="dri_targets.csv 脂肪供能比 20%–30% 区间上限，按每份判定",
    ),
    Population(
        pop_id="POP_VEGETARIAN",
        name_zh="素食（蛋奶素）",
        description="排除畜禽肉与水产；蛋、乳保留；加强铁、钙（植物性铁吸收率低）",
        basis="蛋奶素定义；非血红素铁吸收率约 5%–12%，故按 RNI 足额要求",
    ),
    Population(
        pop_id="POP_VEGAN",
        name_zh="纯素（不含蛋奶与蜂产品）",
        description="在素食基础上再排除蛋、乳与其它动物来源，并加强维生素B12",
        basis="维生素B12 仅动物性食物含有，纯素人群必须强化或补充（RNI 2.4 μg/d）",
    ),
    Population(
        pop_id="POP_LACTOSE_INTOLERANT",
        name_zh="乳糖不耐",
        description="排除乳制品（牛奶、酸奶），钙目标由豆制品与深绿色蔬菜承担",
        basis="乳糖酶活性不足；数据集中乳制品为 I025 牛奶、I026 酸奶",
    ),
    Population(
        pop_id="POP_NUT_ALLERGY",
        name_zh="坚果 / 籽类过敏",
        description="排除花生、混合坚果与籽类（保守合并，见 TAG_NUT / TAG_SEED）",
        basis="花生、树坚果与籽类分属不同致敏原，但同盘混用风险高，规则表按保守方式合并",
    ),
    Population(
        pop_id="POP_SEAFOOD_ALLERGY",
        name_zh="水产过敏",
        description="排除鱼、虾等水产食材",
        basis="甲壳类与鱼类致敏原（原肌球蛋白等）",
    ),
    Population(
        pop_id="POP_SOY_ALLERGY",
        name_zh="大豆过敏",
        description="排除大豆及其制品，含以大豆酿造的生抽、老抽",
        basis="大豆球蛋白致敏；酱油类含大豆成分",
    ),
    Population(
        pop_id="POP_GLUTEN_AVOID",
        name_zh="麸质规避（乳糜泻 / 麸质敏感）",
        description="排除小麦制品（面粉、挂面、馒头、面包）",
        basis="小麦麸质蛋白；数据集中 5 个小麦类食材",
    ),
    Population(
        pop_id="POP_SESAME_ALLERGY",
        name_zh="芝麻过敏",
        description="排除白芝麻与香油",
        basis="芝麻为常见食物致敏原；数据集中 I077 白芝麻、I072 香油",
    ),
)

# 人群继承：纯素在素食之上追加排除与 B12 目标（图上 EXTENDS 边，推理层按祖先链展开）
POPULATION_PARENTS: dict[str, str] = {
    "POP_VEGAN": "POP_VEGETARIAN",
}


# ---------------------------------------------------------------------- 食材标签
TAG_MEAT = "TAG_MEAT"
TAG_FISH = "TAG_FISH"
TAG_EGG = "TAG_EGG"
TAG_DAIRY = "TAG_DAIRY"
TAG_ANIMAL_OTHER = "TAG_ANIMAL_OTHER"
TAG_NUT = "TAG_NUT"
TAG_SEED = "TAG_SEED"
TAG_SESAME = "TAG_SESAME"
TAG_SOY = "TAG_SOY"
TAG_GLUTEN = "TAG_GLUTEN"
TAG_ADDED_SUGAR = "TAG_ADDED_SUGAR"
TAG_HIGH_SODIUM_CONDIMENT = "TAG_HIGH_SODIUM_CONDIMENT"

TAG_DEFINITIONS: tuple[TagDefinition, ...] = (
    TagDefinition(
        tag_id=TAG_MEAT,
        name_zh="畜禽肉",
        description="猪、牛、鸡等畜禽肌肉与内脏类食材",
        usage="素食 / 纯素（硬性排除）",
    ),
    TagDefinition(
        tag_id=TAG_FISH,
        name_zh="水产",
        description="鱼、虾等水产食材",
        usage="素食 / 纯素 / 水产过敏（硬性排除）",
    ),
    TagDefinition(
        tag_id=TAG_EGG,
        name_zh="蛋类",
        description="鸡蛋等禽蛋",
        usage="纯素（硬性排除）",
    ),
    TagDefinition(
        tag_id=TAG_DAIRY,
        name_zh="乳制品",
        description="牛奶、酸奶等含乳糖乳制品",
        usage="纯素 / 乳糖不耐（硬性排除）",
    ),
    TagDefinition(
        tag_id=TAG_ANIMAL_OTHER,
        name_zh="其它动物来源",
        description="蜂产品等非肉蛋奶的动物来源食材",
        usage="纯素（硬性排除）",
    ),
    TagDefinition(
        tag_id=TAG_NUT,
        name_zh="坚果与花生",
        description="花生米、花生酱、混合坚果等",
        usage="坚果过敏（硬性排除）",
    ),
    TagDefinition(
        tag_id=TAG_SEED,
        name_zh="籽类",
        description="南瓜子仁等籽实",
        usage="坚果过敏（与坚果保守合并）",
    ),
    TagDefinition(
        tag_id=TAG_SESAME,
        name_zh="芝麻",
        description="白芝麻与香油",
        usage="芝麻过敏（硬性排除）",
    ),
    TagDefinition(
        tag_id=TAG_SOY,
        name_zh="大豆及其制品",
        description="黄豆、豆腐、豆干，以及以大豆酿造的生抽/老抽",
        usage="大豆过敏（硬性排除）",
    ),
    TagDefinition(
        tag_id=TAG_GLUTEN,
        name_zh="含麸质谷物",
        description="面粉、挂面、馒头、吐司面包、全麦面包",
        usage="麸质规避（硬性排除）",
    ),
    TagDefinition(
        tag_id=TAG_ADDED_SUGAR,
        name_zh="添加糖",
        description="白砂糖、蜂蜜（配方中的游离糖）",
        usage="糖尿病（扣分，替代缺失的 GI 判据）",
    ),
    TagDefinition(
        tag_id=TAG_HIGH_SODIUM_CONDIMENT,
        name_zh="高钠调味料",
        description="食盐、生抽、老抽、豆瓣酱；只用于把钠来源写进证据文本，不单独作排除条件",
        usage="仅解释用（高血压证据文本）",
    ),
)

# 逐食材声明（未列出的食材即无标签）。口径见 docs/schema.md 的食材类别。
INGREDIENT_TAGS: dict[str, tuple[str, ...]] = {
    # 畜禽肉
    "I011": (TAG_MEAT,),  # 鸡胸肉
    "I012": (TAG_MEAT,),  # 鸡腿肉
    "I013": (TAG_MEAT,),  # 鸡翅
    "I014": (TAG_MEAT,),  # 猪里脊
    "I015": (TAG_MEAT,),  # 五花肉
    "I016": (TAG_MEAT,),  # 牛肉（瘦）
    "I017": (TAG_MEAT,),  # 猪排骨
    # 水产
    "I018": (TAG_FISH,),  # 虾仁
    "I019": (TAG_FISH,),  # 鲈鱼
    "I020": (TAG_FISH,),  # 草鱼
    # 蛋
    "I010": (TAG_EGG,),  # 鸡蛋
    # 乳制品
    "I025": (TAG_DAIRY,),  # 牛奶
    "I026": (TAG_DAIRY,),  # 酸奶
    # 坚果 / 籽类 / 芝麻
    "I075": (TAG_NUT,),  # 花生米
    "I076": (TAG_NUT,),  # 花生酱
    "I079": (TAG_NUT,),  # 混合坚果
    "I086": (TAG_SEED,),  # 南瓜子仁
    "I077": (TAG_SESAME,),  # 白芝麻
    "I072": (TAG_SESAME,),  # 香油
    # 大豆及其制品（酱油以大豆酿造）
    "I021": (TAG_SOY,),  # 北豆腐
    "I022": (TAG_SOY,),  # 南豆腐
    "I023": (TAG_SOY,),  # 豆干
    "I024": (TAG_SOY,),  # 黄豆（干）
    "I063": (TAG_SOY, TAG_HIGH_SODIUM_CONDIMENT),  # 生抽
    "I064": (TAG_SOY, TAG_HIGH_SODIUM_CONDIMENT),  # 老抽
    # 含麸质谷物
    "I002": (TAG_GLUTEN,),  # 面粉（中筋）
    "I003": (TAG_GLUTEN,),  # 挂面（干）
    "I004": (TAG_GLUTEN,),  # 馒头
    "I005": (TAG_GLUTEN,),  # 吐司面包
    "I009": (TAG_GLUTEN,),  # 全麦面包
    # 添加糖 / 其它动物来源
    "I068": (TAG_ADDED_SUGAR,),  # 白砂糖
    "I078": (TAG_ADDED_SUGAR, TAG_ANIMAL_OTHER),  # 蜂蜜
    # 高钠调味料（解释用）
    "I065": (TAG_HIGH_SODIUM_CONDIMENT,),  # 豆瓣酱
    "I069": (TAG_HIGH_SODIUM_CONDIMENT,),  # 食盐
}

# 标签中文名反查（写证据文本用）
TAG_NAME = {tag.tag_id: tag.name_zh for tag in TAG_DEFINITIONS}


# ---------------------------------------------------------------------- 派生指标
INDICATORS: dict[str, Indicator] = {
    "fat_energy_ratio_pct": Indicator(
        name_zh="脂肪供能比",
        unit="%E",
        components=("fat_g", "protein_g", "carb_g"),
        note="取自 recipe_nutrition.csv 的「脂肪供能比_%」列；覆盖率取三大营养素覆盖率的最小值",
    ),
}


# ---------------------------------------------------------------------- 规则表
RULES: tuple[Rule, ...] = (
    # ---- 一般平衡膳食（所有画像共享的底线）
    Rule(
        rule_id="RULE_BASE_FIBER",
        pop_id=BASE_POPULATION,
        kind="nutrient_boost",
        name_zh="膳食纤维达标",
        field="fiber_g",
        op=">=",
        threshold=25.0,
        scope="day",
        unit="g",
        basis="膳食指南推荐 25–30 g/d（dri_targets.csv 下限 25 g），单餐按 1/3 折算",
    ),
    Rule(
        rule_id="RULE_BASE_PROTEIN",
        pop_id=BASE_POPULATION,
        kind="nutrient_boost",
        name_zh="蛋白质达标",
        field="protein_g",
        op=">=",
        threshold=55.0,
        scope="day",
        unit="g",
        basis="RNI 55 g/d（dri_targets.csv 下限），单餐按 1/3 折算",
    ),
    # ---- 高血压
    Rule(
        rule_id="RULE_HBP_SODIUM",
        pop_id="POP_HYPERTENSION",
        kind="nutrient_cap",
        name_zh="钠每日上限",
        field="sodium_mg",
        op="<=",
        threshold=2000.0,
        scope="day",
        unit="mg",
        basis="食盐 <5 g/d 折合钠 2000 mg（dri_targets.csv 上限），单餐 667 mg",
    ),
    Rule(
        rule_id="RULE_HBP_POTASSIUM",
        pop_id="POP_HYPERTENSION",
        kind="nutrient_boost",
        name_zh="钾每日目标",
        field="potassium_mg",
        op=">=",
        threshold=2000.0,
        scope="day",
        unit="mg",
        basis="预防慢性病建议摄入量 PI 2000 mg/d（dri_targets.csv 下限），单餐 667 mg",
    ),
    # ---- 糖尿病：无 GI 字段，改用碳水 + 纤维 + 添加糖
    Rule(
        rule_id="RULE_DM_CARB",
        pop_id="POP_DIABETES",
        kind="nutrient_cap",
        name_zh="每餐碳水上限",
        field="carb_g",
        op="<=",
        threshold=225.0,
        scope="day",
        unit="g",
        basis="碳水供能 50% 折合 225 g/d（dri_targets.csv 下限），单餐 75 g；"
        "数据集无 GI，故以碳水负荷作上限判据",
    ),
    Rule(
        rule_id="RULE_DM_ADDED_SUGAR",
        pop_id="POP_DIABETES",
        kind="tag_penalty",
        name_zh="添加糖扣分",
        tags=(TAG_ADDED_SUGAR,),
        weight=0.10,
        basis="数据无「添加糖」与 GI 字段，改用含添加糖食材（白砂糖/蜂蜜）标签作替代判据，只扣分不排除",
    ),
    # ---- 孕期
    Rule(
        rule_id="RULE_PREG_FOLATE",
        pop_id="POP_PREGNANCY",
        kind="nutrient_boost",
        name_zh="叶酸加强",
        field="folate_ug",
        op=">=",
        threshold=400.0,
        scope="day",
        unit="ug",
        basis="孕期 RNI 400 μg DFE/d（dri_targets.csv 下限），单餐 133 μg",
    ),
    Rule(
        rule_id="RULE_PREG_IRON",
        pop_id="POP_PREGNANCY",
        kind="nutrient_boost",
        name_zh="铁加强",
        field="iron_mg",
        op=">=",
        threshold=20.0,
        scope="day",
        unit="mg",
        basis="育龄女性 RNI 20 mg/d（dri_targets.csv 下限），孕期需求更高，单餐 6.7 mg",
    ),
    Rule(
        rule_id="RULE_PREG_CALCIUM",
        pop_id="POP_PREGNANCY",
        kind="nutrient_boost",
        name_zh="钙加强",
        field="calcium_mg",
        op=">=",
        threshold=800.0,
        scope="day",
        unit="mg",
        basis="成人 RNI 800 mg/d（dri_targets.csv 下限），单餐 267 mg",
    ),
    # ---- 减脂
    Rule(
        rule_id="RULE_WL_FAT_RATIO",
        pop_id="POP_WEIGHT_LOSS",
        kind="nutrient_cap",
        name_zh="脂肪供能比上限",
        field="fat_energy_ratio_pct",
        op="<=",
        threshold=30.0,
        scope="serving",
        unit="%E",
        basis="脂肪供能比 20%–30%（dri_targets.csv），按每份判定，不与日总量折算",
    ),
    # ---- 素食 / 纯素
    Rule(
        rule_id="RULE_VEG_IRON",
        pop_id="POP_VEGETARIAN",
        kind="nutrient_boost",
        name_zh="铁加强（植物性铁）",
        field="iron_mg",
        op=">=",
        threshold=20.0,
        scope="day",
        unit="mg",
        basis="非血红素铁吸收率约 5%–12%，按 RNI 20 mg/d 足额要求（dri_targets.csv）",
    ),
    Rule(
        rule_id="RULE_VEG_CALCIUM",
        pop_id="POP_VEGETARIAN",
        kind="nutrient_boost",
        name_zh="钙加强（不依赖乳制品）",
        field="calcium_mg",
        op=">=",
        threshold=800.0,
        scope="day",
        unit="mg",
        basis="不饮奶者易缺钙，按 RNI 800 mg/d（dri_targets.csv）",
    ),
    Rule(
        rule_id="RULE_VEGAN_B12",
        pop_id="POP_VEGAN",
        kind="nutrient_boost",
        name_zh="维生素B12 加强",
        field="b12_ug",
        op=">=",
        threshold=2.4,
        scope="day",
        unit="ug",
        basis="维生素B12 几乎只存在于动物性食物，纯素人群需强化食品或补充剂（RNI 2.4 μg/d）",
    ),
    # ---- 硬性排除（走 菜→食材→标签 的图路径）
    Rule(
        rule_id="RULE_VEG_MEAT_FISH",
        pop_id="POP_VEGETARIAN",
        kind="tag_exclusion",
        name_zh="素食：排除畜禽肉与水产",
        tags=(TAG_MEAT, TAG_FISH),
        basis="蛋奶素允许蛋、乳，但不含任何畜禽肉与水产",
    ),
    Rule(
        rule_id="RULE_VEGAN_ANIMAL",
        pop_id="POP_VEGAN",
        kind="tag_exclusion",
        name_zh="纯素：排除蛋、乳与其它动物来源",
        tags=(TAG_EGG, TAG_DAIRY, TAG_ANIMAL_OTHER),
        basis="纯素不含任何动物来源食材",
    ),
    Rule(
        rule_id="RULE_LACTOSE_DAIRY",
        pop_id="POP_LACTOSE_INTOLERANT",
        kind="tag_exclusion",
        name_zh="乳糖不耐：排除乳制品",
        tags=(TAG_DAIRY,),
        basis="乳糖酶活性不足，牛奶与酸奶的乳糖不可耐受",
    ),
    Rule(
        rule_id="RULE_NUT_ALLERGY",
        pop_id="POP_NUT_ALLERGY",
        kind="tag_exclusion",
        name_zh="坚果过敏：排除坚果与籽类",
        tags=(TAG_NUT, TAG_SEED),
        basis="花生、树坚果与籽类同盘混用风险高，规则表按保守方式合并",
    ),
    Rule(
        rule_id="RULE_SEAFOOD_ALLERGY",
        pop_id="POP_SEAFOOD_ALLERGY",
        kind="tag_exclusion",
        name_zh="水产过敏：排除鱼虾",
        tags=(TAG_FISH,),
        basis="甲壳类与鱼类致敏原",
    ),
    Rule(
        rule_id="RULE_SOY_ALLERGY",
        pop_id="POP_SOY_ALLERGY",
        kind="tag_exclusion",
        name_zh="大豆过敏：排除大豆制品",
        tags=(TAG_SOY,),
        basis="大豆球蛋白致敏，含以大豆酿造的生抽/老抽",
    ),
    Rule(
        rule_id="RULE_GLUTEN_AVOID",
        pop_id="POP_GLUTEN_AVOID",
        kind="tag_exclusion",
        name_zh="麸质规避：排除小麦制品",
        tags=(TAG_GLUTEN,),
        basis="小麦麸质蛋白不耐受",
    ),
    Rule(
        rule_id="RULE_SESAME_ALLERGY",
        pop_id="POP_SESAME_ALLERGY",
        kind="tag_exclusion",
        name_zh="芝麻过敏：排除白芝麻与香油",
        tags=(TAG_SESAME,),
        basis="芝麻致敏原；白芝麻与香油均含芝麻蛋白",
    ),
)

RULE_BY_ID: dict[str, Rule] = {rule.rule_id: rule for rule in RULES}

# 规则表里的顺序即展示/遍历顺序（保证输出稳定）
RULE_ORDER: dict[str, int] = {rule.rule_id: i for i, rule in enumerate(RULES)}


# ---------------------------------------------------------------------- 画像触发
CONDITION_TRIGGERS: dict[str, str] = {
    "hypertension": "POP_HYPERTENSION",
    "diabetes": "POP_DIABETES",
    "pregnancy": "POP_PREGNANCY",
    "weight_loss": "POP_WEIGHT_LOSS",
}

DIET_TRIGGERS: dict[str, str] = {
    "omnivore": BASE_POPULATION,
    "vegetarian": "POP_VEGETARIAN",
    "vegan": "POP_VEGAN",
}

ALLERGY_TRIGGERS: dict[str, str] = {
    "nut": "POP_NUT_ALLERGY",
    "seafood": "POP_SEAFOOD_ALLERGY",
    "soy": "POP_SOY_ALLERGY",
    "gluten": "POP_GLUTEN_AVOID",
    "sesame": "POP_SESAME_ALLERGY",
}

LACTOSE_POPULATION = "POP_LACTOSE_INTOLERANT"

# CLI 演示画像（至少覆盖题目要求的高血压、素食、坚果过敏三个）
PROFILE_PRESETS: tuple[ProfilePreset, ...] = (
    ProfilePreset(
        key="高血压",
        name_zh="高血压",
        description="高血压患者，DASH 型低钠高钾饮食",
        conditions=("hypertension",),
        highlights=("木耳豆腐汤", "蒜蓉菠菜", "土豆炖牛肉", "麻婆豆腐"),
    ),
    ProfilePreset(
        key="糖尿病",
        name_zh="糖尿病",
        description="2 型糖尿病，控制每餐碳水与添加糖（数据无 GI，用替代判据）",
        conditions=("diabetes",),
        highlights=("杂粮饭", "燕麦牛奶粥", "红烧排骨"),
    ),
    ProfilePreset(
        key="孕期",
        name_zh="孕期",
        description="备孕/妊娠期，加强叶酸、铁、钙",
        conditions=("pregnancy",),
        highlights=("菠菜拌南瓜子", "木耳豆腐汤", "麻酱拌豆腐"),
    ),
    ProfilePreset(
        key="减脂",
        name_zh="减脂",
        description="控制脂肪供能比 ≤30%/份",
        conditions=("weight_loss",),
        highlights=("清蒸鲈鱼", "红烧排骨", "醋溜白菜"),
    ),
    ProfilePreset(
        key="素食",
        name_zh="素食（蛋奶素）",
        description="蛋奶素：排除畜禽肉与水产，蛋与乳保留",
        diet="vegetarian",
        highlights=("麻婆豆腐", "木耳豆腐汤", "五香煮黄豆", "番茄鸡蛋面"),
    ),
    ProfilePreset(
        key="纯素",
        name_zh="纯素",
        description="纯素：在素食基础上排除蛋、乳、蜂产品，并加强维生素B12",
        diet="vegan",
        highlights=("麻婆豆腐", "自制豆浆", "燕麦牛奶粥"),
    ),
    ProfilePreset(
        key="乳糖不耐",
        name_zh="乳糖不耐",
        description="排除乳制品",
        lactose_intolerant=True,
        highlights=("木耳豆腐汤", "燕麦牛奶粥", "酸奶（加餐）"),
    ),
    ProfilePreset(
        key="坚果过敏",
        name_zh="坚果过敏",
        description="排除花生、坚果与籽类",
        allergies=("nut",),
        highlights=("宫保鸡丁", "混合坚果（加餐）", "芝麻南瓜子糊", "木耳豆腐汤"),
    ),
    ProfilePreset(
        key="水产过敏",
        name_zh="水产过敏",
        description="排除鱼虾",
        allergies=("seafood",),
        highlights=("清蒸鲈鱼", "冬瓜虾仁汤", "木耳豆腐汤"),
    ),
    ProfilePreset(
        key="大豆过敏",
        name_zh="大豆过敏",
        description="排除大豆及其制品（含酱油）",
        allergies=("soy",),
        highlights=("麻婆豆腐", "自制豆浆", "清炒生菜"),
    ),
    ProfilePreset(
        key="麸质规避",
        name_zh="麸质规避",
        description="排除小麦制品",
        allergies=("gluten",),
        highlights=("番茄鸡蛋面", "馒头夹蛋", "杂粮饭"),
    ),
    ProfilePreset(
        key="芝麻过敏",
        name_zh="芝麻过敏",
        description="排除白芝麻与香油",
        allergies=("sesame",),
        highlights=("麻酱拌豆腐", "菠菜拌南瓜子", "清炒生菜"),
    ),
)

PRESET_BY_KEY: dict[str, ProfilePreset] = {preset.key: preset for preset in PROFILE_PRESETS}

# 中英文别名（CLI 与测试都可用英文键）
PROFILE_ALIASES: dict[str, str] = {
    "hypertension": "高血压",
    "high_bp": "高血压",
    "diabetes": "糖尿病",
    "pregnancy": "孕期",
    "weight_loss": "减脂",
    "vegetarian": "素食",
    "vegan": "纯素",
    "lactose": "乳糖不耐",
    "lactose_intolerance": "乳糖不耐",
    "nut_allergy": "坚果过敏",
    "seafood_allergy": "水产过敏",
    "soy_allergy": "大豆过敏",
    "gluten": "麸质规避",
    "gluten_free": "麸质规避",
    "sesame_allergy": "芝麻过敏",
}

# 题目要求的三个必测画像
DEMO_PRESETS: tuple[str, ...] = ("高血压", "素食", "坚果过敏")
