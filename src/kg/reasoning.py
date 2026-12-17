"""营养知识图谱上的多跳推理与可解释推荐（领域立足点：知识表示与知识推理）。

推理链路
--------
::

    人群/健康状况 ─HAS_RULE→ 饮食规则 ─RESTRICTS→ 营养素（上限 / 需加强）
                                      └EXCLUDES→ 食材属性标签 ←TAGGED_AS─ 食材 ←USES─ 菜品
    菜品 ─CONTAINS→ 营养素（每份值 + 覆盖率）；食材 ─CONTAINS→ 营养素（每 100 g 值）

- **规则层**全部来自 ``src/kg/rules.py`` 的规则表，本模块只负责建图、遍历、打分与组织证据；
- **硬性排除**（素食 / 纯素 / 过敏 / 乳糖不耐 / 营养素上限）只沿
  ``菜品—USES→食材—TAGGED_AS→标签`` 与 ``菜品—CONTAINS→营养素`` 的图路径判定，
  **不看菜名关键词**，因此新增菜品无需改代码，排除结论天然可解释；
- **需加强营养素**只参与排序打分，缺口报告为"缺口"，不与硬性排除混为一谈；
- 数据集缺 ``GI``、缺"添加糖"字段，相关规则用替代判据（每份碳水 + 膳食纤维 + 添加糖食材标签），
  详见 ``rules.py`` 顶部说明，绝不编造数值。

运行（仓库根目录或任意目录均可）::

    python src/kg/reasoning.py                       # 高血压 / 素食 / 坚果过敏三个画像演示
    python src/kg/reasoning.py --profile 孕期 --top 5
    python src/kg/reasoning.py --explain 麻婆豆腐 --profile 素食
    python src/kg/reasoning.py --selftest            # 最小自检（硬性排除不漏、结果稳定）
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kg import rules  # noqa: E402
from kg.loader import NUTRIENTS, NutritionKG, load_kg, nutrient_id  # noqa: E402

# 打分权重：上限余量 > 需加强营养素的达成率 > 成本 > 数据可信度
WEIGHT_CAP = 0.45
WEIGHT_BOOST = 0.35
WEIGHT_COST = 0.10
WEIGHT_RELIABILITY = 0.10
# 营养素覆盖不足时该分项按中性分计（既不当 0 也不当满分），与 evaluator 的"覆盖不足不判定"一致
NEUTRAL_BOOST_SCORE = 0.5

KIND_LABEL = {
    "nutrient_cap": "上限",
    "nutrient_boost": "加强",
    "tag_exclusion": "排除",
    "tag_penalty": "扣分",
}


# ---------------------------------------------------------------------- 工具
def _as_float(value, default: float = 0.0) -> float:
    """把 CSV 里的 NaN/None 收敛成默认值，避免 NaN 参与排序破坏确定性。"""
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return default if number != number else number


def _fmt_amount(value: float | None, unit: str | None) -> str:
    """按量级给数值挑精度：mg/μg/kcal 三位数以上取整，其它保留 1 位。"""
    if value is None:
        return "—"
    if unit in ("mg", "ug", "kcal") and abs(value) >= 100:
        return f"{value:.0f}"
    return f"{value:.1f}"


# ---------------------------------------------------------------------- 画像
@dataclass(frozen=True)
class Profile:
    """人群画像：问卷字段（疾病 / 饮食模式 / 过敏 / 乳糖）→ 规则表里的触发条件。"""

    name: str
    description: str = ""
    conditions: tuple[str, ...] = ()
    diet: str = "omnivore"
    allergies: tuple[str, ...] = ()
    lactose_intolerant: bool = False
    key: str = ""  # 预设键（自定义画像时为空）

    @classmethod
    def from_preset(cls, key: str) -> "Profile":
        preset = rules.PRESET_BY_KEY.get(key)
        if preset is None:
            raise KeyError(f"未知画像: {key!r}；可用预设: {list(rules.PRESET_BY_KEY)}")
        return cls(
            name=preset.name_zh,
            description=preset.description,
            conditions=preset.conditions,
            diet=preset.diet,
            allergies=preset.allergies,
            lactose_intolerant=preset.lactose_intolerant,
            key=preset.key,
        )

    def populations(self) -> tuple[str, ...]:
        """画像字段 → 人群节点（第一个永远是共享底线人群）。"""
        ordered: list[str] = [rules.BASE_POPULATION]
        for condition in self.conditions:
            if condition not in rules.CONDITION_TRIGGERS:
                raise KeyError(
                    f"未知健康状况 {condition!r}；可用: {list(rules.CONDITION_TRIGGERS)}"
                )
            ordered.append(rules.CONDITION_TRIGGERS[condition])
        if self.diet not in rules.DIET_TRIGGERS:
            raise KeyError(f"未知饮食模式 {self.diet!r}；可用: {list(rules.DIET_TRIGGERS)}")
        ordered.append(rules.DIET_TRIGGERS[self.diet])
        for allergy in self.allergies:
            if allergy not in rules.ALLERGY_TRIGGERS:
                raise KeyError(f"未知过敏原 {allergy!r}；可用: {list(rules.ALLERGY_TRIGGERS)}")
            ordered.append(rules.ALLERGY_TRIGGERS[allergy])
        if self.lactose_intolerant:
            ordered.append(rules.LACTOSE_POPULATION)
        unique: list[str] = []
        for pop in ordered:
            if pop not in unique:
                unique.append(pop)
        return tuple(unique)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "key": self.key,
            "description": self.description,
            "conditions": list(self.conditions),
            "diet": self.diet,
            "allergies": list(self.allergies),
            "lactose_intolerant": self.lactose_intolerant,
        }


def to_profile(profile: Profile | str | dict) -> Profile:
    """接受 ``Profile`` / 预设名 / 字典三种写法，统一成 ``Profile``。"""
    if isinstance(profile, Profile):
        return profile
    if isinstance(profile, str):
        key = profile.strip()
        key = rules.PROFILE_ALIASES.get(key, key)
        return Profile.from_preset(key)
    if isinstance(profile, dict):
        payload = dict(profile)
        conditions = payload.get("conditions") or ()
        allergies = payload.get("allergies") or ()
        payload["conditions"] = tuple(conditions)
        payload["allergies"] = tuple(allergies)
        return Profile(**payload)
    raise TypeError(f"无法识别的画像类型: {type(profile)!r}")


# ---------------------------------------------------------------------- 推理引擎
class ReasoningEngine:
    """在 ``NutritionKG`` 之上叠加规则层，做多跳遍历、打分与证据生成。"""

    def __init__(self, kg: NutritionKG | None = None) -> None:
        self.kg = kg if kg is not None else load_kg()
        # 拷一份图再挂规则层，避免污染 loader 的进程内缓存图
        self.graph = self.kg.graph.copy()
        self._recipe_ids = sorted(
            node for node, data in self.graph.nodes(data=True) if data.get("type") == "Recipe"
        )
        self._rules = dict(rules.RULE_BY_ID)
        self._validate_rules()
        self._build_rule_layer()
        self._source_cache: dict[tuple[str, str], list[dict]] = {}
        self._rule_cache: dict[tuple[str, ...], tuple[rules.Rule, ...]] = {}

    def _validate_rules(self) -> None:
        """规则表是手写的领域知识，装载期先暴露 ID 笔误，避免标签/规则静默失效。"""
        known_tags = set(rules.TAG_NAME)
        known_pops = {pop.pop_id for pop in rules.POPULATIONS}
        referenced_pops = {rule.pop_id for rule in rules.RULES}
        referenced_pops |= set(rules.POPULATION_PARENTS) | set(rules.POPULATION_PARENTS.values())
        referenced_pops |= set(rules.CONDITION_TRIGGERS.values())
        referenced_pops |= set(rules.DIET_TRIGGERS.values())
        referenced_pops |= set(rules.ALLERGY_TRIGGERS.values())
        referenced_pops.add(rules.LACTOSE_POPULATION)

        problems: list[str] = []
        unknown_tags = sorted({tag for rule in rules.RULES for tag in rule.tags} - known_tags)
        if unknown_tags:
            problems.append(f"规则引用了未定义的标签: {unknown_tags}")
        if referenced_pops - known_pops:
            problems.append(f"触发条件引用了未定义的人群: {sorted(referenced_pops - known_pops)}")
        unknown_fields = sorted(
            {
                rule.field
                for rule in rules.RULES
                if rule.field is not None
                and rule.field not in NUTRIENTS
                and rule.field not in rules.INDICATORS
            }
        )
        if unknown_fields:
            problems.append(f"规则引用了未定义的营养素/指标: {unknown_fields}")
        unknown_ingredients = sorted(iid for iid in rules.INGREDIENT_TAGS if iid not in self.graph)
        if unknown_ingredients:
            problems.append(f"标签表引用了不存在的食材: {unknown_ingredients}")
        if problems:
            raise ValueError("规则表校验失败：" + "；".join(problems))

    # ------------------------------------------------------------------ 建图
    def _build_rule_layer(self) -> None:
        graph = self.graph
        for pop in rules.POPULATIONS:
            graph.add_node(
                pop.pop_id,
                type="Population",
                name_zh=pop.name_zh,
                description=pop.description,
                basis=pop.basis,
                layer="rule",
            )
        for child, parent in rules.POPULATION_PARENTS.items():
            graph.add_edge(child, parent, key="EXTENDS", relation="EXTENDS")

        # 派生指标节点（脂肪供能比等，不属于 24 项营养列）
        for field, indicator in rules.INDICATORS.items():
            graph.add_node(
                f"IND_{field}",
                type="Indicator",
                name_zh=indicator.name_zh,
                unit=indicator.unit,
                field=field,
                note=indicator.note,
            )

        # 食材类别节点 + 食材属性标签节点
        for tag in rules.TAG_DEFINITIONS:
            graph.add_node(
                tag.tag_id,
                type="IngredientTag",
                name_zh=tag.name_zh,
                description=tag.description,
                usage=tag.usage,
            )
        categories = sorted(
            {
                data.get("category")
                for _, data in graph.nodes(data=True)
                if data.get("type") == "Ingredient"
            }
            - {None}
        )
        for category in categories:
            graph.add_node(f"CAT_{category}", type="IngredientCategory", name_zh=category)
        for node, data in graph.nodes(data=True):
            if data.get("type") != "Ingredient":
                continue
            category = data.get("category")
            if category:
                graph.add_edge(node, f"CAT_{category}", key="BELONGS_TO", relation="BELONGS_TO")
            for tag_id in rules.INGREDIENT_TAGS.get(node, ()):
                graph.add_edge(
                    node, tag_id, key="TAGGED_AS", relation="TAGGED_AS", declared_by="rules.py"
                )

        # 规则节点：人群 —HAS_RULE→ 规则 —RESTRICTS→ 营养素 / —EXCLUDES→ 标签
        for rule in rules.RULES:
            graph.add_node(
                rule.rule_id,
                type="DietRule",
                kind=rule.kind,
                name_zh=rule.name_zh,
                field=rule.field,
                op=rule.op,
                threshold=rule.threshold,
                scope=rule.scope,
                unit=rule.unit,
                tags=list(rule.tags),
                weight=rule.weight,
                basis=rule.basis,
            )
            graph.add_edge(rule.pop_id, rule.rule_id, key="HAS_RULE", relation="HAS_RULE")
            if rule.field is not None:
                graph.add_edge(
                    rule.rule_id,
                    self._indicator_node(rule.field),
                    key="RESTRICTS",
                    relation="RESTRICTS",
                    op=rule.op,
                    threshold=rule.threshold,
                    scope=rule.scope,
                    unit=rule.unit,
                )
            for tag_id in rule.tags:
                relation = "EXCLUDES" if rule.kind == "tag_exclusion" else "PENALIZES"
                graph.add_edge(
                    rule.rule_id, tag_id, key=relation, relation=relation, weight=rule.weight
                )

    def _indicator_node(self, field: str) -> str:
        return nutrient_id(field) if field in NUTRIENTS else f"IND_{field}"

    # ------------------------------------------------------------------ 图遍历
    def _label(self, node: str) -> str:
        return self.graph.nodes.get(node, {}).get("name_zh", node)

    def population_chain(self, profile: Profile | str | dict) -> tuple[str, ...]:
        """画像人群 + 祖先人群（纯素 ⊂ 素食），沿 ``EXTENDS`` 边展开。"""
        prof = to_profile(profile)
        chain: list[str] = []
        pending = list(prof.populations())
        while pending:
            pop = pending.pop(0)
            if pop in chain:
                continue
            if pop not in self.graph:
                raise KeyError(f"规则层缺少人群节点: {pop}")
            chain.append(pop)
            parent = rules.POPULATION_PARENTS.get(pop)
            if parent:
                pending.append(parent)
        return tuple(chain)

    def rules_for(self, profile: Profile | str | dict) -> tuple[rules.Rule, ...]:
        """多跳第 2 步：人群 —HAS_RULE→ 规则节点，按规则表顺序返回。"""
        chain = self.population_chain(profile)
        cached = self._rule_cache.get(chain)
        if cached is not None:
            return cached
        found: list[str] = []
        for pop in chain:
            for _, target, edge_key in self.graph.out_edges(pop, keys=True):
                if edge_key == "HAS_RULE" and target not in found:
                    found.append(target)
        ordered = tuple(
            sorted((self._rules[rid] for rid in found), key=lambda r: rules.RULE_ORDER[r.rule_id])
        )
        self._rule_cache[chain] = ordered
        return ordered

    def _resolve(self, recipe: str) -> str:
        key = str(recipe).strip()
        if key in self.graph and self.graph.nodes[key].get("type") == "Recipe":
            return key
        for rid in self._recipe_ids:
            if self.graph.nodes[rid]["name_zh"] == key:
                return rid
        raise KeyError(f"未知菜品: {recipe!r}")

    def _ingredient_ids(self, rid: str) -> list[str]:
        return [v for _, v, key in self.graph.out_edges(rid, keys=True) if key == "USES"]

    # ------------------------------------------------------------------ 数值
    def _value(self, rid: str, field: str) -> tuple[float | None, float | None]:
        """返回 ``(每份值, 覆盖率%)``；缺失即 None（不按 0 处理）。"""
        if field in rules.INDICATORS:
            raw = self.graph.nodes[rid].get("per_serving", {}).get(field)
            if raw is None or raw != raw:  # None 或 NaN
                return None, self._coverage(rid, field)
            return float(raw), self._coverage(rid, field)
        data = self.graph.get_edge_data(rid, nutrient_id(field), key="CONTAINS")
        if not data:
            return None, None
        return float(data["amount_per_serving"]), self._coverage(rid, field)

    def _coverage(self, rid: str, field: str) -> float | None:
        if field in rules.INDICATORS:
            covers = [
                cover
                for cover in (
                    self._coverage(rid, component)
                    for component in rules.INDICATORS[field].components
                )
                if cover is not None
            ]
            return min(covers) if covers else None
        data = self.graph.get_edge_data(rid, nutrient_id(field), key="CONTAINS")
        if not data:
            return None
        cover = data.get("coverage_pct")
        return None if cover is None or cover != cover else float(cover)

    def nutrient_value(self, recipe: str, field: str) -> tuple[float | None, float | None]:
        """对外接口：某道菜某营养素的 ``(每份值, 覆盖率%)``。"""
        return self._value(self._resolve(recipe), field)

    def _nutrient_name(self, field: str) -> str:
        if field in NUTRIENTS:
            return NUTRIENTS[field][0]
        return rules.INDICATORS[field].name_zh

    def contributors(self, recipe: str, field: str, limit: int = 3) -> list[dict]:
        """多跳第 5 步：菜品 —USES→ 食材 —CONTAINS→ 营养素，按贡献降序取前 ``limit`` 个食材。"""
        rid = self._resolve(recipe)
        if field in rules.INDICATORS:  # 供能比由三大营养素折算，不逐食材分解
            return []
        cache_key = (rid, field)
        rows = self._source_cache.get(cache_key)
        if rows is None:
            rows = []
            for row in self.kg.recipe_nutrient_sources(rid, field)["rows"]:
                iid = row["ingredient_id"]
                rows.append(
                    {
                        **row,
                        "category": self.graph.nodes[iid].get("category"),
                        "tags": [rules.TAG_NAME[tag] for tag in rules.INGREDIENT_TAGS.get(iid, ())],
                    }
                )
            self._source_cache[cache_key] = rows
        return [dict(row) for row in rows[:limit]]

    @staticmethod
    def threshold_per_serving(rule: rules.Rule) -> float:
        """日目标 → 单餐阈值（÷3）；天然按每份的指标不折算。"""
        if rule.scope == "serving":
            return float(rule.threshold)
        return float(rule.threshold) * rules.MEAL_SHARE

    # ------------------------------------------------------------------ 判定
    def _violations(
        self, rid: str, profile: Profile, rule_list: tuple[rules.Rule, ...] | None = None
    ) -> list[dict]:
        rule_list = rule_list or self.rules_for(profile)
        name = self.graph.nodes[rid]["name_zh"]
        ingredients = self._ingredient_ids(rid)
        violations: list[dict] = []

        for rule in rule_list:
            if rule.kind == "tag_exclusion":
                hits = []
                for tag_id in rule.tags:
                    for iid in ingredients:
                        if self.graph.has_edge(iid, tag_id, key="TAGGED_AS"):
                            hits.append((tag_id, iid))
                if not hits:
                    continue
                tag_id, iid = hits[0]
                ing = self.graph.nodes[iid]
                offenders = "、".join(
                    f"{self._label(hit_iid)}（{rules.TAG_NAME[hit_tag]}）"
                    for hit_tag, hit_iid in hits
                )
                violations.append(
                    {
                        "kind": "tag_exclusion",
                        "rule_id": rule.rule_id,
                        "rule_name": rule.name_zh,
                        "basis": rule.basis,
                        "tag": tag_id,
                        "tag_name": rules.TAG_NAME[tag_id],
                        "ingredient_id": iid,
                        "ingredient_name": ing["name_zh"],
                        "ingredient_category": ing.get("category"),
                        "offenders": offenders,
                        "text": (
                            f"{name} 使用 {offenders}"
                            f"（类别 {ing.get('category')}），违反「{rule.name_zh}」"
                        ),
                        "path": [rule.pop_id, rule.rule_id, rid, iid, tag_id],
                        "path_text": " → ".join(
                            [
                                self._label(rule.pop_id),
                                self._label(rule.rule_id),
                                name,
                                ing["name_zh"],
                                rules.TAG_NAME[tag_id],
                            ]
                        ),
                    }
                )
            elif rule.kind == "nutrient_cap":
                value, coverage = self._value(rid, rule.field)
                threshold = self.threshold_per_serving(rule)
                nutrient = self._nutrient_name(rule.field)
                if value is None or (coverage is not None and coverage < rules.MIN_COVERAGE):
                    cover_text = "缺失" if coverage is None else f"{coverage:.0f}%"
                    violations.append(
                        {
                            "kind": "nutrient_unknown",
                            "rule_id": rule.rule_id,
                            "rule_name": rule.name_zh,
                            "basis": rule.basis,
                            "field": rule.field,
                            "nutrient": nutrient,
                            "unit": rule.unit,
                            "threshold": round(threshold, 3),
                            "coverage_pct": None if coverage is None else round(coverage, 1),
                            "text": (
                                f"{name} 的{nutrient}数据覆盖不足（{cover_text} < "
                                f"{rules.MIN_COVERAGE:.0f}%），无法证明满足「{rule.name_zh}」，按不推荐处理"
                            ),
                            "path": [rule.pop_id, rule.rule_id, rid, self._indicator_node(rule.field)],
                            "path_text": " → ".join(
                                [self._label(rule.pop_id), self._label(rule.rule_id), name, nutrient]
                            ),
                        }
                    )
                elif value > threshold + 1e-9:
                    tops = self.contributors(rid, rule.field, 2)
                    sources = "、".join(f"{t['name_zh']} {t['share_pct']:.1f}%" for t in tops)
                    limit_label = "单餐上限" if rule.scope == "day" else "每份上限"
                    violations.append(
                        {
                            "kind": "nutrient_cap",
                            "rule_id": rule.rule_id,
                            "rule_name": rule.name_zh,
                            "basis": rule.basis,
                            "field": rule.field,
                            "nutrient": nutrient,
                            "unit": rule.unit,
                            "value": round(value, 3),
                            "threshold": round(threshold, 3),
                            "excess": round(value - threshold, 3),
                            "sources": sources,
                            "text": (
                                f"{name}：{nutrient} {_fmt_amount(value, rule.unit)} {rule.unit}/份 > "
                                f"{limit_label} {_fmt_amount(threshold, rule.unit)} {rule.unit}，"
                                f"超出 {_fmt_amount(value - threshold, rule.unit)} {rule.unit}"
                                + (f"；主要来源 {sources}" if sources else "")
                            ),
                            "path": [rule.pop_id, rule.rule_id, rid]
                            + ([tops[0]["ingredient_id"]] if tops else [])
                            + [self._indicator_node(rule.field)],
                            "path_text": " → ".join(
                                [self._label(rule.pop_id), self._label(rule.rule_id), name]
                                + ([tops[0]["name_zh"]] if tops else [])
                                + [nutrient]
                            ),
                        }
                    )
        return violations

    def hard_violations(self, dish: str, profile: Profile | str | dict) -> list[dict]:
        """某道菜对某画像的全部硬性违反（含"数据不足无法判定"）。空列表表示可推荐。"""
        prof = to_profile(profile)
        return self._violations(self._resolve(dish), prof, self.rules_for(prof))

    def _penalties(self, rid: str, rule_list: tuple[rules.Rule, ...]) -> list[dict]:
        hits: list[dict] = []
        ingredients = self._ingredient_ids(rid)
        name = self.graph.nodes[rid]["name_zh"]
        for rule in rule_list:
            if rule.kind != "tag_penalty":
                continue
            for tag_id in rule.tags:
                matched = [
                    iid
                    for iid in ingredients
                    if self.graph.has_edge(iid, tag_id, key="TAGGED_AS")
                ]
                if not matched:
                    continue
                iid = matched[0]
                hits.append(
                    {
                        "rule_id": rule.rule_id,
                        "rule_name": rule.name_zh,
                        "tag": tag_id,
                        "tag_name": rules.TAG_NAME[tag_id],
                        "weight": rule.weight,
                        "ingredient_id": iid,
                        "ingredient_name": self._label(iid),
                        "text": (
                            f"{name} 含 {self._label(iid)}（{rules.TAG_NAME[tag_id]}），"
                            f"按「{rule.name_zh}」扣 {rule.weight:.2f} 分 —— {rule.basis}"
                        ),
                        "path": [rule.pop_id, rule.rule_id, rid, iid, tag_id],
                        "path_text": " → ".join(
                            [
                                self._label(rule.pop_id),
                                self._label(rule.rule_id),
                                name,
                                self._label(iid),
                                rules.TAG_NAME[tag_id],
                            ]
                        ),
                    }
                )
                break
        return hits

    def _score(
        self, rid: str, rule_list: tuple[rules.Rule, ...], cost_max: float
    ) -> tuple[float, dict]:
        cap_scores: list[float] = []
        for rule in rule_list:
            if rule.kind != "nutrient_cap":
                continue
            value, coverage = self._value(rid, rule.field)
            threshold = self.threshold_per_serving(rule)
            if value is None or (coverage is not None and coverage < rules.MIN_COVERAGE):
                cap_scores.append(0.0)
            else:
                cap_scores.append(max(0.0, min(1.0, 1.0 - value / threshold)))

        boost_scores: list[float] = []
        for rule in rule_list:
            if rule.kind != "nutrient_boost":
                continue
            value, coverage = self._value(rid, rule.field)
            threshold = self.threshold_per_serving(rule)
            if value is None or (coverage is not None and coverage < rules.MIN_COVERAGE):
                boost_scores.append(NEUTRAL_BOOST_SCORE)
            else:
                boost_scores.append(max(0.0, min(1.0, value / threshold)))

        cost = _as_float(self.graph.nodes[rid].get("per_serving", {}).get("cost_yuan"))
        cost_score = 1.0 - min(1.0, cost / cost_max) if cost_max > 0 else 1.0
        reliability = min(1.0, _as_float(self.graph.nodes[rid].get("min_coverage_pct")) / 100.0)

        cap_part = sum(cap_scores) / len(cap_scores) if cap_scores else 1.0
        boost_part = sum(boost_scores) / len(boost_scores) if boost_scores else 1.0
        base = (
            WEIGHT_CAP * cap_part
            + WEIGHT_BOOST * boost_part
            + WEIGHT_COST * cost_score
            + WEIGHT_RELIABILITY * reliability
        )
        penalties = self._penalties(rid, rule_list)
        total = max(0.0, min(1.0, base - sum(item["weight"] for item in penalties)))
        parts = {
            "cap": round(cap_part, 4),
            "boost": round(boost_part, 4),
            "cost": round(cost_score, 4),
            "reliability": round(reliability, 4),
            "penalty": round(sum(item["weight"] for item in penalties), 4),
        }
        return total, parts

    # ------------------------------------------------------------------ 证据
    def _evidence(self, rid: str, rule: rules.Rule) -> dict:
        """把一条规则在一道菜上的成立/缺口写成可读证据 + 图上路径。"""
        name = self.graph.nodes[rid]["name_zh"]
        nutrient = self._nutrient_name(rule.field)
        value, coverage = self._value(rid, rule.field)
        threshold = self.threshold_per_serving(rule)
        tops = self.contributors(rid, rule.field, 2)
        sources = "、".join(
            f"{t['name_zh']} {t['share_pct']:.1f}%（{t['grams']:g} g）" for t in tops
        )
        daily_hint = (
            f"（日目标 {_fmt_amount(rule.threshold, rule.unit)} {rule.unit} × 1/3）"
            if rule.scope == "day"
            else ""
        )
        limit_label = "单餐上限" if rule.scope == "day" else "每份上限"
        target_label = "单餐目标" if rule.scope == "day" else "每份目标"
        coverage_short = coverage is not None and coverage < rules.MIN_COVERAGE

        if value is None or coverage_short:
            cover_text = "缺失" if coverage is None else f"{coverage:.0f}%"
            status = "coverage_unknown"
            text = (
                f"{name}：{nutrient}数据覆盖 {cover_text} < {rules.MIN_COVERAGE:.0f}%，"
                f"不参与判定（不按 0 计）"
            )
            ratio = None
        elif rule.op == "<=":
            if value <= threshold + 1e-9:
                status = "ok"
                text = (
                    f"{name}：{nutrient} {_fmt_amount(value, rule.unit)} {rule.unit}/份 ≤ "
                    f"{limit_label} {_fmt_amount(threshold, rule.unit)} {rule.unit}{daily_hint}"
                )
            else:
                status = "exceeded"
                text = (
                    f"{name}：{nutrient} {_fmt_amount(value, rule.unit)} {rule.unit}/份 > "
                    f"{limit_label} {_fmt_amount(threshold, rule.unit)} {rule.unit}，"
                    f"超出 {_fmt_amount(value - threshold, rule.unit)} {rule.unit}"
                )
            ratio = value / threshold if threshold else None
        else:
            ratio = value / threshold if threshold else None
            if value >= threshold - 1e-9:
                status = "ok"
                text = (
                    f"{name}：{nutrient} {_fmt_amount(value, rule.unit)} {rule.unit}/份，"
                    f"达到{target_label} {_fmt_amount(threshold, rule.unit)} {rule.unit} 的 {ratio * 100:.0f}%"
                    f"{daily_hint}"
                )
            else:
                status = "gap"
                text = (
                    f"{name}：{nutrient} {_fmt_amount(value, rule.unit)} {rule.unit}/份，"
                    f"仅达{target_label} {_fmt_amount(threshold, rule.unit)} {rule.unit} 的 {ratio * 100:.0f}%"
                    f"（缺口 {_fmt_amount(threshold - value, rule.unit)} {rule.unit}）"
                )
        if status != "coverage_unknown" and sources:
            text += f"；主要来源 {sources}"
        elif status != "coverage_unknown" and rule.field in rules.INDICATORS:
            text += "；该指标由蛋白质/脂肪/碳水折算，不逐食材分解"

        path = [rule.pop_id, rule.rule_id, rid] + ([tops[0]["ingredient_id"]] if tops else [])
        path.append(self._indicator_node(rule.field))
        path_text = " → ".join(
            [self._label(rule.pop_id), self._label(rule.rule_id), name]
            + ([tops[0]["name_zh"]] if tops else [])
            + [nutrient]
        )
        return {
            "rule_id": rule.rule_id,
            "rule_name": rule.name_zh,
            "kind": rule.kind,
            "field": rule.field,
            "nutrient": nutrient,
            "unit": rule.unit,
            "value": None if value is None else round(value, 3),
            "threshold": round(threshold, 3),
            "threshold_daily": None if rule.scope == "serving" else rule.threshold,
            "coverage_pct": None if coverage is None else round(coverage, 1),
            "ratio": None if ratio is None else round(ratio, 4),
            "status": status,
            "text": text,
            "path": path,
            "path_text": path_text,
        }

    def _rule_brief(self, rule: rules.Rule) -> dict:
        return {
            "rule_id": rule.rule_id,
            "kind": rule.kind,
            "kind_label": KIND_LABEL[rule.kind],
            "name_zh": rule.name_zh,
            "population": rule.pop_id,
            "population_name": self._label(rule.pop_id),
            "field": rule.field,
            "nutrient": None if rule.field is None else self._nutrient_name(rule.field),
            "op": rule.op,
            "unit": rule.unit,
            "threshold": rule.threshold,
            "scope": rule.scope,
            "threshold_per_serving": (
                None if rule.threshold is None else round(self.threshold_per_serving(rule), 3)
            ),
            "tags": list(rule.tags),
            "weight": rule.weight,
            "basis": rule.basis,
        }

    # ------------------------------------------------------------------ 推荐
    def recommend(self, profile: Profile | str | dict, top_k: int = 8) -> dict:
        """按画像在图上多跳遍历，返回前 ``top_k`` 道菜及证据路径。

        硬性排除（标签排除 + 营养素上限 + 上限数据不足）的菜一律不进入推荐列表，
        但会在 ``excluded`` 里带上理由与路径，便于"为什么被排除"的展示。
        """
        if top_k <= 0:
            raise ValueError("top_k 必须为正整数")
        prof = to_profile(profile)
        rule_list = self.rules_for(prof)
        costs = {
            rid: _as_float(self.graph.nodes[rid].get("per_serving", {}).get("cost_yuan"))
            for rid in self._recipe_ids
        }
        cost_max = max(costs.values()) if costs else 0.0

        scored: list[tuple[float, str]] = []
        excluded: list[dict] = []
        for rid in self._recipe_ids:
            violations = self._violations(rid, prof, rule_list)
            if violations:
                excluded.append(
                    {
                        "recipe_id": rid,
                        "name_zh": self.graph.nodes[rid]["name_zh"],
                        "category": self.graph.nodes[rid].get("category"),
                        "cost_yuan": costs[rid],
                        "reasons": violations,
                    }
                )
            else:
                score, _parts = self._score(rid, rule_list, cost_max)
                scored.append((score, rid))
        scored.sort(key=lambda item: (-item[0], self.graph.nodes[item[1]]["name_zh"]))

        items = []
        for rank, (score, rid) in enumerate(scored[:top_k], start=1):
            items.append(self._item(rid, rule_list, score, rank))

        excluded_by_rule: dict[str, list[str]] = {}
        for record in excluded:
            for reason in record["reasons"]:
                excluded_by_rule.setdefault(reason["rule_id"], []).append(record["name_zh"])

        return {
            "profile": prof.as_dict(),
            "populations": [
                {"pop_id": pop, "name_zh": self._label(pop)} for pop in self.population_chain(prof)
            ],
            "rules": [self._rule_brief(rule) for rule in rule_list],
            "n_recipes": len(self._recipe_ids),
            "n_eligible": len(scored),
            "n_excluded": len(excluded),
            "items": items,
            "excluded": excluded,
            "excluded_by_rule": excluded_by_rule,
        }

    def _item(self, rid: str, rule_list: tuple[rules.Rule, ...], score: float, rank: int) -> dict:
        node = self.graph.nodes[rid]
        evidence = [
            self._evidence(rid, rule)
            for rule in rule_list
            if rule.kind in ("nutrient_cap", "nutrient_boost")
        ]
        penalties = self._penalties(rid, rule_list)
        return {
            "rank": rank,
            "recipe_id": rid,
            "name_zh": node["name_zh"],
            "category": node.get("category"),
            "cost_yuan": round(_as_float(node.get("per_serving", {}).get("cost_yuan")), 2),
            "min_coverage_pct": round(_as_float(node.get("min_coverage_pct")), 1),
            "score": round(score, 4),
            "evidence": evidence,
            "penalties": penalties,
        }

    # ------------------------------------------------------------------ 解释
    def explain(self, dish: str, profile: Profile | str | dict) -> dict:
        """解释一道菜为什么被推荐 / 被排除，并指出关键食材与营养素贡献。"""
        prof = to_profile(profile)
        rid = self._resolve(dish)
        node = self.graph.nodes[rid]
        rule_list = self.rules_for(prof)
        violations = self._violations(rid, prof, rule_list)
        violated_rules = {item["rule_id"] for item in violations}
        # 已作为 violation 呈现的规则不再重复列一遍证据
        evidence_pairs = [
            (rule, self._evidence(rid, rule))
            for rule in rule_list
            if rule.kind in ("nutrient_cap", "nutrient_boost") and rule.rule_id not in violated_rules
        ]
        evidence = [item for _, item in evidence_pairs]
        penalties = self._penalties(rid, rule_list)

        costs = {
            other: _as_float(self.graph.nodes[other].get("per_serving", {}).get("cost_yuan"))
            for other in self._recipe_ids
        }
        score, parts = self._score(rid, rule_list, max(costs.values()) if costs else 0.0)

        # 关键食材：每项相关营养素取贡献最大的食材
        key_ingredients: list[str] = []
        seen_fields: set[str] = set()
        missing_data: list[dict] = []
        for rule, item in evidence_pairs:
            if rule.field in seen_fields:
                continue
            seen_fields.add(rule.field)
            coverage = item["coverage_pct"]
            if (coverage is not None and coverage < rules.MIN_COVERAGE) or item["value"] is None:
                missing_data.append(
                    {
                        "field": rule.field,
                        "nutrient": item["nutrient"],
                        "coverage_pct": coverage,
                        "note": "覆盖率不足，未参与判定（不按 0 计）",
                    }
                )
                continue
            tops = self.contributors(rid, rule.field, 1)
            if not tops:
                continue
            top = tops[0]
            tag_note = f"｜{'/'.join(top['tags'])}" if top["tags"] else ""
            key_ingredients.append(
                f"{node['name_zh']}的{item['nutrient']} "
                f"{_fmt_amount(item['value'], rule.unit)} {rule.unit}/份中 "
                f"{top['share_pct']:.1f}% 来自{top['name_zh']}"
                f"（{top['grams']:g} g 生重｜{top['category']}{tag_note}）"
            )

        return {
            "recipe": {
                "recipe_id": rid,
                "name_zh": node["name_zh"],
                "category": node.get("category"),
                "servings": _as_float(node.get("servings")),
                "total_weight_g": round(_as_float(node.get("total_weight_g")), 1),
                "cost_yuan": round(_as_float(node.get("per_serving", {}).get("cost_yuan")), 2),
                "min_coverage_pct": round(_as_float(node.get("min_coverage_pct")), 1),
            },
            "profile": prof.as_dict(),
            "populations": [
                {"pop_id": pop, "name_zh": self._label(pop)} for pop in self.population_chain(prof)
            ],
            "verdict": "excluded" if violations else "recommended",
            "score": round(score, 4),
            "components": parts,
            "violations": violations,
            "evidence": evidence,
            "penalties": penalties,
            "key_ingredients": key_ingredients,
            "missing_data": missing_data,
        }


@lru_cache(maxsize=1)
def default_engine() -> ReasoningEngine:
    """进程内缓存的推理引擎（建一次规则层，重复调用结果稳定）。"""
    return ReasoningEngine()


# ---------------------------------------------------------------- 模块级接口
def recommend(profile: Profile | str | dict, top_k: int = 8) -> dict:
    """按画像做多跳推理推荐，返回候选菜、分数与证据路径。"""
    return default_engine().recommend(profile, top_k)


def explain(dish: str, profile: Profile | str | dict) -> dict:
    """解释某道菜在某画像下被推荐或被排除的原因。"""
    return default_engine().explain(dish, profile)


# ---------------------------------------------------------------------- 打印
def _print_rules(result: dict) -> None:
    print("规则（图上 Population —HAS_RULE→ DietRule 得到）：")
    for rule in result["rules"]:
        if rule["kind"] in ("nutrient_cap", "nutrient_boost"):
            symbol = {"<=": "≤", ">=": "≥"}.get(rule["op"], rule["op"])
            if rule["scope"] == "serving":
                target = (
                    f"{rule['nutrient']} {symbol} {_fmt_amount(rule['threshold'], rule['unit'])} "
                    f"{rule['unit']}/份（按每份判定，不与日总量折算）"
                )
            else:
                target = (
                    f"{rule['nutrient']} {symbol} {_fmt_amount(rule['threshold'], rule['unit'])} "
                    f"{rule['unit']}/日，单餐 {_fmt_amount(rule['threshold_per_serving'], rule['unit'])} "
                    f"{rule['unit']}（日目标 ÷ {1 / rules.MEAL_SHARE:.0f}）"
                )
        else:
            target = "、".join(rules.TAG_NAME[tag] for tag in rule["tags"])
            if rule["kind"] == "tag_penalty":
                target += f"（-{rule['weight']:.2f} 分）"
        print(f"  [{rule['kind_label']}] {rule['name_zh']}：{target}")
        print(f"         依据：{rule['basis']}")


def _print_item(item: dict, max_evidence: int = 4) -> None:
    print(
        f"  {item['rank']}. {item['name_zh']}（{item['category']}｜￥{item['cost_yuan']:.2f}/份"
        f"｜最低覆盖率 {item['min_coverage_pct']:.0f}%）得分 {item['score']:.4f}"
    )
    shown = item["evidence"][:max_evidence]
    for evidence in shown:
        print(f"     · {evidence['text']}")
        print(f"       路径 {evidence['path_text']}")
    if len(item["evidence"]) > len(shown):
        print(f"     · （其余 {len(item['evidence']) - len(shown)} 项证据略）")
    for penalty in item["penalties"]:
        print(f"     · {penalty['text']}")


def _print_exclusions(result: dict, per_rule: int = 3) -> None:
    if not result["excluded"]:
        print("被排除的菜品：无")
        return
    print(f"被排除的代表菜品（共 {result['n_excluded']} 道）：")
    for rule_id, names in result["excluded_by_rule"].items():
        rule = rules.RULE_BY_ID[rule_id]
        print(f"  [{KIND_LABEL[rule.kind]}] {rule.name_zh} —— 命中 {len(names)} 道")
        for name in names[:per_rule]:
            record = next(item for item in result["excluded"] if item["name_zh"] == name)
            reason = next(r for r in record["reasons"] if r["rule_id"] == rule_id)
            print(f"     - {reason['text']}")
            print(f"       路径 {reason['path_text']}")
        if len(names) > per_rule:
            print(f"     - …… 另有 {len(names) - per_rule} 道")


def print_profile_report(
    engine: ReasoningEngine,
    profile: Profile,
    top_k: int = 8,
    index: int | None = None,
    total: int | None = None,
) -> None:
    result = engine.recommend(profile, top_k)
    title = profile.name if index is None else f"画像 {index}/{total}：{profile.name}"
    print(f"=== {title} ===")
    if profile.description:
        print(f"说明：{profile.description}")
    print(
        "人群节点："
        + "、".join(f"{pop['name_zh']}({pop['pop_id']})" for pop in result["populations"])
    )
    _print_rules(result)
    print(
        f"候选 {result['n_recipes']} 道｜硬性排除 {result['n_excluded']} 道｜"
        f"进入排序 {result['n_eligible']} 道"
    )
    print()
    print(f"推荐前 {min(top_k, len(result['items']))} 道：")
    for item in result["items"]:
        _print_item(item)
    print()
    _print_exclusions(result)
    print()


def print_explanation(result: dict) -> None:
    recipe = result["recipe"]
    recommended = result["verdict"] == "recommended"
    verdict = "推荐" if recommended else "排除"
    score_text = (
        f"得分 {result['score']:.4f}"
        if recommended
        else f"反事实得分 {result['score']:.4f}（不计排除，仅供比较）"
    )
    print(
        f"—— explain：{recipe['name_zh']}（{recipe['category']}｜{recipe['servings']:.0f} 人份｜"
        f"￥{recipe['cost_yuan']:.2f}/份）→ {verdict}，{score_text} ——"
    )
    print(f"   画像：{result['profile']['name']}")
    for violation in result["violations"]:
        print(f"   ✗ {violation['text']}")
        print(f"     路径 {violation['path_text']}")
        print(f"     依据 {violation['basis']}")
    for evidence in result["evidence"]:
        mark = {"ok": "✓", "gap": "·", "exceeded": "✗", "coverage_unknown": "?"}[evidence["status"]]
        print(f"   {mark} {evidence['text']}")
        print(f"     路径 {evidence['path_text']}")
    for penalty in result["penalties"]:
        print(f"   - {penalty['text']}")
    if result["key_ingredients"]:
        print("   关键食材：")
        for sentence in result["key_ingredients"]:
            print(f"     · {sentence}")
    for item in result["missing_data"]:
        print(f"   ! {item['nutrient']} 覆盖率 {item['coverage_pct']}%：{item['note']}")
    print()


def print_graph_summary(engine: ReasoningEngine) -> None:
    counts: dict[str, int] = {}
    for _, data in engine.graph.nodes(data=True):
        counts[data.get("type", "Unknown")] = counts.get(data.get("type", "Unknown"), 0) + 1
    print("=== NutriPlan 规则化知识图谱（loader 图 + 规则层）===")
    print(f"数据目录: {engine.kg.data_dir}")
    print(
        f"节点 {engine.graph.number_of_nodes()} 个、边 {engine.graph.number_of_edges()} 条；"
        f"其中 人群 {counts.get('Population', 0)}、饮食规则 {counts.get('DietRule', 0)}、"
        f"食材标签 {counts.get('IngredientTag', 0)}、食材类别 {counts.get('IngredientCategory', 0)}、"
        f"派生指标 {counts.get('Indicator', 0)}"
    )
    print(
        f"菜品 {counts.get('Recipe', 0)} 道、食材 {counts.get('Ingredient', 0)} 种、"
        f"营养素 {counts.get('Nutrient', 0)} 项"
    )
    print()


# ---------------------------------------------------------------------- 自检
def self_check(engine: ReasoningEngine | None = None, top_k: int = 6) -> int:
    """最小自检：硬性排除不漏、重复调用稳定、已知案例与路径完整。"""
    engine = engine or ReasoningEngine()
    print("=== 自检：多跳推理与可解释推荐 ===")
    failures: list[str] = []

    # 1) 推荐结果不得包含任何硬性违反（独立重算 hard_violations）
    checked = 0
    for key in rules.DEMO_PRESETS:
        result = engine.recommend(key, top_k=top_k)
        if not result["items"]:
            failures.append(f"[{key}] 没有返回任何推荐")
        if result["n_eligible"] + result["n_excluded"] != result["n_recipes"]:
            failures.append(f"[{key}] 候选数不守恒")
        for item in result["items"]:
            checked += 1
            violations = engine.hard_violations(item["recipe_id"], key)
            if violations:
                failures.append(
                    f"[{key}] 推荐结果 {item['name_zh']} 违反 {violations[0]['rule_name']}"
                )
    if failures:
        print(f"[1/4] 硬性排除不漏检：失败（{len(failures)} 处）")
    else:
        print(f"[1/4] 硬性排除不漏检：通过（{checked} 道推荐菜，0 处违反）")

    # 2) 同一画像重复调用结果稳定
    unstable = []
    for key in rules.DEMO_PRESETS:
        first = json.dumps(engine.recommend(key, top_k=top_k), ensure_ascii=False, sort_keys=True)
        second = json.dumps(engine.recommend(key, top_k=top_k), ensure_ascii=False, sort_keys=True)
        if first != second:
            unstable.append(key)
    if unstable:
        failures.append(f"重复调用结果不一致: {unstable}")
        print(f"[2/4] 重复调用结果稳定：失败（{unstable}）")
    else:
        print(f"[2/4] 重复调用结果稳定：通过（{len(rules.DEMO_PRESETS)} 个画像各调用 2 次完全一致）")

    # 3) 已知应被排除的菜品确实被排除（人肉可核对的领域案例）
    expectations = {
        "素食": ("麻婆豆腐", "宫保鸡丁"),  # 猪里脊 / 鸡胸肉
        "坚果过敏": ("宫保鸡丁", "混合坚果（加餐）", "芝麻南瓜子糊"),  # 花生米 / 混合坚果 / 南瓜子仁
        "高血压": ("土豆炖牛肉",),  # 每份钠 994.6 mg > 667 mg
    }
    missed: list[str] = []
    for key, dishes in expectations.items():
        excluded = {record["name_zh"] for record in engine.recommend(key, top_k=1)["excluded"]}
        for dish in dishes:
            if dish not in excluded:
                missed.append(f"[{key}] 未排除 {dish}")
    if missed:
        failures.extend(missed)
        print(f"[3/4] 已知案例：失败（{len(missed)} 处）")
    else:
        total = sum(len(v) for v in expectations.values())
        print(f"[3/4] 已知案例：通过（{total} 道应排除的菜全部被排除）")

    # 4) 每条排除理由都有完整图路径与可读文本
    broken: list[str] = []
    for key in rules.DEMO_PRESETS:
        for record in engine.recommend(key, top_k=1)["excluded"]:
            for reason in record["reasons"]:
                if len(reason["path"]) < 4 or " → " not in reason["path_text"]:
                    broken.append(f"[{key}] {record['name_zh']} 路径不完整")
                if not reason.get("text"):
                    broken.append(f"[{key}] {record['name_zh']} 缺少理由文本")
    if broken:
        failures.extend(broken)
        print(f"[4/4] 排除理由与路径完整性：失败（{len(broken)} 处）")
    else:
        print("[4/4] 排除理由与路径完整性：通过（每条排除都带完整图路径）")

    print()
    if failures:
        print(f"结论：未通过（{len(failures)} 处失败）")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("结论：通过")
    return 0


# ---------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="NutriPlan 知识图谱多跳推理与可解释推荐（规则表见 src/kg/rules.py）"
    )
    parser.add_argument(
        "--profile",
        action="append",
        help=f"画像预设，可重复或逗号分隔；默认 {'、'.join(rules.DEMO_PRESETS)}；"
        f"可选：{'、'.join(rules.PRESET_BY_KEY)}",
    )
    parser.add_argument("--top", type=int, default=8, help="每个画像展示的推荐条数（默认 8）")
    parser.add_argument(
        "--explain", action="append", help="解释指定菜品（可重复），如 --explain 麻婆豆腐"
    )
    parser.add_argument("--selftest", action="store_true", help="运行最小自检")
    parser.add_argument(
        "--data-dir", type=Path, default=None, help="data/processed 目录（默认仓库内路径）"
    )
    return parser


def _resolve_profiles(values: list[str] | None) -> list[Profile]:
    if not values:
        return [Profile.from_preset(key) for key in rules.DEMO_PRESETS]
    keys: list[str] = []
    for value in values:
        for part in value.replace("，", ",").split(","):
            part = part.strip()
            if part:
                keys.append(rules.PROFILE_ALIASES.get(part, part))
    unknown = [key for key in keys if key not in rules.PRESET_BY_KEY]
    if unknown:
        raise KeyError(f"未知画像 {unknown}；可选：{'、'.join(rules.PRESET_BY_KEY)}")
    return [Profile.from_preset(key) for key in keys]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.data_dir is None:
        engine = ReasoningEngine()
    else:
        engine = ReasoningEngine(NutritionKG(args.data_dir).load())

    if args.selftest:
        return self_check(engine)

    profiles = _resolve_profiles(args.profile)
    print_graph_summary(engine)

    if args.explain:
        for profile in profiles:
            for dish in args.explain:
                print_explanation(engine.explain(dish, profile))
        return 0

    for index, profile in enumerate(profiles, start=1):
        print_profile_report(engine, profile, args.top, index=index, total=len(profiles))
        preset = rules.PRESET_BY_KEY.get(profile.key)
        if preset and preset.highlights:
            print("重点示例（explain）：")
            for dish in preset.highlights:
                print_explanation(engine.explain(dish, profile))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
