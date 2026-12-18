"""营养知识图谱 loader（第一版）。

把 ``data/processed/`` 下五个已冻结的 CSV 读成 pandas DataFrame，构建
``networkx.MultiDiGraph``，并提供按食材分解菜品营养素贡献的查询接口。

运行（仓库根目录或任意目录均可）::

    python src/kg/loader.py

演示查询"麻婆豆腐的钠来自哪些食材"，并把结果与 ``recipe_nutrition.csv`` 的
每份钠对照。口径见 ``docs/schema.md``。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import networkx as nx
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed"

FILES = (
    "ingredients_zh.csv",
    "recipes.csv",
    "recipe_items.csv",
    "recipe_nutrition.csv",
    "dri_targets.csv",
)

# 24 项营养素：CSV 列名 -> (中文名, 单位)
NUTRIENTS: dict[str, tuple[str, str]] = {
    "kcal": ("能量", "kcal"),
    "protein_g": ("蛋白质", "g"),
    "fat_g": ("脂肪", "g"),
    "carb_g": ("碳水化合物", "g"),
    "fiber_g": ("膳食纤维", "g"),
    "sodium_mg": ("钠", "mg"),
    "potassium_mg": ("钾", "mg"),
    "calcium_mg": ("钙", "mg"),
    "iron_mg": ("铁", "mg"),
    "zinc_mg": ("锌", "mg"),
    "selenium_ug": ("硒", "ug"),
    "magnesium_mg": ("镁", "mg"),
    "phosphorus_mg": ("磷", "mg"),
    "va_rae_ug": ("维生素A", "ug RAE"),
    "ve_mg": ("维生素E", "mg alpha-TE"),
    "vc_mg": ("维生素C", "mg"),
    "b1_mg": ("维生素B1", "mg"),
    "b2_mg": ("维生素B2", "mg"),
    "b3_mg": ("烟酸", "mg"),
    "b6_mg": ("维生素B6", "mg"),
    "folate_ug": ("叶酸", "ug DFE"),
    "b12_ug": ("维生素B12", "ug"),
    "vk_ug": ("维生素K", "ug"),
    "chol_mg": ("胆固醇", "mg"),
}

NUTRIENT_NAME_TO_FIELD = {name: field for field, (name, _) in NUTRIENTS.items()}

# recipe_nutrition.csv 中已有的"每份"展示列（其余营养素按总量 / 份数折算）
PER_SERVING_COLUMNS = {
    "kcal": "每份kcal",
    "protein_g": "每份蛋白_g",
    "sodium_mg": "每份钠_mg",
}

# 派生人群的适宜性规则：ID, 名称, 依据字段, 判定符号, 阈值, 规则描述
POPULATION_RULES = (
    (
        "POP_LOW_SODIUM",
        "低钠饮食人群",
        "sodium_mg",
        "<=",
        600.0,
        "每份钠 <= 600 mg (约 2000 mg 上限的 1/3)",
    ),
    (
        "POP_LOW_FAT",
        "低脂饮食人群",
        "fat_energy_ratio_pct",
        "<=",
        30.0,
        "每份脂肪供能比 <= 30%",
    ),
    (
        "POP_HIGH_PROTEIN",
        "高蛋白需求人群",
        "protein_g",
        ">=",
        18.3,
        "每份蛋白质 >= 18.3 g (约 RNI 55 g 的 1/3)",
    ),
)

POP_BASE_ID = "POP_BASE"
POP_BASE_NAME = "轻体力活动成年女性（DRI 基准）"


def nutrient_id(field: str) -> str:
    return f"NUT_{field}"


def resolve_nutrient(nutrient: str) -> str:
    """把 ``sodium_mg`` / ``NUT_sodium_mg`` / ``钠`` 统一解析成 CSV 列名。"""
    key = nutrient.strip()
    if key.startswith("NUT_"):
        key = key[len("NUT_"):]
    if key in NUTRIENTS:
        return key
    if key in NUTRIENT_NAME_TO_FIELD:
        return NUTRIENT_NAME_TO_FIELD[key]
    raise KeyError(f"未知营养素: {nutrient!r}")


def _split_list(value) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    normalized = value.replace("、", ";").replace(",", ";").replace("，", ";")
    return [part.strip() for part in normalized.split(";") if part.strip()]


class NutritionKG:
    """五个冻结 CSV 构成的知识图谱。"""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self.graph = nx.MultiDiGraph(name="NutriPlan-KG-v1")
        self._recipes_by_name: dict[str, str] = {}
        self._recipes_by_id: dict[str, str] = {}
        self._nutrition_by_id: dict[str, dict] = {}
        self._loaded = False

    # ------------------------------------------------------------------ 装载
    def load(self) -> "NutritionKG":
        self._read_csv()
        self._build()
        self._loaded = True
        return self

    def _read_csv(self) -> None:
        missing = [name for name in FILES if not (self.data_dir / name).exists()]
        if missing:
            raise FileNotFoundError(
                f"缺少数据文件（请确认 data/processed 已就位，可由 data/reference/build_dataset.py 重建）: "
                f"{missing}，目录: {self.data_dir}"
            )

        self.ingredients_df = pd.read_csv(self.data_dir / "ingredients_zh.csv", encoding="utf-8-sig")
        self.recipes_df = pd.read_csv(self.data_dir / "recipes.csv", encoding="utf-8-sig")
        self.items_df = pd.read_csv(self.data_dir / "recipe_items.csv", encoding="utf-8-sig")
        self.nutrition_df = pd.read_csv(self.data_dir / "recipe_nutrition.csv", encoding="utf-8-sig")
        self.dri_df = pd.read_csv(self.data_dir / "dri_targets.csv", encoding="utf-8-sig")

        for frame in (self.ingredients_df, self.nutrition_df):
            for field in NUTRIENTS:
                if field in frame.columns:
                    frame[field] = pd.to_numeric(frame[field], errors="coerce")
        for field in NUTRIENTS:
            cover = f"cover_{field}"
            if cover in self.nutrition_df.columns:
                self.nutrition_df[cover] = pd.to_numeric(self.nutrition_df[cover], errors="coerce")
        for column in ("每份kcal", "每份蛋白_g", "每份钠_mg", "脂肪供能比_%", "成本_元", "总重_g"):
            if column in self.nutrition_df.columns:
                self.nutrition_df[column] = pd.to_numeric(self.nutrition_df[column], errors="coerce")

        self.ingredients_df["ingredient_id"] = self.ingredients_df["ingredient_id"].astype(str).str.strip()
        self.recipes_df["recipe_id"] = self.recipes_df["recipe_id"].astype(str).str.strip()
        self.items_df["recipe_id"] = self.items_df["recipe_id"].astype(str).str.strip()
        self.items_df["ingredient_id"] = self.items_df["ingredient_id"].astype(str).str.strip()

    def _build(self) -> None:
        self._add_nutrient_nodes()
        self._add_ingredient_nodes()
        self._add_recipe_nodes()
        self._add_cooking_methods()
        self._add_dri_targets()
        self._add_uses_edges()
        self._add_recipe_nutrient_edges()
        self._add_populations_and_suitability()

    def _add_nutrient_nodes(self) -> None:
        for field, (name, unit) in NUTRIENTS.items():
            self.graph.add_node(
                nutrient_id(field), type="Nutrient", name_zh=name, unit=unit, field=field
            )

    def _add_ingredient_nodes(self) -> None:
        for row in self.ingredients_df.to_dict("records"):
            node = str(row["ingredient_id"])
            nutrients = {f: float(row[f]) for f in NUTRIENTS if pd.notna(row.get(f))}
            self.graph.add_node(
                node,
                type="Ingredient",
                name_zh=row["中文名"],
                aliases=_split_list(row.get("别名")),
                category=row.get("类别"),
                fdc_id=row.get("fdc_id"),
                name_en=row.get("英文名"),
                match_level=row.get("匹配等级"),
                is_proxy=bool(int(row.get("is_proxy") or 0)),
                price_per_100g=row.get("价格_元每100g"),
                missing_fields=_split_list(row.get("缺失字段")),
                nutrients=nutrients,
            )
            for field, amount in nutrients.items():
                self.graph.add_edge(
                    node,
                    nutrient_id(field),
                    key="CONTAINS",
                    relation="CONTAINS",
                    amount_per_100g=amount,
                    unit=NUTRIENTS[field][1],
                    per="100g",
                )

    def _add_recipe_nodes(self) -> None:
        nutrition_map = {
            str(row["recipe_id"]).strip(): row for row in self.nutrition_df.to_dict("records")
        }
        self._nutrition_by_id = nutrition_map
        for row in self.recipes_df.to_dict("records"):
            rid = str(row["recipe_id"])
            nrow = nutrition_map.get(rid, {})
            servings = float(row["份数"])
            per_serving = {
                "kcal": nrow.get("每份kcal"),
                "protein_g": nrow.get("每份蛋白_g"),
                "sodium_mg": nrow.get("每份钠_mg"),
                "fat_energy_ratio_pct": nrow.get("脂肪供能比_%"),
                "cost_yuan": nrow.get("成本_元"),
            }
            self.graph.add_node(
                rid,
                type="Recipe",
                name_zh=row["菜名"],
                category=row.get("类别"),
                servings=servings,
                taste=row.get("口味"),
                prep_minutes=row.get("准备时间_分钟"),
                ingredient_count=row.get("食材数"),
                note=row.get("备注"),
                total_weight_g=nrow.get("总重_g"),
                min_coverage_pct=nrow.get("最低覆盖率_%"),
                low_coverage_fields=_split_list(nrow.get("低覆盖字段")),
                per_serving=per_serving,
            )
            self._recipes_by_id[rid] = rid
            self._recipes_by_name[str(row["菜名"]).strip()] = rid

    def _add_cooking_methods(self) -> None:
        for method in self.recipes_df["烹饪方式"].dropna().unique():
            self.graph.add_node(
                f"COOK_{method}", type="CookingMethod", name_zh=method
            )
        for row in self.recipes_df.to_dict("records"):
            self.graph.add_edge(
                str(row["recipe_id"]),
                f"COOK_{row['烹饪方式']}",
                key="HAS_METHOD",
                relation="HAS_METHOD",
            )

    def _add_dri_targets(self) -> None:
        self.graph.add_node(
            POP_BASE_ID,
            type="Population",
            name_zh=POP_BASE_NAME,
            description="dri_targets.csv 提供的每日营养目标，按每人每日计",
            rule="每日下限/上限见 DRI_* 节点",
            threshold=None,
        )
        for row in self.dri_df.to_dict("records"):
            field = resolve_nutrient(str(row["营养素"]))
            node = f"DRI_{field}"
            lower = row.get("下限")
            upper = row.get("上限")
            self.graph.add_node(
                node,
                type="DietaryTarget",
                name_zh=row["营养素"],
                field=field,
                unit=row.get("单位"),
                lower=None if pd.isna(lower) else float(lower),
                upper=None if pd.isna(upper) else float(upper),
                constraint_type=row.get("约束类型"),
                basis=row.get("依据"),
            )
            self.graph.add_edge(
                node,
                nutrient_id(field),
                key="TARGETS",
                relation="TARGETS",
                lower=None if pd.isna(lower) else float(lower),
                upper=None if pd.isna(upper) else float(upper),
                constraint_type=row.get("约束类型"),
                basis=row.get("依据"),
            )
            self.graph.add_edge(
                node,
                POP_BASE_ID,
                key="FOR_POPULATION",
                relation="FOR_POPULATION",
                role="基准",
            )

    def _add_uses_edges(self) -> None:
        for row in self.items_df.to_dict("records"):
            rid, iid = str(row["recipe_id"]), str(row["ingredient_id"])
            if rid not in self.graph or iid not in self.graph:
                raise ValueError(f"菜谱/食材引用缺失: {rid} -> {iid}")
            self.graph.add_edge(
                rid,
                iid,
                key="USES",
                relation="USES",
                grams=float(row["克数"]),
                unit="g",
                per_recipe_servings=float(self.graph.nodes[rid]["servings"]),
            )

    def _add_recipe_nutrient_edges(self) -> None:
        for rid, node in self._recipes_by_id.items():
            row = self._nutrition_by_id[rid]
            servings = self.graph.nodes[node]["servings"]
            for field in NUTRIENTS:
                total = row.get(field)
                if pd.isna(total):
                    continue
                coverage = row.get(f"cover_{field}")
                self.graph.add_edge(
                    node,
                    nutrient_id(field),
                    key="CONTAINS",
                    relation="CONTAINS",
                    amount_total=float(total),
                    amount_per_serving=float(total) / servings,
                    unit=NUTRIENTS[field][1],
                    coverage_pct=None if pd.isna(coverage) else float(coverage),
                    per="serving",
                )

    def _add_populations_and_suitability(self) -> None:
        for pop_id, name, field, op, threshold, rule in POPULATION_RULES:
            self.graph.add_node(
                pop_id,
                type="Population",
                name_zh=name,
                description="由单份营养值派生的细分人群",
                rule=rule,
                threshold=threshold,
                field=field,
            )
        for rid, node in self._recipes_by_id.items():
            per_serving = self.graph.nodes[node]["per_serving"]
            for pop_id, _, field, op, threshold, _ in POPULATION_RULES:
                observed = per_serving.get(field)
                if observed is None or pd.isna(observed):
                    continue
                passed = float(observed) <= threshold if op == "<=" else float(observed) >= threshold
                if passed:
                    self.graph.add_edge(
                        node,
                        pop_id,
                        key="SUITABLE_FOR",
                        relation="SUITABLE_FOR",
                        observed=float(observed),
                        threshold=threshold,
                        field=field,
                    )

    # ------------------------------------------------------------------ 查询
    def _resolve_recipe(self, recipe: str) -> str:
        key = recipe.strip()
        if key in self._recipes_by_id:
            return key
        if key in self._recipes_by_name:
            return self._recipes_by_name[key]
        raise KeyError(f"未知菜品: {recipe!r}")

    def recipe_nutrient_sources(self, recipe_name: str, nutrient: str) -> dict:
        """把某道菜某营养素的贡献按食材分解。

        参数
        ----
        recipe_name : 菜名（如 ``"麻婆豆腐"``）或 ``recipe_id``（如 ``"R29"``）
        nutrient : CSV 列名 / 节点 ID / 中文名（``sodium_mg`` / ``NUT_sodium_mg`` / ``钠``）

        返回
        ----
        dict: ``rows`` 为按整道菜贡献降序的食材明细（同时给出每人份贡献与占比），
        另含整道菜总量、每人份值、覆盖克重与 CSV 对照值。
        """
        if not self._loaded:
            self.load()
        rid = self._resolve_recipe(recipe_name)
        field = resolve_nutrient(nutrient)
        recipe_node = self.graph.nodes[rid]
        servings = float(recipe_node["servings"])
        unit = NUTRIENTS[field][1]

        rows: list[dict] = []
        missing: list[str] = []
        total_grams = 0.0
        covered_grams = 0.0
        for _, ingredient, key, data in self.graph.out_edges(rid, keys=True, data=True):
            if key != "USES":
                continue
            ing = self.graph.nodes[ingredient]
            grams = float(data["grams"])
            total_grams += grams
            per_100g = ing["nutrients"].get(field)
            if per_100g is None:
                missing.append(ing["name_zh"])
                continue
            covered_grams += grams
            contribution_total = grams * per_100g / 100.0
            rows.append(
                {
                    "ingredient_id": ingredient,
                    "name_zh": ing["name_zh"],
                    "is_proxy": ing["is_proxy"],
                    "grams": grams,
                    "amount_per_100g": per_100g,
                    "contribution_total": contribution_total,
                    "contribution_per_serving": contribution_total / servings,
                }
            )

        rows.sort(key=lambda item: item["contribution_total"], reverse=True)
        total = sum(item["contribution_total"] for item in rows)
        for item in rows:
            item["share_pct"] = item["contribution_total"] / total * 100.0 if total else 0.0

        nutrition = self._nutrition_by_id.get(rid, {})
        per_serving_column = PER_SERVING_COLUMNS.get(field)
        csv_row = {
            "amount_total": nutrition.get(field),
            "amount_per_serving": None,
            "per_serving_column": per_serving_column,
            "per_serving_column_value": (
                nutrition.get(per_serving_column) if per_serving_column else None
            ),
            "coverage_pct": nutrition.get(f"cover_{field}"),
        }
        total_value = csv_row["amount_total"]
        if total_value is not None and pd.notna(total_value):
            csv_row["amount_per_serving"] = float(total_value) / servings

        return {
            "recipe": {
                "id": rid,
                "name_zh": recipe_node["name_zh"],
                "servings": servings,
                "total_weight_g": recipe_node["total_weight_g"],
            },
            "nutrient": {"field": field, "name_zh": NUTRIENTS[field][0], "unit": unit},
            "rows": rows,
            "total": total,
            "per_serving": total / servings,
            "covered_grams": covered_grams,
            "total_grams": total_grams,
            "missing_ingredients": missing,
            "csv": csv_row,
        }

    def verify_recipe_nutrient(self, recipe_name: str, nutrient: str) -> dict:
        """核对分解求和结果与 ``recipe_nutrition.csv`` 的总量 / 每份值。"""
        result = self.recipe_nutrient_sources(recipe_name, nutrient)
        csv_amount = result["csv"]["amount_total"]
        csv_per_serving = result["csv"]["amount_per_serving"]
        csv_column_value = result["csv"]["per_serving_column_value"]

        total_diff = None if csv_amount is None else abs(result["total"] - float(csv_amount))
        per_serving_diff = (
            None if csv_per_serving is None else abs(result["per_serving"] - float(csv_per_serving))
        )
        column_diff = (
            None
            if csv_column_value is None or pd.isna(csv_column_value)
            else abs(result["per_serving"] - float(csv_column_value))
        )
        passed = (
            (total_diff is not None and total_diff <= 0.011)
            and (per_serving_diff is not None and per_serving_diff <= 0.011)
            and (column_diff is None or column_diff <= 0.5)
        )
        return {
            "result": result,
            "total_diff": total_diff,
            "per_serving_diff": per_serving_diff,
            "rounded_column_diff": column_diff,
            "passed": passed,
        }

    # ------------------------------------------------------------------ 统计
    def summary(self) -> dict:
        counts: dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            counts[data.get("type", "Unknown")] = counts.get(data.get("type", "Unknown"), 0) + 1
        return {"nodes": self.graph.number_of_nodes(), "edges": self.graph.number_of_edges(), "by_type": counts}


@lru_cache(maxsize=1)
def load_kg() -> NutritionKG:
    """加载默认数据目录的图谱（进程内缓存）。"""
    return NutritionKG().load()


def recipe_nutrient_sources(recipe_name: str, nutrient: str) -> dict:
    """模块级便捷入口，等价于 ``load_kg().recipe_nutrient_sources(...)``。"""
    return load_kg().recipe_nutrient_sources(recipe_name, nutrient)


def main() -> int:
    kg = load_kg()
    stats = kg.summary()
    by_type = stats["by_type"]
    print("=== NutriPlan 营养知识图谱 v1 ===")
    print(f"数据目录: {kg.data_dir}")
    print(
        f"节点 {stats['nodes']} 个（"
        f"食材 {by_type.get('Ingredient', 0)}、菜品 {by_type.get('Recipe', 0)}、"
        f"营养素 {by_type.get('Nutrient', 0)}、膳食目标 {by_type.get('DietaryTarget', 0)}、"
        f"人群 {by_type.get('Population', 0)}、烹饪方式 {by_type.get('CookingMethod', 0)}），"
        f"边 {stats['edges']} 条"
    )

    check = kg.verify_recipe_nutrient("麻婆豆腐", "钠")
    result = check["result"]
    recipe = result["recipe"]
    nutrient = result["nutrient"]
    print()
    print(
        f"查询：{recipe['name_zh']} 的 {nutrient['name_zh']}"
        f"（{nutrient['field']}，{nutrient['unit']}）"
    )
    print(
        f"整道菜 {recipe['servings']:.0f} 人份，总重 {recipe['total_weight_g']:.1f} g，"
        f"有营养数据的克重 {result['covered_grams']:.1f} g"
    )
    header = f"{'排名':<4}{'食材ID':<8}{'食材':<10}{'用量g':>8}{'每100g':>10}{'整道贡献':>12}{'每份贡献':>12}{'占比':>9}"
    print(header)
    for rank, item in enumerate(result["rows"], start=1):
        name = item["name_zh"] + ("*" if item["is_proxy"] else "")
        print(
            f"{rank:<6}{item['ingredient_id']:<10}{name:<12}"
            f"{item['grams']:>9.1f}{item['amount_per_100g']:>12.1f}"
            f"{item['contribution_total']:>13.2f}{item['contribution_per_serving']:>13.2f}"
            f"{item['share_pct']:>9.1f}%"
        )
    print(f"{'合计':<16}{result['total_grams']:>9.1f}{'':>12}{result['total']:>13.2f}{result['per_serving']:>13.2f}")
    if result["missing_ingredients"]:
        print("无数据食材（不计入）:", "、".join(result["missing_ingredients"]))
    print("注：* 表示 is_proxy 替代食材（FDC 无对应中式条目）")

    csv_info = result["csv"]
    column_value = csv_info["per_serving_column_value"]
    print()
    print("与 recipe_nutrition.csv 对照：")
    print(
        f"  总量      计算 {result['total']:.2f} / CSV {float(csv_info['amount_total']):.2f} "
        f"（差 {check['total_diff']:.4f}）"
    )
    print(
        f"  每人份    计算 {result['per_serving']:.3f} / CSV {csv_info['amount_per_serving']:.3f} "
        f"（差 {check['per_serving_diff']:.4f}）"
    )
    if column_value is not None and pd.notna(column_value):
        print(
            f"  每份展示列 {csv_info['per_serving_column']} = {float(column_value):.0f}，"
            f"与计算值差 {check['rounded_column_diff']:.2f}（舍入容差 0.5）"
        )
    print("结论：", "通过（口径一致）" if check["passed"] else "不通过（请检查单位换算）")
    return 0 if check["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
