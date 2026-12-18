"""约束评估器：每人份口径的硬/软约束判定，外加五张表之间的算术自洽检查。

口径（换算规则见 ``docs/schema.md`` §4）：

1. 缺失值一律为空，**不按 0 参与计算**；
2. ``(菜, 营养素)`` 覆盖率 ``cover_<字段> < 95%`` 视为不可信：求值时跳过该单元格，
   单独报告可评估菜数，既不按 0 计入，也不把"覆盖不足"伪装成达标或违规；
3. 所有营养与成本先换算到**每人份**（整道菜 2 人份总量 ÷ ``份数``）再与 DRI 比较；
4. **硬约束**（能量 1800±10%、蛋白 ≥55 g、钠 ≤2000 mg、钙 ≥800 mg、铁 ≥20 mg）
   报告违反项；**软约束**（膳食纤维 ≥25 g）只报告缺口；两者不合并成"违规总数"。

运行（仓库根目录或任意目录均可）::

    python src/constraints/evaluator.py            # 打印历史对照菜单的每日评估表
    python src/constraints/evaluator.py --check    # 五张表的算术自洽检查（不依赖任何外部脚本）

``--check`` 用 ``recipe_items.csv`` 的克数乘 ``ingredients_zh.csv`` 的每 100 g 系数重算每道菜的
24 项营养素与覆盖率，再与 ``recipe_nutrition.csv`` 逐单元格比对；营养表按 2 位小数存储，
故容差取 0.01（实测最大偏差 0.005，见 ``docs/schema.md`` §1.1）。
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass, field as dc_field
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kg.loader import NUTRIENTS  # noqa: E402  与图谱共用同一份营养列定义

REPO_ROOT = SRC_DIR.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed"

FIELDS = list(NUTRIENTS)  # 24 项营养列
HARD_NUTRIENTS = ("能量", "蛋白质", "钠", "钙", "铁")
SOFT_NUTRIENTS = ("膳食纤维",)
MIN_COVERAGE = 95.0  # cover_<字段> 低于该百分比即判为不可信
ENERGY_TOLERANCE = 0.10  # 能量按目标值 ±10% 取区间
SELF_CHECK_TOLERANCE = 0.01  # 逐项重算与营养表的允许偏差（营养表保留 2 位小数）
COVER_CHECK_TOLERANCE = 0.1  # cover_<字段> 保留 1 位小数

# 数据校验阶段排出的 7 天菜单，D1–D7 逐日抄录，作为长期可对照的固定样例
MENU_7D = (
    ("鸡蛋饼", "电饭煲香菇鸡肉焖饭", "芝麻南瓜子糊", "燕麦香蕉奶昔", "木耳牛肉片", "五香煮黄豆", "木耳豆腐汤"),
    ("葱油饼", "番茄鸡蛋面", "黑豆芝麻糊", "燕麦香蕉奶昔", "木耳牛肉片", "麻酱拌豆腐", "玉米胡萝卜排骨汤"),
    ("牛奶燕麦蓝莓杯", "番茄鸡蛋面", "芝麻南瓜子糊", "自制豆浆", "回锅肉", "菠菜拌南瓜子", "木耳豆腐汤"),
    ("鸡蛋饼", "电饭煲香菇鸡肉焖饭", "芝麻核桃糊", "鲜榨橙汁", "豆腐烧牛肉", "五香煮黄豆", "冬瓜排骨汤"),
    ("葱油饼", "芝麻酱拌面", "芝麻南瓜子糊", "鲜榨橙汁", "红烧排骨", "菠菜拌南瓜子", "木耳豆腐汤"),
    ("葱油饼", "芝麻酱拌面", "芝麻核桃糊", "燕麦香蕉奶昔", "木耳牛肉片", "麻酱拌豆腐", "玉米胡萝卜排骨汤"),
    ("红薯配牛奶", "电饭煲香菇鸡肉焖饭", "芝麻核桃糊", "鲜榨橙汁", "麻婆豆腐", "菠菜拌南瓜子", "玉米胡萝卜排骨汤"),
)

PROFILE = {"population": "轻体力活动成年女性（DRI 基准）", "energy_kcal": 1800.0, "allergies": "无"}


@dataclass
class NutrientCheck:
    """单项营养素在某一菜单上的判定结果。"""

    field: str
    name_zh: str
    unit: str
    kind: str  # "hard" / "soft"
    value: float | None  # 每人份实际合计（仅累加可信单元格；全不可信时为 None）
    lower: float | None
    upper: float | None
    target: str  # 目标的可读描述
    status: str  # 达标 / 未达标 / 覆盖不足
    passed: bool | None  # None 表示覆盖不足、不作判定
    gap: float | None  # 未达标方向的差额：不足为正、超标为正，达标为 0
    direction: str | None  # 不足 / 超标 / None
    evaluable_dishes: int
    total_dishes: int
    skipped_dishes: list[str] = dc_field(default_factory=list)


class MenuEvaluator:
    """按每人份口径评估一天（或一周）的菜单。"""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self._load()

    # ------------------------------------------------------------------ 装载
    def _load(self) -> None:
        for name in ("recipes.csv", "recipe_nutrition.csv", "dri_targets.csv"):
            if not (self.data_dir / name).exists():
                raise FileNotFoundError(f"缺少数据文件: {self.data_dir / name}")

        nutrition = pd.read_csv(self.data_dir / "recipe_nutrition.csv", encoding="utf-8-sig")
        recipes = pd.read_csv(self.data_dir / "recipes.csv", encoding="utf-8-sig")
        dri = pd.read_csv(self.data_dir / "dri_targets.csv", encoding="utf-8-sig")

        for field in FIELDS:
            nutrition[field] = pd.to_numeric(nutrition[field], errors="coerce")
            nutrition[f"cover_{field}"] = pd.to_numeric(
                nutrition[f"cover_{field}"], errors="coerce"
            )
        nutrition["份数"] = pd.to_numeric(nutrition["份数"], errors="coerce")
        nutrition["成本_元"] = pd.to_numeric(nutrition["成本_元"], errors="coerce")

        self._names: list[str] = nutrition["菜名"].astype(str).str.strip().tolist()
        self._categories = nutrition["类别"].astype(str).tolist()
        self._index = {name: i for i, name in enumerate(self._names)}
        if len(self._index) != len(self._names):
            raise ValueError("recipe_nutrition.csv 中存在重名菜品，无法按菜名定位")

        servings = nutrition["份数"].astype(float)
        self._per_serving = {f: nutrition[f].astype(float) / servings for f in FIELDS}
        self._trust = {
            f: nutrition[f"cover_{f}"].fillna(0.0) >= MIN_COVERAGE for f in FIELDS
        }
        self._cost_per_serving = nutrition["成本_元"].astype(float) / servings
        self._servings = servings

        dri_indexed = dri.set_index("营养素")
        self._energies: dict[str, tuple[float | None, float | None, str]] = {}
        for name in HARD_NUTRIENTS + SOFT_NUTRIENTS:
            self._energies[name] = self._bounds(dri_indexed, name)

        self.recipe_count = len(recipes)
        self.category_count = recipes["类别"].value_counts().to_dict()

    @staticmethod
    def _bounds(dri: pd.DataFrame, name_zh: str) -> tuple[float | None, float | None, str]:
        """把 dri_targets 的一行翻译成 (下限, 上限, 可读目标)；无界的方向为 None。"""
        lower = float(dri.loc[name_zh, "下限"])
        upper = float(dri.loc[name_zh, "上限"])
        kind = str(dri.loc[name_zh, "约束类型"]).strip()
        if name_zh == "能量":  # DRI 给的是目标值 1800，按 ±10% 取区间
            return lower * (1 - ENERGY_TOLERANCE), lower * (1 + ENERGY_TOLERANCE), f"{lower:g} ±10%"
        if kind == "区间":
            return lower, upper, f"[{lower:g}, {upper:g}]"
        if kind == "≥":
            return lower, None, f"≥ {lower:g}"
        if kind == "≤":
            return None, upper, f"≤ {upper:g}"
        return lower, upper, kind

    # ------------------------------------------------------------------ 求值
    def targets(self) -> dict[str, dict]:
        """硬/软约束的目标区间，供搜索/优化器复用同一份评估口径。"""
        return {
            name: {
                "field": _field_of(name),
                "lower": lower,
                "upper": upper,
                "target": target,
                "kind": "hard" if name in HARD_NUTRIENTS else "soft",
            }
            for name, (lower, upper, target) in self._energies.items()
        }

    def _resolve(self, dishes: list[str]) -> list[int]:
        unknown = [name for name in dishes if name.strip() not in self._index]
        if unknown:
            raise KeyError(f"菜品不在 recipe_nutrition.csv 中: {unknown}")
        return [self._index[name.strip()] for name in dishes]

    def _check(
        self,
        name_zh: str,
        kind: str,
        idx: list[int],
        names: list[str],
        value: float | None,
        evaluable: int,
    ) -> NutrientCheck:
        field = {v: k for k, (v, _) in NUTRIENTS.items()}[name_zh]
        unit = NUTRIENTS[field][1]
        lower, upper, target = self._energies[name_zh]
        skipped = [n for n, i in zip(names, idx) if not bool(self._trust[field].iloc[i])]

        if evaluable < len(idx):
            status, passed, direction, gap = "覆盖不足", None, None, None
        elif lower is not None and value < lower:
            status, passed, direction, gap = "未达标", False, "不足", lower - value
        elif upper is not None and value > upper:
            status, passed, direction, gap = "未达标", False, "超标", value - upper
        else:
            status, passed, direction, gap = "达标", True, None, 0.0

        return NutrientCheck(
            field=field,
            name_zh=name_zh,
            unit=unit,
            kind=kind,
            value=value,
            lower=lower,
            upper=upper,
            target=target,
            status=status,
            passed=passed,
            gap=gap,
            direction=direction,
            evaluable_dishes=evaluable,
            total_dishes=len(idx),
            skipped_dishes=skipped,
        )

    def evaluate(self, dishes: list[str]) -> dict:
        """评估一天菜单，返回结构化结果（硬/软约束分开）。"""
        if not dishes:
            raise ValueError("菜单为空")
        idx = self._resolve(dishes)
        names = [self._names[i] for i in idx]

        per_serving: dict[str, float | None] = {}
        evaluable: dict[str, int] = {}
        skipped: dict[str, list[str]] = {}
        for field in FIELDS:
            cells = self._per_serving[field].iloc[idx].where(self._trust[field].iloc[idx])
            per_serving[field] = float(cells.sum()) if cells.notna().any() else None
            evaluable[field] = int(self._trust[field].iloc[idx].sum())
            if evaluable[field] < len(idx):
                skipped[field] = [
                    n for n, i in zip(names, idx) if not bool(self._trust[field].iloc[i])
                ]

        checks = {
            "hard": [
                self._check(n, "hard", idx, names, per_serving[_field_of(n)], evaluable[_field_of(n)])
                for n in HARD_NUTRIENTS
            ],
            "soft": [
                self._check(n, "soft", idx, names, per_serving[_field_of(n)], evaluable[_field_of(n)])
                for n in SOFT_NUTRIENTS
            ],
        }
        hard = checks["hard"]
        soft = checks["soft"]
        cost = float(self._cost_per_serving.iloc[idx].sum())

        return {
            "dishes": names,
            "categories": [self._categories[i] for i in idx],
            "servings": {n: float(self._servings.iloc[i]) for n, i in zip(names, idx)},
            "per_serving": per_serving,
            "evaluable_dishes": evaluable,
            "checks": {
                "hard": [asdict(c) for c in hard],
                "soft": [asdict(c) for c in soft],
            },
            "hard_violations": [
                {
                    "field": c.field,
                    "value": c.value,
                    "target": c.target,
                    "gap": c.gap,
                    "direction": c.direction,
                }
                for c in hard
                if c.status == "未达标"
            ],
            "hard_unknown": [c.field for c in hard if c.status == "覆盖不足"],
            "hard_passed": all(c.passed is True for c in hard) and not any(
                c.status == "覆盖不足" for c in hard
            ),
            "soft_gap": next((c.gap for c in soft), None),
            "soft_passed": next((c.passed for c in soft), None),
            "cost_yuan": cost,
            "skipped": {f: v for f, v in skipped.items() if v},
        }

    def evaluate_week(self, days: list[list[str]]) -> dict:
        """评估一周（每天一份菜单），返回逐日结果与会均值/计数汇总。"""
        rows = [self.evaluate(day) for day in days]
        mean_fields = ["kcal", "protein_g", "sodium_mg", "calcium_mg", "iron_mg", "fiber_g"]
        means = {
            f: (sum(r["per_serving"][f] for r in rows if r["per_serving"][f] is not None)
                / max(1, sum(1 for r in rows if r["per_serving"][f] is not None)))
            for f in mean_fields
        }
        usage: dict[str, int] = {}
        for row in rows:
            for name in row["dishes"]:
                usage[name] = usage.get(name, 0) + 1
        return {
            "days": rows,
            "summary": {
                "n_days": len(rows),
                "means": means,
                "cost_total": sum(r["cost_yuan"] for r in rows),
                "cost_mean": sum(r["cost_yuan"] for r in rows) / len(rows),
                "hard_passed_days": sum(1 for r in rows if r["hard_passed"]),
                "hard_violation_total": sum(len(r["hard_violations"]) for r in rows),
                "hard_unknown_days": sum(1 for r in rows if r["hard_unknown"]),
                "fiber_ok_days": sum(1 for r in rows if r["soft_passed"] is True),
                "fiber_gap_total": sum(r["soft_gap"] for r in rows if r["soft_gap"] is not None),
                "max_dish_uses": max(usage.values()) if usage else 0,
                "dish_usage": dict(sorted(usage.items(), key=lambda kv: (-kv[1], kv[0]))),
            },
        }


def _field_of(name_zh: str) -> str:
    for field, (name, _unit) in NUTRIENTS.items():
        if name == name_zh:
            return field
    raise KeyError(name_zh)


# ---------------------------------------------------------------------- 打印
def _fmt(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def print_day_block(day_no: int, result: dict) -> None:
    print(f"D{day_no}  " + " / ".join(result["dishes"]))
    for item in result["checks"]["hard"] + result["checks"]["soft"]:
        value = _fmt(item["value"])
        if item["status"] == "覆盖不足":
            mark = f"覆盖不足（可评估 {item['evaluable_dishes']}/{item['total_dishes']} 道菜）"
        elif item["status"] == "达标":
            mark = "达标"
        else:
            mark = f"未达标（{item['direction']} {item['gap']:.1f} {item['unit']}）"
        label = "硬约束" if item["kind"] == "hard" else "软约束"
        print(f"    {item['field']:<12}{value:>9}  {label} {item['target']:<12}{mark}")
    gap = result["soft_gap"]
    gap_text = "覆盖不足，未判定" if gap is None else f"{gap:.1f} g"
    print(
        f"    每人份成本 {result['cost_yuan']:.2f} 元｜硬约束违反 {len(result['hard_violations'])} 项"
        f"｜纤维缺口 {gap_text}"
    )
    if result["skipped"]:
        detail = "；".join(f"{f}: {'、'.join(names)}" for f, names in result["skipped"].items())
        print(f"    跳过不可信单元格（覆盖率 <{MIN_COVERAGE:g}%）: {detail}")
    print()


def print_week_table(week: dict) -> None:
    print(f"{'天':<4}{'kcal':>7}{'蛋白g':>7}{'钠mg':>7}{'钙mg':>7}{'铁mg':>7}{'纤维g':>7}{'成本元':>7}  硬约束  菜单")
    for no, row in enumerate(week["days"], start=1):
        p = row["per_serving"]
        hard = "达标" if row["hard_passed"] else (
            f"违反{len(row['hard_violations'])}项" if row["hard_violations"] else "覆盖不足"
        )
        print(
            f"D{no:<3}{_fmt(p['kcal'], 0):>7}{_fmt(p['protein_g']):>7}{_fmt(p['sodium_mg'], 0):>7}"
            f"{_fmt(p['calcium_mg'], 0):>7}{_fmt(p['iron_mg']):>7}{_fmt(p['fiber_g']):>7}"
            f"{row['cost_yuan']:>7.2f}  {hard:<6}  " + " / ".join(row["dishes"])
        )


def print_summary(week: dict) -> None:
    s = week["summary"]
    m = s["means"]
    print()
    print("—— 一周汇总（每人份/天）——")
    print(
        f"  均值: kcal {m['kcal']:.0f}、蛋白 {m['protein_g']:.1f} g、钠 {m['sodium_mg']:.0f} mg、"
        f"钙 {m['calcium_mg']:.0f} mg、铁 {m['iron_mg']:.1f} mg、纤维 {m['fiber_g']:.1f} g、"
        f"成本 {s['cost_mean']:.2f} 元/天（￥{s['cost_total']:.2f}/周/人）"
    )
    print(f"  硬约束: {s['hard_passed_days']}/{s['n_days']} 天全部达标，累计违反 {s['hard_violation_total']} 项")
    print(
        f"  软约束: 纤维达标 {s['fiber_ok_days']}/{s['n_days']} 天，缺口合计 {s['fiber_gap_total']:.1f} g"
        f"（日均 {s['fiber_gap_total'] / s['n_days']:.1f} g），不计入硬约束违反"
    )
    print(f"  排期: 单菜最多出现 {s['max_dish_uses']} 次")


def print_header(evaluator: MenuEvaluator) -> None:
    print("=== NutriPlan 约束评估 · 历史对照的 7 天菜单（每人份/天）===")
    print(f"人员画像: {PROFILE['population']}，能量目标 {PROFILE['energy_kcal']:.0f} kcal，过敏: {PROFILE['allergies']}")
    print(f"数据: {evaluator.data_dir}（{evaluator.recipe_count} 道菜，整道菜 2 人份，求值前 ÷ 份数）")
    print("硬约束: 能量 1800 ±10%｜蛋白 ≥55 g｜钠 ≤2000 mg｜钙 ≥800 mg｜铁 ≥20 mg")
    print("软约束: 膳食纤维 ≥25 g（只报缺口，不计入硬约束违反）")
    print(f"覆盖率 <{MIN_COVERAGE:g}% 的单元格跳过，不按 0 计入、不判达标/违规")
    print()


# ---------------------------------------------------------------- 自洽检查
def recompute_nutrition(data_dir: Path) -> dict[str, dict]:
    """用「明细克数 × 食材每 100 g 系数」重算每道菜的 24 项营养与覆盖率。

    口径与营养表一致：缺失系数留空（不按 0 计），覆盖率 = 有数据克重 / 整道菜总重。
    """
    ingredients = pd.read_csv(data_dir / "ingredients_zh.csv", encoding="utf-8-sig")
    items = pd.read_csv(data_dir / "recipe_items.csv", encoding="utf-8-sig")
    for field in FIELDS:
        ingredients[field] = pd.to_numeric(ingredients[field], errors="coerce")
    ingredients = ingredients.set_index(ingredients["中文名"].astype(str).str.strip())
    items["克数"] = pd.to_numeric(items["克数"], errors="coerce")

    recomputed: dict[str, dict] = {}
    for _, group in items.groupby("recipe_id", sort=False):
        name = str(group["菜名"].iloc[0]).strip()
        total = float(group["克数"].sum())
        values: dict[str, float | None] = {}
        coverage: dict[str, float] = {}
        for field in FIELDS:
            acc = covered = 0.0
            for row in group.to_dict("records"):
                coefficient = ingredients.at[str(row["中文名"]).strip(), field]
                grams = float(row["克数"])
                if pd.notna(coefficient):
                    acc += float(coefficient) * grams / 100.0
                    covered += grams
            values[field] = acc if covered > 0 else None
            coverage[field] = round(covered / total * 100, 1) if total else 0.0
        recomputed[name] = {"values": values, "coverage": coverage, "total_g": total}
    return recomputed


def run_self_check(evaluator: MenuEvaluator) -> int:
    """五张表的算术自洽检查：明细 × 食材系数 → 逐菜营养/覆盖率，与营养表逐单元格比对。"""
    data_dir = evaluator.data_dir
    items = pd.read_csv(data_dir / "recipe_items.csv", encoding="utf-8-sig")
    nutrition = pd.read_csv(data_dir / "recipe_nutrition.csv", encoding="utf-8-sig")
    ingredients = pd.read_csv(data_dir / "ingredients_zh.csv", encoding="utf-8-sig")
    print("=== 自洽性检查：recipe_items × ingredients_zh → recipe_nutrition ===")
    print(f"数据: {data_dir}（{len(nutrition)} 道菜，{len(items)} 条明细，{len(ingredients)} 种食材）")
    print(f"容差: 营养 {SELF_CHECK_TOLERANCE:g}（表内 2 位小数）｜覆盖率 {COVER_CHECK_TOLERANCE:g}（1 位小数）")
    print()

    failures = 0
    # ① 结构完整性：明细食材必须在食材表中，每道菜都要有明细，克数为正
    known = set(ingredients["中文名"].astype(str).str.strip())
    unknown = sorted({str(n).strip() for n in items["中文名"]} - known)
    nutrition_names = set(nutrition["菜名"].astype(str).str.strip())
    detail_names = set(items["菜名"].astype(str).str.strip())
    missing_detail = sorted(nutrition_names - detail_names)
    positive = bool((items["克数"] > 0).all())
    print("结构检查:")
    print(f"  明细食材全部在 ingredients_zh 中: {'是' if not unknown else '否 → ' + '、'.join(unknown)}")
    print(f"  每道菜都有食材明细: {'是' if not missing_detail else '否 → ' + '、'.join(missing_detail)}")
    print(f"  克数均为正: {'是' if positive else '否'}")
    failures += len(unknown) + len(missing_detail) + (0 if positive else 1)

    # ② 逐项重算并与营养表比对
    recomputed = recompute_nutrition(data_dir)
    stats = {field: {"n": 0, "max": 0.0, "where": "", "bad": 0} for field in FIELDS}
    cover = {"max": 0.0, "where": "", "bad": 0}
    skipped = 0
    for row in nutrition.to_dict("records"):
        name = str(row["菜名"]).strip()
        mine = recomputed.get(name)
        if mine is None:
            skipped += 1
            continue
        for field in FIELDS:
            value = mine["values"][field]
            table = row.get(field)
            if value is None or pd.isna(table):
                continue
            diff = abs(float(value) - float(table))
            item = stats[field]
            item["n"] += 1
            if diff > item["max"]:
                item["max"], item["where"] = diff, name
            item["bad"] += int(diff > SELF_CHECK_TOLERANCE + 1e-9)

            table_cover = row.get("cover_" + field)
            if pd.notna(table_cover):
                cdiff = abs(mine["coverage"][field] - float(table_cover))
                if cdiff > cover["max"]:
                    cover["max"], cover["where"] = cdiff, f"{name}/{field}"
                cover["bad"] += int(cdiff > COVER_CHECK_TOLERANCE + 1e-9)

    print()
    print(f"逐项重算（每道菜 {len(FIELDS)} 项，共比对 {sum(s['n'] for s in stats.values())} 个单元格）:")
    print(f"  {'字段':<14}{'比对数':>7}{'最大偏差':>10}{'超容差':>7}  最大偏差位置")
    for field in FIELDS:
        item = stats[field]
        print(f"  {field:<14}{item['n']:>7}{item['max']:>10.4f}{item['bad']:>7}  {item['where']}")
        failures += item["bad"]
    cover_where = cover["where"] or "全部一致"
    print(f"  覆盖率 cover_*: 最大偏差 {cover['max']:.1f} 个百分点（{cover_where}），超容差 {cover['bad']} 处")
    failures += cover["bad"]
    if skipped:
        print(f"  未比对菜品: {skipped} 道（营养表里有、明细里没有）")

    print()
    print("说明: 表内为「明细×系数重算值 − recipe_nutrition.csv」，偏差只应来自表内四舍五入（2 位小数）。")
    print("结论:", "一致" if failures == 0 else f"存在 {failures} 处不一致")
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NutriPlan 约束评估器（每人份口径 · 硬/软约束分离）")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="data/processed 目录")
    parser.add_argument("--check", action="store_true",
                        help="五张表算术自洽检查（明细×食材系数 → 逐菜营养，不依赖外部脚本）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    evaluator = MenuEvaluator(args.data_dir)

    if args.check:
        return run_self_check(evaluator)

    print_header(evaluator)
    week = evaluator.evaluate_week([list(day) for day in MENU_7D])
    print_week_table(week)
    print()
    print("—— 每日明细 ——")
    print()
    for no, row in enumerate(week["days"], start=1):
        print_day_block(no, row)
    print_summary(week)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
