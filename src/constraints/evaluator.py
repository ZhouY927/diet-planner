"""约束评估器：把数据侧 ``data/reference/validate_dataset.py`` 的判定逻辑迁入项目。

口径（与数据侧脚本一致，换算规则见 ``docs/schema.md`` §4）：

1. 缺失值一律为空，**不按 0 参与计算**；
2. ``(菜, 营养素)`` 覆盖率 ``cover_<字段> < 95%`` 视为不可信：求值时跳过该单元格，
   单独报告可评估菜数，既不按 0 计入，也不把"覆盖不足"伪装成达标或违规；
3. 所有营养与成本先换算到**每人份**（整道菜 2 人份总量 ÷ ``份数``）再与 DRI 比较；
4. **硬约束**（能量 1800±10%、蛋白 ≥55 g、钠 ≤2000 mg、钙 ≥800 mg、铁 ≥20 mg）
   报告违反项；**软约束**（膳食纤维 ≥25 g）只报告缺口；两者不合并成"违规总数"。

运行（仓库根目录或任意目录均可）::

    python src/constraints/evaluator.py            # 打印数据侧报告里那份 7 天菜单的每日评估表
    python src/constraints/evaluator.py --check    # 与 data/reference/validate_dataset.py 做数值对照检查

数据侧脚本只读；``--check`` 会现场运行仓库内这份副本（同一随机种子、结果确定性，输出报告内容不变）。
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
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
DEFAULT_DATA_SIDE_SCRIPT = REPO_ROOT / "data" / "reference" / "validate_dataset.py"

FIELDS = list(NUTRIENTS)  # 24 项营养列，顺序与数据侧 FIELDS 一致
HARD_NUTRIENTS = ("能量", "蛋白质", "钠", "钙", "铁")
SOFT_NUTRIENTS = ("膳食纤维",)
MIN_COVERAGE = 95.0  # cover_<字段> 低于该百分比即判为不可信
ENERGY_TOLERANCE = 0.10  # 能量按目标值 ±10% 取区间

# 数据侧报告（validation_report.txt）里那份 7 天菜单，D1–D7 逐日抄录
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


def _fmt_diff(diff: float | None) -> str:
    return f"{'—' if diff is None else format(diff, '+.3f'):>12}"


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
    print("=== NutriPlan 约束评估 · 数据侧报告中的 7 天菜单（每人份/天）===")
    print(f"人员画像: {PROFILE['population']}，能量目标 {PROFILE['energy_kcal']:.0f} kcal，过敏: {PROFILE['allergies']}")
    print(f"数据: {evaluator.data_dir}（{evaluator.recipe_count} 道菜，整道菜 2 人份，求值前 ÷ 份数）")
    print("硬约束: 能量 1800 ±10%｜蛋白 ≥55 g｜钠 ≤2000 mg｜钙 ≥800 mg｜铁 ≥20 mg")
    print("软约束: 膳食纤维 ≥25 g（只报缺口，不计入硬约束违反）")
    print(f"覆盖率 <{MIN_COVERAGE:g}% 的单元格跳过，不按 0 计入、不判达标/违规")
    print()


# ---------------------------------------------------------------- 对照检查
_VALUE_RE = {
    "kcal": r"(\d+)",
    "protein_g": r"([\d.]+)",
    "sodium_mg": r"(\d+)",
    "calcium_mg": r"(\d+)",
    "iron_mg": r"([\d.]+)",
    "fiber_g": r"([\d.]+)",
}
# 数据侧报告各列的打印精度，决定可接受差异（差异只可能来自四舍五入）
TOLERANCE = {
    "kcal": 0.5,
    "protein_g": 0.05,
    "sodium_mg": 0.5,
    "calcium_mg": 0.5,
    "iron_mg": 0.05,
    "fiber_g": 0.05,
    "cost_yuan": 0.005,
}
WEEK_ROW_RE = re.compile(
    r"^\s*D(\d+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(.+?)\s*$"
)
DAY_VALUE_RE = re.compile(r"^\s{4}(kcal|protein_g|sodium_mg|calcium_mg|iron_mg|fiber_g)\s+(-?[\d.]+)\s")
COST_RE = re.compile(r"每人份成本\s+([\d.]+)\s*元")


def parse_data_side_report(text: str) -> dict:
    """从数据侧校验报告文本中解析出「试算单日菜单」与「7 天菜单」这两批菜单及其数值。"""
    lines = text.splitlines()
    single = None
    week: list[dict] = []
    in_single = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if "—— 试算菜单" in line:
            in_single = True
            i += 1
            continue
        if "—— 7 天方案口径" in line:
            in_single = False
        match = WEEK_ROW_RE.match(line)
        if match and not in_single:
            week.append(
                {
                    "day": int(match.group(1)),
                    "dishes": [d.strip() for d in match.group(10).split(" / ") if d.strip()],
                    "values": dict(zip(
                        ["kcal", "protein_g", "sodium_mg", "calcium_mg", "iron_mg", "fiber_g", "cost_yuan"],
                        [float(match.group(2)), float(match.group(3)), float(match.group(4)),
                         float(match.group(5)), float(match.group(6)), float(match.group(7)),
                         float(match.group(8))],
                    )),
                }
            )
        elif in_single and single is None and ":" in line and "目标" not in line and i > 0:
            label, _, menu = line.partition(":")
            single = {"label": label.strip(), "dishes": [d.strip() for d in menu.split(" / ") if d.strip()], "values": {}}
        elif in_single and single is not None:
            match = DAY_VALUE_RE.match(line)
            if match:
                single["values"][match.group(1)] = float(match.group(2))
            cost = COST_RE.search(line)
            if cost:
                single["values"]["cost_yuan"] = float(cost.group(1))
                in_single = False
        i += 1
    return {"single_day": single, "week": week}


def load_data_side_report(script: Path) -> tuple[dict, str]:
    """取得数据侧的菜单与数值：优先现场运行脚本，脚本不存在时退回已有报告文件。"""
    if script.exists():
        env_note = "现场运行 validate_dataset.py"
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(script.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        if proc.returncode != 0:
            raise RuntimeError(f"数据侧脚本运行失败（exit {proc.returncode}）:\n{proc.stderr[-2000:]}")
        return parse_data_side_report(proc.stdout), env_note
    report = script.parent / "validation_report.txt"
    if report.exists():
        return parse_data_side_report(report.read_text(encoding="utf-8")), f"已有报告 {report}"
    raise FileNotFoundError(f"找不到数据侧脚本或报告: {script}")


def compare_values(evaluator: MenuEvaluator, dishes: list[str], reference: dict) -> dict:
    """把 evaluator 的数值与数据侧数值逐项比较，返回差异明细。"""
    result = evaluator.evaluate(dishes)
    own = {f: result["per_serving"][f] for f in _VALUE_RE}
    own["cost_yuan"] = result["cost_yuan"]
    diffs = []
    for field, ref_value in reference.items():
        value = own.get(field)
        diff = None if value is None else value - ref_value
        limit = TOLERANCE[field]
        # 差异上限就是打印精度的半个单位，恰好等于容差也算一致（留浮点余量）
        diffs.append(
            {
                "field": field,
                "evaluator": value,
                "data_side": ref_value,
                "diff": diff,
                "tolerance": limit,
                "ok": diff is not None and abs(diff) <= limit + 1e-9,
            }
        )
    return {"result": result, "diffs": diffs, "all_ok": all(d["ok"] for d in diffs)}


def run_consistency_check(evaluator: MenuEvaluator, script: Path) -> int:
    print("=== 对照检查：evaluator vs 数据侧 validate_dataset.py ===")
    print(f"数据侧脚本: {script}")
    report, source = load_data_side_report(script)
    print(f"数值来源: {source}")
    print()

    failures = 0
    single = report["single_day"]
    if single:
        print(f"菜单①: {single['label']}（{len(single['dishes'])} 道菜）")
        print("  " + " / ".join(single["dishes"]))
        check = compare_values(evaluator, single["dishes"], single["values"])
        print(f"  {'字段':<12}{'evaluator':>12}{'数据侧':>12}{'差异':>10}{'容差':>8}  结果")
        for item in check["diffs"]:
            diff = "—" if item["diff"] is None else f"{item['diff']:+.4f}"
            print(
                f"  {item['field']:<12}{_fmt(item['evaluator'], 3):>12}{item['data_side']:>12.3f}"
                f"{diff:>10}{item['tolerance']:>8.3f}  {'一致' if item['ok'] else '不一致'}"
            )
        failures += 0 if check["all_ok"] else 1
    else:
        print("未能从数据侧报告解析出「试算菜单」")
        failures += 1

    print()
    week = report["week"]
    if week:
        print(f"菜单②: 7 天菜单（{len(week)} 天，每天 7 个坑位）")
        print(f"  {'天':<4}" + "".join(f"{f[:10]:>12}" for f in ("kcal", "protein_g", "sodium_mg", "calcium_mg", "iron_mg", "fiber_g", "cost_yuan")) + "  结果")
        for day in week:
            check = compare_values(evaluator, day["dishes"], day["values"])
            cells = "".join(_fmt_diff(item["diff"]) for item in check["diffs"])
            print(f"  D{day['day']:<3}{cells}  {'一致' if check['all_ok'] else '不一致'}")
            if not check["all_ok"]:
                failures += 1
                for item in check["diffs"]:
                    if not item["ok"]:
                        print(
                            f"      偏差超容差: {item['field']} evaluator {item['evaluator']:.3f}"
                            f" / 数据侧 {item['data_side']:.3f}（差 {item['diff']:+.3f}，容差 {item['tolerance']}）"
                        )
    else:
        print("未能从数据侧报告解析出「7 天菜单」（数据侧可能无可行 7 天方案）")
        failures += 1

    print()
    print("说明: 数据侧报告的数值按展示精度四舍五入（kcal/钠/钙取整、蛋白/铁/纤维 1 位小数、成本 2 位小数），"
          "容差由该精度决定；表内为「evaluator − 数据侧」.")
    print("结论:", "一致" if failures == 0 else f"存在 {failures} 处不一致")
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NutriPlan 约束评估器（每人份口径 · 硬/软约束分离）")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="data/processed 目录")
    parser.add_argument("--check", action="store_true", help="与数据侧 validate_dataset.py 做数值对照检查")
    parser.add_argument(
        "--data-side-script",
        type=Path,
        default=DEFAULT_DATA_SIDE_SCRIPT,
        help="数据侧校验脚本路径（只读运行，不修改）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    evaluator = MenuEvaluator(args.data_dir)

    if args.check:
        return run_consistency_check(evaluator, args.data_side_script)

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
