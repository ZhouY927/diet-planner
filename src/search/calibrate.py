"""小样本偏好校准：用 5–10 条「想吃 / 不想吃」反馈更新食材、口味、类别权重。

思路
----
朴素贝叶斯式的**乘性更新**（似然比）：每条反馈给「该菜的食材、该菜的口味、该菜的类别」
各乘一个增益——想吃 ×1.25、不想吃 ×0.55，并对这道菜本身再乘一个更强的直接因子
（想吃 ×1.4、不想吃 ×0.35）；单项权重截断在 [0.2, 2.0]，避免几条反馈就把某个维度锁死。

一道菜的权重 = 「食材权重均值 × 口味权重 × 类别权重」的几何平均 × 该菜的直接因子：

- 不想吃的菜，权重 ≈ 0.2–0.3，低于 ``DROP_WEIGHT``（0.35）→ 应用层直接从候选里剔除（消失）；
- 与它同口味/同类别/共用食材的菜，权重 ≈ 0.6–0.8 → 保留但显著降权，由 GA 的偏好项继续压低
  （``Objective(w_quality=...)`` 用的就是 ``quality()`` 归一到 0–1 的值）；
- 想吃的菜权重 > 1 → 在同等营养/成本下被优先选中。

校准只改「偏好」，不改营养口径：营养数值仍全部来自 ``data/processed`` 的 CSV，
硬约束仍由 ``src/constraints/evaluator.py`` 判定。

运行::

    python src/search/calibrate.py --demo          # 校准前后一周推荐对比（会同时写入 results/）
    python src/search/calibrate.py --demo --no-plan  # 只看权重变化，不跑求解
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_DEMO_OUT = REPO_ROOT / "results" / "calibration_demo.txt"

MIN_FEEDBACK = 5
MAX_FEEDBACK = 10
LIKE_GAIN = 1.25  # 想吃：食材/口味/类别各乘一次
DISLIKE_GAIN = 0.55  # 不想吃：同上
LIKE_DISH_FACTOR = 1.4  # 想吃：该菜本身再乘一次
DISLIKE_DISH_FACTOR = 0.35  # 不想吃：该菜本身再乘一次（直接压到剔除线以下）
WEIGHT_FLOOR = 0.2
WEIGHT_CEIL = 2.0
DROP_WEIGHT = 0.35  # 低于该权重：应用层从候选中剔除

# 演示用的小样本反馈（5 条，覆盖「不想吃」的加餐/汤/素菜与「想吃」的荤菜/素菜）
DEMO_FEEDBACK = (
    ("芝麻南瓜子糊", False),
    ("燕麦香蕉奶昔", False),
    ("木耳豆腐汤", False),
    ("麻酱拌豆腐", True),
    ("番茄炒蛋", True),
)


@dataclass(frozen=True)
class Feedback:
    """一条反馈：这道菜想不想吃。"""

    dish: str
    liked: bool


@dataclass
class CalibrationWeights:
    """校准后的权重向量：食材 / 口味 / 类别三个维度 + 逐菜的直接因子。"""

    ingredient: dict[str, float] = field(default_factory=dict)
    flavor: dict[str, float] = field(default_factory=dict)
    category: dict[str, float] = field(default_factory=dict)
    dish: dict[str, float] = field(default_factory=dict)
    liked: tuple[str, ...] = ()
    disliked: tuple[str, ...] = ()
    n_feedback: int = 0
    _dimensions: dict[str, tuple[str, str, tuple[str, ...]]] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ 应用
    def dish_weight(self, name: str) -> float:
        """一道菜的偏好权重（1.0 为中性）；未登记的菜返回 1.0。"""
        dimension = self._dimensions.get(name)
        if dimension is None:
            return 1.0
        category, flavor, ingredients = dimension
        ingredient_mean = (
            sum(self.ingredient.get(item, 1.0) for item in ingredients) / len(ingredients)
            if ingredients
            else 1.0
        )
        combined = (
            max(1e-6, ingredient_mean)
            * self.flavor.get(flavor, 1.0)
            * self.category.get(category, 1.0)
        ) ** (1.0 / 3.0)
        return combined * self.dish.get(name, 1.0)

    def quality(self, name: str) -> float:
        """归一到 0–1 的偏好质量（0.5 为中性），供 GA 的 quality 项使用。"""
        weight = self.dish_weight(name)
        return weight / (weight + 1.0)

    def dropped(self) -> list[str]:
        """权重低于剔除线的菜（应用层会把这些菜从候选里去掉）。"""
        return sorted(
            (name for name in self._dimensions if self.dish_weight(name) < DROP_WEIGHT),
            key=lambda name: (self.dish_weight(name), name),
        )

    def ranked(self, names: list[str] | None = None) -> list[tuple[str, float]]:
        """按权重升序排列（最低的在前），便于检查「被降权的菜」。"""
        pool = names if names is not None else list(self._dimensions)
        return sorted(((name, self.dish_weight(name)) for name in pool), key=lambda kv: (kv[1], kv[0]))

    def to_dict(self) -> dict:
        """可序列化的权重向量（接口与报告用）。"""
        return {
            "n_feedback": self.n_feedback,
            "liked": list(self.liked),
            "disliked": list(self.disliked),
            "ingredient": dict(sorted(self.ingredient.items())),
            "flavor": dict(sorted(self.flavor.items())),
            "category": dict(sorted(self.category.items())),
            "dish": dict(sorted(self.dish.items())),
            "drop_threshold": DROP_WEIGHT,
        }

    def summary(self) -> str:
        return (
            f"偏好校准：{self.n_feedback} 条反馈（想吃 {len(self.liked)} 道、不想吃 {len(self.disliked)} 道），"
            f"权重低于 {DROP_WEIGHT} 的菜 {len(self.dropped())} 道将从候选中剔除"
        )


class Calibrator:
    """把反馈折算成权重向量；只读菜谱与食材明细，不做任何营养计算。"""

    def __init__(self, data_dir: Path = DEFAULT_DATA_DIR) -> None:
        self.data_dir = Path(data_dir)
        recipes = pd.read_csv(self.data_dir / "recipes.csv", encoding="utf-8-sig")
        self.category: dict[str, str] = {}
        self.flavor: dict[str, str] = {}
        for row in recipes.to_dict("records"):
            name = str(row["菜名"]).strip()
            self.category[name] = str(row["类别"]).strip()
            self.flavor[name] = str(row["口味"]).strip()

        items = pd.read_csv(self.data_dir / "recipe_items.csv", encoding="utf-8-sig")
        ingredients: dict[str, list[str]] = {}
        for row in items.to_dict("records"):
            name = str(row["菜名"]).strip()
            item = str(row["中文名"]).strip()
            bucket = ingredients.setdefault(name, [])
            if item not in bucket:
                bucket.append(item)
        self.ingredients = {name: tuple(items) for name, items in ingredients.items()}

    # ------------------------------------------------------------------ 拟合
    def fit(self, feedback: list[Feedback] | list[tuple[str, bool]]) -> CalibrationWeights:
        """按反馈做乘性更新，返回权重向量；菜名必须是菜谱里的菜，反馈条数限 5–10 条。"""
        entries = [item if isinstance(item, Feedback) else Feedback(*item) for item in feedback]
        seen: dict[str, bool] = {}
        for item in entries:
            if item.dish not in self.category:
                raise KeyError(f"反馈里的菜不在菜谱中: {item.dish}")
            seen[item.dish] = item.liked  # 同一道菜重复反馈时以最后一次为准
        if not MIN_FEEDBACK <= len(seen) <= MAX_FEEDBACK:
            raise ValueError(f"反馈条数需在 {MIN_FEEDBACK}–{MAX_FEEDBACK} 条之间，当前 {len(seen)} 条")

        ingredient: dict[str, float] = {}
        flavor: dict[str, float] = {}
        category: dict[str, float] = {}
        dish: dict[str, float] = {}

        def bump(table: dict[str, float], key: str, gain: float) -> None:
            table[key] = min(WEIGHT_CEIL, max(WEIGHT_FLOOR, table.get(key, 1.0) * gain))

        for name, liked in seen.items():
            gain = LIKE_GAIN if liked else DISLIKE_GAIN
            for item in self.ingredients.get(name, ()):
                bump(ingredient, item, gain)
            bump(flavor, self.flavor[name], gain)
            bump(category, self.category[name], gain)
            bump(dish, name, LIKE_DISH_FACTOR if liked else DISLIKE_DISH_FACTOR)

        return CalibrationWeights(
            ingredient=ingredient,
            flavor=flavor,
            category=category,
            dish=dish,
            liked=tuple(name for name, liked in seen.items() if liked),
            disliked=tuple(name for name, liked in seen.items() if not liked),
            n_feedback=len(seen),
            _dimensions={
                name: (self.category[name], self.flavor[name], self.ingredients.get(name, ()))
                for name in self.category
            },
        )


def apply_feedback(
    feedback: list[Feedback] | list[tuple[str, bool]],
    data_dir: Path = DEFAULT_DATA_DIR,
    calibrator: Calibrator | None = None,
) -> CalibrationWeights:
    """便捷入口：给定反馈直接得到权重向量。"""
    return (calibrator or Calibrator(data_dir)).fit(feedback)


# ---------------------------------------------------------------------- 演示
def _demo(args: argparse.Namespace) -> int:
    calibrator = Calibrator(args.data_dir)
    weights = calibrator.fit(list(DEMO_FEEDBACK))
    names = sorted(calibrator.category)
    before = {name: 1.0 for name in names}
    after = {name: weights.dish_weight(name) for name in names}

    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text)

    say("=== 小样本偏好校准演示（5 条反馈）===")
    say("反馈: " + "；".join(
        f"{name}（{'想吃' if liked else '不想吃'}）" for name, liked in DEMO_FEEDBACK
    ))
    say(weights.summary())
    say()
    say("—— 三处维度的权重变化（偏离 1.0 的部分）——")
    for label, table in (("食材", weights.ingredient), ("口味", weights.flavor), ("类别", weights.category)):
        changed = [(k, v) for k, v in sorted(table.items()) if abs(v - 1.0) > 1e-9]
        detail = "、".join(f"{k}×{v:.2f}" for k, v in changed) or "无变化"
        say(f"  {label}: {detail}")
    say()
    say("—— 逐菜权重：被剔除 / 被降权 / 被加权 ——")
    dropped = weights.dropped()
    say(f"  剔除（权重 < {DROP_WEIGHT}，共 {len(dropped)} 道）: "
        + ("、".join(f"{name} {after[name]:.2f}" for name in dropped[:12]) or "无"))
    down = [(name, after[name]) for name in names if DROP_WEIGHT <= after[name] < 0.99]
    down.sort(key=lambda kv: kv[1])
    say(f"  降权（{DROP_WEIGHT} ≤ 权重 < 1，共 {len(down)} 道，示前 10）: "
        + ("、".join(f"{name} {w:.2f}" for name, w in down[:10]) or "无"))
    up = [(name, after[name]) for name in names if after[name] > 1.01]
    up.sort(key=lambda kv: -kv[1])
    say(f"  加权（权重 > 1，共 {len(up)} 道）: "
        + ("、".join(f"{name} {w:.2f}" for name, w in up[:10]) or "无"))

    if not args.no_plan:
        plan_lines = _demo_plan()
        if plan_lines:
            say()
            say("—— 校准前后一周菜单（/plan 同一条求解链路）——")
            for line in plan_lines:
                say(line)

    say()
    say("说明: 反馈只改偏好权重；营养数值与硬/软约束判定仍全部来自 data/processed 的 CSV 与 evaluator。")
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n演示结果已写入 {out}")
    return 0


def _demo_plan() -> list[str]:
    """用应用层 Planner 跑「无反馈 / 有反馈」两次求解，返回差异描述。"""
    from app.main import Planner, ProfileIn  # 延迟导入：只在演示时需要应用层

    planner = Planner()
    feedback = [{"dish": name, "liked": liked} for name, liked in DEMO_FEEDBACK]
    base = ProfileIn(name="校准演示", budget=30.0)
    calibrated = ProfileIn(**{**base.model_dump(), "feedback": feedback})

    before = planner.plan(base)
    after = planner.plan(calibrated)
    before_dishes = {dish["name"] for day in before["week"] for dish in day["dishes"]}
    after_dishes = {dish["name"] for day in after["week"] for dish in day["dishes"]}

    out = [
        f"  校准前: 硬约束 {before['summary']['hard_passed_days']}/{before['summary']['n_days']} 天，"
        f"周成本 {before['summary']['cost_total_yuan']:.2f} 元，去重菜品 {before['summary']['unique_dishes']} 道",
        f"  校准后: 硬约束 {after['summary']['hard_passed_days']}/{after['summary']['n_days']} 天，"
        f"周成本 {after['summary']['cost_total_yuan']:.2f} 元，去重菜品 {after['summary']['unique_dishes']} 道",
    ]
    gone = sorted(before_dishes - after_dishes)
    new = sorted(after_dishes - before_dishes)
    out.append(f"  从菜单中消失: {'、'.join(gone) or '无'}")
    out.append(f"  新出现的菜: {'、'.join(new) or '无'}")
    disliked = [item["dish"] for item in feedback if not item["liked"]]
    left = sorted(set(after_dishes) & set(disliked))
    out.append(f"  不想吃的菜仍留在菜单里: {'、'.join(left) or '无（全部降权或消失）'}")
    calibration = after.get("calibration") or {}
    if calibration.get("dropped"):
        out.append("  被剔除的候选: " + "、".join(
            f"{item['name']}({item['weight']:.2f})" for item in calibration["dropped"][:10]
        ))
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="小样本偏好校准（5–10 条反馈 → 食材/口味/类别权重）")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--demo", action="store_true", help="跑内置的 5 条反馈演示")
    parser.add_argument("--no-plan", action="store_true", help="演示时只算权重，不跑 Planner")
    parser.add_argument("--out", type=Path, default=DEFAULT_DEMO_OUT, help="演示结果输出文件")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.demo:
        return _demo(args)
    calibrator = Calibrator(args.data_dir)
    weights = calibrator.fit(list(DEMO_FEEDBACK))
    print(weights.summary())
    print("（未指定 --demo，仅展示内置反馈的权重；用 --demo 可看校准前后的一周菜单对比）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
