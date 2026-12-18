"""按天 MCTS 菜单搜索：七个坑位各放一道菜，硬约束为主、纤维作软奖励。

搜索建模
--------
- 坑位顺序 ``早餐 / 主食 / 加餐 / 饮品 / 荤菜 / 素菜 / 汤``，树的第 ``depth`` 层只放该类别、
  且本周使用次数未超上限（默认 3 次）的菜；输出到 CSV 时按 ``早餐/主食/荤菜/素菜/汤/加餐/饮品``
  排列，与 ``results/baseline_llm.csv`` 对齐；
- 状态 = 已填坑位 + 已选菜品（连同累计的每人份营养向量）；
- 动作 = 给下一个空坑位放一道候选菜；
- 扩展剪枝（预算）：用剩余坑位的最小/最大营养和做上下界——能量下界已超 1980 或上界不足 1620、
  钠下界超 2000、蛋白/钙/铁上界够不到下限的候选直接剔除；钠累计已超 1800 时再剔除高钠
  （> 450 mg/份）候选；
- 奖励取 ``src/constraints/evaluator.py`` 的目标区间：5 项硬约束各给一个"区间距离"得分
  （落在区间内为 1，不足/超标按各自尺度线性衰减），5 项全部达标额外加成，纤维达标作软奖励；
- **大模型语义先验（可选，默认开启）**：``src/search/llm_prior.py`` 给出每道候选菜与画像的
  语义契合度（0–1，不含任何营养数值）。它只作两路信号使用——
  ① **候选剪枝**：契合度低于 ``PRIOR_PRUNE`` 的菜在该坑位候选里剔除（该坑位保留数不少于
  ``PRIOR_MIN_KEEP`` 时才剪，避免把可行解剪没）；② **先验打分**：模拟回报按
  ``(1-w)·约束奖励 + w·菜单平均契合度`` 混合（``w = PRIOR_WEIGHT``）。无 key / 调用失败时
  全部取中性分 0.5，此时剪枝不生效、混合后与纯约束奖励等价（即消融对照），并在 ``note`` 里标注；
- UCT 选枝（``c`` 可配），每日模拟预算可配，随机源固定种子，结果可复现。

周排期
------
逐天搜索并累计菜品使用次数。若某天在"同菜 ≤ 上限"下拿不到硬约束全达标的菜单，会再跑一次
不设上限的搜索；后者达标时采用后者，并在该天 ``note`` 里标注同菜上限已放宽（数据侧冻结
数据下这一步是必要的，见报告）。

运行（一条命令复现一周结果）::

    python src/search/mcts.py --sims 300 --c 1.414 --seed 20261217
    python src/search/mcts.py --no-llm-prior --out results/mcts_week_no_llm.csv   # 关闭语义先验做消融

输出 ``results/mcts_week.csv``，字段与 ``results/baseline_llm.csv`` 完全一致，便于并排比较。
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from constraints.evaluator import MENU_7D, MenuEvaluator  # noqa: E402
from search.llm_prior import DEFAULT_PROFILE, dishes_from_csv, load_prior  # noqa: E402

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_OUT = REPO_ROOT / "results" / "mcts_week.csv"
DEFAULT_BASELINE = REPO_ROOT / "results" / "baseline_llm.csv"
DEFAULT_PRIOR_CACHE = REPO_ROOT / ".cache" / "llm_prior.json"

SEARCH_SLOTS = ("早餐", "主食", "加餐", "饮品", "荤菜", "素菜", "汤")
OUTPUT_SLOTS = ("早餐", "主食", "荤菜", "素菜", "汤", "加餐", "饮品")
FIELDS = ("kcal", "protein_g", "sodium_mg", "calcium_mg", "iron_mg", "fiber_g")
HARD_FIELDS = FIELDS[:5]
SOFT_FIELD = FIELDS[5]

MAX_USE = 3  # 同一道菜一周最多出现次数
SODIUM_WARN = 1800.0  # 钠预算警戒线：累计超过它就不再接受高钠菜
HIGH_SODIUM = 450.0  # 每人份钠高于该值视为高钠菜
EPSILON = 0.2  # 模拟阶段以该概率随机走子，其余走贪心
PRIOR_WEIGHT = 0.25  # 语义先验在模拟回报里的权重（0 即完全不用先验）
PRIOR_PRUNE = 0.25  # 语义契合度低于该值的菜在候选剪枝中剔除
PRIOR_MIN_KEEP = 4  # 每个坑位剪枝后至少保留的候选数（不够就不剪，保住可行性）
# 各项营养偏离目标区间后的得分衰减尺度（按每人份/天量级取）
SCALE = {
    "kcal": 540.0,
    "protein_g": 27.5,
    "sodium_mg": 600.0,
    "calcium_mg": 400.0,
    "iron_mg": 10.0,
    "fiber_g": 12.5,
}

# 结果 CSV 的列顺序：mcts.py 与 ga.py 共用，保证两份结果可按列并排比较
CSV_COLUMNS = (
    "run_id", "generated_at", "provider", "model", "is_placeholder", "day",
    "n_dishes", "kcal", "protein_g", "sodium_mg", "calcium_mg", "iron_mg", "fiber_g",
    "cost_yuan", "hard_passed", "hard_violations", "hard_unknown", "fiber_gap",
    "fiber_passed", "dishes", "note",
)


@dataclass(frozen=True)
class Dish:
    """一道候选菜：类别 + 每人份营养向量 + 每人份成本。"""

    name: str
    category: str
    vector: tuple[float, ...]
    cost_yuan: float


class Reward:
    """把 evaluator 的目标区间翻译成 [0, 1] 的连续奖励。"""

    def __init__(self, targets: dict[str, dict]) -> None:
        self.bands = {item["field"]: (item["lower"], item["upper"]) for item in targets.values()}

    def in_band(self, field: str, value: float) -> bool:
        lower, upper = self.bands[field]
        return (lower is None or value >= lower - 1e-9) and (upper is None or value <= upper + 1e-9)

    def band(self, field: str, value: float) -> float:
        lower, upper = self.bands[field]
        scale = SCALE[field]
        if lower is not None and value < lower:
            return max(0.0, 1.0 - (lower - value) / scale)
        if upper is not None and value > upper:
            return max(0.0, 1.0 - (value - upper) / scale)
        return 1.0

    def __call__(self, totals: tuple[float, ...]) -> tuple[float, bool]:
        values = dict(zip(FIELDS, totals))
        hard = [self.band(f, values[f]) for f in HARD_FIELDS]
        passed = all(self.in_band(f, values[f]) for f in HARD_FIELDS)
        # 硬约束 5 分 + 全达标加成 2 分 + 纤维软奖励 1 分，归一到 [0, 1]
        return (sum(hard) + 2.0 * passed + self.band(SOFT_FIELD, values[SOFT_FIELD])) / 8.0, passed


def build_dishes(evaluator: MenuEvaluator, data_dir: Path) -> dict[str, list[Dish]]:
    """按类别收集候选菜，每人份营养值直接取自 evaluator（覆盖不足的单元格按 0 处理）。"""
    recipes = pd.read_csv(data_dir / "recipes.csv", encoding="utf-8-sig")
    catalog: dict[str, list[Dish]] = {slot: [] for slot in SEARCH_SLOTS}
    for row in recipes.to_dict("records"):
        category = str(row["类别"]).strip()
        if category not in catalog:
            continue
        name = str(row["菜名"]).strip()
        result = evaluator.evaluate([name])
        vector = tuple(float(result["per_serving"][f] or 0.0) for f in FIELDS)
        catalog[category].append(Dish(name, category, vector, float(result["cost_yuan"])))
    missing = [slot for slot, dishes in catalog.items() if not dishes]
    if missing:
        raise ValueError(f"以下坑位没有任何候选菜: {missing}")
    return catalog


class _Node:
    """搜索树节点：depth 为已填坑位数，totals 为累计营养向量。"""

    __slots__ = ("depth", "totals", "chosen", "parent", "action", "visits", "value", "children", "untried")

    def __init__(self, depth, totals, chosen, parent, action) -> None:
        self.depth = depth
        self.totals = totals
        self.chosen = chosen
        self.parent = parent
        self.action = action
        self.visits = 0
        self.value = 0.0
        self.children: list[_Node] = []
        self.untried: list[Dish] = []


class DaySearch:
    """单日 MCTS：在七个坑位上一次决策一道菜。"""

    def __init__(
        self,
        catalog: dict[str, list[Dish]],
        reward: Reward,
        bounds: dict[str, tuple[float | None, float | None]],
        usage: dict[str, int],
        max_use: int | None,
        c: float = math.sqrt(2),
        seed: int = 0,
        prior: dict[str, float] | None = None,
        prior_weight: float = PRIOR_WEIGHT,
    ) -> None:
        self.reward = reward
        self.bounds = bounds
        self.c = c
        self.rng = random.Random(seed)
        self.n_slots = len(SEARCH_SLOTS)
        # 语义先验：{菜名: 0–1 契合度}；为空表示关闭（剪枝不生效、回报不加权）
        self.prior = dict(prior or {})
        self.prior_weight = prior_weight if self.prior else 0.0

        # 每个坑位的候选池：先按本周使用次数过滤，池子被用空时放宽到全类别；
        # 再按语义契合度剪枝（保留数不足 PRIOR_MIN_KEEP 时放弃剪枝，保证可行解不被剪没）
        self.pools: list[list[Dish]] = []
        for slot in SEARCH_SLOTS:
            dishes = catalog[slot]
            if max_use is None:
                self.pools.append(self._prune(dishes))
                continue
            available = [d for d in dishes if usage.get(d.name, 0) < max_use]
            self.pools.append(self._prune(available or list(dishes)))

        # 剩余坑位的营养和上下界/均值，供剪枝与贪心模拟使用
        self.rest_min = [(0.0,) * 6 for _ in range(self.n_slots + 1)]
        self.rest_max = [(0.0,) * 6 for _ in range(self.n_slots + 1)]
        self.rest_mean = [(0.0,) * 6 for _ in range(self.n_slots + 1)]
        for depth in range(self.n_slots - 1, -1, -1):
            pool = self.pools[depth]
            prev_min, prev_max, prev_mean = (
                self.rest_min[depth + 1],
                self.rest_max[depth + 1],
                self.rest_mean[depth + 1],
            )
            self.rest_min[depth] = tuple(
                min(d.vector[i] for d in pool) + prev_min[i] for i in range(6)
            )
            self.rest_max[depth] = tuple(
                max(d.vector[i] for d in pool) + prev_max[i] for i in range(6)
            )
            self.rest_mean[depth] = tuple(
                sum(d.vector[i] for d in pool) / len(pool) + prev_mean[i] for i in range(6)
            )

    # ------------------------------------------------------------------ 语义先验
    def _prune(self, dishes: list[Dish]) -> list[Dish]:
        """按语义契合度剪枝：低于 PRIOR_PRUNE 的菜剔除，但每个坑位至少保留 PRIOR_MIN_KEEP 道。

        契合度为中性（降级场景）时所有菜都在阈值之上，等价于不剪枝。
        """
        if not self.prior:
            return list(dishes)
        kept = [d for d in dishes if self.prior.get(d.name, 0.5) >= PRIOR_PRUNE]
        return kept if len(kept) >= PRIOR_MIN_KEEP else list(dishes)

    def _blend(self, base: float, prior_value: float) -> float:
        """把约束奖励与语义契合度按权重混合；关闭先验时原样返回约束奖励。"""
        if self.prior_weight <= 0:
            return base
        return (1.0 - self.prior_weight) * base + self.prior_weight * prior_value

    def _prior_of(self, dish: Dish) -> float:
        return self.prior.get(dish.name, 0.5)

    # ------------------------------------------------------------------ 剪枝
    def candidates(self, depth: int, totals: tuple[float, ...]) -> list[Dish]:
        if depth >= self.n_slots:
            return []
        rest_min = self.rest_min[depth + 1]
        rest_max = self.rest_max[depth + 1]
        energy_lo, energy_hi = self.bounds["kcal"]
        _, sodium_hi = self.bounds["sodium_mg"]
        protein_lo, _ = self.bounds["protein_g"]
        calcium_lo, _ = self.bounds["calcium_mg"]
        iron_lo, _ = self.bounds["iron_mg"]
        out: list[Dish] = []
        for dish in self.pools[depth]:
            vec = dish.vector
            kcal = totals[0] + vec[0]
            if kcal + rest_min[0] > energy_hi:  # 能量预算已超上限
                continue
            if kcal + rest_max[0] < energy_lo:  # 剩余坑位全力也补不满
                continue
            sodium = totals[2] + vec[2]
            if sodium + rest_min[2] > sodium_hi:  # 钠预算已超上限
                continue
            if sodium > SODIUM_WARN and vec[2] > HIGH_SODIUM:  # 钠警戒线后不再接受高钠菜
                continue
            if totals[1] + vec[1] + rest_max[1] < protein_lo:
                continue
            if totals[3] + vec[3] + rest_max[3] < calcium_lo:
                continue
            if totals[4] + vec[4] + rest_max[4] < iron_lo:
                continue
            out.append(dish)
        return out

    # ------------------------------------------------------------------ 模拟
    def _greedy(self, depth: int, totals: tuple[float, ...], cands: list[Dish]) -> Dish:
        rest_mean = self.rest_mean[depth + 1]
        best, best_score = cands[0], -1.0
        for dish in cands:
            estimate = tuple(totals[i] + dish.vector[i] + rest_mean[i] for i in range(6))
            score, _ = self.reward(estimate)
            score = self._blend(score, self._prior_of(dish))
            if score > best_score:
                best, best_score = dish, score
        return best

    def _rollout(self, node: _Node) -> tuple[float, bool, list[Dish]]:
        totals, depth = node.totals, node.depth
        menu = list(node.chosen)
        while depth < self.n_slots:
            cands = self.candidates(depth, totals)
            if not cands:
                cands = self.pools[depth]
            if self.rng.random() < EPSILON:
                dish = cands[self.rng.randrange(len(cands))]
            else:
                dish = self._greedy(depth, totals, cands)
            totals = tuple(totals[i] + dish.vector[i] for i in range(6))
            menu.append(dish)
            depth += 1
        score, passed = self.reward(totals)
        if self.prior_weight > 0:
            # 语义先验只参与「回报排序」，营养数值与达标判定仍全部来自数据表与 evaluator
            score = self._blend(score, sum(self._prior_of(d) for d in menu) / len(menu))
        return score, passed, menu

    def _uct(self, child: _Node) -> float:
        if child.visits == 0:
            return float("inf")
        parent_visits = max(1, child.parent.visits)
        return child.value / child.visits + self.c * math.sqrt(math.log(parent_visits) / child.visits)

    # ------------------------------------------------------------------ 主循环
    def search(self, simulations: int) -> tuple[list[Dish], float, bool]:
        root = _Node(0, (0.0,) * 6, (), None, None)
        root.untried = self.candidates(0, root.totals)
        best_menu, best_score, best_passed = [], -1.0, False

        for _ in range(simulations):
            node = root
            while not node.untried and node.children:
                node = max(node.children, key=self._uct)
            if node.untried:
                dish = node.untried.pop(self.rng.randrange(len(node.untried)))
                child = _Node(
                    node.depth + 1,
                    tuple(node.totals[i] + dish.vector[i] for i in range(6)),
                    node.chosen + (dish,),
                    node,
                    dish,
                )
                if child.depth < self.n_slots:
                    child.untried = self.candidates(child.depth, child.totals)
                node.children.append(child)
                node = child

            score, passed, menu = self._rollout(node)
            if score > best_score:
                best_menu, best_score, best_passed = menu, score, passed
            while node is not None:
                node.visits += 1
                node.value += score
                node = node.parent

        return best_menu, best_score, best_passed


@dataclass
class DayPlan:
    """一天的搜索结果。"""

    day: int
    dishes: list[str]
    score: float
    passed: bool
    over_cap: bool  # 当天是否有菜已经用满本周上限（同菜上限被突破）


def search_day(
    catalog: dict[str, list[Dish]],
    reward: Reward,
    bounds: dict[str, tuple[float | None, float | None]],
    usage: dict[str, int],
    day: int,
    simulations: int,
    c: float,
    seed: int,
    max_use: int | None,
    prior: dict[str, float] | None = None,
    prior_weight: float = PRIOR_WEIGHT,
) -> DayPlan:
    """搜一天；"同菜 ≤ 上限"下拿不到硬约束全达标时，再放宽上限搜一次择优。"""
    search = DaySearch(
        catalog, reward, bounds, usage, max_use, c=c, seed=seed,
        prior=prior, prior_weight=prior_weight,
    )
    menu, score, passed = search.search(simulations)

    if max_use is not None and not passed:
        alt = DaySearch(
            catalog, reward, bounds, usage, None, c=c, seed=seed + 1,
            prior=prior, prior_weight=prior_weight,
        )
        alt_menu, alt_score, alt_passed = alt.search(simulations)
        if alt_passed:
            menu, score, passed = alt_menu, alt_score, alt_passed

    by_slot = {dish.category: dish.name for dish in menu}
    dishes = [by_slot[slot] for slot in OUTPUT_SLOTS]
    # 只标注"这一天实际用超了本周同菜上限"，与报告里的判定口径一致
    over_cap = max_use is not None and any(usage.get(name, 0) >= max_use for name in dishes)
    return DayPlan(day, dishes, score, passed, over_cap)


def search_week(
    catalog: dict[str, list[Dish]],
    reward: Reward,
    bounds: dict[str, tuple[float | None, float | None]],
    days: int,
    simulations: int,
    c: float,
    seed: int,
    max_use: int | None,
    prior: dict[str, float] | None = None,
    prior_weight: float = PRIOR_WEIGHT,
) -> list[DayPlan]:
    usage: dict[str, int] = {}
    plans: list[DayPlan] = []
    for day in range(1, days + 1):
        plan = search_day(
            catalog, reward, bounds, usage, day, simulations, c, seed + day * 1000, max_use,
            prior=prior, prior_weight=prior_weight,
        )
        for name in plan.dishes:
            usage[name] = usage.get(name, 0) + 1
        plans.append(plan)
    return plans


def score_plans(evaluator: MenuEvaluator, plans: list[DayPlan], note: str) -> list[dict]:
    """用 evaluator 复评每天的菜单，字段与 baseline_llm.csv 对齐。"""
    rows = []
    for plan in plans:
        result = evaluator.evaluate(plan.dishes)
        per = result["per_serving"]
        violations = ";".join(
            f"{v['field']}={v['value']:.1f}({v['direction']})" for v in result["hard_violations"]
        )
        rows.append(
            {
                "day": plan.day,
                "dishes": " / ".join(result["dishes"]),
                "n_dishes": len(result["dishes"]),
                "kcal": round(per["kcal"], 1),
                "protein_g": round(per["protein_g"], 2),
                "sodium_mg": round(per["sodium_mg"], 1),
                "calcium_mg": round(per["calcium_mg"], 1),
                "iron_mg": round(per["iron_mg"], 2),
                "fiber_g": round(per["fiber_g"], 2),
                "cost_yuan": round(result["cost_yuan"], 2),
                "hard_passed": result["hard_passed"],
                "hard_violations": violations,
                "hard_unknown": ";".join(result["hard_unknown"]),
                "fiber_gap": None if result["soft_gap"] is None else round(result["soft_gap"], 2),
                "fiber_passed": result["soft_passed"],
                "note": note
                + ("；同菜上限已放宽（该类别可用菜已用尽）" if plan.over_cap else ""),
            }
        )
    return rows


def write_results(rows: list[dict], simulations: int, c: float, seed: int, max_use: int, out_path: Path) -> None:
    run_id = datetime.now().strftime("%Y%m%dT%H%M%S")
    generated_at = datetime.now().isoformat(timespec="seconds")
    for row in rows:
        row.update(
            {
                "run_id": run_id,
                "generated_at": generated_at,
                "provider": "mcts",
                "model": "mcts-uct",
                "is_placeholder": 0,
            }
        )
    frame = pd.DataFrame(rows)[list(CSV_COLUMNS)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n结果已写入 {out_path}（{len(frame)} 行，sims={simulations}, c={c}, seed={seed}, "
          f"max_use={max_use}）")


def load_baseline_menu(path: Path) -> list[list[str]] | None:
    """读 baseline_llm.csv 的菜单列，按天还原成菜名列表。"""
    if not path.exists():
        return None
    frame = pd.read_csv(path, encoding="utf-8-sig").sort_values("day")
    menu = []
    for raw in frame["dishes"]:
        dishes = [part.strip() for part in str(raw).split("/") if part.strip()]
        if dishes:
            menu.append(dishes)
    return menu or None


def print_comparison(
    evaluator: MenuEvaluator,
    plans: list[DayPlan],
    baseline_path: Path,
    max_use: int,
) -> None:
    entries = [("MCTS（本次）", [plan.dishes for plan in plans])]
    baseline = load_baseline_menu(baseline_path)
    if baseline:
        entries.append((f"LLM 基线（{baseline_path.name}）", baseline))
    entries.append(("数据侧手排 7 天", [list(day) for day in MENU_7D]))

    print()
    print("—— 并排对比（每人份/天均值）——")
    print(
        f"{'方案':<22}{'kcal':>7}{'蛋白g':>7}{'钠mg':>7}{'钙mg':>7}{'铁mg':>7}{'纤维g':>7}"
        f"{'硬约束':>8}{'纤维达标':>9}{'单菜最多':>9}  同菜>上限"
    )
    for label, menu in entries:
        week = evaluator.evaluate_week(menu)
        summary, means = week["summary"], week["summary"]["means"]
        over = summary["max_dish_uses"] > max_use
        print(
            f"{label:<22}{means['kcal']:>7.0f}{means['protein_g']:>7.1f}{means['sodium_mg']:>7.0f}"
            f"{means['calcium_mg']:>7.0f}{means['iron_mg']:>7.1f}{means['fiber_g']:>7.1f}"
            f"{summary['hard_passed_days']:>5}/{summary['n_days']:<2}"
            f"{summary['fiber_ok_days']:>6}/{summary['n_days']:<2}"
            f"{summary['max_dish_uses']:>7}{'  是' if over else '  否':>10}"
        )
        if over:
            repeated = [
                f"{name}×{count}" for name, count in summary["dish_usage"].items() if count > max_use
            ]
            print(f"    超过 {max_use} 次的菜: " + "、".join(repeated))


def print_report(rows: list[dict], plans: list[DayPlan], max_use: int) -> None:
    print()
    print(f"{'天':<4}{'kcal':>7}{'蛋白g':>7}{'钠mg':>7}{'钙mg':>7}{'铁mg':>7}{'纤维g':>7}{'成本元':>7}  硬约束")
    for row in rows:
        hard = "达标" if row["hard_passed"] else (row["hard_violations"] or "覆盖不足")
        print(
            f"D{row['day']:<3}{row['kcal']:>7.0f}{row['protein_g']:>7.1f}{row['sodium_mg']:>7.0f}"
            f"{row['calcium_mg']:>7.0f}{row['iron_mg']:>7.1f}{row['fiber_g']:>7.1f}"
            f"{row['cost_yuan']:>7.2f}  {hard}"
        )
        print(f"    {row['dishes']}")
    if not rows:
        return
    n = len(rows)
    print()
    print(f"硬约束 5 项全部达标: {sum(1 for r in rows if r['hard_passed'])}/{n} 天"
          f"；纤维达标: {sum(1 for r in rows if r['fiber_passed'] is True)}/{n} 天")
    usage: dict[str, int] = {}
    for plan in plans:
        for name in plan.dishes:
            usage[name] = usage.get(name, 0) + 1
    frequent = sorted(usage.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    print(f"出现最多的菜（上限 {max_use} 次）: "
          + "、".join(f"{name}×{count}" for name, count in frequent))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="按天 MCTS 搜索七天菜单并用约束评估器打分")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE, help="并排比较用的基线 CSV")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--sims", type=int, default=300, help="每天模拟次数（默认 300）")
    parser.add_argument("--c", type=float, default=round(math.sqrt(2), 3), help="UCT 探索常数")
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--max-use", type=int, default=MAX_USE, help="同一道菜一周最多出现次数")
    parser.add_argument("--llm-prior", action=argparse.BooleanOptionalAction, default=True,
                        help="启用大模型语义先验（默认开启；--no-llm-prior 作消融对照）")
    parser.add_argument("--llm-prior-weight", type=float, default=PRIOR_WEIGHT,
                        help=f"语义分在模拟回报里的权重（默认 {PRIOR_WEIGHT}）")
    parser.add_argument("--llm-cache", type=Path, default=DEFAULT_PRIOR_CACHE,
                        help="语义先验本地缓存（按画像哈希，不入库）")
    parser.add_argument("--profile-text", default=DEFAULT_PROFILE,
                        help="传给语义先验的画像描述（同时作为缓存键的一部分）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    evaluator = MenuEvaluator(args.data_dir)
    targets = evaluator.targets()
    reward = Reward(targets)
    bounds = {item["field"]: (item["lower"], item["upper"]) for item in targets.values()}
    catalog = build_dishes(evaluator, args.data_dir)

    print(f"候选菜: " + "、".join(f"{slot} {len(catalog[slot])}" for slot in SEARCH_SLOTS))
    print("硬约束区间（每人份/天）: " + "、".join(
        f"{name} {targets[name]['target']}" for name in ("能量", "蛋白质", "钠", "钙", "铁")
    ))
    print(f"UCT c={args.c}，每日模拟 {args.sims} 次，seed={args.seed}，同菜上限 {args.max_use} 次/周")

    # 语义先验：只给 0–1 契合度与理由；关闭/无 key/调用失败时退化为中性分，主流程照常
    prior_result = load_prior(
        args.profile_text,
        dishes_from_csv(args.data_dir),
        enabled=args.llm_prior,
        cache_path=args.llm_cache,
    )
    prior_map = prior_result.as_float_dict() or None
    weight = args.llm_prior_weight if prior_map else 0.0
    print(prior_result.summary())
    if prior_map:
        levels = sorted(prior_map.items(), key=lambda kv: (-kv[1], kv[0]))
        print("  契合度最高: " + "、".join(f"{n} {s:.2f}" for n, s in levels[:4]))
        print("  契合度最低: " + "、".join(f"{n} {s:.2f}" for n, s in levels[-3:]))
        lows = [name for name, score in levels if score < PRIOR_PRUNE]
        print(f"  候选剪枝：{len(lows)} 道契合度 < {PRIOR_PRUNE} 的菜在该坑位候选里剔除"
              f"（每坑位至少保留 {PRIOR_MIN_KEEP} 道），先验权重 w={weight}")

    plans = search_week(
        catalog, reward, bounds, args.days, args.sims, args.c, args.seed, args.max_use,
        prior=prior_map, prior_weight=weight,
    )
    note = (
        f"MCTS 搜索（sims={args.sims}, c={args.c}, seed={args.seed}, max_use={args.max_use}）"
        f"；{prior_result.summary()}"
    )
    rows = score_plans(evaluator, plans, note)
    print_report(rows, plans, args.max_use)
    print_comparison(evaluator, plans, args.baseline, args.max_use)
    write_results(rows, args.sims, args.c, args.seed, args.max_use, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
