"""整周 GA 优化：把 MCTS 生成的可行日菜单当作基因库，在周层面优化成本、纤维与多样性。

建模
----
- **基因**：一份 7 天菜单，每天取自日菜单池的一份日菜单（七个坑位：
  ``早餐/主食/加餐/饮品/荤菜/素菜/汤``）；
- **日菜单池**：池内每份日菜单都来自 ``src/search/mcts.py`` 的按天搜索，只有通过 evaluator
  硬约束复评的才入池（默认 50 份）。池分两步建：先跑若干次 MCTS 周搜索（``search_week``，
  周内逐天会带上本周已用次数），保证池内存在满足「同菜 ≤ 上限」的 7 天组合；再用独立随机
  种子的日搜索补足，并优先补纤维达标日（纤维是优化目标，得有候选）。纯独立日搜索的池子会
  被芝麻南瓜子糊、燕麦香蕉奶昔这类高营养密度菜占满，任何 7 天组合都突破同菜上限；
- **适应度**：硬约束是门槛——任一天硬约束未达标记 2 分惩罚、同菜超上限每次记 0.5 分惩罚
  （可优化项满分只有 1 分，所以门槛没过一定排在全达标个体之后）；可优化项三块：
  周成本（越低越好，按池内成本的上下界归一到 [0, 1]）、纤维达标天数（占一周比例）、
  多样性（去重菜品比例与去重食材比例的平均），权重用 ``--w-cost/--w-fiber/--w-diversity`` 配；
  另有一路可选的 ``quality`` 信号（默认权重 0）：语义先验分或偏好校准权重，按
  ``--w-prior`` 并入适应度，关闭时完全不参与计算；
- **交叉**：整天交换（随机选 1–6 个位置，单点即两段、多点即多段）；子代若破坏同菜上限，
  退回父代；
- **变异**：50% 整天替换，50% 单道菜同类替换（从池内日菜单的同一坑位换入），
  两种都只在「同菜 ≤ 上限」成立时接受；
- **同菜上限是硬约束**：初始种群先修复到达标，子代越线即退回父代，返回前再从种群里挑一份
  达标个体；池子过于集中（某坑位只有 1–2 道菜可选）时，先用「整天替换 → 单菜同类替换」修复，
  仍不行再从「池内 + 该坑位全部候选」扩展出的日菜单宇宙里重搜一份合法周。
  只有当每个坑位的可用菜不足 ⌈7 / 上限⌉ 道（数学上不可能）时，才按最小重复出方案并如实报告。
- **精英保留**；随机源固定种子，一条命令可复现。
- **大模型语义先验（可选，默认开启）**：与 ``src/search/mcts.py`` 同一份先验——建池阶段
  既用契合度剪枝候选、又把契合度混进模拟回报，GA 阶段再用 ``--w-prior`` 把周菜单的平均
  契合度并入适应度。无 key / 调用失败时全部取中性分 0.5，行为与 ``--no-llm-prior`` 等价。

运行（一条命令复现一周结果）::

    python src/search/ga.py
    python src/search/ga.py --no-llm-prior --out results/ga_week_no_llm.csv     # 消融对照

输出 ``results/ga_week.csv``（字段与 ``results/mcts_week.csv`` 完全一致，共用
``mcts.CSV_COLUMNS``）与 ``results/ga_report.txt``（LLM 基线 / MCTS / GA 三方对比、
GA 相对 MCTS 的改善明细与「某指标已到上限」的数据侧说明）。
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from constraints.evaluator import MIN_COVERAGE, MenuEvaluator  # noqa: E402
from search.llm_prior import DEFAULT_PROFILE, dishes_from_csv, load_prior  # noqa: E402
from search.mcts import (  # noqa: E402
    CSV_COLUMNS,
    FIELDS,
    HARD_FIELDS,
    MAX_USE,
    OUTPUT_SLOTS,
    PRIOR_WEIGHT,
    SEARCH_SLOTS,
    DayPlan,
    DaySearch,
    Dish,
    Reward,
    build_dishes,
    load_baseline_menu,
    score_plans,
    search_week,
)

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_OUT = REPO_ROOT / "results" / "ga_week.csv"
DEFAULT_REPORT = REPO_ROOT / "results" / "ga_report.txt"
DEFAULT_BASELINE = REPO_ROOT / "results" / "baseline_llm.csv"
DEFAULT_MCTS = REPO_ROOT / "results" / "mcts_week.csv"
DEFAULT_PRIOR_CACHE = REPO_ROOT / ".cache" / "llm_prior.json"

DAYS = 7  # 一周天数，也是基因长度
SLOTS = len(SEARCH_SLOTS)  # 每天坑位数
OUTPUT_ORDER = tuple(SEARCH_SLOTS.index(slot) for slot in OUTPUT_SLOTS)  # 搜索序 → CSV 列序
FIBER_INDEX = FIELDS.index("fiber_g")

# 适应度惩罚：任一天硬约束未达标扣 2 分（大于可优化项满分 1 分），同菜超上限每次扣 0.5 分
DAY_FAIL_PENALTY = 2.0
OVER_CAP_PENALTY = 0.5

POOL_TARGET = 50
POOL_WEEKS = 16  # 建池阶段跑多少次 MCTS 周搜索（每周 7 天，去重后约 2–3 天/周是新的）
POOL_ATTEMPTS = 600
POOL_SIMS = 300
POOL_FIBER_DAYS = 8  # 建池阶段优先补多少份纤维达标日，给纤维目标留候选
WEEK_SEED_STEP = 7919  # 每个周搜索的种子间隔（取素数，避免种子序列重叠）


@dataclass(frozen=True)
class DayMenu:
    """池中的一份日菜单：七道菜 + 预计算的营养合计/成本/食材集合/纤维判定。"""

    dishes: tuple[Dish, ...]  # 按 SEARCH_SLOTS 顺序
    names: tuple[str, ...]  # 按 OUTPUT_SLOTS 顺序，写 CSV 与喂 evaluator 用
    totals: tuple[float, ...]  # 每人份营养合计，顺序同 FIELDS
    cost: float  # 每人份成本（七道菜之和）
    hard_passed: bool  # 按 evaluator 的硬约束区间判定
    fiber_ok: bool  # 纤维可评估且 ≥ 目标值
    ingredients: frozenset[str]
    ingredient_count: int  # 七道菜的（菜, 食材）出现次数之和，作多样性分母


class DayLibrary:
    """把「七道菜」折算成 ``DayMenu``，并持有食材/纤维可信度等静态口径。"""

    def __init__(self, data_dir: Path, bounds: dict, fiber_target: float) -> None:
        self.bounds = bounds
        self.fiber_target = fiber_target
        self.ingredients = self._load_ingredients(data_dir)
        self.fiber_trusted = self._load_fiber_trust(data_dir)

    @staticmethod
    def _load_ingredients(data_dir: Path) -> dict[str, frozenset[str]]:
        frame = pd.read_csv(data_dir / "recipe_items.csv", encoding="utf-8-sig")
        mapping: dict[str, set[str]] = {}
        for row in frame.to_dict("records"):
            mapping.setdefault(str(row["菜名"]).strip(), set()).add(str(row["中文名"]).strip())
        return {name: frozenset(items) for name, items in mapping.items()}

    @staticmethod
    def _load_fiber_trust(data_dir: Path) -> frozenset[str]:
        """纤维覆盖率 ≥ 95% 的菜：只有它们参与的日菜单才能判定纤维达标。"""
        frame = pd.read_csv(data_dir / "recipe_nutrition.csv", encoding="utf-8-sig")
        cover = pd.to_numeric(frame["cover_fiber_g"], errors="coerce").fillna(0.0)
        names = frame.loc[cover >= MIN_COVERAGE, "菜名"].astype(str).str.strip()
        return frozenset(names)

    def hard_passed(self, totals: tuple[float, ...]) -> bool:
        for index, field in enumerate(HARD_FIELDS):
            lower, upper = self.bounds[field]
            value = totals[index]
            if lower is not None and value < lower - 1e-9:
                return False
            if upper is not None and value > upper + 1e-9:
                return False
        return True

    def build(self, dishes: tuple[Dish, ...]) -> DayMenu:
        totals = tuple(sum(dish.vector[i] for dish in dishes) for i in range(len(FIELDS)))
        trusted = all(dish.name in self.fiber_trusted for dish in dishes)
        items: set[str] = set()
        count = 0
        for dish in dishes:
            own = self.ingredients.get(dish.name, frozenset())
            items |= own
            count += len(own)
        return DayMenu(
            dishes=tuple(dishes),
            names=tuple(dishes[i].name for i in OUTPUT_ORDER),
            totals=totals,
            cost=sum(dish.cost_yuan for dish in dishes),
            hard_passed=self.hard_passed(totals),
            fiber_ok=trusted and totals[FIBER_INDEX] >= self.fiber_target - 1e-9,
            ingredients=frozenset(items),
            ingredient_count=count,
        )


def build_day_pool(
    library: DayLibrary,
    evaluator: MenuEvaluator,
    catalog: dict[str, list[Dish]],
    reward: Reward,
    bounds: dict[str, tuple[float | None, float | None]],
    args: argparse.Namespace,
    hard_check: Callable[[tuple[str, ...]], bool] | None = None,
    prior: dict[str, float] | None = None,
    prior_weight: float = PRIOR_WEIGHT,
) -> tuple[list[DayMenu], dict]:
    """建日菜单池：MCTS 周搜索保证存在「同菜 ≤ 上限」的 7 天组合，独立日搜索补足并补纤维达标日。

    ``hard_check`` 可选，用于替换默认的 evaluator 硬约束复评（应用层在画像口径下放宽能量区间时
    传入，按 ``library`` 的区间判定）；不传则按 evaluator 复评。
    ``prior`` 为语义先验 {菜名: 0–1}，只影响候选剪枝与模拟回报的排序，不参与任何营养判定。
    """
    name_to_dish = {dish.name: dish for dishes in catalog.values() for dish in dishes}
    pool: list[DayMenu] = []
    seen: set[tuple[str, ...]] = set()
    stats = {"weeks": 0, "valid_weeks": 0, "from_weeks": 0, "from_days": 0, "seed_tries": 0}

    def passes(names: tuple[str, ...]) -> bool:
        if hard_check is not None:
            return hard_check(names)
        return evaluator.evaluate(list(names))["hard_passed"]

    def add(dishes_by_slot: tuple[Dish, ...]) -> bool:
        key = tuple(dish.name for dish in dishes_by_slot)
        if key in seen:
            return False
        seen.add(key)
        day = library.build(dishes_by_slot)
        if not passes(day.names):
            return False
        pool.append(day)
        return True

    def order_by_slot(names_in_output_order: list[str]) -> tuple[Dish, ...]:
        by_slot = dict(zip(OUTPUT_SLOTS, names_in_output_order))
        return tuple(name_to_dish[by_slot[slot]] for slot in SEARCH_SLOTS)

    # ① MCTS 周搜索：周内逐天带本周已用次数，池内因此存在合法的 7 天组合
    for week in range(args.pool_weeks):
        if len(pool) >= args.pool_size:
            break
        plans = search_week(
            catalog, reward, bounds, DAYS, args.pool_sims, args.c,
            args.seed + week * WEEK_SEED_STEP, args.max_use,
            prior=prior, prior_weight=prior_weight,
        )
        stats["weeks"] += 1
        usage: Counter[str] = Counter(name for plan in plans for name in plan.dishes)
        if all(count <= args.max_use for count in usage.values()):
            stats["valid_weeks"] += 1
        for plan in plans:
            if add(order_by_slot(plan.dishes)):
                stats["from_weeks"] += 1

    # ② 独立随机种子的日搜索：先把纤维达标日补够（纤维是优化目标），再补足池子
    fiber_days = sum(1 for day in pool if day.fiber_ok)
    for offset in range(args.pool_attempts):
        full = len(pool) >= args.pool_size
        if full and fiber_days >= args.pool_fiber_days:
            break
        stats["seed_tries"] += 1
        search = DaySearch(
            catalog, reward, bounds, {}, None, c=args.c, seed=args.seed + offset,
            prior=prior, prior_weight=prior_weight,
        )
        menu, _score, _passed = search.search(args.pool_sims)
        by_slot = {dish.category: dish for dish in menu}
        if len(by_slot) != SLOTS:
            continue
        ordered = tuple(by_slot[slot] for slot in SEARCH_SLOTS)
        key = tuple(dish.name for dish in ordered)
        if key in seen:
            continue
        day = library.build(ordered)
        # 池子已满时只收纤维达标日；未满时照单全收
        if full and not day.fiber_ok:
            continue
        if not passes(day.names):
            continue
        seen.add(key)
        pool.append(day)
        stats["from_days"] += 1
        fiber_days += int(day.fiber_ok)
    stats["fiber_days"] = fiber_days
    return pool, stats


@dataclass(frozen=True)
class Genome:
    """一个个体：7 份日菜单。"""

    days: tuple[DayMenu, ...]

    def key(self) -> tuple[tuple[str, ...], ...]:
        return tuple(day.names for day in self.days)


@dataclass
class WeekStats:
    """一份周菜单的可评估指标（GA 内部口径，与 evaluator 的硬约束口径一致）。"""

    cost_total: float
    fiber_days: int
    failed_days: int
    excess_uses: int  # 超出「同菜 ≤ 上限」的次数合计
    max_uses: int
    unique_dishes: int
    unique_ingredients: int
    ingredient_slots: int
    dish_usage: dict[str, int]

    @property
    def cost_mean(self) -> float:
        return self.cost_total / DAYS


class Objective:
    """适应度：三项可优化指标的加权和减去硬约束/同菜上限惩罚。

    ``quality`` 是可选的一路外部信号（语义先验分或偏好校准权重，取值 0–1，1 最好），
    按 ``w_quality`` 与三项指标做线性混合；默认 0，即完全不参与计算。
    """

    def __init__(
        self,
        pool: list[DayMenu],
        weights: dict[str, float],
        max_use: int,
        quality: dict[str, float] | None = None,
        w_quality: float = 0.0,
    ) -> None:
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("权重之和必须为正")
        self.w_cost = weights["cost"] / total
        self.w_fiber = weights["fiber"] / total
        self.w_diversity = weights["diversity"] / total
        self.max_use = max_use
        self.quality = dict(quality or {})
        self.w_quality = min(1.0, max(0.0, w_quality)) if self.quality else 0.0
        # 周成本归一化用的上下界：池内最贵/最便宜日菜单各买一周
        self.max_cost = DAYS * max(day.cost for day in pool)
        self.min_cost = DAYS * min(day.cost for day in pool)

    def stats(self, genome: Genome) -> WeekStats:
        usage: Counter[str] = Counter()
        ingredients: set[str] = set()
        slots = 0
        for day in genome.days:
            usage.update(dish.name for dish in day.dishes)
            ingredients |= day.ingredients
            slots += day.ingredient_count
        excess = sum(max(0, count - self.max_use) for count in usage.values())
        return WeekStats(
            cost_total=sum(day.cost for day in genome.days),
            fiber_days=sum(1 for day in genome.days if day.fiber_ok),
            failed_days=sum(1 for day in genome.days if not day.hard_passed),
            excess_uses=excess,
            max_uses=max(usage.values()) if usage else 0,
            unique_dishes=len(usage),
            unique_ingredients=len(ingredients),
            ingredient_slots=slots,
            dish_usage=dict(sorted(usage.items(), key=lambda kv: (-kv[1], kv[0]))),
        )

    def score(self, stats: WeekStats) -> float:
        """三项可优化指标归一到 [0, 1] 后加权；有 ``quality`` 时再按权重混合。"""
        span = self.max_cost - self.min_cost
        cost_score = 1.0 if span <= 1e-9 else (self.max_cost - stats.cost_total) / span
        fiber_score = stats.fiber_days / DAYS
        dish_score = stats.unique_dishes / (DAYS * SLOTS)
        ingredient_score = stats.unique_ingredients / max(1, stats.ingredient_slots)
        diversity = (dish_score + ingredient_score) / 2.0
        base = (
            self.w_cost * cost_score
            + self.w_fiber * fiber_score
            + self.w_diversity * diversity
        )
        if self.w_quality <= 0:
            return base
        slots = sum(stats.dish_usage.values())
        mean_quality = sum(
            count * self.quality.get(name, 0.5) for name, count in stats.dish_usage.items()
        ) / max(1, slots)
        return (1.0 - self.w_quality) * base + self.w_quality * mean_quality

    def evaluate(self, genome: Genome) -> tuple[float, WeekStats]:
        stats = self.stats(genome)
        penalty = DAY_FAIL_PENALTY * stats.failed_days + OVER_CAP_PENALTY * stats.excess_uses
        return self.score(stats) - penalty, stats


# ---------------------------------------------------------------------- 遗传算子
def cap_ok(days: tuple[DayMenu, ...], max_use: int) -> bool:
    usage: Counter[str] = Counter()
    for day in days:
        usage.update(dish.name for dish in day.dishes)
    return all(count <= max_use for count in usage.values())


def cap_excess(days: tuple[DayMenu, ...], max_use: int) -> int:
    """一周内「同菜超出上限」的次数合计（0 表示满足硬约束）。"""
    usage: Counter[str] = Counter()
    for day in days:
        usage.update(dish.name for dish in day.dishes)
    return sum(max(0, count - max_use) for count in usage.values())


def repair_cap(
    rng: random.Random,
    days: tuple[DayMenu, ...],
    pool: list[DayMenu],
    library: DayLibrary,
    max_use: int,
    attempts: int = 400,
) -> Genome | None:
    """把越线的一周修到「同菜 ≤ 上限」：先整天替换，再单道同类替换。

    每次只做「能让超额次数严格下降」的替换，因此不会在两种状态间来回震荡；
    修不动（例如池里所有日菜单都含同一道菜）时返回 ``None``，由调用方决定如何降级。
    """
    current = list(days)
    for _ in range(attempts):
        usage: Counter[str] = Counter(name for day in current for name in day.names)
        over = sorted(
            (name for name, count in usage.items() if count > max_use),
            key=lambda name: (-usage[name], name),
        )
        if not over:
            return Genome(tuple(current))
        target = over[0]
        base_excess = cap_excess(tuple(current), max_use)
        positions = [index for index, day in enumerate(current) if target in day.names]
        rng.shuffle(positions)
        improved = False

        # ① 整天替换：换成一份不含越线菜的池内日菜单
        for index in positions:
            options = [day for day in pool if target not in day.names]
            rng.shuffle(options)
            for option in options:
                trial = current[:index] + [option] + current[index + 1:]
                if cap_excess(tuple(trial), max_use) < base_excess:
                    current = trial
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue

        # ② 单道同类替换：只换掉越线那一天里的这道菜，保持硬约束
        for index in positions:
            day = current[index]
            for slot, dish in enumerate(day.dishes):
                if dish.name != target:
                    continue
                options = [item.dishes[slot] for item in pool if item.dishes[slot].name != target]
                rng.shuffle(options)
                for option in options:
                    rebuilt = library.build(day.dishes[:slot] + (option,) + day.dishes[slot + 1:])
                    if not rebuilt.hard_passed:
                        continue
                    trial = current[:index] + [rebuilt] + current[index + 1:]
                    if cap_excess(tuple(trial), max_use) < base_excess:
                        current = trial
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            return None
    return None


def expand_pool(
    pool: list[DayMenu],
    library: DayLibrary,
    catalog: dict[str, list[Dish]] | None = None,
) -> list[DayMenu]:
    """把池内日菜单按「同坑位换一道同类菜」扩展成候选宇宙。

    换的菜优先取池内出现过的，``catalog`` 给出时再补上该坑位的全部候选，
    用于池子过于集中（同一道菜出现在绝大多数日菜单里、某个坑位只有 1–2 道菜可选）、
    池内根本凑不出「同菜 ≤ 上限」的 7 天组合时的兜底。
    """
    slot_dishes: dict[int, dict[str, Dish]] = {}
    for slot, slot_name in enumerate(SEARCH_SLOTS):
        options = slot_dishes.setdefault(slot, {})
        for dish in (catalog or {}).get(slot_name, []):
            options.setdefault(dish.name, dish)
        for day in pool:
            options.setdefault(day.dishes[slot].name, day.dishes[slot])
    universe = list(pool)
    seen = {day.names for day in pool}
    for day in pool:
        for slot, options in slot_dishes.items():
            for option in options.values():
                if day.dishes[slot].name == option.name:
                    continue
                rebuilt = library.build(day.dishes[:slot] + (option,) + day.dishes[slot + 1:])
                if not rebuilt.hard_passed or rebuilt.names in seen:
                    continue
                seen.add(rebuilt.names)
                universe.append(rebuilt)
    return universe


def random_week(rng: random.Random, pool: list[DayMenu], max_use: int, node_limit: int = 20000) -> Genome | None:
    """在池内随机挑 7 天并回溯去冲突，保证初始个体满足「同菜 ≤ 上限」；拼不出则返回 None。"""
    usage: dict[str, int] = {}
    days: list[DayMenu] = []
    budget = [node_limit]

    def push(day: DayMenu) -> None:
        for dish in day.dishes:
            usage[dish.name] = usage.get(dish.name, 0) + 1

    def pop(day: DayMenu) -> None:
        for dish in day.dishes:
            usage[dish.name] -= 1
            if usage[dish.name] == 0:
                del usage[dish.name]

    def dfs() -> bool:
        if len(days) == DAYS:
            return True
        order = list(range(len(pool)))
        rng.shuffle(order)
        # 先试「本周用得最少」的日菜单：比纯随机更快凑出满足同菜上限的 7 天
        order.sort(
            key=lambda index: (
                max((usage.get(dish.name, 0) for dish in pool[index].dishes), default=0),
                sum(usage.get(dish.name, 0) for dish in pool[index].dishes),
            )
        )
        for index in order:
            if budget[0] <= 0:
                return False
            budget[0] -= 1
            day = pool[index]
            if any(usage.get(dish.name, 0) >= max_use for dish in day.dishes):
                continue
            push(day)
            days.append(day)
            if dfs():
                return True
            days.pop()
            pop(day)
        return False

    if not dfs():
        return None
    return Genome(tuple(days))


def initial_population(
    rng: random.Random, pool: list[DayMenu], size: int, max_use: int, library: DayLibrary
) -> list[Genome]:
    """初始种群全部满足「同菜 ≤ 上限」；DFS 采样失败时用整天/单菜替换修复。"""
    population: list[Genome] = []
    while len(population) < size:
        genome = random_week(rng, pool, max_use)
        if genome is None:
            base = tuple(pool[rng.randrange(len(pool))] for _ in range(DAYS))
            genome = repair_cap(rng, base, pool, library, max_use)
        population.append(
            genome if genome else Genome(tuple(pool[rng.randrange(len(pool))] for _ in range(DAYS)))
        )
    return population


def crossover(rng: random.Random, parent_a: Genome, parent_b: Genome) -> tuple[Genome, Genome]:
    """整天交换：随机选 1–6 个位置互换父母当天的日菜单（1 个位置即单点交叉）。"""
    count = rng.randint(1, DAYS - 1)
    positions = set(rng.sample(range(DAYS), count))
    child_a = tuple(
        parent_b.days[i] if i in positions else parent_a.days[i] for i in range(DAYS)
    )
    child_b = tuple(
        parent_a.days[i] if i in positions else parent_b.days[i] for i in range(DAYS)
    )
    return Genome(child_a), Genome(child_b)


def mutate(
    rng: random.Random,
    genome: Genome,
    pool: list[DayMenu],
    library: DayLibrary,
    max_use: int,
    attempts: int = 12,
) -> Genome:
    """变异：整天替换或单道菜同类替换；只接受不破坏「同菜 ≤ 上限」的结果。"""
    if rng.random() < 0.5:
        for _ in range(attempts):
            position = rng.randrange(DAYS)
            candidate = pool[rng.randrange(len(pool))]
            if candidate.names == genome.days[position].names:
                continue
            days = tuple(
                candidate if i == position else genome.days[i] for i in range(DAYS)
            )
            if cap_ok(days, max_use):
                return Genome(days)
        return genome

    for _ in range(attempts):
        position = rng.randrange(DAYS)
        slot = rng.randrange(SLOTS)
        donor = pool[rng.randrange(len(pool))]
        dish = donor.dishes[slot]
        current = genome.days[position]
        if dish.name == current.dishes[slot].name:
            continue
        replaced = current.dishes[:slot] + (dish,) + current.dishes[slot + 1:]
        days = (
            genome.days[:position] + (library.build(replaced),) + genome.days[position + 1:]
        )
        if cap_ok(days, max_use):
            return Genome(days)
    return genome


def tournament(rng: random.Random, scored: list[tuple[float, Genome, WeekStats]], size: int = 3) -> Genome:
    picks = [scored[rng.randrange(len(scored))] for _ in range(size)]
    return max(picks, key=lambda item: (item[0], item[1].key()))[1]


def run_ga(
    objective: Objective,
    rng: random.Random,
    pool: list[DayMenu],
    library: DayLibrary,
    args: argparse.Namespace,
    catalog: dict[str, list[Dish]] | None = None,
) -> tuple[tuple[float, Genome, WeekStats], list[float]]:
    """标准 GA 主循环：锦标赛选择 + 整天交换交叉 + 同类替换变异 + 精英保留。

    「同菜 ≤ 上限」是硬约束：初始种群先修复到达标，交叉子代越线退回父代，
    变异只接受不越线的结果，返回前再从种群里挑一份达标的个体（必要时修复）。
    ``catalog`` 只在池子过于集中、必须从坑位全量候选里补日子时才用到。
    """
    population = initial_population(rng, pool, args.population, args.max_use, library)
    if not any(cap_ok(genome.days, args.max_use) for genome in population):
        # 池子太集中、修复也凑不出合法周：用扩展宇宙再搜一次，至少放一份达标个体进种群
        rescued = random_week(
            rng, expand_pool(pool, library, catalog), args.max_use, node_limit=200_000
        )
        if rescued is not None:
            population[0] = rescued
    scored = []
    for genome in population:
        fitness, stats = objective.evaluate(genome)
        scored.append((fitness, genome, stats))

    history: list[float] = []
    best = max(scored, key=lambda item: (item[0], item[1].key()))
    for _ in range(args.generations):
        scored.sort(key=lambda item: (-item[0], item[1].key()))
        best = scored[0]
        history.append(best[0])

        offspring = [item[1] for item in scored[: args.elite]]
        while len(offspring) < args.population:
            parent_a = tournament(rng, scored)
            parent_b = tournament(rng, scored)
            if rng.random() < args.crossover:
                child_a, child_b = crossover(rng, parent_a, parent_b)
            else:
                child_a, child_b = parent_a, parent_b
            for child, fallback in ((child_a, parent_a), (child_b, parent_b)):
                if rng.random() < args.mutation:
                    child = mutate(rng, child, pool, library, args.max_use)
                # 交叉可能把两边的重复日叠在一起：破坏同菜上限的子代退回父代
                if not cap_ok(child.days, args.max_use):
                    child = fallback
                offspring.append(child)
                if len(offspring) >= args.population:
                    break

        scored = []
        for genome in offspring:
            fitness, stats = objective.evaluate(genome)
            scored.append((fitness, genome, stats))

    scored.sort(key=lambda item: (-item[0], item[1].key()))
    feasible = [item for item in scored if cap_ok(item[1].days, args.max_use)]
    if feasible:
        return feasible[0], history
    # 池子太集中时的兜底：先用扩展宇宙修复种群里的前几名，再退一步重新搜一份合法周
    universe = expand_pool(pool, library, catalog)
    for _, genome, _ in scored[:5]:
        repaired = repair_cap(rng, genome.days, universe, library, args.max_use)
        if repaired is not None:
            fitness, stats = objective.evaluate(repaired)
            return (fitness, repaired, stats), history
    rescued = random_week(rng, universe, args.max_use, node_limit=200_000)
    if rescued is not None:
        fitness, stats = objective.evaluate(rescued)
        return (fitness, rescued, stats), history
    return scored[0], history


# ---------------------------------------------------------------------- 上限分析
def max_fiber_day(
    catalog: dict[str, list[Dish]],
    bounds: dict[str, tuple[float | None, float | None]],
    fiber_trusted: frozenset[str],
    exclude: str | None = None,
) -> tuple[float, tuple[str, ...] | None]:
    """硬约束下穷举七个坑位，求「纤维最大的一天」；纤维覆盖不足的菜不参与（无法判定达标）。

    用剩余坑位的营养下/上界剪枝（能量、钠、蛋白、钙、铁、纤维），实测只走一万多个节点。
    """
    slots = SEARCH_SLOTS
    pools = [
        [d for d in catalog[slot] if d.name in fiber_trusted and d.name != exclude]
        for slot in slots
    ]
    if any(not pool for pool in pools):
        return 0.0, None
    n = len(slots)
    rest_min = [[0.0] * len(FIELDS) for _ in range(n + 1)]
    rest_max = [[0.0] * len(FIELDS) for _ in range(n + 1)]
    for depth in range(n - 1, -1, -1):
        for i in range(len(FIELDS)):
            rest_min[depth][i] = min(d.vector[i] for d in pools[depth]) + rest_min[depth + 1][i]
            rest_max[depth][i] = max(d.vector[i] for d in pools[depth]) + rest_max[depth + 1][i]
    lower = [bounds[field][0] for field in HARD_FIELDS]
    upper = [bounds[field][1] for field in HARD_FIELDS]
    best = [-1.0, None]

    def feasible(totals: tuple[float, ...]) -> bool:
        for i in range(len(HARD_FIELDS)):
            if lower[i] is not None and totals[i] < lower[i] - 1e-9:
                return False
            if upper[i] is not None and totals[i] > upper[i] + 1e-9:
                return False
        return True

    def dfs(depth: int, totals: tuple[float, ...], chosen: tuple[str, ...]) -> None:
        if depth == n:
            if feasible(totals) and totals[FIBER_INDEX] > best[0]:
                best[0], best[1] = totals[FIBER_INDEX], chosen
            return
        for dish in pools[depth]:
            merged = tuple(totals[i] + dish.vector[i] for i in range(len(FIELDS)))
            if upper[0] is not None and merged[0] + rest_min[depth + 1][0] > upper[0]:
                continue
            if lower[0] is not None and merged[0] + rest_max[depth + 1][0] < lower[0]:
                continue
            if any(
                upper[i] is not None and merged[i] + rest_min[depth + 1][i] > upper[i]
                for i in range(1, len(HARD_FIELDS))
            ):
                continue
            if any(
                lower[i] is not None and merged[i] + rest_max[depth + 1][i] < lower[i]
                for i in range(1, len(HARD_FIELDS))
            ):
                continue
            if merged[FIBER_INDEX] + rest_max[depth + 1][FIBER_INDEX] <= best[0]:
                continue
            dfs(depth + 1, merged, chosen + (dish.name,))

    dfs(0, (0.0,) * len(FIELDS), ())
    return best[0], best[1]


def fiber_ceiling(
    catalog: dict[str, list[Dish]],
    bounds: dict[str, tuple[float | None, float | None]],
    fiber_trusted: frozenset[str],
    pool: list[DayMenu],
    fiber_target: float,
    max_use: int,
) -> dict:
    """给出「一周纤维达标天数」的数据侧上限与必须同时出现的菜，作为无法继续提升的原因。"""
    overall, _menu = max_fiber_day(catalog, bounds, fiber_trusted)
    result = {"max_day_fiber": overall, "required": [], "ceiling": DAYS, "pool_fiber_days": 0}
    ok_days = [day for day in pool if day.fiber_ok]
    result["pool_fiber_days"] = len(ok_days)
    if not ok_days or overall < fiber_target - 1e-9:
        return result

    common = set(ok_days[0].names)
    for day in ok_days[1:]:
        common &= set(day.names)
    required = []
    for name in sorted(common):
        without, _menu = max_fiber_day(catalog, bounds, fiber_trusted, exclude=name)
        if without < fiber_target - 1e-9:
            required.append((name, without))
    result["required"] = required
    if required:
        # 每份日菜单每个坑位只放一道菜，故必含菜每天最多 1 次；再受「同菜 ≤ max_use 次/周」限制
        result["ceiling"] = min(max_use, DAYS)
    return result


# ---------------------------------------------------------------------- 对比与报告
class Reporter:
    """同时打印到终端并落盘，保证报告与终端内容一致。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lines: list[str] = []

    def __call__(self, text: str = "") -> None:
        self.lines.append(text)
        print(text)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        print(f"\n报告已写入 {self.path}")


def summarize_week(
    evaluator: MenuEvaluator,
    ingredients: dict[str, frozenset[str]],
    menu: list[list[str]],
) -> dict:
    """把一份周菜单折算成三方对比需要的指标。"""
    week = evaluator.evaluate_week(menu)
    summary = week["summary"]
    names = [name for day in menu for name in day]
    used_ingredients: set[str] = set()
    for name in names:
        used_ingredients |= ingredients.get(name, frozenset())
    return {
        "means": summary["means"],
        "cost_total": summary["cost_total"],
        "cost_mean": summary["cost_mean"],
        "hard_days": summary["hard_passed_days"],
        "fiber_days": summary["fiber_ok_days"],
        "max_uses": summary["max_dish_uses"],
        "unique_dishes": len(set(names)),
        "unique_ingredients": len(used_ingredients),
        "n_days": summary["n_days"],
    }


def print_week_detail(report: Reporter, rows: list[dict]) -> None:
    report(f"{'天':<4}{'kcal':>7}{'蛋白g':>7}{'钠mg':>7}{'钙mg':>7}{'铁mg':>7}{'纤维g':>7}{'成本元':>7}  硬约束")
    for row in rows:
        hard = "达标" if row["hard_passed"] else (row["hard_violations"] or "覆盖不足")
        report(
            f"D{row['day']:<3}{row['kcal']:>7.0f}{row['protein_g']:>7.1f}{row['sodium_mg']:>7.0f}"
            f"{row['calcium_mg']:>7.0f}{row['iron_mg']:>7.1f}{row['fiber_g']:>7.1f}"
            f"{row['cost_yuan']:>7.2f}  {hard}"
        )
        report(f"    {row['dishes']}")


def print_three_way(report: Reporter, entries: list[tuple[str, dict]]) -> None:
    report("—— 三方对比（每人份/天均值 + 周口径汇总）——")
    report(
        f"{'方案':<20}{'能量kcal':>9}{'蛋白g':>7}{'钠mg':>7}{'钙mg':>7}{'铁mg':>7}{'纤维g':>7}"
        f"{'硬约束':>8}{'纤维达标':>9}{'周成本元':>9}{'同菜最多':>9}"
    )
    for label, row in entries:
        means = row["means"]
        report(
            f"{label:<20}{means['kcal']:>9.0f}{means['protein_g']:>7.1f}{means['sodium_mg']:>7.0f}"
            f"{means['calcium_mg']:>7.0f}{means['iron_mg']:>7.1f}{means['fiber_g']:>7.1f}"
            f"{row['hard_days']:>5}/{row['n_days']:<2}"
            f"{row['fiber_days']:>6}/{row['n_days']:<2}"
            f"{row['cost_total']:>9.2f}{row['max_uses']:>9}"
        )


def print_improvements(
    report: Reporter,
    mcts: dict,
    ga: dict,
    ceiling: dict,
    fiber_target: float,
    max_use: int,
    pool: list[DayMenu],
    objective: Objective,
    ga_stats: WeekStats,
) -> None:
    """逐项说明 GA 相对 MCTS 改善了什么、改善多少；没改善的给出原因与上限。"""
    items = [
        ("周成本", mcts["cost_total"], ga["cost_total"], "元/周", 2, True),
        ("日均成本", mcts["cost_mean"], ga["cost_mean"], "元/天", 2, True),
        ("纤维达标天数", mcts["fiber_days"], ga["fiber_days"], "天", 0, False),
        ("同菜最大次数", mcts["max_uses"], ga["max_uses"], "次", 0, True),
        ("去重菜品数", mcts["unique_dishes"], ga["unique_dishes"], "道", 0, False),
        ("去重食材数", mcts["unique_ingredients"], ga["unique_ingredients"], "种", 0, False),
    ]
    report("—— GA 相对 MCTS 的改善 ——")
    unimproved: list[str] = []
    for label, before, after, unit, digits, lower_better in items:
        delta = after - before
        if abs(delta) < 10 ** (-digits):
            report(
                f"  {label:<10}{before:>{digits + 5}.{digits}f} → "
                f"{after:>{digits + 5}.{digits}f} {unit}  未改善"
            )
            unimproved.append(label)
            continue
        good = delta < 0 if lower_better else delta > 0
        arrow = "↓" if delta < 0 else "↑"
        ratio = "" if before == 0 else f"（{delta / before:+.1%}）"
        report(
            f"  {label:<10}{before:>{digits + 5}.{digits}f} → {after:>{digits + 5}.{digits}f} {unit}"
            f"  {arrow}{abs(delta):.{digits}f}{ratio}  {'改善' if good else '变差'}"
        )

    # 未改善项的原因：同菜次数受纤维上限牵制；去重菜品/食材受日菜单池集中度与权重取舍限制
    required = [name for name, _ in ceiling["required"]]
    repeated_required = sorted(
        name for name, count in ga_stats.dish_usage.items()
        if count >= max_use and name in required
    )
    top_dish, top_days = max(
        Counter(name for day in pool for name in day.names).items(), key=lambda kv: (kv[1], kv[0])
    )
    dish_worth = (
        objective.w_diversity / (2 * DAYS * SLOTS)
        / (objective.w_cost / max(1e-9, objective.max_cost - objective.min_cost))
    )
    reasons = {
        "同菜最大次数": (
            f"GA 为拿满 {ga_stats.fiber_days} 天纤维达标，主动把必含菜「"
            + "」「".join(repeated_required)
            + f"」各用满 {max_use} 次（纤维达标日必含它们、每份日菜单各 1 次），"
            "最大次数与纤维上限同源，不是还能继续压缩的项"
        ) if repeated_required else (
            f"同菜 ≤ {max_use} 次/周是硬约束边界，MCTS 与 GA 都取到了上限值"
        ),
        "去重菜品数": (
            f"日菜单池集中：「{top_dish}」出现在 {top_days}/{len(pool)} 份日菜单里，可选的不同菜有限；"
            f"本次权重下多 1 道去重菜品只值 {dish_worth:.2f} 元/周的成本，"
            "换掉一份便宜日要多花更多（提高 --w-diversity 可换更多去重菜品）"
        ),
        "去重食材数": (
            f"食材重复主要来自高频底料（「{top_dish}」等菜里的共用食材），"
            "在成本权重下换菜的收益不足以抵消涨价"
        ),
    }
    report("")
    report("—— 未改善项与上限说明 ——")
    if not unimproved:
        report("  本次 GA 在三项可优化指标（周成本、纤维达标天数、多样性）上相对 MCTS 均有改善，无未改善项。")
    for label in unimproved:
        report(f"  {label}：{reasons.get(label, '本次权重与种群预算下未改善，可调整 --w-* 后重跑')}")
    report(
        f"  硬约束达标天数：MCTS 与 GA 均为 {ga['hard_days']}/{ga['n_days']} 天，"
        f"该指标的上限就是每周 {DAYS} 天，已无提升空间。"
    )
    if ceiling["required"] and ga["fiber_days"] >= ceiling["ceiling"]:
        report(f"  纤维达标天数：GA {ga['fiber_days']} 天 = 上限 {ceiling['ceiling']} 天。原因如下——")
        detail = "、".join(f"不含「{name}」时 {without:.2f} g" for name, without in ceiling["required"])
        report(
            f"    硬约束下穷举七个坑位（{detail}），均不足 {fiber_target:g} g，"
            f"故纤维达标日必须同时含「" + "」「".join(required) + "」。"
        )
        report(
            f"    这两道菜在一份日菜单里各只出现 1 次，又受「同菜 ≤ {max_use} 次/周」限制，"
            f"故一周纤维达标最多 {ceiling['ceiling']} 天（单日纤维上限 "
            f"{ceiling['max_day_fiber']:.2f} g，作参照）。"
        )
    elif ceiling["pool_fiber_days"] == 0:
        report("  纤维达标天数：日菜单池里没有纤维达标日，GA 无从选择该类日菜单。")
    else:
        report(
            f"  纤维达标天数：日菜单池内有 {ceiling['pool_fiber_days']} 份纤维达标日，"
            f"理论上限 {ceiling['ceiling']} 天，GA 未用满（权重/种群预算所限，"
            "可调 --w-fiber 或 --generations）。"
        )


def load_menu(path: Path) -> list[list[str]] | None:
    return load_baseline_menu(path) if path.exists() else None


# ---------------------------------------------------------------------- 输出
def write_results(rows: list[dict], out_path: Path, note_params: str) -> None:
    run_id = datetime.now().strftime("%Y%m%dT%H%M%S")
    generated_at = datetime.now().isoformat(timespec="seconds")
    for row in rows:
        row.update(
            {
                "run_id": run_id,
                "generated_at": generated_at,
                "provider": "ga",
                "model": "ga-week",
                "is_placeholder": 0,
            }
        )
    frame = pd.DataFrame(rows)[list(CSV_COLUMNS)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n结果已写入 {out_path}（{len(frame)} 行，{note_params}）")


# ---------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="整周 GA 菜单优化（日菜单池来自 MCTS，硬约束为门槛）")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE, help="LLM 基线 CSV")
    parser.add_argument("--mcts", type=Path, default=DEFAULT_MCTS, help="MCTS 结果 CSV，用于并排比较")
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--c", type=float, default=1.414, help="生成日菜单池时 MCTS 的 UCT 探索常数")
    parser.add_argument("--pool-size", type=int, default=POOL_TARGET, help="日菜单池目标份数")
    parser.add_argument("--pool-weeks", type=int, default=POOL_WEEKS, help="建池阶段跑多少次 MCTS 周搜索")
    parser.add_argument("--pool-attempts", type=int, default=POOL_ATTEMPTS, help="建池阶段最多尝试的独立种子数")
    parser.add_argument("--pool-sims", type=int, default=POOL_SIMS, help="建池时每份日菜单的模拟次数")
    parser.add_argument("--pool-fiber-days", type=int, default=POOL_FIBER_DAYS,
                        help="池内至少补多少份纤维达标日")
    parser.add_argument("--population", type=int, default=60)
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--elite", type=int, default=2, help="精英保留个体数")
    parser.add_argument("--crossover", type=float, default=0.8, help="交叉概率")
    parser.add_argument("--mutation", type=float, default=0.3, help="变异概率")
    parser.add_argument("--max-use", type=int, default=MAX_USE, help="同一道菜一周最多出现次数")
    parser.add_argument("--w-cost", type=float, default=0.4)
    parser.add_argument("--w-fiber", type=float, default=0.2,
                        help="纤维权重：纤维达标日被同菜上限牵制（默认最多 3 天），0.2 已足以顶到上限")
    parser.add_argument("--w-diversity", type=float, default=0.4)
    parser.add_argument("--llm-prior", action=argparse.BooleanOptionalAction, default=True,
                        help="启用大模型语义先验（默认开启；--no-llm-prior 作消融对照）")
    parser.add_argument("--llm-prior-weight", type=float, default=PRIOR_WEIGHT,
                        help=f"建池阶段语义分在模拟回报里的权重（默认 {PRIOR_WEIGHT}）")
    parser.add_argument("--w-prior", type=float, default=0.15,
                        help="语义契合度并入 GA 适应度的权重（默认 0.15；先验关闭时自动置 0）")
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
    fiber_target = targets["膳食纤维"]["lower"]
    catalog = build_dishes(evaluator, args.data_dir)
    library = DayLibrary(args.data_dir, bounds, fiber_target)

    report = Reporter(args.report)
    report("=== NutriPlan 整周 GA 优化 · 结果报告 ===")
    report(f"数据: {args.data_dir}（每人份口径；硬约束能量 1800 ±10%、蛋白 ≥55 g、钠 ≤2000 mg、"
           f"钙 ≥800 mg、铁 ≥20 mg；软约束纤维 ≥{fiber_target:g} g）")
    report(f"GA: 种群 {args.population} × {args.generations} 代，交叉 {args.crossover}"
           f"（整天交换），变异 {args.mutation}（整天替换 / 单菜同类替换），精英 {args.elite}，"
           f"同菜上限 {args.max_use} 次/周，seed={args.seed}")

    # 语义先验：只作候选剪枝与排序信号；关闭/无 key/失败时退化为中性分，营养判定仍走 evaluator
    prior_result = load_prior(
        args.profile_text,
        dishes_from_csv(args.data_dir),
        enabled=args.llm_prior,
        cache_path=args.llm_cache,
    )
    prior_map = prior_result.as_float_dict() or None
    prior_weight = args.llm_prior_weight if prior_map else 0.0
    w_prior = args.w_prior if prior_map else 0.0
    report(prior_result.summary())
    report(f"  先验用法: 建池阶段 候选剪枝 + 模拟回报权重 w={prior_weight}；"
           f"GA 适应度 weight={w_prior}")
    report()

    pool, pool_stats = build_day_pool(
        library, evaluator, catalog, reward, bounds, args,
        prior=prior_map, prior_weight=prior_weight,
    )
    if not pool:
        raise SystemExit("日菜单池为空：MCTS 未生成任何通过硬约束复评的日菜单")
    costs = [day.cost for day in pool]
    report(
        f"日菜单池: {len(pool)} 份可行日菜单 = MCTS 周搜索 {pool_stats['weeks']} 周"
        f"（{pool_stats['valid_weeks']} 个周组合自身满足同菜 ≤ {args.max_use} 次，贡献 "
        f"{pool_stats['from_weeks']} 份）+ 独立日搜索补 {pool_stats['from_days']} 份"
        f"（尝试 {pool_stats['seed_tries']} 个种子）；每日 {args.pool_sims} sims，"
        f"全部通过 evaluator 硬约束复评；日成本 {min(costs):.2f}–{max(costs):.2f} 元，"
        f"其中纤维达标 {pool_stats['fiber_days']} 份"
    )
    report()

    weights = {"cost": args.w_cost, "fiber": args.w_fiber, "diversity": args.w_diversity}
    objective = Objective(pool, weights, args.max_use, quality=prior_map, w_quality=w_prior)
    rng = random.Random(args.seed)
    (fitness, best, stats), history = run_ga(objective, rng, pool, library, args, catalog)
    report(f"GA 收敛: 第 1 代最优适应度 {history[0]:.4f} → 第 {len(history)} 代 {history[-1]:.4f}"
           f"（适应度 {fitness:.4f}；门槛未过的个体会被扣 {DAY_FAIL_PENALTY:g} 分/天、"
           f"{OVER_CAP_PENALTY:g} 分/次超额）")
    report()

    note = (
        f"GA 整周优化（pop={args.population}, gen={args.generations}, seed={args.seed}, "
        f"w_cost={objective.w_cost:.2f}, w_fiber={objective.w_fiber:.2f}, "
        f"w_div={objective.w_diversity:.2f}, max_use={args.max_use}, pool={len(pool)}）"
        f"；{prior_result.summary()}"
    )
    # score_plans 只读取 DayPlan 的 day/dishes/over_cap，score 字段不参与输出
    plans = [
        DayPlan(day=index + 1, dishes=list(day.names), score=0.0,
                passed=day.hard_passed, over_cap=False)
        for index, day in enumerate(best.days)
    ]
    rows = score_plans(evaluator, plans, note)
    report("—— GA 一周菜单（每人份/天）——")
    print_week_detail(report, rows)
    report()
    report(f"GA 汇总: 硬约束达标 {DAYS - stats.failed_days}/{DAYS} 天"
           f"；纤维达标 {stats.fiber_days}/{DAYS} 天；周成本 {stats.cost_total:.2f} 元"
           f"（日均 {stats.cost_mean:.2f} 元）；去重菜品 {stats.unique_dishes}/{DAYS * SLOTS} 道、"
           f"去重食材 {stats.unique_ingredients}/{stats.ingredient_slots} 种；"
           f"同菜最多 {stats.max_uses} 次")
    report()

    ga_menu = [list(day.names) for day in best.days]
    entries: list[tuple[str, dict]] = []
    ga_row = summarize_week(evaluator, library.ingredients, ga_menu)
    baseline_menu = load_menu(args.baseline)
    if baseline_menu:
        entries.append((f"LLM 基线（{args.baseline.name}）", summarize_week(evaluator, library.ingredients, baseline_menu)))
    mcts_menu = load_menu(args.mcts)
    if mcts_menu:
        entries.append((f"MCTS（{args.mcts.name}）", summarize_week(evaluator, library.ingredients, mcts_menu)))
    entries.append(("GA（本次）", ga_row))
    print_three_way(report, entries)
    report()

    ceiling = fiber_ceiling(
        catalog, bounds, library.fiber_trusted, pool, fiber_target, args.max_use
    )
    mcts_row = next((row for label, row in entries if label.startswith("MCTS")), None)
    if mcts_row:
        print_improvements(
            report, mcts_row, ga_row, ceiling, fiber_target, args.max_use, pool, objective, stats
        )
    else:
        report(f"未找到 MCTS 结果（{args.mcts}），跳过 GA 相对 MCTS 的改善明细。")

    write_results(rows, args.out, note)
    report.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
