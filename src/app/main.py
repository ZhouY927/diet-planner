"""应用层：FastAPI 服务与单页前端。

职责
----
把已经稳定的三个能力模块拼成一个可用系统，本模块只做编排、校验与呈现，不重写算法：

- ``src/kg/reasoning.py``：按画像做多跳推理，给出「可推荐 / 硬性排除 + 证据路径」；
- ``src/search/mcts.py``：按天搜索日菜单（七个坑位）；
- ``src/search/ga.py``：整周方案（日菜单池 + GA 优化）；
- ``src/constraints/evaluator.py``：每人份营养口径与硬/软约束判定（唯一的达标权威）。

编排口径（每一步都写进响应的 ``relaxations``，不静默放宽）：

1. **硬性排除**：KG 的 ``tag_exclusion``（过敏 / 素食）一律不进候选。
2. **按份营养素上限**：KG 的 ``nutrient_cap``（如减脂的脂肪供能比）默认也排除；只有当某个坑位
   候选少于 ``SLOT_MIN_CANDIDATES`` 道、日菜单无法凑齐时，才纳入这部分菜并明确标注。
3. **能量区间**：若该画像候选菜的单日能量上限（各坑位上限之和）低于 1800±10% 的下限，
   说明数据侧不可达（例如全素食候选上限仅 1605 kcal），此时把搜索用的能量下限下调一个
   目标能量容差，报告仍按 evaluator 的 1800±10% 判定并给出每日缺口。
4. **预算 / 口味**：预算用于裁剪日菜单池（不足则逐级放宽并标注）；口味作为日菜单池的
   偏好排序与裁剪依据，最终由 GA 在成本/纤维/多样性上折中。

运行::

    uvicorn src.app.main:app --reload
    # 浏览器打开 http://127.0.0.1:8000
"""

from __future__ import annotations

import copy
import json
import random
import sys
import threading
import time
from argparse import Namespace
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from constraints.evaluator import ENERGY_TOLERANCE, MenuEvaluator  # noqa: E402
from kg.reasoning import Profile, default_engine  # noqa: E402
from search.ga import DayLibrary, Objective, build_day_pool, run_ga  # noqa: E402
from search.mcts import FIELDS, MAX_USE, OUTPUT_SLOTS, SEARCH_SLOTS, Reward, build_dishes  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "processed"
STATIC_DIR = Path(__file__).resolve().parent / "static"

# 坑位候选少于该数量时，纳入「仅因按份 nutrients 上限被排除」的菜，否则日菜单大概率凑不齐
SLOT_MIN_CANDIDATES = 6
# 日菜单池下限：GA 要在 7 天里保证「同菜 ≤ 3 次」，池内少于这个数就没有多样性可挑
MIN_POOL_DAYS = 14
# 单次 /plan 的搜索预算（约 2–3 秒；GA 本身不到 1 秒，其余是建池的 MCTS）
POOL_ARGS = {
    "pool_size": 21,
    "pool_weeks": 3,
    "pool_attempts": 90,
    "pool_sims": 120,
    "pool_fiber_days": 4,
    "population": 40,
    "generations": 25,
    "elite": 2,
    "crossover": 0.8,
    "mutation": 0.3,
    "c": 1.414,
}
BUDGET_RELAX_STEPS = (0.15, 0.35, 0.6)  # 预算逐级放宽比例
FLAVOR_MIN_HITS = 4  # 一天七道菜里至少几道符合偏好口味才算「贴合」

FLAVOR_LABELS = ("清淡", "咸鲜", "酸甜", "甜", "香辣")  # 与前端下拉一致；匹配按口味字符串子串判定
CONDITION_LABELS = {
    "hypertension": "高血压",
    "diabetes": "糖尿病",
    "pregnancy": "孕期",
    "weight_loss": "减脂",
}
DIET_LABELS = {"omnivore": "荤素不限", "vegetarian": "蛋奶素", "vegan": "纯素"}
ALLERGY_LABELS = {
    "nut": "坚果/花生",
    "seafood": "水产",
    "soy": "大豆",
    "gluten": "麸质",
    "sesame": "芝麻",
}
ACTIVITY_FACTORS = {"sedentary": 1.2, "light": 1.375, "moderate": 1.55, "high": 1.725}


# ---------------------------------------------------------------------- 入参模型
class ProfileIn(BaseModel):
    """问卷画像。字段与 KG 规则表的触发条件一一对应，枚举值不做自由文本，避免脏输入进规则层。"""

    name: str = Field("自定义画像", max_length=40)
    sex: Literal["female", "male"] = "female"
    age: int = Field(30, ge=18, le=90, description="岁")
    activity: Literal["sedentary", "light", "moderate", "high"] = "light"
    conditions: list[Literal["hypertension", "diabetes", "pregnancy", "weight_loss"]] = Field(
        default_factory=list, description="健康状况，可多选"
    )
    diet: Literal["omnivore", "vegetarian", "vegan"] = "omnivore"
    allergies: list[Literal["nut", "seafood", "soy", "gluten", "sesame"]] = Field(
        default_factory=list, description="过敏/忌口，可多选"
    )
    lactose_intolerant: bool = False
    budget: float = Field(30.0, gt=0, le=500, description="每人每天预算（元）")
    flavor: Literal["清淡", "咸鲜", "酸甜", "甜", "香辣"] | None = None

    @field_validator("conditions", "allergies")
    @classmethod
    def _dedupe(cls, value: list[str]) -> list[str]:
        seen: list[str] = []
        for item in value:
            if item not in seen:
                seen.append(item)
        return seen

    def to_profile(self) -> Profile:
        """问卷画像 → KG 画像（只保留规则层认识的字段）。"""
        return Profile(
            name=self.name,
            description="、".join(self.labels()),
            conditions=tuple(self.conditions),
            diet=self.diet,
            allergies=tuple(self.allergies),
            lactose_intolerant=self.lactose_intolerant,
            key="",
        )

    def labels(self) -> list[str]:
        out = [CONDITION_LABELS[c] for c in self.conditions]
        if self.diet != "omnivore":
            out.append(DIET_LABELS[self.diet])
        out += [f"{ALLERGY_LABELS[a]}过敏" for a in self.allergies]
        if self.lactose_intolerant:
            out.append("乳糖不耐")
        return out or ["无特殊限制"]

    def cache_key(self) -> str:
        return json.dumps(self.model_dump(), ensure_ascii=False, sort_keys=True)


class ApiError(Exception):
    """业务异常：统一转成 ``{"error": {...}}``，不让 500 裸奔。"""

    def __init__(self, code: str, message: str, status: int = 400, detail=None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.detail = detail


# ---------------------------------------------------------------------- 编排服务
class Planner:
    """进程内单例：装载一次数据与推理引擎，之后按画像缓存结果。"""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = Path(data_dir)
        self.evaluator = MenuEvaluator(self.data_dir)
        self.engine = default_engine()
        self.targets = self.evaluator.targets()  # 硬/软约束目标区间（评估口径的唯一来源）
        self.bounds = {
            item["field"]: (item["lower"], item["upper"]) for item in self.targets.values()
        }
        self.energy_target = self.targets["能量"]["lower"] / (1 - ENERGY_TOLERANCE)
        self.fiber_target = self.targets["膳食纤维"]["lower"]
        self.catalog = build_dishes(self.evaluator, self.data_dir)
        self.all_dishes = {dish.name for dishes in self.catalog.values() for dish in dishes}
        self._load_side_data()
        self._explain_cache: dict[tuple, dict] = {}
        self._cost_cache: dict[str, float] = {}
        self._library_cache: dict[tuple, DayLibrary] = {}
        self._plan_cache: dict[str, dict] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._lock_guard = threading.Lock()
        self.started_at = time.time()
        self.warm: dict[str, bool] = {}

    # ------------------------------------------------------------------ 静态数据
    def _load_side_data(self) -> None:
        """口味（前端展示 / 偏好匹配）与食材克数、单价（购物清单）。"""
        recipes = pd.read_csv(self.data_dir / "recipes.csv", encoding="utf-8-sig")
        self.flavor_of = {
            str(row["菜名"]).strip(): str(row["口味"]).strip()
            for row in recipes.to_dict("records")
        }
        nutrition = pd.read_csv(self.data_dir / "recipe_nutrition.csv", encoding="utf-8-sig")
        self.servings = {
            str(row["菜名"]).strip(): float(row["份数"])
            for row in nutrition.to_dict("records")
        }
        items = pd.read_csv(self.data_dir / "recipe_items.csv", encoding="utf-8-sig")
        self.recipe_items: dict[str, list[tuple[str, float]]] = {}
        for row in items.to_dict("records"):
            dish = str(row["菜名"]).strip()
            self.recipe_items.setdefault(dish, []).append(
                (str(row["中文名"]).strip(), float(row["克数"]))
            )
        ingredients = pd.read_csv(self.data_dir / "ingredients_zh.csv", encoding="utf-8-sig")
        self.ingredient_info = {
            str(row["中文名"]).strip(): {
                "category": str(row["类别"]).strip(),
                "price_per_100g": float(row["价格_元每100g"] or 0.0),
            }
            for row in ingredients.to_dict("records")
        }

    # ------------------------------------------------------------------ 画像筛选
    def _eligibility(self, prof: Profile) -> dict:
        """复用 KG 多跳推理：得到可推荐集合、硬性排除、仅因按份上限被排除的菜。"""
        result = self.engine.recommend(prof, top_k=len(self.all_dishes))
        eligible = {item["name_zh"] for item in result["items"]}
        soft: dict[str, dict] = {}
        hard: list[dict] = []
        for record in result["excluded"]:
            kinds = {reason["kind"] for reason in record["reasons"]}
            if "tag_exclusion" in kinds:  # 过敏 / 素食：事实性排除，任何情况下都不放开
                hard.append(record)
            else:  # 仅按份营养素上限：可作为可行性放宽项
                soft.setdefault(record["name_zh"], record)
        return {
            "raw": result,
            "eligible": eligible,
            "soft_blocked": soft,
            "hard_excluded": hard,
        }

    def _catalog(self, allowed: set[str]) -> dict[str, list]:
        return {slot: [d for d in dishes if d.name in allowed] for slot, dishes in self.catalog.items()}

    @staticmethod
    def _energy_ceiling(catalog: dict[str, list]) -> float:
        """单日能量上限：每坑位取能量最高的菜求和（可达上限的保守估计）。"""
        return sum(max(dish.vector[0] for dish in catalog[slot]) for slot in SEARCH_SLOTS)

    def _flavor_hit(self, dish: str, pref: str | None) -> bool:
        if not pref:
            return False
        flavor = self.flavor_of.get(dish, "")
        if pref == "香辣":
            return "辣" in flavor
        if pref == "酸甜":
            return "酸" in flavor
        if pref == "清淡":
            return any(key in flavor for key in ("清淡", "清鲜", "清香", "鲜淡", "嫩滑"))
        if pref == "甜":
            return "甜" in flavor and "酸" not in flavor
        return "咸" in flavor or "鲜" in flavor

    # ------------------------------------------------------------------ 主流程
    def plan(self, payload: ProfileIn) -> dict:
        key = payload.cache_key()
        if key in self._plan_cache:
            cached = dict(self._plan_cache[key])
            cached["diagnostics"] = {**cached["diagnostics"], "cached": True}
            return cached
        with self._lock_for(key):
            if key in self._plan_cache:  # 并发请求只算一次
                cached = dict(self._plan_cache[key])
                cached["diagnostics"] = {**cached["diagnostics"], "cached": True}
                return cached
            result = self._build(payload)
            self._plan_cache[key] = result
            return result

    def _lock_for(self, key: str) -> threading.Lock:
        with self._lock_guard:
            return self._locks.setdefault(key, threading.Lock())

    def _build(self, payload: ProfileIn) -> dict:
        t0 = time.perf_counter()
        prof = payload.to_profile()
        elig = self._eligibility(prof)
        relaxations: list[dict] = []

        # ① 候选菜：KG 可推荐集合；坑位候选不足时再纳入「仅按份上限」被排除的菜
        allowed = set(elig["eligible"])
        catalog = self._catalog(allowed)
        starved = [slot for slot in SEARCH_SLOTS if len(catalog[slot]) < SLOT_MIN_CANDIDATES]
        relaxed_in: list[dict] = []
        if starved and elig["soft_blocked"]:
            usable = sorted(set(elig["soft_blocked"]) & self.all_dishes)
            allowed |= set(usable)
            catalog = self._catalog(allowed)
            relaxed_in = [
                {
                    "name": name,
                    "category": self._category(name),
                    "flavor": self.flavor_of.get(name, ""),
                    "reasons": [
                        {"rule_name": r["rule_name"], "text": r["text"]}
                        for r in elig["soft_blocked"][name]["reasons"]
                    ],
                }
                for name in usable
            ]
            relaxations.append(
                {
                    "kind": "per_serving_cap",
                    "title": "放宽按份营养素上限",
                    "detail": (
                        f"严格口径下 {'、'.join(starved)} 的候选不足 {SLOT_MIN_CANDIDATES} 道，"
                        f"无法凑出可行日菜单，故纳入 {len(usable)} 道"
                        "「仅因按份营养素上限被排除」的菜（过敏、素食等事实性排除不放开）。"
                    ),
                    "items": relaxed_in,
                }
            )
        still = [slot for slot in SEARCH_SLOTS if not catalog[slot]]
        if still:
            raise ApiError(
                "no_candidates",
                f"该画像下 {'、'.join(still)} 没有任何可用候选菜",
                status=422,
                detail={"empty_slots": still, "hint": "请放宽过敏/忌口或饮食模式后重试"},
            )
        relaxed_names = {item["name"] for item in relaxed_in}

        # ② 能量区间：数据侧不可达时按阶梯下调搜索下限（报告仍按 1800±10% 判定）
        energy_lower, energy_upper = self.bounds["kcal"]
        ceiling = self._energy_ceiling(catalog)
        ladder: list[tuple[dict, dict]] = []
        if ceiling >= energy_lower - 1e-9:
            ladder.append((dict(self.bounds), copy.deepcopy(self.targets)))
        else:
            for ratio in (ENERGY_TOLERANCE, 0.14, 0.19):
                new_lower = round(max(0.0, ceiling - ratio * self.energy_target), 1)
                bounds = dict(self.bounds)
                bounds["kcal"] = (new_lower, energy_upper)
                targets = copy.deepcopy(self.targets)
                targets["能量"]["lower"] = new_lower
                ladder.append((bounds, targets))

        # ③ 建日菜单池：先用最小放宽；池子太薄就换更大搜索预算或下一级放宽
        small = Namespace(seed=20261218, max_use=MAX_USE, **POOL_ARGS)
        big = Namespace(
            seed=20261218,
            max_use=MAX_USE,
            **{**POOL_ARGS, "pool_attempts": 320, "pool_sims": 190, "pool_weeks": 6, "pool_size": 28},
        )
        chosen = None
        for bounds, targets in ladder:
            budgets = (small,) if len(ladder) > 1 else (small, big)
            for attempt in budgets:
                pool, stats, library = self._build_pool(catalog, bounds, targets, attempt)
                if chosen is None or len(pool) > len(chosen[0]):
                    chosen = (pool, stats, library, bounds, targets)
                if len(pool) >= MIN_POOL_DAYS:
                    break
            if len(chosen[0]) >= MIN_POOL_DAYS:
                break

        pool, pool_stats, library, search_bounds, search_targets = chosen
        if not pool:
            raise ApiError(
                "no_feasible_day",
                "在硬约束下找不到任何可行日菜单",
                status=422,
                detail={
                    "energy_ceiling_kcal": round(ceiling, 1),
                    "candidates": {slot: len(catalog[slot]) for slot in SEARCH_SLOTS},
                    "hint": "可尝试放宽预算/过敏限制，或检查数据是否完整",
                },
            )
        if ceiling < energy_lower - 1e-9:
            relaxations.append(
                {
                    "kind": "energy_band",
                    "title": "能量目标数据侧不可达",
                    "detail": (
                        f"该画像候选菜的单日能量上限只有 {ceiling:.0f} kcal，"
                        f"低于 1800±10% 的下限 {energy_lower:.0f} kcal；"
                        f"搜索能量下限已下调到 {search_bounds['kcal'][0]:.0f} kcal，"
                        "报告仍按 1800±10% 判定并逐日给出缺口。"
                    ),
                    "energy_ceiling_kcal": round(ceiling, 1),
                    "shortfall_kcal": round(energy_lower - ceiling, 1),
                    "search_lower_kcal": search_bounds["kcal"][0],
                }
            )
        if len(pool) < MIN_POOL_DAYS:
            relaxations.append(
                {
                    "kind": "pool_size",
                    "title": "可行日菜单数量偏少",
                    "detail": (
                        f"该画像只有 {len(pool)} 份可行日菜单（少于 {MIN_POOL_DAYS} 份），"
                        f"7 天菜单会出现重复，无法保证「同菜 ≤ {MAX_USE} 次/周」。"
                    ),
                    "pool_days": len(pool),
                }
            )

        # ④ 预算：裁剪日菜单池，不足则逐级放宽
        budget = float(payload.budget)
        affordable = [day for day in pool if day.cost <= budget + 1e-9]
        applied_budget = budget
        step = 0
        while len(affordable) < MIN_POOL_DAYS and step < len(BUDGET_RELAX_STEPS):
            applied_budget = round(budget * (1 + BUDGET_RELAX_STEPS[step]), 2)
            step += 1
            affordable = [day for day in pool if day.cost <= applied_budget + 1e-9]
        if len(affordable) < MIN_POOL_DAYS:
            applied_budget = round(max(day.cost for day in pool), 2)
            affordable = pool
        if applied_budget > budget + 1e-9:
            relaxations.append(
                {
                    "kind": "budget",
                    "title": "预算内可行日菜单不足",
                    "detail": (
                        f"预算 {budget:.0f} 元/天只能筛出 {len([d for d in pool if d.cost <= budget + 1e-9])} 份"
                        f"可行日菜单（少于 {MIN_POOL_DAYS} 份），已放宽到 {applied_budget:.0f} 元/天。"
                    ),
                    "budget_yuan": budget,
                    "applied_budget_yuan": applied_budget,
                }
            )

        # ⑤ 口味：偏好作为日菜单池的裁剪依据（贴合不足则保留全部，交给 GA 折中）
        used_pool = affordable
        if payload.flavor:
            hits = [
                day
                for day in affordable
                if sum(1 for dish in day.dishes if self._flavor_hit(dish.name, payload.flavor))
                >= FLAVOR_MIN_HITS
            ]
            if len(hits) >= MIN_POOL_DAYS:
                used_pool = hits
                flavor_note = (
                    f"日菜单池已按「七道菜中至少 {FLAVOR_MIN_HITS} 道为{payload.flavor}口味」筛出 "
                    f"{len(hits)} 份。"
                )
            else:
                flavor_note = (
                    f"贴合{payload.flavor}口味的日菜单只有 {len(hits)} 份（少于 {MIN_POOL_DAYS} 份），"
                    "保留全部候选，由 GA 在成本/纤维/多样性上折中。"
                )
            relaxations.append(
                {"kind": "flavor", "title": "口味偏好", "detail": flavor_note,
                 "flavor": payload.flavor, "matched_days": len(hits)}
            )

        objective = Objective(used_pool, {"cost": 0.4, "fiber": 0.2, "diversity": 0.4}, MAX_USE)
        (fitness, best, stats), history = run_ga(
            objective, random.Random(20261218), used_pool, library, small
        )

        week = self._assemble_week(best, prof, relaxed_names)
        summary = self._assemble_summary(week, stats, applied_budget)
        shopping = self._shopping_list(best)
        return {
            "profile": {
                **payload.model_dump(),
                "labels": payload.labels(),
                "populations": [
                    {"pop_id": p["pop_id"], "name_zh": p["name_zh"]}
                    for p in elig["raw"]["populations"]
                ],
                "reference_energy_kcal": self._reference_energy(payload),
            },
            "rules": [
                {
                    "rule_id": r["rule_id"],
                    "kind": r["kind"],
                    "kind_label": r["kind_label"],
                    "name_zh": r["name_zh"],
                    "field": r["field"],
                    "nutrient": r["nutrient"],
                    "op": r["op"],
                    "unit": r["unit"],
                    "threshold": r["threshold"],
                    "basis": r["basis"],
                }
                for r in elig["raw"]["rules"]
            ],
            "week": week,
            "summary": summary,
            "shopping_list": shopping,
            "excluded": self._excluded_block(elig, relaxed_in),
            "relaxations": relaxations,
            "diagnostics": {
                "pool_days": len(pool),
                "pool_days_budgeted": len(affordable),
                "pool_days_used": len(used_pool),
                "pool_stats": pool_stats,
                "candidates": {slot: len(catalog[slot]) for slot in SEARCH_SLOTS},
                "n_eligible": len(elig["eligible"]),
                "n_hard_excluded": len(elig["hard_excluded"]),
                "n_soft_relaxed": len(relaxed_in),
                "fitness": round(fitness, 4),
                "fitness_history": [round(x, 4) for x in history],
                "energy_ceiling_kcal": round(ceiling, 1),
                "search_energy_band": [
                    round(search_bounds["kcal"][0], 1),
                    round(search_bounds["kcal"][1], 1),
                ],
                "budget_yuan": budget,
                "applied_budget_yuan": applied_budget,
                "seconds": round(time.perf_counter() - t0, 2),
                "cached": False,
            },
        }

    # ------------------------------------------------------------------ 结果装配
    def _build_pool(self, catalog: dict, bounds: dict, targets: dict, args: Namespace):
        """按给定区间建日菜单池；区间被放宽时，建池复评改用放宽后的 library 口径。"""
        reward = Reward(targets)
        library = self._library(bounds)
        relaxed = any(
            (bounds[field][0] or 0.0) != (self.bounds[field][0] or 0.0)
            or (bounds[field][1] or 0.0) != (self.bounds[field][1] or 0.0)
            for field in bounds
        )
        hard_check = None
        if relaxed:
            name_to_dish = {dish.name: dish for dishes in catalog.values() for dish in dishes}

            def hard_check(names: tuple[str, ...]) -> bool:  # noqa: E306
                totals = tuple(
                    sum(name_to_dish[name].vector[i] for name in names)
                    for i in range(len(FIELDS))
                )
                return library.hard_passed(totals)

        pool, stats = build_day_pool(
            library, self.evaluator, catalog, reward, bounds, args, hard_check
        )
        return pool, stats, library

    def _library(self, bounds: dict) -> DayLibrary:
        key = tuple(sorted((field, value) for field, value in bounds.items()))
        library = self._library_cache.get(key)
        if library is None:
            library = DayLibrary(self.data_dir, bounds, self.fiber_target)
            self._library_cache[key] = library
        return library

    def _category(self, name: str) -> str:
        for slot, dishes in self.catalog.items():
            if any(dish.name == name for dish in dishes):
                return slot
        return ""

    def _reference_energy(self, payload: ProfileIn) -> float:
        """Mifflin-St Jeor 参考能量（仅用于展示「本版按 1800 kcal 口径评估」的对照）。"""
        base = 10 * 60 + 6.25 * 165 - 5 * payload.age
        base = base - 161 if payload.sex == "female" else base + 5
        return round(base * ACTIVITY_FACTORS[payload.activity], 0)

    def _dish_entry(self, name: str, slot: str, prof: Profile, relaxed: bool = False) -> dict:
        detail = self._explain(name, prof)
        rationale = []
        if detail["key_ingredients"]:
            rationale.append(detail["key_ingredients"][0])
        for evidence in detail["evidence"][:2]:
            rationale.append(evidence["text"])
        paths = [e["path_text"] for e in detail["evidence"][:3]]
        if detail["violations"]:
            paths = [v["path_text"] for v in detail["violations"][:3]] + paths
        return {
            "slot": slot,
            "name": name,
            "category": slot,
            "flavor": self.flavor_of.get(name, ""),
            "cost_yuan": round(self._dish_cost(name), 2),
            "verdict": detail["verdict"],
            "relaxed": relaxed,
            "reason": "；".join(rationale),
            "evidence_path": paths[0] if paths else "",
            "evidence_paths": paths,
            "key_ingredient": detail["key_ingredients"][0] if detail["key_ingredients"] else "",
        }

    def _dish_cost(self, name: str) -> float:
        cached = self._cost_cache.get(name)
        if cached is None:
            cached = float(self.evaluator.evaluate([name])["cost_yuan"])
            self._cost_cache[name] = cached
        return cached

    def _explain(self, name: str, prof: Profile) -> dict:
        key = (name, prof.populations())
        cached = self._explain_cache.get(key)
        if cached is None:
            cached = self.engine.explain(name, prof)
            self._explain_cache[key] = cached
        return cached

    def _assemble_week(self, best, prof: Profile, relaxed_names: set[str]) -> list[dict]:
        menus = [list(day.names) for day in best.days]
        week = self.evaluator.evaluate_week(menus)
        out: list[dict] = []
        for index, (day_row, menu) in enumerate(zip(week["days"], menus), start=1):
            dishes = [
                self._dish_entry(name, slot, prof, name in relaxed_names)
                for slot, name in zip(OUTPUT_SLOTS, menu)
            ]
            out.append(
                {
                    "day": index,
                    "dishes": dishes,
                    "totals": {
                        field: (None if value is None else round(value, 1))
                        for field, value in day_row["per_serving"].items()
                        if field in ("kcal", "protein_g", "sodium_mg", "calcium_mg", "iron_mg", "fiber_g")
                    },
                    "checks": {
                        "hard": [
                            {
                                "field": c["field"],
                                "name_zh": c["name_zh"],
                                "unit": c["unit"],
                                "value": None if c["value"] is None else round(c["value"], 1),
                                "lower": c["lower"],
                                "upper": c["upper"],
                                "target": c["target"],
                                "status": c["status"],
                                "passed": c["passed"],
                                "gap": None if c["gap"] is None else round(c["gap"], 1),
                                "direction": c["direction"],
                            }
                            for c in day_row["checks"]["hard"]
                        ],
                        "soft": [
                            {
                                "field": c["field"],
                                "name_zh": c["name_zh"],
                                "unit": c["unit"],
                                "value": None if c["value"] is None else round(c["value"], 1),
                                "lower": c["lower"],
                                "upper": c["upper"],
                                "target": c["target"],
                                "status": c["status"],
                                "passed": c["passed"],
                                "gap": None if c["gap"] is None else round(c["gap"], 1),
                                "direction": c["direction"],
                            }
                            for c in day_row["checks"]["soft"]
                        ],
                    },
                    "hard_passed": day_row["hard_passed"],
                    "soft_passed": day_row["soft_passed"],
                    "hard_violations": day_row["hard_violations"],
                    "cost_yuan": round(day_row["cost_yuan"], 2),
                }
            )
        return out

    def _assemble_summary(self, week: list[dict], stats, applied_budget: float) -> dict:
        n = len(week)
        hard_ok = sum(1 for day in week if day["hard_passed"])
        fiber_ok = sum(1 for day in week if day["soft_passed"] is True)
        means = {}
        for field in ("kcal", "protein_g", "sodium_mg", "calcium_mg", "iron_mg", "fiber_g"):
            values = [day["totals"][field] for day in week if day["totals"].get(field) is not None]
            means[field] = round(sum(values) / len(values), 1) if values else None
        return {
            "n_days": n,
            "hard_passed_days": hard_ok,
            "fiber_passed_days": fiber_ok,
            "means": means,
            "cost_total_yuan": round(sum(day["cost_yuan"] for day in week), 2),
            "cost_mean_yuan": round(sum(day["cost_yuan"] for day in week) / n, 2),
            "budget_yuan": applied_budget,
            "budget_ok_days": sum(1 for day in week if day["cost_yuan"] <= applied_budget + 1e-9),
            "unique_dishes": stats.unique_dishes,
            "unique_ingredients": stats.unique_ingredients,
            "max_dish_uses": stats.max_uses,
            "max_use_limit": MAX_USE,
            "dish_usage": stats.dish_usage,
        }

    def _shopping_list(self, best) -> list[dict]:
        """按食材汇总一周每人份克数与成本；克数按「整份菜 / 份数」折算到每人份。"""
        grams: dict[str, float] = {}
        uses: dict[str, set[str]] = {}
        for day in best.days:
            for name in day.names:
                servings = self.servings.get(name) or 1.0
                for ingredient, amount in self.recipe_items.get(name, []):
                    grams[ingredient] = grams.get(ingredient, 0.0) + amount / servings
                    uses.setdefault(ingredient, set()).add(name)
        rows = []
        for ingredient, total in grams.items():
            info = self.ingredient_info.get(ingredient, {"category": "", "price_per_100g": 0.0})
            rows.append(
                {
                    "name": ingredient,
                    "category": info["category"],
                    "grams": round(total, 1),
                    "cost_yuan": round(total / 100.0 * info["price_per_100g"], 2),
                    "dish_count": len(uses[ingredient]),
                }
            )
        rows.sort(key=lambda row: (-row["cost_yuan"], -row["grams"]))
        return rows

    def _excluded_block(self, elig: dict, relaxed_in: list[dict]) -> dict:
        by_rule: dict[str, dict] = {}
        for record in elig["hard_excluded"]:
            for reason in record["reasons"]:
                entry = by_rule.setdefault(
                    reason["rule_id"],
                    {
                        "rule_id": reason["rule_id"],
                        "rule_name": reason["rule_name"],
                        "count": 0,
                        "examples": [],
                    },
                )
                entry["count"] += 1
                if len(entry["examples"]) < 6:
                    entry["examples"].append(record["name_zh"])
        items = [
            {
                "name": record["name_zh"],
                "category": record.get("category"),
                "flavor": self.flavor_of.get(record["name_zh"], ""),
                "reasons": [
                    {
                        "rule_id": reason["rule_id"],
                        "rule_name": reason["rule_name"],
                        "kind": reason["kind"],
                        "text": reason["text"],
                        "path": reason.get("path", []),
                        "path_text": reason.get("path_text", ""),
                    }
                    for reason in record["reasons"]
                ],
            }
            for record in elig["hard_excluded"][:60]
        ]
        return {
            "n_hard_excluded": len(elig["hard_excluded"]),
            "n_soft_relaxed": len(relaxed_in),
            "by_rule": sorted(by_rule.values(), key=lambda item: -item["count"]),
            "items": items,
            "soft_relaxed": relaxed_in,
        }

    # ------------------------------------------------------------------ 预热
    def prewarm(self, payloads: list[ProfileIn]) -> None:
        """启动后在后台把典型画像算一遍，命中缓存后首屏即快。"""
        for payload in payloads:
            try:
                self.plan(payload)
                self.warm[payload.name] = True
            except Exception:  # 预热失败不影响正常请求
                self.warm[payload.name] = False


# ---------------------------------------------------------------------- 预设画像
# 与前端三个一键预设保持完全一致，预热才能命中缓存
PRESET_PAYLOADS = [
    ProfileIn(name="高血压", sex="female", age=55, activity="light",
              conditions=["hypertension"], diet="omnivore", allergies=[],
              lactose_intolerant=False, budget=30.0, flavor=None),
    ProfileIn(name="素食", sex="female", age=30, activity="light",
              conditions=[], diet="vegetarian", allergies=[],
              lactose_intolerant=False, budget=30.0, flavor=None),
    ProfileIn(name="减脂", sex="female", age=28, activity="moderate",
              conditions=["weight_loss"], diet="omnivore", allergies=[],
              lactose_intolerant=False, budget=30.0, flavor=None),
]


# ---------------------------------------------------------------------- FastAPI
_planner: Planner | None = None
_planner_lock = threading.Lock()


def get_planner() -> Planner:
    global _planner
    if _planner is None:
        with _planner_lock:
            if _planner is None:
                _planner = Planner()
    return _planner


@asynccontextmanager
async def lifespan(_: FastAPI):
    """启动即装载数据，并在后台预热三个预设画像（首屏命中缓存）。"""
    planner = get_planner()
    threading.Thread(target=planner.prewarm, args=(PRESET_PAYLOADS,), daemon=True).start()
    yield


app = FastAPI(
    title="NutriPlan",
    version="0.1.0",
    description="基于营养知识图谱与混合搜索的约束饮食规划 —— 系统层 API",
    lifespan=lifespan,
)


def _error_response(status: int, code: str, message: str, detail=None) -> JSONResponse:
    body = {"error": {"code": code, "message": message, "detail": detail}}
    return JSONResponse(status_code=status, content=body)


@app.exception_handler(ApiError)
async def _api_error_handler(_: Request, exc: ApiError) -> JSONResponse:
    return _error_response(exc.status, exc.code, exc.message, exc.detail)


@app.exception_handler(RequestValidationError)
async def _validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    fields = [
        {"loc": ".".join(str(x) for x in err["loc"]), "msg": err["msg"], "type": err["type"]}
        for err in exc.errors()
    ]
    return _error_response(422, "invalid_request", "入参校验失败", {"fields": fields})


@app.exception_handler(Exception)
async def _unexpected_handler(_: Request, exc: Exception) -> JSONResponse:
    return _error_response(500, "internal_error", f"服务内部错误: {type(exc).__name__}", str(exc))


@app.get("/health", summary="健康检查")
def health() -> dict:
    planner = get_planner()
    return {
        "status": "ok",
        "data_dir": str(planner.data_dir),
        "recipes": len(planner.all_dishes),
        "kg_rules": len(planner.engine.rules_for(PRESET_PAYLOADS[0].to_profile())),
        "slots": list(SEARCH_SLOTS),
        "targets": {
            name: {"lower": item["lower"], "upper": item["upper"], "target": item["target"]}
            for name, item in planner.targets.items()
        },
        "cached_profiles": len(planner._plan_cache),
        "warm": planner.warm,
        "uptime_s": round(time.time() - planner.started_at, 1),
    }


@app.post("/plan", summary="生成一周饮食方案")
def post_plan(payload: ProfileIn) -> dict:
    return get_planner().plan(payload)


@app.get("/explain/{dish}", summary="单菜解释")
def get_explain(
    dish: str,
    profile: str = Query(..., description="画像 JSON（与 /plan 入参同构）或预设名（高血压/素食/减脂…）"),
) -> dict:
    planner = get_planner()
    prof = _parse_profile_param(profile)
    try:
        detail = planner.engine.explain(dish, prof)
    except KeyError as exc:
        raise ApiError("unknown_dish", str(exc), status=404) from exc
    return {
        "summary": _explain_summary(detail),
        **detail,
    }


def _parse_profile_param(raw: str) -> Profile:
    """``profile`` 支持三种写法：画像 JSON / 预设名（含英文别名）/ 单个健康状况键。"""
    text = raw.strip()
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ApiError("invalid_request", f"profile 不是合法 JSON: {exc}", status=422) from exc
        try:
            return ProfileIn(**payload).to_profile()
        except Exception as exc:  # pydantic 校验错误统一转业务错误
            raise ApiError("invalid_request", f"profile 字段不合法: {exc}", status=422) from exc
    try:
        return _preset_profile(text)
    except ApiError:
        pass
    if text in CONDITION_LABELS:
        return ProfileIn(name=CONDITION_LABELS[text], conditions=[text]).to_profile()
    raise ApiError(
        "invalid_request",
        f"未知画像: {text}",
        status=422,
        detail={"hint": "可传画像 JSON、预设名（高血压/素食/减脂…）或健康状况键（hypertension 等）"},
    )


def _preset_profile(key: str) -> Profile:
    """预设名 / 英文别名 → 画像；别名与 KG 规则表共用一份映射。"""
    from kg import rules

    alias = rules.PROFILE_ALIASES.get(key, key)
    if alias not in rules.PRESET_BY_KEY:
        raise ApiError(
            "invalid_request",
            f"未知画像: {key}",
            status=422,
            detail={"available": list(rules.PRESET_BY_KEY)},
        )
    preset = rules.PRESET_BY_KEY[alias]
    return Profile(
        name=preset.name_zh,
        description=preset.description,
        conditions=preset.conditions,
        diet=preset.diet,
        allergies=preset.allergies,
        lactose_intolerant=preset.lactose_intolerant,
        key=preset.key,
    )


def _explain_summary(detail: dict) -> str:
    dish = detail["recipe"]["name_zh"]
    if detail["verdict"] == "excluded":
        head = f"{dish} 在「{detail['profile']['name']}」下被排除"
        reasons = "；".join(v["text"] for v in detail["violations"][:2])
        return f"{head}：{reasons}"
    hits = [e["text"] for e in detail["evidence"] if e["status"] == "ok"][:2]
    gaps = [e["text"] for e in detail["evidence"] if e["status"] == "gap"][:1]
    body = "；".join(hits + gaps) or "无按份规则需要判定"
    return f"{dish} 在「{detail['profile']['name']}」下可推荐：{body}"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
