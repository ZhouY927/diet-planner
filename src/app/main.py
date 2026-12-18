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
3. **偏好校准**：前端可提交 5–10 条「想吃 / 不想吃」反馈，``src/search/calibrate.py`` 据此给出
   食材/口味/类别权重；权重低于 ``DROP_WEIGHT`` 的菜从候选中剔除，其余按 ``quality`` 并入 GA
   适应度。校准只改偏好，不改营养口径。
4. **能量区间**：若该画像候选菜的单日能量上限（各坑位上限之和）低于 1800±10% 的下限，
   说明数据侧不可达（例如全素食候选上限仅 1605 kcal），此时把搜索用的能量下限下调一个
   目标能量容差，报告仍按 evaluator 的 1800±10% 判定并给出每日缺口。
5. **预算 / 口味**：预算用于裁剪日菜单池（不足则逐级放宽并标注）；口味作为日菜单池的
   偏好排序与裁剪依据，最终由 GA 在成本/纤维/多样性上折中。
6. **同菜上限**：一周内同一道菜 ≤ ``MAX_USE`` 次是硬约束，由 ``src/search/ga.py`` 在初始种群、
   交叉、变异与最终选择四处校验；只有当某个坑位的可用菜不足 ⌈7 / MAX_USE⌉ 道、数学上不可能时，
   才按最小重复出方案，并在 ``relaxations`` 里写清是哪几个坑位、各几道菜。
7. **纯素画像**：「荤菜」坑位没有任何候选时，按每人份蛋白质从高到低取一半素菜候选回填该坑位
   （与「素菜」坑位不重叠），并在 ``relaxations`` 里标注 ``slot_fallback``。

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
from dataclasses import replace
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
from search.calibrate import (  # noqa: E402
    DROP_WEIGHT,
    MAX_FEEDBACK,
    MIN_FEEDBACK,
    Calibrator,
    CalibrationWeights,
    Feedback,
)
from search.ga import DayLibrary, Objective, build_day_pool, run_ga  # noqa: E402
from search.mcts import FIELDS, MAX_USE, OUTPUT_SLOTS, SEARCH_SLOTS, Reward, build_dishes  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "processed"
STATIC_DIR = Path(__file__).resolve().parent / "static"

# 坑位候选少于该数量时，纳入「仅因按份 nutrients 上限被排除」的菜，否则日菜单大概率凑不齐
SLOT_MIN_CANDIDATES = 6
# 日菜单池下限：GA 要在 7 天里保证「同菜 ≤ 3 次」，池内少于这个数就没有多样性可挑
MIN_POOL_DAYS = 14
# 纯素画像下「荤菜」坑位没有任何候选：用素菜里蛋白质最高的一半回填该坑位
PROTEIN_INDEX = FIELDS.index("protein_g")
WEEK_DAYS = 7  # 一周天数，用于判断「同菜 ≤ 3 次」是否还能凑满 49 个坑位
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
CALIB_MIN_SLOT = 4  # 偏好校准剔除后，每个坑位至少保留的候选数
CALIB_W_QUALITY = 0.35  # 校准权重（归一到 0–1 的 quality）并入 GA 适应度的权重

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
class FeedbackIn(BaseModel):
    """一条偏好反馈：这道菜想不想吃（用于小样本校准）。"""

    dish: str = Field(..., min_length=1, max_length=40, description="菜名，必须是 recipes.csv 里的菜")
    liked: bool = Field(False, description="True=想吃，False=不想吃")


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
    feedback: list[FeedbackIn] = Field(
        default_factory=list, description="小样本偏好反馈：留空表示不校准，填写需 5–10 条"
    )

    @field_validator("conditions", "allergies")
    @classmethod
    def _dedupe(cls, value: list[str]) -> list[str]:
        seen: list[str] = []
        for item in value:
            if item not in seen:
                seen.append(item)
        return seen

    @field_validator("feedback")
    @classmethod
    def _check_feedback(cls, value: list[FeedbackIn]) -> list[FeedbackIn]:
        """同一道菜只保留最后一条反馈；非空时条数必须在 5–10 条之间。"""
        merged: dict[str, bool] = {}
        for item in value:
            merged[str(item.dish).strip()] = item.liked
        if merged and not MIN_FEEDBACK <= len(merged) <= MAX_FEEDBACK:
            raise ValueError(
                f"偏好反馈需 {MIN_FEEDBACK}–{MAX_FEEDBACK} 条（当前 {len(merged)} 条），或留空不校准"
            )
        return [FeedbackIn(dish=dish, liked=liked) for dish, liked in merged.items()]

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
        if self.feedback:
            out.append(f"偏好校准 {len(self.feedback)} 条")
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
        self.calibrator = Calibrator(self.data_dir)
        self._load_side_data()
        self._explain_cache: dict[tuple, dict] = {}
        self._cost_cache: dict[str, float] = {}
        self._library_cache: dict[tuple, DayLibrary] = {}
        self._calibration_cache: dict[tuple, CalibrationWeights] = {}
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

    # ------------------------------------------------------------------ 偏好校准
    def _calibration(self, feedback: tuple[tuple[str, bool], ...]) -> CalibrationWeights:
        """按反馈拟合权重（同一组反馈只算一次）；菜名不在菜谱里时转成 422。"""
        weights = self._calibration_cache.get(feedback)
        if weights is None:
            try:
                weights = self.calibrator.fit([Feedback(dish, liked) for dish, liked in feedback])
            except KeyError as exc:
                raise ApiError(
                    "unknown_dish",
                    str(exc),
                    status=422,
                    detail={"hint": "菜名需与 GET /dishes 返回的一致"},
                ) from exc
            self._calibration_cache[feedback] = weights
        return weights

    def _apply_calibration(
        self, catalog: dict[str, list], weights: CalibrationWeights
    ) -> tuple[dict[str, list], dict]:
        """按权重剔除「不想吃」的菜；坑位候选太少时按权重补回，保证日菜单可行。"""
        names_all = [dish.name for slot in SEARCH_SLOTS for dish in catalog[slot]]
        kept_catalog: dict[str, list] = {}
        dropped: list[dict] = []
        restored: list[str] = []
        for slot in SEARCH_SLOTS:
            kept = [d for d in catalog[slot] if weights.dish_weight(d.name) >= DROP_WEIGHT]
            dropped += [
                {"name": d.name, "category": slot, "weight": round(weights.dish_weight(d.name), 3)}
                for d in catalog[slot]
                if weights.dish_weight(d.name) < DROP_WEIGHT
            ]
            if len(kept) < CALIB_MIN_SLOT:
                extra = sorted(
                    (d for d in catalog[slot] if d not in kept),
                    key=lambda d: -weights.dish_weight(d.name),
                )[: CALIB_MIN_SLOT - len(kept)]
                kept += extra
                restored += [d.name for d in extra]
            kept_catalog[slot] = kept

        ranked = sorted(
            ((name, weights.dish_weight(name)) for name in names_all),
            key=lambda kv: (kv[1], kv[0]),
        )
        block = {
            "n_feedback": weights.n_feedback,
            "liked": list(weights.liked),
            "disliked": list(weights.disliked),
            "drop_threshold": DROP_WEIGHT,
            "n_candidates": len(names_all),
            "dropped": sorted(dropped, key=lambda item: (item["weight"], item["name"])),
            "kept_for_feasibility": restored,
            "downweighted": [
                {"name": name, "weight": round(weight, 3)}
                for name, weight in ranked
                if DROP_WEIGHT <= weight < 0.95
            ][:12],
            "upweighted": [
                {"name": name, "weight": round(weight, 3)}
                for name, weight in reversed(ranked)
                if weight > 1.05
            ][:8],
            "weights": {
                "ingredient": dict(sorted(weights.ingredient.items())),
                "flavor": dict(sorted(weights.flavor.items())),
                "category": dict(sorted(weights.category.items())),
                "dish": dict(sorted(weights.dish.items())),
            },
            "note": weights.summary(),
        }
        return kept_catalog, block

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
        # 纯素画像下「荤菜」坑位必然为空：按每人份蛋白质从高到低取一半素菜候选回填，
        # 与「素菜」坑位互不重叠，保证一天里不会出现同一道菜两次
        if "荤菜" in still and catalog["素菜"]:
            donor = sorted(
                catalog["素菜"], key=lambda dish: (-dish.vector[PROTEIN_INDEX], dish.name)
            )
            half = max(1, len(donor) // 2)
            catalog["荤菜"] = [replace(dish, category="荤菜") for dish in donor[:half]]
            if donor[half:]:
                catalog["素菜"] = donor[half:]
            relaxations.append(
                {
                    "kind": "slot_fallback",
                    "title": "荤菜坑位改由素菜候选填充",
                    "detail": (
                        "该画像下没有任何菜能通过 KG 规则进入「荤菜」坑位，"
                        f"故按每人份蛋白质从高到低取 {len(catalog['荤菜'])} 道素菜候选填入该坑位"
                        "（与「素菜」坑位的候选不重叠，避免同一道菜在一天里出现两次）；"
                        "营养口径、硬/软约束判定均不变。"
                    ),
                    "slot": "荤菜",
                    "donor": "素菜",
                    "n_filled": len(catalog["荤菜"]),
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

        # ①.5 偏好校准：5–10 条反馈 → 食材/口味/类别权重；低权重菜剔除，其余并入 GA 适应度
        calibration: dict | None = None
        quality: dict[str, float] | None = None
        if payload.feedback:
            weights = self._calibration(tuple((f.dish, f.liked) for f in payload.feedback))
            catalog, calibration = self._apply_calibration(catalog, weights)
            quality = {
                dish.name: weights.quality(dish.name)
                for slot in SEARCH_SLOTS
                for dish in catalog[slot]
            }
            relaxations.append(
                {
                    "kind": "preference",
                    "title": "偏好校准",
                    "detail": (
                        f"按 {calibration['n_feedback']} 条反馈更新食材/口味/类别权重："
                        f"{len(calibration['dropped'])} 道菜权重低于 {DROP_WEIGHT} 已从候选剔除，"
                        f"其余菜按权重折算成 quality（0–1）并入 GA 适应度（权重 {CALIB_W_QUALITY}）。"
                        "校准只改偏好，营养口径与硬/软约束判定不变。"
                    ),
                    "n_feedback": calibration["n_feedback"],
                    "n_dropped": len(calibration["dropped"]),
                }
            )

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
            for attempt in (small, big):
                pool, stats, library = self._build_pool(catalog, bounds, targets, attempt)
                if chosen is None or len(pool) > len(chosen[0]):
                    chosen = (pool, stats, library, bounds, targets)
                # 池子够用就停；池子够大但候选目录本身不够时，换大预算也补不出多样性
                if self._pool_can_cap(pool) or (
                    len(pool) >= MIN_POOL_DAYS and not self._catalog_can_cap(catalog)
                ):
                    break
            if chosen is not None and (
                self._pool_can_cap(chosen[0])
                or (len(chosen[0]) >= MIN_POOL_DAYS and not self._catalog_can_cap(catalog))
            ):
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

        objective = Objective(
            used_pool,
            {"cost": 0.4, "fiber": 0.2, "diversity": 0.4},
            MAX_USE,
            quality=quality,
            w_quality=CALIB_W_QUALITY,
        )
        (fitness, best, stats), history = run_ga(
            objective, random.Random(20261218), used_pool, library, small, catalog
        )
        if stats.max_uses > MAX_USE:
            # 一周 7 天、同菜 ≤ MAX_USE 次 ⇒ 每个坑位至少要 ceil(7 / MAX_USE) 道不同菜
            need_per_slot = -(-WEEK_DAYS // MAX_USE)
            thin = [slot for slot in SEARCH_SLOTS if len(catalog[slot]) < need_per_slot]
            distinct = len({name for day in best.days for name in day.names})
            if thin:
                cause = (
                    f"「同菜 ≤ {MAX_USE} 次/周」要求每个坑位至少有 {need_per_slot} 道不同菜"
                    f"（{WEEK_DAYS} 天 ÷ {MAX_USE} 次向上取整），但该画像下 "
                    + "、".join(f"{slot}只有 {len(catalog[slot])} 道" for slot in thin)
                    + "，凑不出满足上限的 7 天方案"
                )
            else:
                cause = (
                    f"「同菜 ≤ {MAX_USE} 次/周」下每个坑位的候选数都够"
                    f"（各 ≥ {need_per_slot} 道），但该画像的日菜单池（{len(pool)} 份）"
                    "里组不出完全满足上限的 7 天方案"
                )
            relaxations.append(
                {
                    "kind": "cap_relaxed",
                    "title": "同菜上限受候选数量限制",
                    "detail": (
                        cause
                        + f"；已按最小重复给出方案"
                        f"（一周 {distinct} 道不同菜，同菜最多 {stats.max_uses} 次）。"
                    ),
                    "max_dish_uses": stats.max_uses,
                    "max_use_limit": MAX_USE,
                    "distinct_dishes": distinct,
                    "required_distinct_per_slot": need_per_slot,
                    "thin_slots": {slot: len(catalog[slot]) for slot in thin},
                }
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
            "calibration": calibration,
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
    def _pool_can_cap(self, pool: list) -> bool:
        """池子是否足以支撑「同菜 ≤ MAX_USE 次/周」。

        一周 7 天共 49 个坑位，同一道菜最多用 MAX_USE 次，所以池里至少要有
        ⌈49 / MAX_USE⌉ 道不同的菜；而且每个坑位自身的候选也要够（7 天 ÷ MAX_USE 向上取整），
        不够就换更大搜索预算，仍不够则在报告里说明。
        """
        if len(pool) < MIN_POOL_DAYS:
            return False
        distinct = len({name for day in pool for name in day.names})
        if distinct * MAX_USE < WEEK_DAYS * len(SEARCH_SLOTS):
            return False
        need = -(-WEEK_DAYS // MAX_USE)
        for slot in range(len(SEARCH_SLOTS)):
            if len({day.dishes[slot].name for day in pool}) < need:
                return False
        return True

    @staticmethod
    def _catalog_can_cap(catalog: dict) -> bool:
        """候选目录本身能否支撑「同菜 ≤ MAX_USE」：每个坑位至少要 ⌈7 / MAX_USE⌉ 道菜。"""
        need = -(-WEEK_DAYS // MAX_USE)
        return all(len(catalog[slot]) >= need for slot in SEARCH_SLOTS)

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
        """Mifflin-St Jeor 参考能量（仅用于与「按 1800 kcal 口径评估」对照展示）。"""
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


@app.get("/dishes", summary="候选菜清单（偏好校准反馈用）")
def get_dishes() -> dict:
    planner = get_planner()
    order = {slot: index for index, slot in enumerate(SEARCH_SLOTS)}
    dishes = [
        {
            "name": dish.name,
            "category": dish.category,
            "flavor": planner.flavor_of.get(dish.name, ""),
        }
        for slot in SEARCH_SLOTS
        for dish in planner.catalog[slot]
    ]
    dishes.sort(key=lambda item: (order[item["category"]], item["name"]))
    return {"n_dishes": len(dishes), "categories": list(SEARCH_SLOTS), "dishes": dishes}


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
