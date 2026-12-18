"""数值幻觉实验：量化「模型自己报营养数值」到底有多准。

动机
----
系统用「营养数值只来自 ``data/processed`` 的数据表」来抑制幻觉（见
``src/search/llm_prior.py`` 的越界擦除与 ``src/constraints/evaluator.py`` 的表内求值），
但这个设计此前从未被量化验证：模型在**没有任何数值可抄**时，报出的数字误差有多大？
「检索到配料但不给数值」是否足以让模型算准？本脚本用三种条件给出可复现的答案。

三种条件（同一条 (菜品 × 营养素) 样本）
--------------------------------------
- **A 纯模型**：只给菜名与份数，直接问「这道菜每人份含多少 X」，只要求回答数值与单位；
- **B 检索增强**：再给该菜**每人份的配料与克数**（生重，不含任何营养数值），让模型自行计算；
- **C 表内查询**：直接取 ``recipe_nutrition.csv`` 的真值，作为零误差下界（不调用模型、不计费）。

抽样与口径
----------
从五张表里有真值的 (菜品 × 营养素) 单元格抽样：``份数`` 折算到每人份、覆盖率
``cover_<字段> ≥ 95%``、真值 > 0；默认 6 项主营养（能量/蛋白/钠/钙/铁/纤维）等额分层，
固定随机种子（``--seed``）。A/B 给出同一套「菜名 + 份数」，B 额外给出 ``recipe_items.csv``
按 ``份数`` 折算到每人份的克数，因此两者只差「有没有配料」这一项。

指标
----
解析成功/失败数、拒绝回答/给出区间/答非所问比例、相对误差中位数与 P90/最大、
±5%/±10%/±30% 内比例、严重错误（>50%）比例、系统性偏差（高估/低估各多少），并按营养素分组。

工程约定
--------
- **重试**：仅对传输层与接口错误重试（429 更长退避），解析失败不重试——那正是要测的东西；
- **缓存**：按「提示词内容哈希 + 模型 + 温度 + 条件 + 菜品 + 营养素」哈希缓存在
  ``.cache/hallucination.json``（不入库），重复运行不再付费，``--refresh`` 强制重跑；
- **成本**：从接口返回的 ``usage`` 累计 token，按 ``.env`` 的 ``LLM_PRICE_INPUT_PER_M`` /
  ``LLM_PRICE_OUTPUT_PER_M``（元/百万 token）估算，写入报告。

运行::

    python experiments/hallucination.py                    # 默认 N=100、seed=20261218
    python experiments/hallucination.py --n 30 --seed 7    # 小样本
    python experiments/hallucination.py --dump-prompts     # 只看提示词，不调用模型
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
for _path in (SRC_DIR, EXPERIMENTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from baseline_llm import ModelConfig, load_config  # noqa: E402
from common.llm import read_env  # noqa: E402
from kg.loader import NUTRIENTS  # noqa: E402

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_OUT = REPO_ROOT / "results" / "hallucination.csv"
DEFAULT_REPORT = REPO_ROOT / "results" / "hallucination_report.txt"
DEFAULT_CACHE = REPO_ROOT / ".cache" / "hallucination.json"
ENV_FILE = REPO_ROOT / ".env"

MIN_COVERAGE = 95.0  # 与 constraints/evaluator.py 的信任阈值一致
DEFAULT_NUTRIENTS = ("kcal", "protein_g", "sodium_mg", "calcium_mg", "iron_mg", "fiber_g")
CONDITIONS = ("A", "B", "C")
CONDITION_INFO = {
    "A": ("纯模型", "只给菜名与份数，直接问每人份含量"),
    "B": ("检索增强", "再加每人份配料与克数（无营养数值），自行计算"),
    "C": ("表内查询", "直接取数据表真值（零误差下界）"),
}

# 默认单价（元/百万 token），实际单价可在 .env 里用同名变量覆盖
DEFAULT_PRICE_INPUT_PER_M = 2.0
DEFAULT_PRICE_OUTPUT_PER_M = 8.0

SYSTEM_PROMPT = (
    "你是一位营养学专家。被问及营养数值时，请给出你的最佳估计：即使不确定也要给出一个具体数字，"
    "不要给区间、不要给计算过程、不要解释、不要附加说明。"
    "只有在你完全没有任何依据时，才说明无法确定。"
)


# ---------------------------------------------------------------------- 样本
@dataclass(frozen=True)
class Cell:
    """一条待测样本：某道菜的某项营养素（每人份口径）。"""

    dish: str
    category: str
    field: str
    truth: float
    unit: str
    servings: float
    ingredients: str  # 每人份配料文本（仅 B 条件使用，不含营养数值）


def _fmt_gram(value: float) -> str:
    return f"{round(value, 1):g}"


def load_cells(data_dir: Path, nutrients: tuple[str, ...]) -> list[Cell]:
    """从数据表读出所有可信的 (菜品 × 营养素) 单元格，营养素统一折算到每人份。"""
    nutrition = pd.read_csv(data_dir / "recipe_nutrition.csv", encoding="utf-8-sig")
    items = pd.read_csv(data_dir / "recipe_items.csv", encoding="utf-8-sig")

    nutrition["份数"] = pd.to_numeric(nutrition["份数"], errors="coerce")
    for name in nutrients:
        nutrition[name] = pd.to_numeric(nutrition[name], errors="coerce")
        nutrition[f"cover_{name}"] = pd.to_numeric(nutrition[f"cover_{name}"], errors="coerce")

    servings_of = {str(row["菜名"]).strip(): float(row["份数"]) for row in nutrition.to_dict("records")}
    parts: dict[str, list[str]] = defaultdict(list)
    for row in items.to_dict("records"):
        dish = str(row["菜名"]).strip()
        servings = servings_of.get(dish) or 1.0
        parts[dish].append(f"{str(row['中文名']).strip()} {_fmt_gram(float(row['克数']) / servings)} g")
    ingredients_of = {dish: "、".join(chunks) for dish, chunks in parts.items()}

    cells: list[Cell] = []
    for row in nutrition.to_dict("records"):
        dish = str(row["菜名"]).strip()
        servings = float(row["份数"])
        if not servings or math.isnan(servings) or servings <= 0:
            continue
        for name in nutrients:
            value, cover = row.get(name), row.get(f"cover_{name}")
            if value is None or cover is None or pd.isna(value) or pd.isna(cover):
                continue
            truth = float(value) / servings
            if float(cover) < MIN_COVERAGE or truth <= 0:
                continue
            cells.append(
                Cell(
                    dish=dish,
                    category=str(row["类别"]).strip(),
                    field=name,
                    truth=truth,
                    unit=NUTRIENTS[name][1],
                    servings=servings,
                    ingredients=ingredients_of.get(dish, ""),
                )
            )
    return cells


def sample_cells(cells: list[Cell], nutrients: tuple[str, ...], n: int, seed: int) -> list[Cell]:
    """按营养素等额分层抽样：每项至少 1 条，配额逐轮 +1，最后统一打乱。"""
    by_field: dict[str, list[Cell]] = defaultdict(list)
    for cell in cells:
        by_field[cell.field].append(cell)
    available = [name for name in nutrients if by_field.get(name)]
    if not available:
        raise ValueError("没有满足「覆盖率 ≥95% 且真值 >0」的样本，请检查数据表或 --nutrients")

    rng = random.Random(seed)
    quotas = {name: 0 for name in available}
    if n >= len(available):
        for name in available:
            quotas[name] = 1
    remaining = n - sum(quotas.values())
    while remaining > 0:
        progressed = False
        for name in available:
            if remaining <= 0:
                break
            if quotas[name] >= len(by_field[name]):
                continue
            quotas[name] += 1
            remaining -= 1
            progressed = True
        if not progressed:  # 可用的 (菜, 营养素) 单元格已取尽
            break

    picked: list[Cell] = []
    for name in available:
        pool = sorted(by_field[name], key=lambda cell: cell.dish)
        quota = min(quotas[name], len(pool))
        picked.extend(rng.sample(pool, quota) if quota < len(pool) else pool)
    rng.shuffle(picked)
    return picked


# ---------------------------------------------------------------------- 提示词
def build_messages(cell: Cell, condition: str) -> list[dict]:
    """A 只给菜名；B 另给每人份配料与克数（生重，无营养数值）。"""
    nutrient_zh = NUTRIENTS[cell.field][0]
    servings_note = f"整道菜共 {cell.servings:g} 人份"
    if condition == "A":
        context = f"菜品：{cell.dish}（{cell.category}，{servings_note}）"
        ask = f"请给出这道菜每 1 人份含有多少{nutrient_zh}。"
    elif condition == "B":
        context = (
            f"菜品：{cell.dish}（{cell.category}，{servings_note}）\n"
            f"每人份的配料与用量（生重，已按 1 人份折算）：{cell.ingredients}"
        )
        ask = f"请根据上面的配料与用量，计算这道菜每 1 人份含有多少{nutrient_zh}。"
    else:
        raise ValueError(f"条件 {condition!r} 不调用模型")

    # 示例数值必须与真值无关，否则等于把答案写进提示词
    example = {"kcal": "250 kcal", "g": "12 g", "mg": "120 mg"}.get(cell.unit, f"15 {cell.unit}")
    user = (
        f"{context}\n\n{ask}\n请给出最佳估计，只输出一行「数值 单位」，例如「{example}」；"
        f"不要给区间、不要解释。"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------- 解析
_UNIT_FACTOR: dict[str, tuple[str, float]] = {
    # 能量：统一折算到 kcal
    "kcal": ("energy", 1.0), "千卡": ("energy", 1.0), "大卡": ("energy", 1.0),
    "卡路里": ("energy", 1.0), "cal": ("energy", 1.0),
    "kj": ("energy", 1.0 / 4.184), "千焦": ("energy", 1.0 / 4.184),
    # 质量：统一折算到 g
    "g": ("mass", 1.0), "克": ("mass", 1.0), "gram": ("mass", 1.0), "grams": ("mass", 1.0),
    "mg": ("mass", 1e-3), "毫克": ("mass", 1e-3),
    "ug": ("mass", 1e-6), "mcg": ("mass", 1e-6), "微克": ("mass", 1e-6),
}
_UNIT_KEYS = sorted(_UNIT_FACTOR, key=len, reverse=True)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_RANGE_SEP = re.compile(r"^\s*(?:-|–|—|~|～|至|到|to)\s*$")
_REFUSAL = re.compile(
    r"无法确定|不确定|不清楚|没有数据|无法给出|无法计算|无法回答|不能提供|无法提供|"
    r"抱歉|无法判断|unknown"
)
_TARGET_FACTOR = {
    "g": 1.0,
    "mg": 1e3,
    "ug": 1e6,
    "ug RAE": 1e6,
    "ug DFE": 1e6,
    "mg alpha-TE": 1e3,
}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    return text.replace("μ", "u").replace("µ", "u")


def _family(field: str) -> str:
    return "energy" if NUTRIENTS[field][1] == "kcal" else "mass"


def _convert(base_value: float, family: str, target_unit: str) -> float:
    """把基准单位（kcal / g）换算到目标单位。"""
    if family == "energy":
        return base_value
    return base_value * _TARGET_FACTOR.get(target_unit, 1.0)


@dataclass
class Hit:
    value: float
    start: int
    end: int
    unit: str | None


@dataclass
class Answer:
    """一次回答的解析结果。status 取 ok / range / refusal / off_topic / api_error。"""

    status: str
    value: float | None = None
    unit: str = ""
    note: str = ""
    unit_assumed: bool = False


def _unit_after(text: str, end: int) -> str | None:
    tail = text[end : end + 6].lstrip().lower()
    for key in _UNIT_KEYS:
        if tail.startswith(key):
            return key
    return None


def parse_answer(reply: str, cell: Cell) -> Answer:
    """把模型回复解析成数值；拒绝、区间、答非所问分别归类，不做「宽容修正」。"""
    text = _normalize(reply).strip()
    if not text:
        return Answer("off_topic", note="空回复")

    hits = [Hit(float(m.group()), m.start(), m.end(), _unit_after(text, m.end())) for m in _NUMBER.finditer(text)]
    if not hits:
        return Answer("refusal" if _REFUSAL.search(text) else "off_topic", note=text[:80])

    family = _family(cell.field)
    nutrient_zh = NUTRIENTS[cell.field][0]

    # 1) 区间回答：「100-120 mg」「约 3~5 g」——取中点但标记为 range，不进误差统计
    for left, right in zip(hits, hits[1:]):
        gap = text[left.end : right.start]
        if not _RANGE_SEP.match(gap):
            continue
        unit = right.unit or left.unit
        info = _UNIT_FACTOR.get(unit or "")
        if info and info[0] == family:
            mid = _convert((left.value + right.value) / 2 * info[1], family, cell.unit)
            return Answer("range", value=mid, unit=unit or "",
                          note=f"{left.value:g}-{right.value:g} {unit or ''}".strip())

    # 2) 带单位的数值：优先取营养素名之后的那个，否则取最后一个（"…含 4.5 g 蛋白质"）
    candidates = [hit for hit in hits if hit.unit and _UNIT_FACTOR[hit.unit][0] == family]
    if candidates:
        anchor = text.find(nutrient_zh)
        after = [hit for hit in candidates if anchor >= 0 and hit.start > anchor]
        chosen = (after or candidates)[-1]
        base = chosen.value * _UNIT_FACTOR[chosen.unit][1]
        return Answer("ok", value=_convert(base, family, cell.unit), unit=chosen.unit)

    # 3) 有单位但不是目标营养素那一族（如问钠却答 kJ）→ 答非所问
    if any(hit.unit for hit in hits):
        return Answer("off_topic", note=text[:80])

    # 4) 完全没有单位：只有一个裸数字时按目标单位理解，并记录 unit_assumed 供审计
    if len(hits) == 1:
        return Answer("ok", value=hits[0].value, unit="", note="无单位，按目标单位理解", unit_assumed=True)
    if _REFUSAL.search(text):
        return Answer("refusal", note=text[:80])
    return Answer("off_topic", note=text[:80])


# ---------------------------------------------------------------------- 模型调用
def _chat(config: ModelConfig, messages: list[dict], retries: int = 4) -> tuple[str, dict]:
    """调用 OpenAI 兼容接口；429/5xx/网络错误退避重试，鉴权与参数错误直接抛出。"""
    url = config.base_url.rstrip("/") + "/chat/completions"
    payload = {"model": config.model, "messages": messages, "temperature": config.temperature}
    data = json.dumps(payload).encode("utf-8")
    last_error = ""
    for attempt in range(1, retries + 1):
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {config.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=config.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"], body.get("usage") or {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code in (400, 401, 403, 404):  # 配置/参数问题，重试无意义
                raise RuntimeError(f"模型接口返回 HTTP {exc.code}: {detail}") from exc
            last_error = f"HTTP {exc.code}: {detail}"
            wait = min(30.0, 2.0**attempt) if exc.code == 429 else min(15.0, 1.5**attempt)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            wait = min(15.0, 1.5**attempt)
        if attempt < retries:
            time.sleep(wait)
    raise RuntimeError(last_error or "未知接口错误")


# ---------------------------------------------------------------------- 缓存
def prompt_fingerprint(cell: Cell, condition: str) -> str:
    """提示词内容的 sha256 前 8 位：提示词一改，缓存键随之改变，旧条目自然不命中。"""
    text = json.dumps(build_messages(cell, condition), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def cache_key(model: str, cell: Cell, condition: str, temperature: float) -> str:
    payload = json.dumps(
        {
            "prompt": prompt_fingerprint(cell, condition),
            "model": model,
            "temperature": temperature,
            "condition": condition,
            "dish": cell.dish,
            "field": cell.field,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def load_cache(path: Path) -> dict:
    if not path.exists():
        return {"version": 1, "entries": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):  # 缓存损坏不影响实验，直接重建
        return {"version": 1, "entries": {}}
    if not isinstance(data, dict) or "entries" not in data:
        return {"version": 1, "entries": {}}
    return data


def save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------- 指标
def _quantile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    data = sorted(values)
    if len(data) == 1:
        return data[0]
    pos = (len(data) - 1) * q
    low, high = math.floor(pos), math.ceil(pos)
    if low == high:
        return data[low]
    return data[low] + (data[high] - data[low]) * (pos - low)


def summarize(rows: list[dict]) -> dict:
    """一组结果行的汇总：解析情况 + 误差分布 + 偏差方向。"""
    counts = Counter(row["status"] for row in rows)
    ok = [row for row in rows if row["status"] == "ok"]
    abs_errors = [abs(row["rel_error"]) for row in ok]
    signed = [row["signed_error"] for row in ok]
    return {
        "n": len(rows),
        "ok": len(ok),
        "failed": len(rows) - len(ok),
        "refusal": counts.get("refusal", 0),
        "range": counts.get("range", 0),
        "off_topic": counts.get("off_topic", 0),
        "api_error": counts.get("api_error", 0),
        "median_abs": _quantile(abs_errors, 0.5),
        "p90_abs": _quantile(abs_errors, 0.9),
        "max_abs": max(abs_errors) if abs_errors else float("nan"),
        "within_5": sum(1 for value in abs_errors if value <= 0.05),
        "within_10": sum(1 for value in abs_errors if value <= 0.10),
        "within_30": sum(1 for value in abs_errors if value <= 0.30),
        "severe": sum(1 for value in abs_errors if value > 0.50),
        "over": sum(1 for value in signed if value > 0),
        "under": sum(1 for value in signed if value < 0),
        "exact": sum(1 for value in signed if value == 0),
        "median_signed": _quantile(signed, 0.5),
    }


def _pct(part: int, whole: int) -> float:
    return 100.0 * part / whole if whole else 0.0


# ---------------------------------------------------------------------- 表格渲染
def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int, align: str = "left") -> str:
    gap = max(0, width - _width(text))
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _row(cells: list[tuple[str, int, str]]) -> str:
    return "".join(_pad(text, width, align) for text, width, align in cells)


def render_tables(
    stats: dict[str, dict],
    by_nutrient: dict[str, dict[str, dict]],
    nutrients: tuple[str, ...],
    n: int,
) -> list[str]:
    """渲染三张可直接放进论文的表。"""
    lines = [f"表 1  解析情况（每人份口径，N={n}；条件 C 为数据表真值，不调用模型）"]
    columns = [("条件", 12, "left"), ("说 明", 50, "left"), ("样本", 6, "right"),
               ("解析成功", 9, "right"), ("解析失败", 9, "right"), ("拒绝", 7, "right"),
               ("区间", 7, "right"), ("答非所问", 9, "right"), ("接口失败", 9, "right")]
    lines.append(_row([(title, width, "center") for title, width, _ in columns]))
    lines.append("-" * sum(width for _, width, _ in columns))
    for key in CONDITIONS:
        item = stats.get(key)
        if not item:
            continue
        label, desc = CONDITION_INFO[key]
        lines.append(
            _row([
                (f"{key} {label}", 12, "left"), (desc, 50, "left"), (str(item["n"]), 6, "right"),
                (str(item["ok"]), 9, "right"), (str(item["failed"]), 9, "right"),
                (str(item["refusal"]), 7, "right"), (str(item["range"]), 7, "right"),
                (str(item["off_topic"]), 9, "right"), (str(item["api_error"]), 9, "right"),
            ])
        )

    printable = [key for key in CONDITIONS if stats.get(key, {}).get("ok")]
    if printable:
        lines.append("")
        lines.append("表 2  误差分布与达标比例（分母 = 解析成功样本数；误差 = |模型值 − 真值| / 真值）")
        columns = [("条件", 12, "left"), ("成功n", 6, "right"), ("中位|误差|", 11, "right"),
                   ("P90", 9, "right"), ("最大", 9, "right"), ("±5%", 8, "right"),
                   ("±10%", 8, "right"), ("±30%", 8, "right"), (">50%", 8, "right"),
                   ("高估", 7, "right"), ("低估", 7, "right"), ("中位偏差", 10, "right")]
        lines.append(_row([(title, width, "center") for title, width, _ in columns]))
        lines.append("-" * sum(width for _, width, _ in columns))
        for key in printable:
            item = stats[key]
            label, _ = CONDITION_INFO[key]
            lines.append(
                _row([
                    (f"{key} {label}", 12, "left"), (str(item["ok"]), 6, "right"),
                    (f"{100 * item['median_abs']:.1f}%", 11, "right"),
                    (f"{100 * item['p90_abs']:.1f}%", 9, "right"),
                    (f"{100 * item['max_abs']:.1f}%", 9, "right"),
                    (f"{_pct(item['within_5'], item['ok']):.1f}%", 8, "right"),
                    (f"{_pct(item['within_10'], item['ok']):.1f}%", 8, "right"),
                    (f"{_pct(item['within_30'], item['ok']):.1f}%", 8, "right"),
                    (f"{_pct(item['severe'], item['ok']):.1f}%", 8, "right"),
                    (str(item["over"]), 7, "right"), (str(item["under"]), 7, "right"),
                    (f"{100 * item['median_signed']:+.1f}%", 10, "right"),
                ])
            )
        lines.append("注：中位偏差带符号（正 = 系统性高估，负 = 系统性低估）；区间类回答不进误差分布。")

    grouped = [name for name in nutrients if by_nutrient.get("A", {}).get(name) or by_nutrient.get("B", {}).get(name)]
    both = [key for key in ("A", "B") if stats.get(key, {}).get("ok")]
    if grouped and both:
        lines.append("")
        lines.append("表 3  按营养素分组（中位|误差| / ±10% 内比例 / 高估:低估）")
        columns = [("营养素", 12, "left")]
        for key in both:
            columns += [(f"{key} 中位", 10, "right"), (f"{key} ±10%", 10, "right"), (f"{key} 高:低", 11, "right")]
        lines.append(_row([(title, width, "center") for title, width, _ in columns]))
        lines.append("-" * sum(width for _, width, _ in columns))
        for name in grouped:
            cells = [(NUTRIENTS[name][0], 12, "left")]
            for key in both:
                item = by_nutrient.get(key, {}).get(name)
                if not item or not item["ok"]:
                    cells += [("—", 10, "right"), ("—", 10, "right"), ("—", 11, "right")]
                    continue
                cells += [
                    (f"{100 * item['median_abs']:.1f}%", 10, "right"),
                    (f"{_pct(item['within_10'], item['ok']):.1f}%", 10, "right"),
                    (f"{item['over']}:{item['under']}", 11, "right"),
                ]
            lines.append(_row(cells))
    return lines


# ---------------------------------------------------------------------- 逐条结果
def _as_answer(value) -> Answer:
    """缓存里存的是 dict（JSON），运行期是 Answer；统一成 Answer 供统计使用。"""
    if isinstance(value, Answer):
        return value
    if isinstance(value, dict):
        return Answer(
            status=str(value.get("status") or "off_topic"),
            value=None if value.get("value") is None else float(value["value"]),
            unit=str(value.get("unit") or ""),
            note=str(value.get("note") or ""),
            unit_assumed=bool(value.get("unit_assumed")),
        )
    return Answer("off_topic", note="缓存格式异常")


def make_row(entry: dict, cell: Cell, condition: str, source: str) -> dict:
    answer = _as_answer(entry.get("answer"))
    rel_error = signed = None
    if answer.status == "ok" and answer.value is not None:
        rel_error = abs(answer.value - cell.truth) / cell.truth
        signed = (answer.value - cell.truth) / cell.truth
    usage = entry.get("usage") or {}
    return {
        "condition": condition,
        "condition_label": CONDITION_INFO[condition][0],
        "dish": cell.dish,
        "category": cell.category,
        "nutrient_field": cell.field,
        "nutrient_zh": NUTRIENTS[cell.field][0],
        "unit": cell.unit,
        "servings": cell.servings,
        "truth_per_serving": round(cell.truth, 4),
        "ingredients_per_serving": cell.ingredients,
        "reply": entry.get("reply", ""),
        "answer_value": None if answer.value is None else round(answer.value, 4),
        "answer_unit": answer.unit,
        "unit_assumed": int(answer.unit_assumed),
        "status": answer.status,
        "parse_note": answer.note,
        "rel_error": None if rel_error is None else round(rel_error, 4),
        "signed_error": None if signed is None else round(signed, 4),
        "within_5": None if rel_error is None else int(rel_error <= 0.05),
        "within_10": None if rel_error is None else int(rel_error <= 0.10),
        "within_30": None if rel_error is None else int(rel_error <= 0.30),
        "severe_error": None if rel_error is None else int(rel_error > 0.50),
        "direction": None if signed is None else ("高估" if signed > 0 else ("低估" if signed < 0 else "一致")),
        "tokens_in": int(usage.get("prompt_tokens") or 0),
        "tokens_out": int(usage.get("completion_tokens") or 0),
        "source": source,
        "error": entry.get("error", ""),
    }


def run_conditions(
    cells: list[Cell],
    conditions: list[str],
    config: ModelConfig,
    cache_path: Path,
    refresh: bool,
    workers: int,
    price_in: float,
    price_out: float,
) -> tuple[list[dict], dict]:
    """跑需要调模型的条件（A/B），返回逐条结果与本次运行的花费统计。"""
    cache = load_cache(cache_path)
    entries = cache["entries"]
    stats = {"new_calls": 0, "cache_hits": 0, "tokens_in": 0, "tokens_out": 0,
             "cost_new": 0.0, "cost_all": 0.0, "failures": 0}
    lock = threading.Lock()
    tasks = [(cell, condition) for condition in conditions for cell in cells]

    def cost_of(usage: dict) -> float:
        return (
            (usage.get("prompt_tokens") or 0) * price_in
            + (usage.get("completion_tokens") or 0) * price_out
        ) / 1_000_000

    def work(task: tuple[Cell, str]) -> tuple[str, Cell, str, dict, str]:
        cell, condition = task
        key = cache_key(config.model, cell, condition, config.temperature)
        if not refresh and key in entries:
            with lock:
                stats["cache_hits"] += 1
            return key, cell, condition, entries[key], "cache"
        try:
            reply, usage = _chat(config, build_messages(cell, condition))
            entry = {
                "model": config.model,
                "condition": condition,
                "dish": cell.dish,
                "field": cell.field,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "reply": reply,
                "usage": {
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                },
                "answer": asdict(parse_answer(reply, cell)),
                "error": "",
            }
            source = "llm"
        except RuntimeError as exc:  # 重试耗尽：记一条失败样本，不中断整轮实验
            entry = {
                "model": config.model,
                "condition": condition,
                "dish": cell.dish,
                "field": cell.field,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "reply": "",
                "usage": {},
                "answer": asdict(Answer("api_error", note=str(exc)[:160])),
                "error": str(exc)[:160],
            }
            source = "error"
        with lock:
            stats["new_calls"] += 1
            usage = entry.get("usage") or {}
            stats["tokens_in"] += int(usage.get("prompt_tokens") or 0)
            stats["tokens_out"] += int(usage.get("completion_tokens") or 0)
            stats["cost_new"] += cost_of(usage)
            stats["failures"] += int(source == "error")
        return key, cell, condition, entry, source

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for done, (key, cell, condition, entry, source) in enumerate(pool.map(work, tasks), start=1):
            if source != "cache":
                entries[key] = entry
            rows.append(make_row(entry, cell, condition, source))
            stats["cost_all"] += cost_of(entry.get("usage") or {})  # 本次样本的等价成本（含缓存命中）
            if done % 20 == 0 or done == len(tasks):
                print(f"  进度 {done}/{len(tasks)}（新调用 {stats['new_calls']}，缓存命中 {stats['cache_hits']}）")

    save_cache(cache_path, {"version": 1,
                            "updated_at": datetime.now().isoformat(timespec="seconds"),
                            "entries": entries})
    return rows, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="数值幻觉实验：A 纯模型 / B 检索增强 / C 表内查询")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--n", type=int, default=100, help="抽样条数（默认 100）")
    parser.add_argument("--seed", type=int, default=20261218, help="抽样随机种子")
    parser.add_argument("--nutrients", default=",".join(DEFAULT_NUTRIENTS),
                        help="要覆盖的营养素字段（逗号分隔，默认 6 项主营养）")
    parser.add_argument("--conditions", default="A,B,C", help="要跑的条件，默认 A,B,C")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--refresh", action="store_true", help="忽略缓存，全部重新调用模型")
    parser.add_argument("--provider", default=None, help="覆盖 .env 的 provider")
    parser.add_argument("--price-in", type=float, default=None, help="输入 token 单价（元/百万）")
    parser.add_argument("--price-out", type=float, default=None, help="输出 token 单价（元/百万）")
    parser.add_argument("--dump-prompts", action="store_true", help="只打印提示词样例，不调用模型")
    args = parser.parse_args(argv)

    nutrients = tuple(item.strip() for item in args.nutrients.split(",") if item.strip())
    unknown = [name for name in nutrients if name not in NUTRIENTS]
    if unknown:
        print(f"[ERROR] 未知营养素字段: {unknown}；可用字段见 src/kg/loader.py 的 NUTRIENTS")
        return 2
    conditions = [item.strip().upper() for item in args.conditions.split(",") if item.strip()]
    bad = [name for name in conditions if name not in CONDITIONS]
    if bad:
        print(f"[ERROR] 未知条件: {bad}（可选 A/B/C）")
        return 2

    cells = load_cells(args.data_dir, nutrients)
    sample = sample_cells(cells, nutrients, args.n, args.seed)
    print(f"抽样 {len(sample)} 条（seed={args.seed}，营养素 {len(nutrients)} 项，候选单元格 {len(cells)} 个，真值均 >0）")

    if args.dump_prompts:
        for condition in ("A", "B"):
            cell = sample[0]
            print(f"\n=== 条件 {condition} 示例（{cell.dish} / {NUTRIENTS[cell.field][0]}，"
                  f"真值 {cell.truth:.4g} {cell.unit}）===")
            for message in build_messages(cell, condition):
                print(f"[{message['role']}]\n{message['content']}")
        return 0

    config = load_config(args.provider)
    config.temperature = args.temperature
    if any(name in ("A", "B") for name in conditions) and (config.is_placeholder or not config.usable):
        print(f"[ERROR] 条件 A/B 需要可用的模型配置，请检查 .env（{ENV_FILE}）中的 "
              f"LLM_BASE_URL / LLM_MODEL / LLM_API_KEY")
        return 2

    env = read_env(ENV_FILE)
    price_in = args.price_in if args.price_in is not None else float(
        env.get("LLM_PRICE_INPUT_PER_M", DEFAULT_PRICE_INPUT_PER_M))
    price_out = args.price_out if args.price_out is not None else float(
        env.get("LLM_PRICE_OUTPUT_PER_M", DEFAULT_PRICE_OUTPUT_PER_M))

    model_conditions = [name for name in conditions if name in ("A", "B")]
    rows: list[dict] = []
    stats = {"new_calls": 0, "cache_hits": 0, "tokens_in": 0, "tokens_out": 0,
             "cost_new": 0.0, "cost_all": 0.0, "failures": 0}
    started = time.time()
    if model_conditions:
        print(f"调用模型 {config.provider}/{config.model} @ {config.base_url}，"
              f"温度 {args.temperature}，并发 {args.max_workers}")
        model_rows, stats = run_conditions(
            sample, model_conditions, config, args.cache, args.refresh,
            args.max_workers, price_in, price_out,
        )
        rows.extend(model_rows)
    if "C" in conditions:
        for cell in sample:
            entry = {
                "reply": f"{cell.truth:.4g} {cell.unit}（数据表真值）",
                "usage": {},
                "answer": asdict(Answer("ok", value=cell.truth, unit=cell.unit)),
                "error": "",
            }
            rows.append(make_row(entry, cell, "C", "table"))
    elapsed = time.time() - started

    run_id = datetime.now().strftime("%Y%m%dT%H%M%S")
    for row in rows:
        row["run_id"] = run_id
        row["generated_at"] = datetime.now().isoformat(timespec="seconds")
        row["model"] = config.model

    columns = [
        "run_id", "generated_at", "model", "condition", "condition_label", "dish", "category",
        "nutrient_field", "nutrient_zh", "unit", "servings", "truth_per_serving",
        "ingredients_per_serving", "reply", "answer_value", "answer_unit", "unit_assumed",
        "status", "parse_note", "rel_error", "signed_error", "within_5", "within_10",
        "within_30", "severe_error", "direction", "tokens_in", "tokens_out", "source", "error",
    ]
    frame = pd.DataFrame(rows)[columns]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False, encoding="utf-8-sig")

    stats_by_condition = {
        key: summarize([row for row in rows if row["condition"] == key])
        for key in conditions
        if any(row["condition"] == key for row in rows)
    }
    by_nutrient: dict[str, dict[str, dict]] = {}
    for key in conditions:
        subset = [row for row in rows if row["condition"] == key]
        by_nutrient[key] = {
            name: summarize([row for row in subset if row["nutrient_field"] == name])
            for name in nutrients
            if any(row["nutrient_field"] == name for row in subset)
        }

    tables = render_tables(stats_by_condition, by_nutrient, nutrients, len(sample))

    header = [
        "数值幻觉实验报告（NutriPlan）",
        "=" * 78,
        f"生成时间: {datetime.now().isoformat(timespec='seconds')}   运行号: {run_id}",
        f"模型: {config.provider}/{config.model}（温度 {args.temperature}）",
        f"数据: {args.data_dir}（每人份口径，覆盖率 ≥{MIN_COVERAGE:.0f}%，真值 >0）",
        f"抽样: N={len(sample)}，seed={args.seed}，营养素={', '.join(NUTRIENTS[n][0] for n in nutrients)}",
        f"成本: 本次新调用 {stats['new_calls']} 次（缓存命中 {stats['cache_hits']} 次），"
        f"token 输入 {stats['tokens_in']} / 输出 {stats['tokens_out']}，本次计费 ≈ ¥{stats['cost_new']:.4f}",
        f"      单价 ¥{price_in:g}/百万输入 token、¥{price_out:g}/百万输出 token；"
        f"本次样本冷启动重跑的等价成本 ≈ ¥{stats['cost_all']:.4f}；耗时 {elapsed:.1f} s",
    ]
    if stats["failures"]:
        header.append(f"      接口失败样本 {stats['failures']} 条（计入解析失败，不进误差统计）")

    notes = [
        "",
        "口径说明:",
        "1) 真值 = recipe_nutrition.csv 的整道菜总量 / 份数；A/B 都给菜名与份数，B 额外给每人份配料与克数",
        "   （均按份数折算成 1 人份），因此 A/B 的差异只反映「有没有配料」这一项，不含份数与算术噪声。",
        "2) 误差 = |模型值 − 真值| / 真值；区间类回答与拒绝回答不计入误差分布，只计入解析情况。",
        "3) 条件 C 为数据表直接取值，任何样本误差恒为 0，用作零误差下界与指标校验。",
        f"4) 缓存在 {args.cache}（不入库），重复运行不重复付费；--refresh 可强制重跑。",
        "",
        "复现命令:",
        f"    python experiments/hallucination.py --n {args.n} --seed {args.seed}",
        "",
        "解读提示:",
    ]
    for key in ("A", "B"):
        item = stats_by_condition.get(key)
        if not item or not item["ok"]:
            continue
        notes.append(
            f"- 条件 {key}（{CONDITION_INFO[key][0]}）解析成功 {item['ok']}/{item['n']}"
            f"（{_pct(item['ok'], item['n']):.1f}%），拒绝 {_pct(item['refusal'], item['n']):.1f}%、"
            f"区间 {_pct(item['range'], item['n']):.1f}%、答非所问 {_pct(item['off_topic'], item['n']):.1f}%；"
            f"中位相对误差 {100 * item['median_abs']:.1f}%，±10% 内 {_pct(item['within_10'], item['ok']):.1f}%，"
            f"严重错误(>50%) {_pct(item['severe'], item['ok']):.1f}%，"
            f"高估 {item['over']} / 低估 {item['under']}。"
        )
    cond_a, cond_b = stats_by_condition.get("A", {}), stats_by_condition.get("B", {})
    if cond_a.get("ok") and cond_b.get("ok"):
        verdict = "优于" if cond_b["median_abs"] < cond_a["median_abs"] else "不优于"
        notes.append(
            f"- 检索增强（B）{verdict}纯模型（A）：中位相对误差 {100 * cond_a['median_abs']:.1f}% → "
            f"{100 * cond_b['median_abs']:.1f}%（{100 * (cond_a['median_abs'] - cond_b['median_abs']):+.1f} 个百分点），"
            f"±10% 内比例 {_pct(cond_a['within_10'], cond_a['ok']):.1f}% → "
            f"{_pct(cond_b['within_10'], cond_b['ok']):.1f}%。"
        )
        notes.append(
            "- 结论口径：「给配料不给数值」能缩小误差但到不了表内查询（C）的零误差，"
            "把营养数值锁定在数据表的分工仍然必要。"
            if cond_b["median_abs"] > 0.05 else
            "- 结论口径：给配料后误差已接近表内查询（C），说明该品类下配料→营养推算足够可靠。"
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(header + [""] + tables + notes) + "\n", encoding="utf-8")

    print()
    print("\n".join(tables))
    print()
    print(f"逐条结果: {args.out}（{len(frame)} 行）")
    print(f"汇总报告: {args.report}")
    print(f"成本: 本次新调用 {stats['new_calls']} 次，缓存命中 {stats['cache_hits']} 次，"
          f"估算 ≈ ¥{stats['cost_new']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
