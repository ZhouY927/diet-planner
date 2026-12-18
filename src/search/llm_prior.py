"""大模型语义先验：给候选菜打 0–1 的「与画像契合度」并附一句理由。

定位
----
本模块只提供**语义信号**，是搜索（MCTS / GA）里「候选剪枝 + 先验打分」的一路输入：

- **只输出语义分与理由**：分值 ∈ [0, 1]、理由为一句话；提示词明确禁止模型给出任何营养数值，
  返回后还会再过一道 ``_sanitize_reason`` 把「数字 + 单位」擦掉（改写为「数值以数据表为准」）。
  营养数值一律来自 ``data/processed`` 的 CSV（``src/kg/loader.py`` / ``src/constraints/evaluator.py``），
  模型输出不参与营养口径、不进任何达标判定。
- **缓存**：结果按「模型 + 画像 + 候选菜集合」哈希缓存在 ``.cache/llm_prior.json``（不入库），
  同一画像重复求解不再调用模型（``source`` 记为 ``cache``）。
- **降级**：没有可用 API key、网络/接口失败、回复不是合法 JSON、或候选菜大面积缺失时，
  一律返回**中性分 0.5** 并在 ``note`` 里标注原因（``degraded=True``），绝不抛出到主流程；
  此时搜索行为与「关闭语义先验」等价，可作消融对照。

调用协议与 ``experiments/baseline_llm.py`` 一致：OpenAI 兼容的 ``/chat/completions``，
配置全部来自 ``.env``（``LLM_BASE_URL`` / ``LLM_MODEL`` / ``LLM_API_KEY`` / ``LLM_TIMEOUT``）。

运行（查看某画像下候选菜的语义分）::

    python src/search/llm_prior.py                 # 默认画像，打印得分最高/最低各 5 道
    python src/search/llm_prior.py --no-llm        # 只看降级路径（中性分）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_CACHE = REPO_ROOT / ".cache" / "llm_prior.json"
ENV_FILE = REPO_ROOT / ".env"

NEUTRAL_SCORE = 0.5  # 降级时所有菜取中性分，等价于「不给先验」
DEFAULT_PROFILE = "轻体力活动成年女性，每日能量目标 1800 kcal，无过敏，荤素不限，预算 30 元/天，口味不限"

# 理由里出现「数字 + 单位」就视为模型越界给了营养数值：擦掉并改写提示语
_NUTRITION_NUMBER = re.compile(
    r"\d+(?:\.\d+)?\s*(?:kcal|千卡|大卡|cal|kg|克|g|mg|毫克|ug|μg|微克|%|％)", re.IGNORECASE
)


@dataclass
class PriorResult:
    """一次语义先验的结果：分值表 + 来源/降级说明。"""

    scores: dict[str, dict] = field(default_factory=dict)  # 菜名 -> {"score": float, "reason": str}
    enabled: bool = False
    degraded: bool = False
    source: str = "disabled"  # disabled / llm / cache / fallback
    note: str = ""
    model: str = ""

    def score(self, name: str) -> float:
        """取某道菜的语义分；没有记录时返回中性分（保持主流程可用）。"""
        item = self.scores.get(name)
        return NEUTRAL_SCORE if item is None else float(item["score"])

    def reason(self, name: str) -> str:
        item = self.scores.get(name)
        return "" if item is None else str(item["reason"])

    def as_float_dict(self) -> dict[str, float]:
        """给搜索用的紧凑形式：{菜名: 分值}。"""
        return {name: float(item["score"]) for name, item in self.scores.items()}

    def summary(self) -> str:
        """一行可写进 CSV ``note`` / 报告的说明。"""
        return f"LLM 语义先验：{self.note}"


# ---------------------------------------------------------------------- 配置与缓存
def read_env(path: Path = ENV_FILE) -> dict[str, str]:
    """读取极简 KEY=VALUE 形式的 .env（不引入额外依赖，.env 不入库）。"""
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def model_config(env_path: Path = ENV_FILE) -> dict[str, str]:
    """合并 .env 与同名环境变量（环境变量优先），返回调用所需的四个字段。"""
    env = read_env(env_path)

    def pick(key: str, default: str = "") -> str:
        return str(os.environ.get(key, env.get(key, default))).strip()

    return {
        "base_url": pick("LLM_BASE_URL", "https://api.deepseek.com/v1"),
        "model": pick("LLM_MODEL", "deepseek-chat"),
        "api_key": pick("LLM_API_KEY"),
        "timeout": pick("LLM_TIMEOUT", "120") or "120",
    }


def cache_key(profile: str, model: str, dishes: list[str]) -> str:
    """画像 + 模型 + 候选菜集合的哈希：同一画像重复求解命中同一条缓存。"""
    payload = json.dumps(
        {"profile": profile, "model": model, "dishes": sorted(dishes)},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def load_cache(path: Path) -> dict:
    if not path.exists():
        return {"version": 1, "entries": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):  # 缓存损坏不影响主流程，直接重建
        return {"version": 1, "entries": {}}
    if not isinstance(data, dict) or "entries" not in data:
        return {"version": 1, "entries": {}}
    return data


def save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------- 提示词与调用
def build_messages(profile: str, dishes: list[tuple[str, str, str]]) -> list[dict]:
    """把画像与候选菜（菜名/类别/口味）拼成一次批处理请求，要求只回 JSON。"""
    lines = [f"- {name}（类别：{category}；口味：{flavor or '未标注'}）" for name, category, flavor in dishes]
    system = (
        "你是一位饮食偏好分析师。任务：只判断「候选菜与用户画像的语义契合度」，"
        "分值 0–1（1 表示非常契合），并给一句不超过 25 字的中文理由。"
        "严禁输出任何营养数值（能量、蛋白质、脂肪、碳水、钠、钙、铁、纤维等的数字），"
        "营养数据以数据表为准，不在你的职责范围内。"
        "只输出一个 JSON 对象，不要解释、不要 Markdown 代码块。"
    )
    user = f"""用户画像：{profile}

候选菜（共 {len(dishes)} 道，菜名必须原样返回，不得增删、不得改写）：
{chr(10).join(lines)}

请对每道菜给出契合度与理由，只输出如下结构的 JSON：
{{"items": [{{"name": "菜名", "score": 0.0, "reason": "一句中文理由（不含任何数字与单位）"}}]}}"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def call_model(config: dict[str, str], messages: list[dict], temperature: float = 0.0) -> str:
    """调用 OpenAI 兼容的 /chat/completions 接口，返回首条回复文本。"""
    url = config["base_url"].rstrip("/") + "/chat/completions"
    payload = {"model": config["model"], "messages": messages, "temperature": temperature}
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config['api_key']}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=float(config["timeout"])) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def extract_json(text: str) -> dict:
    """从模型回复里取出 JSON（容忍 ```json 代码块或前后多余文字）。"""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"回复中找不到 JSON：{text[:200]!r}")
    return json.loads(text[start : end + 1])


def _sanitize_reason(text: str) -> tuple[str, bool]:
    """擦掉理由里的营养数值（数字 + 单位），返回 (清洗后理由, 是否发生过擦除)。"""
    text = str(text).strip().replace("\n", " ")
    cleaned = _NUTRITION_NUMBER.sub("（数值以数据表为准）", text)
    return cleaned, cleaned != text


def normalize_scores(payload: dict, dishes: list[tuple[str, str, str]]) -> tuple[dict[str, dict], int]:
    """把模型回复规整成 {菜名: {score, reason}}；忽略不在候选表里的菜名，分值截断到 [0,1]。"""
    allowed = {name for name, _c, _f in dishes}
    scores: dict[str, dict] = {}
    stripped = 0
    for item in payload.get("items", []) or []:
        name = str(item.get("name", "")).strip()
        if name not in allowed or name in scores:
            continue
        try:
            value = float(item.get("score"))
        except (TypeError, ValueError):
            continue
        reason, did_strip = _sanitize_reason(item.get("reason", ""))
        stripped += int(did_strip)
        scores[name] = {"score": min(1.0, max(0.0, value)), "reason": reason}
    return scores, stripped


# ---------------------------------------------------------------------- 对外入口
def load_prior(
    profile: str,
    dishes: list[tuple[str, str, str]],
    enabled: bool = True,
    cache_path: Path = DEFAULT_CACHE,
    env_path: Path = ENV_FILE,
) -> PriorResult:
    """取一份语义先验：命中缓存 → 直接返回；否则调用模型；任何失败都降级为中性分。

    ``dishes`` 为 ``[(菜名, 类别, 口味), ...]``。返回的 ``scores`` 只含语义分与理由，
    不含任何营养数值。
    """
    names = [name for name, _c, _f in dishes]
    if not enabled:
        return PriorResult(
            scores={},
            enabled=False,
            degraded=False,
            source="disabled",
            note="已关闭（消融模式，搜索不接收语义信号）",
        )

    config = model_config(env_path)
    if not config["api_key"]:
        return PriorResult(
            scores={},
            enabled=True,
            degraded=True,
            source="fallback",
            note="降级：未配置 LLM_API_KEY，全部取中性分 0.5（不影响主流程）",
            model=config["model"],
        )

    key = cache_key(profile, config["model"], names)
    cache = load_cache(cache_path)
    cached = cache["entries"].get(key)
    if cached and set(names) <= set(cached.get("scores", {})):
        return PriorResult(
            scores=cached["scores"],
            enabled=True,
            degraded=False,
            source="cache",
            note=f"缓存命中（{config['model']}，{cached.get('created_at', '')[:19]}，覆盖 {len(cached['scores'])} 道菜）",
            model=config["model"],
        )

    try:
        reply = call_model(config, build_messages(profile, dishes))
        scores, stripped = normalize_scores(extract_json(reply), dishes)
        if not scores:
            raise ValueError("模型未返回任何合法候选菜")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, KeyError,
            ValueError, json.JSONDecodeError) as exc:  # 网络/协议/格式问题一律降级
        return PriorResult(
            scores={},
            enabled=True,
            degraded=True,
            source="fallback",
            note=f"降级：模型调用失败（{type(exc).__name__}: {str(exc)[:120]}），全部取中性分 0.5",
            model=config["model"],
        )

    cache["entries"][key] = {
        "model": config["model"],
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "profile": profile,
        "scores": scores,
    }
    save_cache(cache_path, cache)

    note = f"已调用 {config['model']}，覆盖 {len(scores)}/{len(names)} 道菜"
    if stripped:
        note += f"；已擦除 {stripped} 条理由中的营养数值（模型越界输出，营养口径仍以数据表为准）"
    return PriorResult(
        scores=scores,
        enabled=True,
        degraded=False,
        source="llm",
        note=note,
        model=config["model"],
    )


def dishes_from_csv(data_dir: Path = DEFAULT_DATA_DIR) -> list[tuple[str, str, str]]:
    """从 ``recipes.csv`` 取 (菜名, 类别, 口味)，作为语义先验的候选集合。"""
    frame = pd.read_csv(data_dir / "recipes.csv", encoding="utf-8-sig")
    return [
        (str(row["菜名"]).strip(), str(row["类别"]).strip(), str(row["口味"]).strip())
        for row in frame.to_dict("records")
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="大模型语义先验（只给 0–1 契合度与一句理由）")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--no-llm", action="store_true", help="关闭模型调用，演示降级路径")
    args = parser.parse_args(argv)

    dishes = dishes_from_csv(args.data_dir)
    prior = load_prior(args.profile, dishes, enabled=not args.no_llm, cache_path=args.cache)
    print(prior.summary())
    print(f"画像: {args.profile}")
    if not prior.scores:
        print(f"（{len(dishes)} 道候选菜全部取中性分 {NEUTRAL_SCORE}）")
        return 0
    ranked = sorted(prior.scores.items(), key=lambda kv: (-kv[1]["score"], kv[0]))
    print("\n契合度最高 5 道:")
    for name, item in ranked[:5]:
        print(f"  {item['score']:.2f}  {name}｜{item['reason']}")
    print("\n契合度最低 5 道:")
    for name, item in ranked[-5:]:
        print(f"  {item['score']:.2f}  {name}｜{item['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
