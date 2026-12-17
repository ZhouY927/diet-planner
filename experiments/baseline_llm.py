"""纯大模型基线：给定画像直接让模型排 7 天菜单，再用约束评估器打分。

流程
----
1. 读取画像（轻体力活动成年女性、1800 kcal、无过敏）与 ``recipes.csv`` 的候选菜；
2. 调用模型生成 7 天 × 7 个坑位（早餐/主食/荤菜/素菜/汤/加餐/饮品）的菜单，
   菜名只能取自候选列表；
3. 用 ``src/constraints/evaluator.py`` 按每人份口径打分（硬约束违反 / 软约束缺口分开）；
4. 逐日结果写入 ``results/baseline_llm.csv``。

模型调用可插拔：``provider`` / ``base_url`` / ``model`` / ``api_key`` 全部从 ``.env``
（或同名环境变量）读取，``.env`` 不入库，模板见 ``.env.example``。当前只实现了
OpenAI 兼容的 ``/chat/completions`` 协议（DeepSeek、通义、Moonshot 等均一致）。

本机没有可用 API key 时，自动退回**占位基线**：按类别随机抽样生成菜单，
用于验证流程与输出格式，结果会显式标注"真实模型未接入"。

运行::

    python experiments/baseline_llm.py                 # 有 key 走模型，无 key 走占位基线
    python experiments/baseline_llm.py --provider placeholder
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from constraints.evaluator import PROFILE, MenuEvaluator  # noqa: E402

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_OUT = REPO_ROOT / "results" / "baseline_llm.csv"
ENV_FILE = REPO_ROOT / ".env"

SLOTS = ("早餐", "主食", "荤菜", "素菜", "汤", "加餐", "饮品")
MAX_USE = 3  # 同一道菜一周最多出现次数
PLACEHOLDER_PROVIDER = "placeholder"
PLACEHOLDER_NOTE = "真实模型未接入：未配置可用 API key，本行为按类别随机抽样的占位基线"


@dataclass
class ModelConfig:
    """模型调用配置（全部来自 .env 或环境变量）。"""

    provider: str = "openai"
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    temperature: float = 0.7
    timeout: float = 120.0

    @property
    def is_placeholder(self) -> bool:
        return self.provider == PLACEHOLDER_PROVIDER

    @property
    def usable(self) -> bool:
        return bool(self.provider and self.base_url and self.model and self.api_key)


def read_env(path: Path = ENV_FILE) -> dict[str, str]:
    """读取极简 KEY=VALUE 形式的 .env（不引入额外依赖）。"""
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


def load_config(provider_override: str | None = None, env_path: Path = ENV_FILE) -> ModelConfig:
    """合并 .env 与同名环境变量（环境变量优先）。"""
    env = read_env(env_path)

    def pick(key: str, default: str = "") -> str:
        return str(os.environ.get(key, env.get(key, default))).strip()

    provider = (provider_override or pick("LLM_PROVIDER", "openai")).strip().lower()
    return ModelConfig(
        provider=provider,
        base_url=pick("LLM_BASE_URL", "https://api.deepseek.com/v1"),
        model=pick("LLM_MODEL", "deepseek-chat"),
        api_key=pick("LLM_API_KEY"),
        temperature=float(pick("LLM_TEMPERATURE", "0.7") or 0.7),
        timeout=float(pick("LLM_TIMEOUT", "120") or 120),
    )


def load_candidates(data_dir: Path) -> dict[str, list[str]]:
    recipes = pd.read_csv(data_dir / "recipes.csv", encoding="utf-8-sig")
    candidates = {slot: [] for slot in SLOTS}
    for row in recipes.to_dict("records"):
        category = str(row["类别"]).strip()
        if category in candidates:
            candidates[category].append(str(row["菜名"]).strip())
    return candidates


def build_messages(candidates: dict[str, list[str]], days: int) -> list[dict]:
    lines = [f"- {slot}（{len(candidates[slot])} 道）：" + "、".join(candidates[slot]) for slot in SLOTS]
    system = (
        "你是一位注册营养师，需要在给定约束下为一位成年人排出每日菜单。"
        "只输出一个 JSON 对象，不要输出解释、Markdown 或代码块。"
    )
    user = f"""请为以下人员排出 {days} 天菜单。

人员画像：{PROFILE['population']}；每日能量目标 {PROFILE['energy_kcal']:.0f} kcal；过敏：{PROFILE['allergies']}。

每日营养约束（每人份）：能量 1800±10%、蛋白质 ≥55 g、钠 ≤2000 mg、钙 ≥800 mg、铁 ≥20 mg、
膳食纤维 ≥25 g。

候选菜品（菜名必须逐字取自下列列表，不得自创、不得改写）：
{chr(10).join(lines)}

规则：
1) 每天恰好 7 道菜，{"/".join(SLOTS)} 各 1 道，且必须来自对应类别；
2) 同一道菜在 {days} 天内最多出现 {MAX_USE} 次；
3) 尽量让每天的 5 项硬约束（能量/蛋白/钠/钙/铁）同时达标，膳食纤维尽量 ≥25 g；
4) 只输出如下结构的 JSON，不要任何额外文字：
{{"days": [{{"day": 1, "dishes": {{{", ".join(f'"{s}": "菜名"' for s in SLOTS)}}}}}]}}"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def call_model(config: ModelConfig, messages: list[dict]) -> str:
    """调用 OpenAI 兼容的 /chat/completions 接口，返回首条回复文本。"""
    url = config.base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {config.api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=config.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # 便于定位 key/模型名问题
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"模型接口返回 HTTP {exc.code}: {detail}") from exc
    return body["choices"][0]["message"]["content"]


def extract_json(text: str) -> dict:
    """从模型回复中取出 JSON（容忍 ```json 代码块或前后多余文字）。"""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"回复中找不到 JSON：{text[:200]!r}")
    return json.loads(text[start : end + 1])


def normalize_menu(payload: dict, candidates: dict[str, list[str]], days: int) -> tuple[list[list[str]], list[str], list[str]]:
    """把模型返回的 JSON 规整成 ``days`` 组菜名，并记录非法菜名与类别错位。"""
    allowed = {name for names in candidates.values() for name in names}
    slot_set = {slot: set(names) for slot, names in candidates.items()}
    menu: list[list[str]] = []
    invalid: list[str] = []
    misplaced: list[str] = []

    for i, day in enumerate(payload.get("days", []), start=1):
        dishes = day.get("dishes", {})
        row: list[str] = []
        if isinstance(dishes, dict):
            for slot in SLOTS:
                name = str(dishes.get(slot, "")).strip()
                if name and name in allowed:
                    row.append(name)
                    if name not in slot_set[slot]:
                        misplaced.append(f"D{i}/{slot}:{name}")
                elif name:
                    invalid.append(f"D{i}/{slot}:{name}")
        else:  # 兼容按坑位顺序给出的数组
            for slot, name in zip(SLOTS, [str(x).strip() for x in dishes]):
                if name and name in allowed:
                    row.append(name)
                    if name not in slot_set[slot]:
                        misplaced.append(f"D{i}/{slot}:{name}")
                elif name:
                    invalid.append(f"D{i}/{slot}:{name}")
        if row:
            menu.append(row)
    if len(menu) < days:
        menu.extend([] for _ in range(days - len(menu)))
    return menu[:days], invalid, misplaced


def generate_placeholder(candidates: dict[str, list[str]], days: int, seed: int) -> list[list[str]]:
    """占位基线：每个坑位按类别随机抽样（不保证满足任何约束，这正是基线要暴露的）。"""
    rng = random.Random(seed)
    return [[rng.choice(candidates[slot]) for slot in SLOTS] for _ in range(days)]


def score_week(evaluator: MenuEvaluator, menu: list[list[str]]) -> list[dict]:
    rows = []
    for day_no, dishes in enumerate(menu, start=1):
        if not dishes:
            continue
        result = evaluator.evaluate(dishes)
        per = result["per_serving"]
        violations = ";".join(
            f"{v['field']}={v['value']:.1f}({v['direction']})" for v in result["hard_violations"]
        )
        rows.append(
            {
                "day": day_no,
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
            }
        )
    return rows


def write_results(rows: list[dict], config: ModelConfig, note: str, out_path: Path) -> None:
    run_id = datetime.now().strftime("%Y%m%dT%H%M%S")
    for row in rows:
        row.update(
            {
                "run_id": run_id,
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "provider": config.provider,
                "model": config.model if not config.is_placeholder else PLACEHOLDER_PROVIDER,
                "is_placeholder": int(config.is_placeholder),
                "note": note,
            }
        )
    columns = [
        "run_id", "generated_at", "provider", "model", "is_placeholder", "day",
        "n_dishes", "kcal", "protein_g", "sodium_mg", "calcium_mg", "iron_mg", "fiber_g",
        "cost_yuan", "hard_passed", "hard_violations", "hard_unknown", "fiber_gap",
        "fiber_passed", "dishes", "note",
    ]
    frame = pd.DataFrame(rows)[columns]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n结果已写入 {out_path}（{len(frame)} 行）")


def print_report(rows: list[dict], config: ModelConfig) -> None:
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
        print("（没有可评估的菜单）")
        return
    n = len(rows)
    print()
    print("—— 基线汇总（每人份/天）——")
    for field, digits in (("kcal", 0), ("protein_g", 1), ("sodium_mg", 0), ("calcium_mg", 0), ("iron_mg", 1), ("fiber_g", 1)):
        values = [r[field] for r in rows if r[field] is not None]
        if values:
            print(f"  {field:<12} 均值 {sum(values) / len(values):.{digits}f}（{min(values):.{digits}f}–{max(values):.{digits}f}）")
    print(f"  硬约束 5 项全部达标的白天数: {sum(1 for r in rows if r['hard_passed'])}/{n}")
    print(f"  出现硬约束违反的天数: {sum(1 for r in rows if r['hard_violations'])}/{n}")
    print(f"  软约束（纤维 ≥25 g）达标天数: {sum(1 for r in rows if r['fiber_passed'] is True)}/{n}")
    print(f"  模型: {config.provider}/{config.model or '-'}"
          + ("（占位基线：真实模型未接入）" if config.is_placeholder else ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="纯大模型基线：模型直接生成 7 天菜单并用约束评估器打分")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261217, help="占位基线的随机种子")
    parser.add_argument("--provider", default=None, help="覆盖 .env 的 provider，如 openai / placeholder")
    parser.add_argument("--dump-prompt", action="store_true", help="只打印提示词，不调用模型")
    args = parser.parse_args(argv)

    config = load_config(args.provider)
    evaluator = MenuEvaluator(args.data_dir)
    candidates = load_candidates(args.data_dir)
    messages = build_messages(candidates, args.days)

    if args.dump_prompt:
        print(messages[1]["content"])
        return 0

    if not config.usable and not config.is_placeholder:
        print(f"[WARN] 未读到可用 API key（.env: {ENV_FILE}），退回占位基线：按类别随机抽样")
        config = ModelConfig(provider=PLACEHOLDER_PROVIDER, model=PLACEHOLDER_PROVIDER)

    if config.is_placeholder:
        menu = generate_placeholder(candidates, args.days, args.seed)
        note = PLACEHOLDER_NOTE
        print(f"占位基线（seed={args.seed}）：按类别随机抽样，共 {len(menu)} 天")
    else:
        print(f"调用模型 {config.provider}/{config.model} @ {config.base_url}")
        reply = call_model(config, messages)
        menu, invalid, misplaced = normalize_menu(extract_json(reply), candidates, args.days)
        note = "真实模型生成"
        if invalid:
            note += f"；非法菜名已剔除 {len(invalid)} 个: {', '.join(invalid)}"
            print(f"[WARN] 模型给出 {len(invalid)} 个不在 recipes.csv 中的菜名，已剔除: {', '.join(invalid)}")
        if misplaced:
            print(f"[WARN] {len(misplaced)} 个菜名与该坑位类别不符（保留评分）: {', '.join(misplaced)}")

    rows = score_week(evaluator, menu)
    print_report(rows, config)
    write_results(rows, config, note, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
