"""系统层自测：打 /health、/plan、/explain、错误结构与首页，输出可入库的文本报告。

先把服务起起来，再跑本脚本：

    uvicorn src.app.main:app --port 8011
    python experiments/app_selftest.py --base http://127.0.0.1:8011 --out results/app_report.txt

报告里的每个数字都来自当次 HTTP 响应，不含人工抄写；脚本不启动也不关闭服务。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "results" / "app_report.txt"

# 与前端 index.html 的 PRESETS 保持同构，确保测的是用户真实点的那份入参
PRESETS: list[tuple[str, dict[str, Any]]] = [
    (
        "高血压（预设）",
        {
            "name": "高血压", "sex": "female", "age": 55, "activity": "light",
            "conditions": ["hypertension"], "diet": "omnivore", "allergies": [],
            "lactose_intolerant": False, "budget": 30, "flavor": None,
        },
    ),
    (
        "素食（预设）",
        {
            "name": "素食", "sex": "female", "age": 30, "activity": "light",
            "conditions": [], "diet": "vegetarian", "allergies": [],
            "lactose_intolerant": False, "budget": 30, "flavor": None,
        },
    ),
    (
        "自定义·减脂+水产过敏+低预算+清淡（非预设画像）",
        {
            "name": "自定义画像", "sex": "female", "age": 28, "activity": "moderate",
            "conditions": ["weight_loss"], "diet": "omnivore", "allergies": ["seafood"],
            "lactose_intolerant": False, "budget": 12, "flavor": "清淡",
        },
    ),
]

FIELD_LABEL = {
    "kcal": "能量", "protein_g": "蛋白质", "sodium_mg": "钠",
    "calcium_mg": "钙", "iron_mg": "铁", "fiber_g": "膳食纤维",
}
FIELD_UNIT = {
    "kcal": "kcal", "protein_g": "g", "sodium_mg": "mg",
    "calcium_mg": "mg", "iron_mg": "mg", "fiber_g": "g",
}


class HttpResponse:
    def __init__(self, status: int, body: bytes, seconds: float) -> None:
        self.status = status
        self.body = body
        self.seconds = seconds

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


def request(base: str, path: str, payload: dict | None = None, timeout: float = 180.0) -> HttpResponse:
    """发一次请求；4xx/5xx 也正常返回，交给调用方判断。"""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base + path, data=data,
        headers={"Content-Type": "application/json"} if data else {},
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return HttpResponse(resp.status, resp.read(), time.perf_counter() - started)
    except urllib.error.HTTPError as exc:
        return HttpResponse(exc.code, exc.read(), time.perf_counter() - started)


def wait_until_warm(base: str, expected: int, timeout: float = 120.0) -> dict:
    """等后台预热把 expected 个画像跑完，否则测不到“命中缓存”那条路径。"""
    deadline = time.time() + timeout
    health: dict = {}
    while time.time() < deadline:
        resp = request(base, "/health")
        if resp.status == 200:
            health = resp.json()
            if len(health.get("warm", {})) >= expected and all(health["warm"].values()):
                return health
        time.sleep(2)
    return health


def fmt_targets(targets: dict) -> str:
    parts = []
    for name, spec in targets.items():
        parts.append(f"{name} {spec['target']}")
    return "；".join(parts)


def fmt_day_checks(day: dict, targets: dict) -> str:
    """逐项给出“数值（达标/未达标，目标 …）”，判定口径与后端 targets 一致。"""
    out = []
    for field, label in FIELD_LABEL.items():
        value = day["totals"].get(field)
        if value is None:
            out.append(f"{label} 覆盖不足未计入")
            continue
        spec = targets.get(label, {})
        low, high = spec.get("lower"), spec.get("upper")
        ok = (low is None or value >= low) and (high is None or value <= high)
        out.append(
            f"{label} {value:.1f} {FIELD_UNIT[field]}"
            f"（{'达标' if ok else '未达标'}，目标 {spec.get('target', '-')}）"
        )
    return "；".join(out)


def render_plan(idx: int, title: str, resp: HttpResponse, targets: dict) -> list[str]:
    lines: list[str] = []
    body = resp.json()
    prof = body["profile"]
    summary = body["summary"]
    diag = body["diagnostics"]
    pops = " → ".join(item["name_zh"] for item in prof["populations"])
    cached = "（命中进程内缓存）" if diag.get("cached") else "（实时计算）"
    lines.append(f"[{idx}] POST /plan  [{title}] -> HTTP {resp.status}  {resp.seconds:.2f}s{cached}")
    lines.append(
        f"    画像: {prof['name']}｜{'·'.join(prof['labels']) or '无特殊标签'}"
        f"｜参考能量 {prof['reference_energy_kcal']:.0f} kcal｜预算 {prof['budget']:.0f} 元/天"
    )
    lines.append(f"    人群链: {pops}")
    lines.append(f"    命中规则: {'、'.join(r['name_zh'] for r in body['rules'])}")
    lines.append(
        f"    周汇总: 硬约束达标 {summary['hard_passed_days']}/{summary['n_days']} 天；"
        f"纤维达标 {summary['fiber_passed_days']}/{summary['n_days']} 天；"
        f"周成本 {summary['cost_total_yuan']:.1f} 元"
        f"（日均 {summary['cost_mean_yuan']:.2f} 元，预算内 {summary['budget_ok_days']}/{summary['n_days']} 天）"
    )
    means = summary["means"]
    lines.append(
        "    周均营养: " + "；".join(
            f"{field} {means[field]:.1f}" for field in ("kcal", "protein_g", "sodium_mg",
                                                        "calcium_mg", "iron_mg", "fiber_g")
        )
    )
    lines.append(
        f"    多样性: 去重菜品 {summary['unique_dishes']} 道、去重食材 {summary['unique_ingredients']} 种、"
        f"同菜最多 {summary['max_dish_uses']} 次（上限 {summary['max_use_limit']}）"
    )
    lines.append(
        f"    日菜单池: {diag['pool_days']} 份，预算内 {diag['pool_days_budgeted']} 份，"
        f"参与 GA {diag['pool_days_used']} 份；候选坑位 {diag['candidates']}"
    )
    groups: dict[tuple, list[int]] = {}
    for day in body["week"]:
        groups.setdefault(tuple(d["name"] for d in day["dishes"]), []).append(day["day"])
    repeats = [days for days in groups.values() if len(days) > 1]
    if repeats:
        detail = "；".join("第 " + "、".join(str(d) for d in days) + " 天完全相同" for days in repeats)
        lines.append(
            f"    日菜单重复: {len(groups)} 份不同日菜单 / {summary['n_days']} 天（{detail}）"
        )
    else:
        lines.append(f"    日菜单重复: 无（{summary['n_days']} 天各不相同）")
    if body["relaxations"]:
        for item in body["relaxations"]:
            lines.append(f"    放宽记录［{item['title']}］{item['detail']}")
    else:
        lines.append("    放宽记录: 无（严格按画像口径求解）")

    for day in body["week"][:2]:
        state = "硬约束达标" if day["hard_passed"] else "硬约束未达标"
        lines.append(
            f"    第 {day['day']} 天（能量 {day['totals'].get('kcal', 0):.1f} kcal / "
            f"成本 {day['cost_yuan']:.2f} 元 / {state}）:"
        )
        lines.append("      " + "｜".join(f"{d['slot']}：{d['name']}" for d in day["dishes"]))
        lines.append("      " + fmt_day_checks(day, targets))

    # 挑一道带完整证据链的菜做示例，优先选最多菜品重复出现的坑位
    sample = None
    for day in body["week"]:
        for dish in day["dishes"]:
            if dish.get("evidence_path") and dish.get("reason"):
                sample = (dish["slot"], dish)
                break
        if sample:
            break
    if sample:
        slot, dish = sample
        path = " → ".join(dish["evidence_path"].split("→")) if isinstance(dish["evidence_path"], str) else ""
        lines.append(f"    理由与证据路径示例（{slot}·{dish['name']}）:")
        lines.append(f"      理由: {dish['reason']}")
        lines.append(f"      路径: {path}")

    shopping = body["shopping_list"]
    total = sum(item["cost_yuan"] for item in shopping)
    top = sorted(shopping, key=lambda item: -item["cost_yuan"])[:3]
    lines.append(f"    购物清单: {len(shopping)} 种食材，按单价合计 {total:.2f} 元/周；前 3:")
    for item in top:
        lines.append(f"      {item['name']}（{item['category']}）{item['grams']:.1f} g  {item['cost_yuan']:.2f} 元")

    excluded = body["excluded"]
    lines.append(
        f"    被排除候选: 硬性排除 {excluded['n_hard_excluded']} 道；"
        f"按份上限放宽纳入 {excluded['n_soft_relaxed']} 道"
    )
    for rule in excluded["by_rule"]:
        examples = "、".join(rule.get("examples", [])[:3])
        lines.append(
            f"      {rule.get('rule_name', rule.get('rule_id'))}: {rule.get('count')} 道"
            + (f"（示例 {examples}）" if examples else "")
        )
    if excluded.get("items"):
        first = excluded["items"][0]
        reason = (first.get("reasons") or [{}])[0].get("text", "")
        lines.append(f"      例: {first.get('name')} → {reason[:120]}…")
    lines.append("")
    return lines


def render_explain(base: str) -> list[str]:
    lines = ["[5] GET /explain/{dish}?profile=..."]
    profile_json = json.dumps(
        {"name": "高血压", "sex": "female", "age": 55, "activity": "light",
         "conditions": ["hypertension"]}, ensure_ascii=False
    )
    cases = [
        ("麻婆豆腐", urllib.parse.quote(profile_json, safe=""), "画像 JSON"),
        ("红烧排骨", urllib.parse.quote("素食"), "预设名「素食」"),
    ]
    for dish, profile, tag in cases:
        path = f"/explain/{urllib.parse.quote(dish)}?profile={profile}"
        resp = request(base, path)
        body = resp.json()
        lines.append(
            f"    {dish}（{tag}）-> HTTP {resp.status}  {resp.seconds * 1000:.0f} ms"
            f"  verdict={body.get('verdict')}"
        )
        lines.append(f"      {body.get('summary', '')}")
        lines.append(
            f"      证据 {len(body.get('evidence', []))} 条，"
            f"关键食材 {len(body.get('key_ingredients', []))} 条，"
            f"违规 {len(body.get('violations', []))} 条"
        )
    lines.append("")
    return lines


def _first_errors(detail: Any, limit: int = 3) -> list[str]:
    """统一错误 detail 的三种形态：list[str] / dict[str, str] / str。"""
    if not detail:
        return []
    if isinstance(detail, str):
        return [detail]
    if isinstance(detail, dict):
        fields = detail.get("fields")
        if isinstance(fields, list):  # 入参校验错误：逐条列出字段
            out = []
            for item in fields[:limit]:
                if isinstance(item, dict):
                    out.append(f"{item.get('loc')}: {item.get('msg')}")
                else:
                    out.append(str(item))
            return out
        items = [f"{key}: {value}" for key, value in detail.items()]
        return items[:limit]
    if isinstance(detail, list):
        return [str(item) for item in detail[:limit]]
    return [str(detail)]


def render_errors(base: str) -> list[str]:
    lines = ["[6] 统一错误结构（不 500 裸奔）"]
    bad_payload = {"sex": "x", "age": 3, "conditions": ["nope"]}
    resp = request(base, "/plan", bad_payload)
    body = resp.json()
    err = body.get("error", {})
    lines.append(f"    POST /plan 非法入参 -> HTTP {resp.status}  code={err.get('code')}  message={err.get('message')}")
    for item in _first_errors(err.get("detail")):
        lines.append(f"      {item}")
    resp = request(base, "/explain/" + urllib.parse.quote("不存在的菜") + "?profile=" + urllib.parse.quote("高血压"))
    err = resp.json().get("error", {})
    lines.append(f"    GET /explain/不存在的菜 -> HTTP {resp.status}  code={err.get('code')}  message={err.get('message')}")
    resp = request(base, "/explain/" + urllib.parse.quote("麻婆豆腐") + "?profile=xxx")
    err = resp.json().get("error", {})
    lines.append(f"    GET /explain/麻婆豆腐?profile=xxx -> HTTP {resp.status}  code={err.get('code')}  message={err.get('message')}")
    lines.append("")
    return lines


def render_index(base: str) -> list[str]:
    lines = ["[7] GET / -> 首页"]
    resp = request(base, "/")
    html = resp.body.decode("utf-8", errors="replace")
    external = [part for part in ("http://", "https://") if part in html]
    lines.append(f"    HTTP {resp.status}  {len(resp.body)} 字节  {resp.seconds * 1000:.0f} ms")
    lines.append(f"    外链协议出现: {'、'.join(external) if external else '无（纯内联 CSS + 内联 SVG，断网可用）'}")
    for tag, label in (
        ('data-preset="hypertension"', "一键预设按钮"),
        ('id="drawer"', "证据链抽屉"),
        ('id="energyChart"', "内联 SVG 能量图"),
        ('id="excludedCard"', "被排除候选卡片"),
        ('id="calibrationCard"', "偏好校准卡片"),
    ):
        lines.append(f"    {label}: {'有' if tag in html else '缺'}")
    lines.append("")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="系统层自测（需服务已启动）")
    parser.add_argument("--base", default="http://127.0.0.1:8011", help="服务地址")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="报告输出路径")
    args = parser.parse_args(argv)
    base = args.base.rstrip("/")

    health = wait_until_warm(base, expected=len(PRESETS))
    if not health:
        print("服务不可达，先启动 uvicorn src.app.main:app", file=sys.stderr)
        return 1
    targets = health["targets"]

    lines = ["=== NutriPlan 系统层（FastAPI + 单页前端）自测报告 ==="]
    lines.append(f"服务地址: {base}  ·  生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("生成方式: python experiments/app_selftest.py（数值全部取自当次 HTTP 响应）")
    lines.append("")
    resp = request(base, "/health")
    lines.append(f"[1] GET /health -> HTTP {resp.status}  ({resp.seconds * 1000:.0f} ms)")
    lines.append(f"    status: \"{health['status']}\"")
    lines.append(f"    recipes: {health['recipes']}")
    lines.append(f"    kg_rules: {health['kg_rules']}")
    lines.append(f"    cached_profiles: {health['cached_profiles']}")
    lines.append(f"    warm: {json.dumps(health['warm'], ensure_ascii=False)}")
    lines.append(f"    uptime_s: {health['uptime_s']}")
    lines.append(f"    targets: {fmt_targets(targets)}")
    lines.append("")

    for offset, (title, payload) in enumerate(PRESETS, start=2):
        resp = request(base, "/plan", payload)
        if resp.status != 200:
            lines.append(f"[{offset}] POST /plan  [{title}] -> HTTP {resp.status}  失败")
            lines.append("")
            continue
        lines.extend(render_plan(offset, title, resp, targets))

    lines.extend(render_explain(base))
    lines.extend(render_errors(base))
    lines.extend(render_index(base))

    lines.append("说明: 本文件由脚本生成，只覆盖 HTTP 层；浏览器点击核对需人工另做（前端零外链、")
    lines.append("      元素静态存在性已在上节校验）。")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"自测报告已写入 {out_path}（{len(lines)} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
