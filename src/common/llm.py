"""OpenAI 兼容 ``/chat/completions`` 客户端的唯一实现。

为什么单独抽出来
----------------
原先 ``src/search/llm_prior.py`` 与 ``experiments/baseline_llm.py`` 各自实现了一份
``read_env`` / 配置组装 / ``call_model`` / ``extract_json``，两处默认 base_url 与
解析逻辑完全相同，改一处容易漏另一处。本模块收敛为一份，两处改为薄封装：

- ``src/search/llm_prior.py``：语义先验（保留原有 ``model_config`` / ``call_model`` 签名）；
- ``experiments/baseline_llm.py``：纯大模型基线（保留 ``ModelConfig`` / ``load_config``）。

约定：``.env`` 是极简 ``KEY=VALUE``，不入库；同名环境变量优先于 ``.env``。
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / ".env"

DEFAULT_PROVIDER = "openai"
DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TIMEOUT = 120.0


class ModelCallError(RuntimeError):
    """模型接口返回了 HTTP 错误（key 无效、限流、服务端 5xx 等）。

    统一成一个异常类型，调用方只需捕获它就能实现「失败即降级」，
    不必再区分 urllib 的 ``HTTPError`` / ``URLError``。
    """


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


def load_settings(env_path: Path = ENV_FILE) -> dict:
    """组装一次模型调用所需的全部字段（provider 保持原样，由调用方决定语义）。"""
    env = read_env(env_path)

    def pick(key: str, default: str = "") -> str:
        return str(os.environ.get(key, env.get(key, default))).strip()

    return {
        "provider": pick("LLM_PROVIDER", DEFAULT_PROVIDER).lower(),
        "base_url": pick("LLM_BASE_URL", DEFAULT_BASE_URL),
        "model": pick("LLM_MODEL", DEFAULT_MODEL),
        "api_key": pick("LLM_API_KEY"),
        "temperature": float(pick("LLM_TEMPERATURE", str(DEFAULT_TEMPERATURE)) or DEFAULT_TEMPERATURE),
        "timeout": float(pick("LLM_TIMEOUT", str(DEFAULT_TIMEOUT)) or DEFAULT_TIMEOUT),
    }


def call_model(
    base_url: str,
    model: str,
    api_key: str,
    messages: list[dict],
    temperature: float = 0.0,
    timeout: float = DEFAULT_TIMEOUT,
) -> str:
    """调用 OpenAI 兼容的 /chat/completions，返回首条回复文本。"""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {"model": model, "messages": messages, "temperature": temperature}
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # 便于定位 key / 模型名问题
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise ModelCallError(f"模型接口返回 HTTP {exc.code}: {detail}") from exc
    return body["choices"][0]["message"]["content"]


def extract_json(text: str) -> dict:
    """从模型回复里取出 JSON（容忍 ```json 代码块或前后多余文字）。"""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"回复中找不到 JSON：{text[:200]!r}")
    return json.loads(text[start : end + 1])
