# -*- coding: utf-8 -*-
"""V7.7.0: minimal, auditable gateway for an optional OpenAI-compatible LLM.

Design rules:
* standard-library HTTP only; no vendor SDK and no new dependency;
* the API key is read from local_secrets and never logged, echoed or saved in a
  report;
* one request per explicit user action; no background retry storm;
* the caller supplies the compact evidence prompt; this module only transports
  it and extracts JSON;
* a network failure is reported as a short, sanitised message.
"""
from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

MAX_INPUT_CHARS = 240000
MAX_OUTPUT_TOKENS = 8192
DEFAULT_TIMEOUT = 90
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 3000


class LLMError(RuntimeError):
    """One user-facing failure; its message must never contain the API key."""

    def __init__(self, message: Any, *, code: str = "llm_error", hint: str = "",
                 retryable: bool = False, status: Any = None) -> None:
        super().__init__(str(message))
        self.code = str(code or "llm_error")
        self.hint = str(hint or "")
        self.retryable = bool(retryable)
        self.status = status


_PROVIDER_PRESETS = (
    {"id": "deepseek", "label": "DeepSeek", "base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat"},
    {"id": "openai", "label": "OpenAI", "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    {"id": "moonshot", "label": "Kimi / Moonshot", "base_url": "https://api.moonshot.cn/v1", "model": "moonshot-v1-8k"},
    {"id": "zhipu", "label": "智谱 GLM", "base_url": "https://open.bigmodel.cn/api/paas/v4", "model": "glm-4-flash"},
    {"id": "qwen", "label": "阿里云百炼 Qwen", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-plus"},
    {"id": "siliconflow", "label": "SiliconFlow", "base_url": "https://api.siliconflow.cn/v1", "model": "deepseek-ai/DeepSeek-V3"},
)


def provider_presets() -> List[Dict[str, str]]:
    """Common OpenAI-compatible endpoints; addresses and models only, never keys."""
    return [dict(item) for item in _PROVIDER_PRESETS]


def provider_preset(name: Any) -> Optional[Dict[str, str]]:
    key = str(name or "").strip().lower()
    for item in _PROVIDER_PRESETS:
        if item["id"] == key:
            return dict(item)
    return None


_ERROR_TITLES = {
    "missing_key": "未配置 API Key",
    "missing_model": "未配置模型名",
    "bad_endpoint": "接口地址无效",
    "input_too_large": "输入超过预算",
    "auth": "鉴权失败",
    "forbidden": "没有访问权限",
    "not_found": "接口或模型不存在",
    "rate_limit": "触发限流",
    "server_error": "模型服务端错误",
    "http_error": "接口返回错误",
    "network": "网络不可达",
    "timeout": "请求超时",
    "invalid_response": "返回不是 JSON",
    "bad_response": "返回结构异常",
    "empty_content": "模型返回空内容",
    "invalid_json": "无法解析模型 JSON",
}
_ERROR_HINTS = {
    "missing_key": "在下方配置里保存 Key；本地筛选和 Prompt 导出不需要 Key。",
    "missing_model": "填写提供方文档里的模型名，例如 deepseek-chat。",
    "bad_endpoint": "确认 base_url 以 http(s):// 开头，并可带 /v1；程序会自动补 /chat/completions。",
    "input_too_large": "减少候选/落选条数，或缩短 Prompt 后再发送。",
    "auth": "检查 Key 是否有效、是否复制完整、是否有多余空格；不要把它贴到聊天里。",
    "forbidden": "确认该 Key 有调用此模型的权限，或换用有权限的模型。",
    "not_found": "确认 base_url 的版本前缀和模型名；有些服务需要 /v1，有些需要 /api/paas/v4。",
    "rate_limit": "等待一会儿再重试一次；不要连续点击，避免费用和限流叠加。",
    "server_error": "服务端暂时异常，稍后重试一次；不要自动循环重试。",
    "http_error": "查看错误信息里的 HTTP 状态码，先核对地址、模型和账户状态。",
    "network": "检查网络、代理或防火墙；本地地址是否已启动。",
    "timeout": "模型可能仍在生成；等待后只重试一次，或减少 max_tokens。",
    "invalid_response": "接口可能返回了 HTML 错误页；确认地址指向 OpenAI 兼容接口。",
    "bad_response": "确认服务返回 OpenAI 兼容的 choices 结构。",
    "empty_content": "换一个模型或降低 temperature；也可以减少 Prompt 长度。",
    "invalid_json": "模型没有按 JSON 输出；重试一次或换更擅长结构化输出的模型。",
}


def classify_error(exc: BaseException) -> Dict[str, Any]:
    """Map a gateway failure to an actionable, non-sensitive UI message."""
    code = getattr(exc, "code", "") or "llm_error"
    hint = getattr(exc, "hint", "") or ""
    retryable = bool(getattr(exc, "retryable", False))
    if not hasattr(exc, "code"):
        text = str(exc or "").lower()
        if "timed out" in text or "timeout" in text:
            code = "timeout"
        elif "http 401" in text:
            code = "auth"
        elif "http 403" in text:
            code = "forbidden"
        elif "http 404" in text:
            code = "not_found"
        elif "http 429" in text:
            code = "rate_limit"
        elif "http 5" in text:
            code = "server_error"
        elif "network" in text or "url" in text:
            code = "network"
        else:
            code = "llm_error"
    return {
        "ok": False,
        "code": code,
        "title": _ERROR_TITLES.get(code, "调用失败"),
        "message": str(exc),
        "hint": hint or _ERROR_HINTS.get(code, "先检查配置；仍失败时保留 Prompt，换一个接口或模型再试。"),
        "retryable": retryable or code in ("timeout", "rate_limit", "server_error", "network"),
        "status": getattr(exc, "status", None),
    }


def _http_meta(status: Any) -> Tuple[str, str, bool]:
    try:
        number = int(status)
    except (TypeError, ValueError):
        number = 0
    if number == 401:
        return "auth", _ERROR_HINTS["auth"], False
    if number == 403:
        return "forbidden", _ERROR_HINTS["forbidden"], False
    if number == 404:
        return "not_found", _ERROR_HINTS["not_found"], False
    if number == 429:
        return "rate_limit", _ERROR_HINTS["rate_limit"], True
    if number >= 500:
        return "server_error", _ERROR_HINTS["server_error"], True
    return "http_error", _ERROR_HINTS["http_error"], False


def estimate_tokens(text: Any) -> int:
    """Cheap planning estimate (Chinese-heavy prompt): ~1.6 chars per token."""
    length = len(str(text or ""))
    return int(math.ceil(length / 1.6)) if length else 0


def normalize_endpoint(base_url: Any) -> str:
    """Return a /chat/completions URL; the configured prefix is preserved."""
    text = str(base_url or "").strip().rstrip("/")
    if not text:
        raise LLMError("未配置接口地址（base_url）。", code="bad_endpoint", hint=_ERROR_HINTS["bad_endpoint"])
    parsed = urlparse(text)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise LLMError("接口地址必须是 http(s) URL，例如 https://api.deepseek.com/v1。", code="bad_endpoint", hint=_ERROR_HINTS["bad_endpoint"])
    if text.endswith("/chat/completions"):
        return text
    return text + "/chat/completions"


def endpoint_host(endpoint: str) -> str:
    try:
        return urlparse(endpoint).netloc
    except ValueError:
        return ""


def redact_secret(text: Any, secret: Any) -> str:
    """Remove a known key from an error string; never return an empty key."""
    out = str(text or "")
    key = str(secret or "").strip()
    if key:
        out = out.replace(key, "***")
    # Common bearer-shaped values that might be echoed by a proxy.
    out = re.sub(r"(?i)bearer\s+[A-Za-z0-9._\-]{8,}", "Bearer ***", out)
    return out[:1200]


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return "" if content is None else str(content)


def build_payload(
    model: Any,
    messages: Any,
    *,
    temperature: Any = DEFAULT_TEMPERATURE,
    max_tokens: Any = DEFAULT_MAX_TOKENS,
    response_format: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if isinstance(messages, str):
        message_list: List[Dict[str, str]] = [{"role": "user", "content": messages}]
    elif isinstance(messages, list):
        message_list = []
        for item in messages:
            if isinstance(item, dict):
                message_list.append({
                    "role": str(item.get("role") or "user"),
                    "content": str(item.get("content") or ""),
                })
    else:
        raise LLMError("messages 必须是字符串或消息列表。")
    if not message_list:
        raise LLMError("messages 不能为空。")
    model_text = str(model or "").strip()
    if not model_text:
        raise LLMError("未配置模型名（model）。")
    try:
        temp = float(temperature)
    except (TypeError, ValueError):
        temp = DEFAULT_TEMPERATURE
    temp = min(max(temp, 0.0), 2.0)
    try:
        limit = int(max_tokens)
    except (TypeError, ValueError):
        limit = DEFAULT_MAX_TOKENS
    limit = min(max(limit, 1), MAX_OUTPUT_TOKENS)
    payload: Dict[str, Any] = {
        "model": model_text,
        "messages": message_list,
        "temperature": temp,
        "max_tokens": limit,
    }
    if response_format:
        payload["response_format"] = response_format
    return payload


def _default_opener(request: urllib.request.Request, timeout: float):
    return urllib.request.urlopen(request, timeout=timeout)


def _read_http_error(exc: urllib.error.HTTPError, secret: str) -> str:
    try:
        body = exc.read().decode("utf-8", "replace")
    except Exception:
        body = ""
    detail = ""
    try:
        payload = json.loads(body)
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                detail = str(error.get("message") or "")
            elif error:
                detail = str(error)
            if not detail:
                detail = str(payload.get("message") or "")
    except (TypeError, ValueError):
        detail = body
    detail = redact_secret(detail.strip(), secret)
    if detail:
        return "HTTP %s：%s" % (exc.code, detail[:500])
    return "HTTP %s" % exc.code


def chat(
    messages: Any,
    *,
    config: Dict[str, Any],
    opener: Optional[Callable[..., Any]] = None,
    timeout: Optional[float] = None,
    response_format: Optional[Dict[str, Any]] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
) -> Dict[str, Any]:
    """One non-streaming chat request.  Raises LLMError on any failure."""
    cfg = config if isinstance(config, dict) else {}
    key = str(cfg.get("api_key") or "").strip()
    if not key:
        raise LLMError("未配置 API Key；本页仍可使用本地筛选与导出 Prompt。", code="missing_key", hint=_ERROR_HINTS["missing_key"])
    endpoint = normalize_endpoint(cfg.get("base_url"))
    model = str(cfg.get("model") or "").strip()
    if not model:
        raise LLMError("未配置模型名（model）。", code="missing_model", hint=_ERROR_HINTS["missing_model"])
    prompt_chars = 0
    if isinstance(messages, str):
        prompt_chars = len(messages)
    elif isinstance(messages, list):
        prompt_chars = sum(len(str(item.get("content") or "")) for item in messages if isinstance(item, dict))
    if prompt_chars > MAX_INPUT_CHARS:
        raise LLMError("输入约 %d 字符，超过单次预算 %d；请减少候选数量。" % (prompt_chars, MAX_INPUT_CHARS), code="input_too_large", hint=_ERROR_HINTS["input_too_large"])
    payload = build_payload(
        model,
        messages,
        temperature=temperature if temperature is not None else cfg.get("temperature", DEFAULT_TEMPERATURE),
        max_tokens=max_tokens if max_tokens is not None else cfg.get("max_tokens", DEFAULT_MAX_TOKENS),
        response_format=response_format,
    )
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": "Bearer " + key,
            "User-Agent": "QuantWorkbench/7.7 (research-only)",
        },
    )
    call = opener or _default_opener
    started = time.perf_counter()
    try:
        with call(request, timeout=float(timeout or DEFAULT_TIMEOUT)) as response:
            raw = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        code, hint, retryable = _http_meta(exc.code)
        raise LLMError(_read_http_error(exc, key), code=code, hint=hint, retryable=retryable, status=exc.code) from None
    except urllib.error.URLError as exc:
        reason = redact_secret(getattr(exc, "reason", exc), key)
        raise LLMError("网络错误：%s" % reason, code="network", hint=_ERROR_HINTS["network"], retryable=True) from None
    except TimeoutError:
        raise LLMError("请求超时；模型可能仍在生成，请稍后只重试一次。", code="timeout", hint=_ERROR_HINTS["timeout"], retryable=True) from None
    except OSError as exc:
        raise LLMError("网络错误：%s" % redact_secret(exc, key), code="network", hint=_ERROR_HINTS["network"], retryable=True) from None
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    try:
        data = json.loads(raw)
    except ValueError:
        raise LLMError("接口返回的不是 JSON：%s" % redact_secret(raw[:300], key), code="invalid_response", hint=_ERROR_HINTS["invalid_response"]) from None
    if not isinstance(data, dict):
        raise LLMError("接口返回结构异常。", code="bad_response", hint=_ERROR_HINTS["bad_response"])
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError("接口没有返回 choices。", code="bad_response", hint=_ERROR_HINTS["bad_response"])
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = _message_text(message.get("content"))
    if not content.strip():
        raise LLMError("接口返回了空内容。", code="empty_content", hint=_ERROR_HINTS["empty_content"], retryable=True)
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return {
        "content": content,
        "model": str(data.get("model") or model),
        "endpoint_host": endpoint_host(endpoint),
        "elapsed_ms": elapsed_ms,
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        },
        "estimated_prompt_tokens": estimate_tokens(prompt_chars),
    }


def extract_json(text: Any) -> Dict[str, Any]:
    """Parse the first JSON object from a reply, tolerating code fences."""
    raw = str(text or "").strip()
    if not raw:
        raise LLMError("模型返回为空，无法解析 JSON。", code="invalid_json", hint=_ERROR_HINTS["invalid_json"])
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", raw)
        raw = re.sub(r"\s*```\s*$", "", raw)
    candidates = [raw]
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        candidates.append(raw[start:end + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    raise LLMError("模型没有返回可解析的 JSON 对象：%s" % raw[:300], code="invalid_json", hint=_ERROR_HINTS["invalid_json"])


def chat_json(
    prompt: str,
    *,
    config: Dict[str, Any],
    opener: Optional[Callable[..., Any]] = None,
    timeout: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Call the model and parse one JSON object; return (data, meta)."""
    result = chat(
        [{"role": "user", "content": str(prompt or "")}],
        config=config,
        opener=opener,
        timeout=timeout,
        max_tokens=max_tokens,
    )
    data = extract_json(result.get("content"))
    meta = {
        "model": result.get("model"),
        "endpoint_host": result.get("endpoint_host"),
        "elapsed_ms": result.get("elapsed_ms"),
        "usage": result.get("usage"),
        "estimated_prompt_tokens": result.get("estimated_prompt_tokens"),
    }
    return data, meta


def test_connection(
    *,
    config: Dict[str, Any],
    opener: Optional[Callable[..., Any]] = None,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Explicit small round-trip used by the settings panel; never automatic."""
    result = chat(
        [{"role": "user", "content": "只回复 OK"}],
        config=config,
        opener=opener,
        timeout=timeout or 30,
        max_tokens=8,
        temperature=0.0,
    )
    return {
        "ok": True,
        "model": result.get("model"),
        "endpoint_host": result.get("endpoint_host"),
        "elapsed_ms": result.get("elapsed_ms"),
        "reply": str(result.get("content") or "")[:80],
    }


def _price(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number) or number < 0:
        return 0.0
    return number


def estimate_cost(
    prompt_chars: Any,
    *,
    max_output_tokens: Any = DEFAULT_MAX_TOKENS,
    price_input_per_m: Any = 0.0,
    price_output_per_m: Any = 0.0,
) -> Dict[str, Any]:
    """Worst-case planning estimate in the currency of the entered unit price."""
    if isinstance(prompt_chars, bool) or prompt_chars is None:
        prompt_length = 0
    elif isinstance(prompt_chars, (int, float)):
        prompt_length = max(0, int(prompt_chars))
    else:
        prompt_length = len(str(prompt_chars or ""))
    prompt_tokens = int(math.ceil(prompt_length / 1.6)) if prompt_length else 0
    output_tokens = max(0, int(_price(max_output_tokens)))
    pin = _price(price_input_per_m)
    pout = _price(price_output_per_m)
    input_cost = prompt_tokens / 1e6 * pin
    output_cost = output_tokens / 1e6 * pout
    return {
        "prompt_tokens": prompt_tokens,
        "max_output_tokens": output_tokens,
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost,
        "priced": bool(pin or pout),
        "price_input_per_m": pin,
        "price_output_per_m": pout,
    }


def usage_cost(
    usage: Any,
    *,
    price_input_per_m: Any = 0.0,
    price_output_per_m: Any = 0.0,
) -> Dict[str, Any]:
    """Actual cost from an API usage block; missing token counts stay unknown."""
    payload = usage if isinstance(usage, dict) else {}
    try:
        prompt_tokens = int(payload.get("prompt_tokens"))
        output_tokens = int(payload.get("completion_tokens"))
    except (TypeError, ValueError):
        return {"available": False, "prompt_tokens": None, "output_tokens": None, "total_cost": None, "priced": False}
    pin = _price(price_input_per_m)
    pout = _price(price_output_per_m)
    total = prompt_tokens / 1e6 * pin + output_tokens / 1e6 * pout
    return {
        "available": True,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "input_cost": prompt_tokens / 1e6 * pin,
        "output_cost": output_tokens / 1e6 * pout,
        "total_cost": total,
        "priced": bool(pin or pout),
    }


def budget_check(estimated_cost: Any, budget_cny: Any) -> Dict[str, Any]:
    """Block only when a positive budget is exceeded by the worst-case estimate."""
    cost = _price(estimated_cost)
    budget = _price(budget_cny)
    if budget <= 0:
        return {"allowed": True, "budget": 0.0, "over_by": 0.0, "note": "未设置预算上限。"}
    allowed = cost <= budget
    return {
        "allowed": allowed,
        "budget": budget,
        "over_by": max(0.0, cost - budget),
        "note": "预估在最坏情况下仍在预算内。" if allowed else "预估最坏成本超过预算，已阻止发送。",
    }


__all__ = [
    "LLMError", "MAX_INPUT_CHARS", "MAX_OUTPUT_TOKENS", "estimate_tokens",
    "normalize_endpoint", "endpoint_host", "redact_secret", "build_payload", "chat", "chat_json",
    "extract_json", "test_connection", "provider_presets", "provider_preset",
    "classify_error", "estimate_cost", "usage_cost", "budget_check",
]
