"""
大模型接入层 —— OpenAI 兼容客户端

只用标准库 urllib 实现，不依赖 requests，因此：
  * 桌面端不必新增依赖；
  * 无网络的单元测试可以注入自定义 transport。

支持：普通对话、SSE 流式输出、JSON 模式、function calling、失败重试。
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, Optional

from .config import LLMConfig


class LLMError(RuntimeError):
    """LLM 调用失败（网络、鉴权、限流、返回体异常）。"""


@dataclass
class ToolCall:
    """模型请求调用某个工具。"""

    id: str
    name: str
    arguments: dict


@dataclass
class ChatResult:
    """一次对话的结果。"""

    text: str = ""
    tool_calls: list = field(default_factory=list)
    finish_reason: str = ""
    usage: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    @property
    def wants_tool(self) -> bool:
        return bool(self.tool_calls)


def _urllib_transport(url: str, headers: dict, payload: dict, timeout: int, stream: bool):
    """默认的 HTTP transport（urllib）。返回 (status, body_bytes_or_iter)。"""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:  # 4xx/5xx 仍带 body，需读出错误信息
        detail = e.read().decode("utf-8", "replace")[:800]
        raise LLMError(f"HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"网络错误: {e.reason}") from e

    if stream:
        return resp.status, resp  # 交给调用方逐行读取
    return resp.status, resp.read()


class LLMClient:
    """
    OpenAI 兼容协议的轻量客户端。

    参数:
    config     : LLMConfig
    transport  : 可注入的传输函数，默认走 urllib。单元测试可换成假实现。
    """

    def __init__(self, config: LLMConfig, transport: Optional[Callable] = None):
        self.config = config
        self._transport = transport or _urllib_transport

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------
    def chat(
        self,
        messages: list,
        tools: Optional[list] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
        stream: bool = False,
    ):
        """
        发起一次对话。

        stream=False → 返回 ChatResult
        stream=True  → 返回 Iterator[str]（逐块文本增量）
        """
        if not self.config.is_configured():
            raise LLMError(self.config.explain_missing_key())

        payload = self._build_payload(messages, tools, temperature, json_mode, stream)

        if stream:
            return self._chat_stream(payload)
        return self._chat_once(payload)

    # ------------------------------------------------------------------
    # 内部实现
    # ------------------------------------------------------------------
    def _build_payload(self, messages, tools, temperature, json_mode, stream) -> dict:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens,
            "stream": bool(stream),
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _headers(self) -> dict:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if True else "application/json",
            "User-Agent": "bohai-forecast-llm/1.0",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _with_retry(self, fn):
        """指数退避重试：只对网络/限流类错误重试，鉴权错误直接抛出。"""
        last = None
        for attempt in range(self.config.max_retries + 1):
            try:
                return fn()
            except LLMError as e:
                last = e
                msg = str(e)
                if "401" in msg or "403" in msg or "Key" in msg:
                    raise
                if attempt >= self.config.max_retries:
                    raise
                time.sleep(0.6 * (2 ** attempt))
        raise last  # pragma: no cover

    def _chat_once(self, payload: dict) -> ChatResult:
        def _call():
            status, body = self._transport(
                self.config.chat_url(), self._headers(), payload, self.config.timeout, False
            )
            if isinstance(body, (bytes, bytearray)):
                body = body.decode("utf-8", "replace")
            try:
                return json.loads(body)
            except json.JSONDecodeError as e:
                raise LLMError(f"返回体不是合法 JSON: {body[:300]}") from e

        data = self._with_retry(_call)
        return self._parse_response(data)

    def _chat_stream(self, payload: dict) -> Iterator[str]:
        status, resp = self._with_retry(
            lambda: self._transport(
                self.config.chat_url(), self._headers(), payload, self.config.timeout, True
            )
        )
        try:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
                if not line or not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                for choice in obj.get("choices", []):
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        yield piece
        finally:
            close = getattr(resp, "close", None)
            if callable(close):
                close()

    def chat_stream_events(self, messages: list, tools: Optional[list] = None,
                           temperature: Optional[float] = None) -> Iterator[dict]:
        """
        流式对话，产出结构化事件：

            {"type": "content", "text": "增量文本"}
            {"type": "done", "text": "完整文本", "tool_calls": [ToolCall, ...]}

        与 ``chat(stream=True)`` 的区别：这里额外解析 ``delta.tool_calls``
        （流式模式下工具调用是按 index 分片下发的，需要累积拼接），
        因此可以在流式的同时保留 function calling 能力。
        """
        if not self.config.is_configured():
            raise LLMError(self.config.explain_missing_key())

        payload = self._build_payload(messages, tools, temperature, False, True)
        status, resp = self._with_retry(
            lambda: self._transport(
                self.config.chat_url(), self._headers(), payload, self.config.timeout, True
            )
        )

        chunks: list = []
        slots: dict = {}   # index -> {"id","name","arguments"}
        try:
            for raw in resp:
                line = (raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray))
                        else str(raw)).strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    obj = json.loads(body)
                except json.JSONDecodeError:
                    continue

                for choice in obj.get("choices", []):
                    delta = choice.get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        chunks.append(piece)
                        yield {"type": "content", "text": piece}

                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        slot = slots.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
        finally:
            close = getattr(resp, "close", None)
            if callable(close):
                close()

        calls = []
        for idx in sorted(slots):
            s = slots[idx]
            try:
                args = json.loads(s["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {"__raw__": s["arguments"]}
            calls.append(ToolCall(id=s["id"], name=s["name"], arguments=args))

        yield {"type": "done", "text": "".join(chunks), "tool_calls": calls}

    @staticmethod
    def _parse_response(data: dict) -> ChatResult:
        if "error" in data and not data.get("choices"):
            raise LLMError(f"服务端返回错误: {data['error']}")

        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"返回体缺少 choices: {str(data)[:300]}")

        choice = choices[0]
        message = choice.get("message") or {}
        calls = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except json.JSONDecodeError:
                args = {"__raw__": raw_args}
            calls.append(
                ToolCall(id=tc.get("id", ""), name=fn.get("name", ""), arguments=args)
            )

        return ChatResult(
            text=(message.get("content") or "").strip(),
            tool_calls=calls,
            finish_reason=choice.get("finish_reason", ""),
            usage=data.get("usage") or {},
            raw=data,
        )
