"""OpenAI-compatible MLX adapter for the block-based trajectory loop."""

import json
import time
from collections.abc import Sequence

import httpx
from pydantic import Field

from .types import Block, ConverseResult, InferenceConfig, TokenUsage


class LocalResult(ConverseResult):
    tokens_per_second: float = Field(ge=0)


def _chat_messages(messages: Sequence[Block], system: Sequence[Block]) -> list[Block]:
    chat = []
    if system:
        chat.append(
            {"role": "system", "content": "\n".join(b["text"] for b in system if "text" in b)}
        )
    for message in messages:
        parts, calls, thoughts = [], [], []
        for block in message["content"]:
            if "text" in block:
                parts.append(block["text"])
            elif "reasoningContent" in block:
                if "reasoningText" in block["reasoningContent"]:
                    thoughts.append(block["reasoningContent"]["reasoningText"]["text"])
            elif "toolUse" in block:
                use = block["toolUse"]
                arguments = use["input"]
                calls.append(
                    {
                        "id": use["toolUseId"],
                        "type": "function",
                        "function": {
                            "name": use["name"],
                            "arguments": (
                                arguments if isinstance(arguments, str) else json.dumps(arguments)
                            ),
                        },
                    }
                )
            elif "toolResult" in block:
                result = block["toolResult"]
                content = [
                    b["text"] if "text" in b else json.dumps(b["json"]) for b in result["content"]
                ]
                chat.append(
                    {
                        "role": "tool",
                        "tool_call_id": result["toolUseId"],
                        "content": "\n".join(content),
                    }
                )
        if parts or calls or thoughts:
            item = {"role": message["role"], "content": "\n".join(parts) or None}
            if calls:
                item["tool_calls"] = calls
            if thoughts:
                item["reasoning_content"] = "\n".join(thoughts)
            chat.append(item)
    return chat


class LocalMLXClient:
    def __init__(
        self,
        model_id: str = "thinkingmachines/Inkling-2-Mini",
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        timeout: float = 300,
        default_max_tokens: int | None = 8192,
        reasoning_effort: str | None = None,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        if client is not None and transport is not None:
            raise ValueError("Supply either client or transport")
        self.model_id = model_id
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.timeout = timeout
        self.default_max_tokens = default_max_tokens
        self.reasoning_effort = reasoning_effort
        self._owns_client = client is None
        self._client = client or httpx.Client(transport=transport, trust_env=False)

    def close(self):
        if self._owns_client:
            self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def converse(
        self,
        messages: Sequence[Block],
        *,
        system: Sequence[Block] = (),
        tool_config: Block | None = None,
        inference_config: InferenceConfig | None = None,
        reasoning_effort: str | None = None,
    ) -> LocalResult:
        payload = {"model": self.model_id, "messages": _chat_messages(messages, system)}
        if tool_config:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": spec["name"],
                        "description": spec.get("description", ""),
                        "parameters": spec["inputSchema"]["json"],
                    },
                }
                for block in tool_config["tools"]
                if (spec := block.get("toolSpec"))
            ]
        keys = {
            "maxTokens": "max_tokens",
            "temperature": "temperature",
            "topP": "top_p",
            "stopSequences": "stop",
        }
        payload.update({keys[k]: v for k, v in (inference_config or {}).items()})
        if "max_tokens" not in payload and self.default_max_tokens is not None:
            payload["max_tokens"] = self.default_max_tokens
        eff = reasoning_effort if reasoning_effort is not None else self.reasoning_effort
        if eff is not None:
            payload["reasoning_effort"] = eff
        start = time.monotonic()
        response = self._client.post(self.url, json=payload, timeout=self.timeout)
        elapsed = time.monotonic() - start
        response.raise_for_status()
        body = response.json()
        choice = body["choices"][0]
        message = choice["message"]
        blocks = []
        thought = (
            message.get("reasoning_content") or message.get("thinking") or message.get("reasoning")
        )
        if thought:
            blocks.append({"reasoningContent": {"reasoningText": {"text": thought}}})
        if message.get("content"):
            blocks.append({"text": message["content"]})
        for index, call in enumerate(message.get("tool_calls") or []):
            if not isinstance(call, dict):
                call = {}
            function = call.get("function")
            if not isinstance(function, dict):
                function = {}
            args = function.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass  # Preserve malformed arguments for error feedback and replay.
            call_id = call.get("id")
            blocks.append(
                {
                    "toolUse": {
                        "toolUseId": call_id or f"call_{len(messages)}_{index}",
                        "name": function.get("name", ""),
                        "input": args,
                    }
                }
            )
        stats = body.get("usage") or {}
        usage = TokenUsage(
            input_tokens=stats.get("prompt_tokens", 0),
            output_tokens=stats.get("completion_tokens", 0),
        )
        return LocalResult(
            message={"role": "assistant", "content": blocks},
            stop_reason={"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}.get(
                choice.get("finish_reason"), choice.get("finish_reason") or "end_turn"
            ),
            usage=usage,
            latency_ms=round(elapsed * 1000),
            tokens_per_second=usage.output_tokens / elapsed if elapsed else 0,
            cost_usd=0,
            cumulative_spend_usd=0,
        )
