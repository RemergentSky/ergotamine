"""Stateless OpenAI Responses API client with prompt caching, retries, and atomic spend ledger."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import random
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated, Any, Literal, Self, TextIO

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .types import Block, BudgetExceededError, TokenUsage

Dollars = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
ReasoningEffort = Literal["minimal", "low", "medium", "high", "xhigh"]


class OpenAIPricingConfig(BaseModel):
    """Per-1M-token pricing for OpenAI frontier models (defaults: gpt-6.2-sol)."""

    model_config = ConfigDict(extra="forbid")

    input_per_1m: Dollars = Decimal("2.00")
    cache_read_per_1m: Dollars = Decimal("0.10")
    cache_write_per_1m: Dollars = Decimal("2.50")
    output_per_1m: Dollars = Decimal("10.00")
    long_context_threshold: int = Field(default=272_000, ge=1)
    long_context_input_multiplier: Decimal = Field(default=Decimal("2.0"), gt=0)
    long_context_output_multiplier: Decimal = Field(default=Decimal("1.5"), gt=0)

    def cost_usd(self, usage: OpenAITokenUsage) -> Decimal:
        total_input = (
            usage.input_tokens + usage.cache_read_input_tokens + usage.cache_write_input_tokens
        )
        in_mult = (
            self.long_context_input_multiplier
            if total_input > self.long_context_threshold
            else Decimal(1)
        )
        out_mult = (
            self.long_context_output_multiplier
            if total_input > self.long_context_threshold
            else Decimal(1)
        )
        return (
            (
                usage.input_tokens * self.input_per_1m
                + usage.cache_read_input_tokens * self.cache_read_per_1m
                + usage.cache_write_input_tokens * self.cache_write_per_1m
            )
            * in_mult
            + usage.output_tokens * self.output_per_1m * out_mult
        ) / Decimal(1_000_000)


MODEL_PRICING_DEFAULTS: dict[str, OpenAIPricingConfig] = {
    "gpt-6.2-sol": OpenAIPricingConfig(
        input_per_1m=Decimal("2.00"),
        cache_read_per_1m=Decimal("0.10"),
        cache_write_per_1m=Decimal("2.50"),
        output_per_1m=Decimal("10.00"),
    ),
    "gpt-6.2-astra": OpenAIPricingConfig(
        input_per_1m=Decimal("8.00"),
        cache_read_per_1m=Decimal("0.40"),
        cache_write_per_1m=Decimal("10.00"),
        output_per_1m=Decimal("40.00"),
    ),
}


def pricing_for_model(model_id: str) -> OpenAIPricingConfig:
    """Return pinned OpenAI per-1M-token pricing for known GPT-6.2 models."""
    low = model_id.lower()
    for prefix, cfg in MODEL_PRICING_DEFAULTS.items():
        if low == prefix or low.startswith(prefix + "-"):
            return cfg.model_copy()
    return OpenAIPricingConfig()


class OpenAITokenUsage(TokenUsage):
    """Token usage separating uncached input, cached input, cache writes, output, and reasoning."""

    reasoning_tokens: int = Field(default=0, ge=0, strict=True)
    total_input_tokens: int = Field(default=0, ge=0, strict=True)

    @classmethod
    def from_responses_usage(cls, raw: dict[str, Any] | None) -> OpenAITokenUsage:
        data = raw or {}
        total_in = int(data.get("input_tokens") or data.get("prompt_tokens") or 0)
        in_details = data.get("input_tokens_details") or data.get("prompt_tokens_details") or {}
        cache_read = int(in_details.get("cached_tokens") or 0)
        cache_write = int(
            in_details.get("cache_write_tokens") or in_details.get("cache_creation_tokens") or 0
        )
        uncached_in = max(0, total_in - cache_read - cache_write)

        out_tokens = int(data.get("output_tokens") or data.get("completion_tokens") or 0)
        out_details = (
            data.get("output_tokens_details") or data.get("completion_tokens_details") or {}
        )
        reasoning = int(out_details.get("reasoning_tokens") or 0)
        return cls(
            input_tokens=uncached_in,
            output_tokens=out_tokens,
            cache_read_input_tokens=cache_read,
            cache_write_input_tokens=cache_write,
            reasoning_tokens=reasoning,
            total_input_tokens=total_in,
        )


class OpenAIRetryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_attempts: int = Field(default=4, ge=1)
    base_delay_seconds: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    max_delay_seconds: float = Field(default=20.0, ge=0, allow_inf_nan=False)


class OpenAIConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(default="gpt-6.2-sol", min_length=1)
    base_url: str = Field(default="https://api.openai.com/v1", min_length=1)
    reasoning_effort: ReasoningEffort = "medium"
    max_output_tokens: int = Field(default=16384, ge=1)
    timeout_seconds: float = Field(default=300.0, gt=0, allow_inf_nan=False)
    pricing: OpenAIPricingConfig | None = None
    retry: OpenAIRetryConfig = Field(default_factory=OpenAIRetryConfig)

    @model_validator(mode="after")
    def validate_model_policy(self) -> OpenAIConfig:
        low = self.model_id.lower()
        if "claude" in low or "anthropic" in low:
            raise ValueError("Claude/Anthropic models are prohibited by project rules")
        if self.pricing is None:
            self.pricing = pricing_for_model(self.model_id)
        return self


class OpenAIResponseResult(BaseModel):
    """Normalized Responses API turn result with raw output items for lossless prefix replay."""

    response_id: str
    status: str
    stop_reason: str
    message: Block
    raw_output_items: list[dict[str, Any]]
    usage: OpenAITokenUsage
    raw_usage: dict[str, Any] = Field(default_factory=dict)
    cost_usd: Dollars
    cumulative_spend_usd: Dollars
    latency_ms: int = Field(ge=0)
    retries: int = Field(default=0, ge=0)


class OpenAISpendLedger:
    """File-locked append-only JSONL spend ledger with hard USD circuit breaker."""

    def __init__(self, path: str | Path, max_usd: Decimal | str | float):
        self.path = Path(path)
        self._thread_lock = threading.Lock()
        try:
            self.max_usd = Decimal(str(max_usd))
        except InvalidOperation as error:
            raise ValueError("max_usd must be a decimal amount") from error
        if not self.max_usd.is_finite() or self.max_usd < 0:
            raise ValueError("max_usd must be finite and nonnegative")

    @contextmanager
    def _locked_file(self) -> Iterator[TextIO]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._thread_lock, self.path.open("a+", encoding="utf-8") as ledger_file:
            fcntl.flock(ledger_file, fcntl.LOCK_EX)
            yield ledger_file

    @staticmethod
    def _read_total(ledger_file: TextIO) -> Decimal:
        total = Decimal(0)
        ledger_file.seek(0)
        for line_number, line in enumerate(ledger_file, 1):
            try:
                entry = json.loads(line, parse_float=Decimal)
                cost = entry["cost_usd"]
                if isinstance(cost, bool):
                    raise TypeError
                amount = Decimal(cost)
                if not line.endswith("\n") or not amount.is_finite() or amount < 0:
                    raise ValueError
            except (ValueError, KeyError, TypeError, InvalidOperation) as error:
                raise ValueError(f"Invalid spend ledger entry on line {line_number}") from error
            total += amount
        return total

    def total_usd(self) -> Decimal:
        with self._locked_file() as ledger_file:
            return self._read_total(ledger_file)

    def check_before_call(self) -> Decimal:
        with self._locked_file() as ledger_file:
            spent = self._read_total(ledger_file)
            if spent >= self.max_usd:
                raise BudgetExceededError(spent, self.max_usd, after_invocation=False)
            return spent

    def record(
        self,
        *,
        model_id: str,
        usage: OpenAITokenUsage,
        raw_usage: dict[str, Any],
        cost_usd: Decimal,
        metadata: dict[str, Any] | None = None,
    ) -> Decimal:
        with self._locked_file() as ledger_file:
            spent = self._read_total(ledger_file)
            record = {
                "recorded_at": datetime.now(UTC).isoformat(),
                "provider": "openai",
                "model_id": model_id,
                "usage": usage.model_dump(),
                "raw_usage": raw_usage,
                "cost_usd": format(cost_usd, "f"),
                **(metadata or {}),
            }
            ledger_file.write(json.dumps(record) + "\n")
            ledger_file.flush()
            os.fsync(ledger_file.fileno())
            total = spent + cost_usd
            if total > self.max_usd:
                raise BudgetExceededError(total, self.max_usd, after_invocation=True)
            return total


def load_api_key(*, api_key: str | None = None, api_key_file: str | Path | None = None) -> str:
    """Resolve an OpenAI API key from direct value, secret file, or OPENAI_API_KEY env var."""
    if api_key is not None:
        cleaned = api_key.strip()
        if cleaned:
            return cleaned
    if api_key_file is not None:
        cleaned = Path(api_key_file).read_text(encoding="utf-8").strip()
        if cleaned:
            return cleaned
    env_val = os.getenv("OPENAI_API_KEY", "").strip()
    if env_val:
        return env_val
    raise ValueError("Missing OpenAI API key (provide --api-key-file or OPENAI_API_KEY)")


def _responses_tools(tool_specs: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not tool_specs:
        return []
    tools: list[dict[str, Any]] = []
    for item in tool_specs:
        if item.get("type") == "function" and "name" in item:
            tools.append(item)
        elif item.get("type") == "function" and isinstance(item.get("function"), dict):
            fn = item["function"]
            tools.append(
                {
                    "type": "function",
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "parameters": fn["parameters"],
                    "strict": False,
                }
            )
        elif isinstance(item.get("toolSpec"), dict):
            spec = item["toolSpec"]
            tools.append(
                {
                    "type": "function",
                    "name": spec["name"],
                    "description": spec.get("description", ""),
                    "parameters": spec["inputSchema"]["json"],
                    "strict": False,
                }
            )
    return tools


def _parse_response_output(output_items: Sequence[dict[str, Any]]) -> tuple[Block, str]:
    blocks: list[Block] = []
    has_calls = False
    for index, item in enumerate(output_items):
        item_type = item.get("type")
        if item_type == "reasoning":
            summaries = []
            for part in item.get("summary") or ():
                if isinstance(part, dict) and part.get("text"):
                    summaries.append(str(part["text"]))
            if summaries:
                blocks.append({"reasoningContent": {"reasoningText": {"text": "\n".join(summaries)}}})
        elif item_type == "message":
            texts = []
            for part in item.get("content") or ():
                if (
                    isinstance(part, dict)
                    and part.get("type") in {"output_text", "text"}
                    and part.get("text")
                ):
                    texts.append(str(part["text"]))
            if texts:
                blocks.append({"text": "\n".join(texts)})
        elif item_type == "function_call":
            has_calls = True
            args = item.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            blocks.append(
                {
                    "toolUse": {
                        "toolUseId": str(item.get("call_id") or item.get("id") or f"call_{index}"),
                        "name": str(item.get("name") or ""),
                        "input": args,
                    }
                }
            )
    stop_reason = "tool_use" if has_calls else "end_turn"
    return {"role": "assistant", "content": blocks}, stop_reason


def _is_retryable_status(status_code: int) -> bool:
    return status_code in {408, 409, 429} or 500 <= status_code < 600


def _retry_after_seconds(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    try:
        val = float(raw)
        return val if val >= 0 else None
    except ValueError:
        return None


def strip_encrypted_reasoning(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return telemetry-safe copies of Responses API items without opaque encrypted blobs."""
    cleaned: list[dict[str, Any]] = []
    for item in items:
        if item.get("type") == "reasoning" and "encrypted_content" in item:
            copy = {k: v for k, v in item.items() if k != "encrypted_content"}
            copy["has_encrypted_content"] = True
            cleaned.append(copy)
        else:
            cleaned.append(item)
    return cleaned


class OpenAIResponsesClient:
    """Stateless Responses API client optimized for GPT-6.2 prefix caching & encrypted reasoning."""

    def __init__(
        self,
        config: OpenAIConfig,
        *,
        ledger: OpenAISpendLedger,
        api_key: str | None = None,
        api_key_file: str | Path | None = None,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        if client is not None and transport is not None:
            raise ValueError("Supply either client or transport")
        self.config = config
        self.ledger = ledger
        self._api_key = (
            api_key
            if (client is not None or transport is not None) and api_key is not None
            else (
                "test-key"
                if (client is not None or transport is not None) and api_key_file is None
                else load_api_key(api_key=api_key, api_key_file=api_key_file)
            )
        )
        self.url = config.base_url.rstrip("/") + "/responses"
        self._owns_client = client is None
        self._client = client or httpx.Client(transport=transport, trust_env=True)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def respond(
        self,
        input_items: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        max_output_tokens: int | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        prompt_cache_key: str | None = None,
        ledger_metadata: dict[str, Any] | None = None,
    ) -> OpenAIResponseResult:
        if not input_items:
            raise ValueError("Responses API requires at least one input item")
        # Never put reusable system instructions in top-level `instructions` (GPT-6.2 caching rule).
        payload: dict[str, Any] = {
            "model": self.config.model_id,
            "input": list(input_items),
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "reasoning": {"effort": reasoning_effort or self.config.reasoning_effort},
            "max_output_tokens": max_output_tokens or self.config.max_output_tokens,
        }
        formatted_tools = _responses_tools(tools)
        if formatted_tools:
            payload["tools"] = formatted_tools
        if prompt_cache_key:
            if len(prompt_cache_key) > 64:
                digest = hashlib.sha256(prompt_cache_key.encode("utf-8")).hexdigest()[:48]
                payload["prompt_cache_key"] = f"ergo-{digest}"
            else:
                payload["prompt_cache_key"] = prompt_cache_key

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        retry = self.config.retry
        delay = min(retry.base_delay_seconds, retry.max_delay_seconds)
        retries_used = 0

        for attempt in range(1, retry.max_attempts + 1):
            self.ledger.check_before_call()
            started = time.monotonic()
            try:
                response = self._client.post(
                    self.url,
                    json=payload,
                    headers=headers,
                    timeout=self.config.timeout_seconds,
                )
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
                if attempt == retry.max_attempts:
                    raise
                retries_used += 1
                time.sleep(random.uniform(0, delay))
                delay = min(delay * 2, retry.max_delay_seconds)
                continue

            elapsed_ms = round((time.monotonic() - started) * 1000)
            if response.status_code >= 400:
                if attempt < retry.max_attempts and _is_retryable_status(response.status_code):
                    retries_used += 1
                    wait_s = _retry_after_seconds(response)
                    if wait_s is None:
                        wait_s = random.uniform(0, delay)
                    time.sleep(min(wait_s, retry.max_delay_seconds))
                    delay = min(delay * 2, retry.max_delay_seconds)
                    continue
                # Raise a safe error message that never includes request headers or API key.
                snippet = response.text[:500]
                raise httpx.HTTPStatusError(
                    f"OpenAI Responses API error {response.status_code}: {snippet}",
                    request=httpx.Request("POST", self.url),
                    response=response,
                )

            body = response.json()
            raw_usage = body.get("usage") or {}
            usage = OpenAITokenUsage.from_responses_usage(raw_usage)
            cost = self.config.pricing.cost_usd(usage)
            cumulative = self.ledger.record(
                model_id=str(body.get("model") or self.config.model_id),
                usage=usage,
                raw_usage=raw_usage,
                cost_usd=cost,
                metadata=ledger_metadata,
            )

            raw_output = list(body.get("output") or ())
            message, stop_reason = _parse_response_output(raw_output)
            status = str(body.get("status") or "completed")
            if status == "incomplete":
                reason = (body.get("incomplete_details") or {}).get("reason")
                if reason == "max_output_tokens":
                    stop_reason = "max_tokens"
            return OpenAIResponseResult(
                response_id=str(body.get("id") or ""),
                status=status,
                stop_reason=stop_reason,
                message=message,
                raw_output_items=raw_output,
                usage=usage,
                raw_usage=raw_usage,
                cost_usd=cost,
                cumulative_spend_usd=cumulative,
                latency_ms=elapsed_ms,
                retries=retries_used,
            )

        raise AssertionError("Retry loop exhausted without returning or raising")
