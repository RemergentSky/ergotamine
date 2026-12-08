"""Core message, usage, and inference config types for local agentic evaluation."""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, ConfigDict, Field

Dollars = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
Block = dict[str, Any]


class TokenUsage(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    input_tokens: int = Field(alias="inputTokens", ge=0, strict=True)
    output_tokens: int = Field(alias="outputTokens", ge=0, strict=True)
    cache_read_input_tokens: int = Field(default=0, alias="cacheReadInputTokens", ge=0, strict=True)
    cache_write_input_tokens: int = Field(
        default=0, alias="cacheWriteInputTokens", ge=0, strict=True
    )


class ConverseResult(BaseModel):
    message: Block
    stop_reason: str
    usage: TokenUsage
    cost_usd: Dollars = Decimal("0")
    cumulative_spend_usd: Dollars = Decimal("0")
    latency_ms: int = Field(ge=0)


class InferenceConfig(TypedDict, total=False):
    maxTokens: int
    temperature: float
    topP: float
    stopSequences: list[str]


class BudgetExceededError(RuntimeError):
    def __init__(self, spent_usd: Decimal, max_usd: Decimal, *, after_invocation: bool):
        self.spent_usd = spent_usd
        self.max_usd = max_usd
        phase = "after invocation" if after_invocation else "before invocation"
        super().__init__(
            f"Budget limit reached {phase}: {spent_usd:f} recorded, {max_usd:f} cap"
        )
