from __future__ import annotations

import os
from typing import Any, TypeVar

import anthropic
import structlog
from pydantic import BaseModel
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from autoreview.llm.model_capabilities import (
    forced_tool_choice_supported,
    min_max_tokens,
    sampling_params,
)
from autoreview.llm.provider import LLMResponse, LLMStructuredResponse

logger = structlog.get_logger()
T = TypeVar("T", bound=BaseModel)

STRUCTURED_TOOL_NAME = "structured_output"
#: Attempts at a structured call when ``tool_choice`` cannot force the tool (``auto`` does
#: not guarantee a call, so a turn that answers in prose is re-sent once).
STRUCTURED_AUTO_ATTEMPTS = 2
_STRUCTURED_INSTRUCTION = (
    f"Answer by calling the `{STRUCTURED_TOOL_NAME}` tool exactly once with your complete "
    "answer as its input. Do not answer in plain text."
)


class IncompleteLLMOutputError(RuntimeError):
    """The model stopped without a usable answer (``max_tokens`` with nothing written, or a
    ``refusal``). Not retried: the identical request stops the same way."""

    def __init__(self, model: str, stop_reason: str | None, detail: str) -> None:
        super().__init__(f"{model} stopped with stop_reason={stop_reason!r}: {detail}")
        self.model = model
        self.stop_reason = stop_reason


def _max_tokens(model: str, requested: int) -> int:
    floor = min_max_tokens(model)
    if requested < floor:
        logger.debug("llm.max_tokens.floored", model=model, requested=requested, applied=floor)
        return floor
    return requested


def _text(response: Any) -> str:
    """The answer text: every ``text`` block, in order. A thinking model's first block is a
    ``thinking`` block, so ``content[0]`` is not the answer."""
    return "".join(b.text for b in response.content if getattr(b, "type", None) == "text")


class ClaudeLLMProvider:
    """Claude implementation of LLMProvider using Anthropic async SDK."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: str | None = None,
        max_retries: int = 3,
        max_tokens_generate: int = 4096,
        max_tokens_structured: int = 4096,
    ) -> None:
        self.model = model
        self.client = anthropic.AsyncAnthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
            max_retries=0,  # We handle retries ourselves via tenacity
        )
        self.max_retries = max_retries
        self.max_tokens_generate = max_tokens_generate
        self.max_tokens_structured = max_tokens_structured

    @retry(
        retry=retry_if_exception_type((anthropic.RateLimitError, anthropic.InternalServerError)),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(5),
    )
    async def generate(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int | None = None,
        temperature: float = 0.3,
        model_override: str | None = None,
    ) -> LLMResponse:
        """Generate free-form text response."""
        effective_model = model_override or self.model
        messages = [{"role": "user", "content": prompt}]
        kwargs: dict[str, Any] = {
            "model": effective_model,
            "max_tokens": _max_tokens(
                effective_model,
                max_tokens if max_tokens is not None else self.max_tokens_generate,
            ),
            "messages": messages,
            **sampling_params(effective_model, temperature=temperature),
        }
        if system:
            kwargs["system"] = [
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ]

        response = await self.client.messages.create(**kwargs)

        cache_creation = getattr(response.usage, "cache_creation_input_tokens", 0) or 0
        cache_read = getattr(response.usage, "cache_read_input_tokens", 0) or 0

        text = _text(response)
        if not text and response.stop_reason in ("max_tokens", "refusal"):
            raise IncompleteLLMOutputError(effective_model, response.stop_reason, "no text written")

        result = LLMResponse(
            content=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cache_creation_input_tokens=cache_creation,
            cache_read_input_tokens=cache_read,
            model=response.model,
        )

        logger.info(
            "llm.generate",
            model=response.model,
            requested_model=model_override,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cache_creation_input_tokens=cache_creation,
            cache_read_input_tokens=cache_read,
        )

        return result

    @retry(
        retry=retry_if_exception_type((anthropic.RateLimitError, anthropic.InternalServerError)),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(5),
    )
    async def generate_structured(
        self,
        prompt: str,
        response_model: type[T],
        system: str = "",
        max_tokens: int | None = None,
        temperature: float = 0.0,
        model_override: str | None = None,
    ) -> LLMStructuredResponse:
        """Generate structured output constrained to a Pydantic model schema."""
        effective_model = model_override or self.model
        messages = [{"role": "user", "content": prompt}]
        kwargs: dict[str, Any] = {
            "model": effective_model,
            "max_tokens": _max_tokens(
                effective_model,
                max_tokens if max_tokens is not None else self.max_tokens_structured,
            ),
            "messages": messages,
            **sampling_params(effective_model, temperature=temperature),
        }
        forced = forced_tool_choice_supported(effective_model)
        if not forced:
            system = f"{system}\n\n{_STRUCTURED_INSTRUCTION}" if system else _STRUCTURED_INSTRUCTION
        if system:
            kwargs["system"] = [
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ]

        schema = response_model.model_json_schema()
        kwargs["tools"] = [
            {
                "name": STRUCTURED_TOOL_NAME,
                "description": f"Return a {response_model.__name__} object",
                "input_schema": schema,
            }
        ]
        # Forced where the model accepts it; otherwise ``auto`` with the instruction above.
        kwargs["tool_choice"] = (
            {"type": "tool", "name": STRUCTURED_TOOL_NAME} if forced else {"type": "auto"}
        )

        attempts = 1 if forced else STRUCTURED_AUTO_ATTEMPTS
        tool_block = None
        for attempt in range(1, attempts + 1):
            response = await self.client.messages.create(**kwargs)
            tool_block = next(
                (
                    b
                    for b in response.content
                    if b.type == "tool_use" and b.name == STRUCTURED_TOOL_NAME
                ),
                None,
            )
            if tool_block is not None:
                break
            if response.stop_reason in ("max_tokens", "refusal"):
                raise IncompleteLLMOutputError(
                    effective_model, response.stop_reason, f"no {STRUCTURED_TOOL_NAME} call"
                )
            logger.warning(
                "llm.generate_structured.no_tool_call",
                model=effective_model,
                response_model=response_model.__name__,
                attempt=attempt,
                attempts=attempts,
                stop_reason=response.stop_reason,
            )

        if tool_block is None:
            raise ValueError("No tool use block in response")

        parsed = response_model.model_validate(tool_block.input)

        cache_creation = getattr(response.usage, "cache_creation_input_tokens", 0) or 0
        cache_read = getattr(response.usage, "cache_read_input_tokens", 0) or 0

        result = LLMStructuredResponse(
            parsed=parsed,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cache_creation_input_tokens=cache_creation,
            cache_read_input_tokens=cache_read,
            model=response.model,
        )

        logger.info(
            "llm.generate_structured",
            model=response.model,
            requested_model=model_override,
            response_model=response_model.__name__,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cache_creation_input_tokens=cache_creation,
            cache_read_input_tokens=cache_read,
        )

        return result
