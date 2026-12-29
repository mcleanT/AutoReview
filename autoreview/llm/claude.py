from __future__ import annotations

import copy
import json
import os
from typing import Any, TypeVar

import anthropic
import structlog
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from autoreview.llm.model_capabilities import (
    forced_tool_choice_supported,
    max_output_tokens,
    min_max_tokens,
    sampling_params,
)
from autoreview.llm.provider import LLMResponse, LLMStructuredResponse

logger = structlog.get_logger()
T = TypeVar("T", bound=BaseModel)

STRUCTURED_TOOL_NAME = "structured_output"
#: Attempts at a structured call when ``tool_choice`` cannot force the tool (``auto`` does
#: not guarantee a call, or a schema-shaped one, so such a turn is re-sent). Three, because
#: on Sonnet 5.5 about one extraction call in seven came back with an unusable input.
STRUCTURED_AUTO_ATTEMPTS = 3
_STRUCTURED_INSTRUCTION = (
    f"Answer by calling the `{STRUCTURED_TOOL_NAME}` tool exactly once with your complete "
    "answer as its input. Do not answer in plain text."
)


#: The stop reasons after which a structured tool call is a whole answer.
_TOOL_ANSWER_STOP_REASONS = frozenset({"tool_use", "end_turn", "stop_sequence"})

#: The largest ceiling the SDK sends unstreamed: it refuses a request it expects to take
#: over 10 minutes, estimating 128k output tokens per hour.
NON_STREAMED_MAX_TOKENS = 128_000 * 600 // 3600
#: Error types a streamed turn reports as an ``error`` event on a 200 response, which the SDK
#: raises as a plain ``APIStatusError`` rather than ``RateLimitError``/``InternalServerError``.
_RETRYABLE_STREAM_ERRORS = frozenset({"overloaded_error", "api_error", "rate_limit_error"})


def _retryable(exc: BaseException) -> bool:
    """Rate limits and server errors, whether returned as a status or inside a stream."""
    if isinstance(exc, (anthropic.RateLimitError, anthropic.InternalServerError)):
        return True
    if not isinstance(exc, anthropic.APIStatusError) or not isinstance(exc.body, dict):
        return False
    error = exc.body.get("error")
    return isinstance(error, dict) and error.get("type") in _RETRYABLE_STREAM_ERRORS


class IncompleteLLMOutputError(RuntimeError):
    """The model stopped without a usable answer (``max_tokens`` with nothing written at the
    model's output limit, or a ``refusal``). Not retried: the identical request stops the
    same way."""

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


def _tokens(responses: list[Any]) -> dict[str, int]:
    """Token counts summed over every billed turn of one call (a prose answer re-sent, or a
    turn stopped at the ceiling and sent again at the model's limit)."""
    usage = [r.usage for r in responses]
    return {
        "input_tokens": sum(u.input_tokens for u in usage),
        "output_tokens": sum(u.output_tokens for u in usage),
        "cache_creation_input_tokens": sum(
            getattr(u, "cache_creation_input_tokens", 0) or 0 for u in usage
        ),
        "cache_read_input_tokens": sum(
            getattr(u, "cache_read_input_tokens", 0) or 0 for u in usage
        ),
    }


def _text(response: Any) -> str:
    """The answer text: every ``text`` block, in order. A thinking model's first block is a
    ``thinking`` block, so ``content[0]`` is not the answer."""
    return "".join(b.text for b in response.content if getattr(b, "type", None) == "text")


def schema_is_closed(schema: dict[str, Any]) -> bool:
    """Whether every object in *schema* lists its properties and admits no others.

    The API's JSON output format closes every object (``transform_schema`` sets
    ``additionalProperties: false``), so a free-form ``dict`` field would be forced empty
    there and read as "no scores" rather than "not measured". Such a schema keeps the tool
    path."""
    defs = schema.get("$defs", {})
    seen: set[str] = set()

    def closed(node: Any) -> bool:
        if not isinstance(node, dict):
            return True
        ref = node.get("$ref")
        if ref is not None:
            name = ref.rsplit("/", 1)[-1]
            if name in seen:
                return True
            seen.add(name)
            return closed(defs.get(name, {}))
        is_object = node.get("type") == "object" or "properties" in node
        if is_object and (
            "properties" not in node or node.get("additionalProperties") not in (None, False)
        ):
            return False
        children = [
            *(node.get("properties") or {}).values(),
            node.get("items"),
            *(node.get("prefixItems") or []),
        ]
        for key in ("anyOf", "allOf", "oneOf"):
            children.extend(node.get(key) or [])
        return all(closed(c) for c in children)

    return closed(schema)


def schema_is_recursive(schema: dict[str, Any]) -> bool:
    """Whether a definition in *schema* reaches itself through ``$ref``.

    The API's JSON output format refuses self- or mutually-referencing definitions with a
    400 ("Circular reference detected", live 2026-10-22 on ``ReviewOutline``), so such a
    schema keeps the tool path."""
    defs = schema.get("$defs", {})
    done: set[str] = set()

    def reaches_itself(node: Any, path: tuple[str, ...]) -> bool:
        if isinstance(node, list):
            return any(reaches_itself(c, path) for c in node)
        if not isinstance(node, dict):
            return False
        ref = node.get("$ref")
        if isinstance(ref, str):
            name = ref.rsplit("/", 1)[-1]
            if name in path:
                return True
            if name in done:
                return False
            found = reaches_itself(defs.get(name, {}), (*path, name))
            done.add(name)
            return found
        return any(reaches_itself(v, path) for k, v in node.items() if k != "$defs")

    return reaches_itself(schema, ())


#: Pydantic error types meaning "a list or an object was expected here".
_CONTAINER_ERROR_TYPES = frozenset(
    {"list_type", "dict_type", "model_type", "model_attributes_type", "tuple_type", "set_type"}
)


def _is_open_object(node: Any) -> bool:
    return (
        isinstance(node, dict)
        and (node.get("type") == "object" or "properties" in node)
        and ("properties" not in node or node.get("additionalProperties") not in (None, False))
    )


def _text_open_objects(schema: dict[str, Any]) -> tuple[dict[str, Any], frozenset[str]] | None:
    """*schema* with each free-form object property sent as that object's JSON text, plus
    the names of those properties; ``None`` when there is none, or when the result is still
    open or recursive (an open object nested anywhere but a top-level property).

    The JSON output format closes every object, so a ``dict`` field cannot carry anything
    there, while the ``auto`` tool path it otherwise needs garbled about one Sonnet 5.5
    extraction in seven (live 2026-10-22: a pseudo tool call written into a list field,
    still wrong after three asks for 79 of 457 papers). As text, the field rides the
    guaranteed-JSON route and is decoded and validated against the real model."""
    texted = frozenset(
        name for name, node in schema.get("properties", {}).items() if _is_open_object(node)
    )
    if not texted:
        return None
    sent = copy.deepcopy(schema)
    for name in texted:
        node = sent["properties"][name]
        # No invitation to leave it empty: for a score map, empty reads as measured.
        hint = 'The JSON text of an object, for example {"key": "value"}.'
        description = node.get("description")
        sent["properties"][name] = {
            "type": "string",
            "title": node.get("title", name),
            "description": f"{description} {hint}" if description else hint,
        }
    if not schema_is_closed(sent) or schema_is_recursive(sent):
        return None
    return sent, texted


def _untext_open_objects(data: Any, texted: frozenset[str]) -> Any:
    """*data* with each texted property decoded: an empty string is an absent field; text
    that is not JSON is left as it is, so validation against the real model refuses it."""
    if not isinstance(data, dict):
        return data
    data = dict(data)
    for name in texted:
        raw = data.get(name)
        if not isinstance(raw, str):
            continue
        if not raw.strip():
            del data[name]
            continue
        try:
            data[name] = json.loads(raw)
        except ValueError:
            continue
    return data


def _decode_stringified(data: Any, exc: ValidationError) -> Any | None:
    """A copy of tool input *data* in which each string standing where a list or object was
    expected is replaced by its JSON decoding; ``None`` when no such string decodes to one.

    Seen live (Sonnet 5.5 with ``auto`` tool choice, 2026-10-22): ``pubmed_queries`` arrived
    as the JSON text of a list. Only the field's own value is decoded, and the result is
    validated again, so anything that is not that list or object still fails."""
    repaired = copy.deepcopy(data)
    changed = False
    for err in exc.errors():
        raw = err.get("input")
        if err.get("type") not in _CONTAINER_ERROR_TYPES or not isinstance(raw, str):
            continue
        try:
            value = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(value, (list, dict)):
            continue
        *parents, last = err["loc"]
        node = repaired
        try:
            for key in parents:
                node = node[key]
            if node[last] == raw:
                node[last] = value
                changed = True
        except (KeyError, IndexError, TypeError):
            continue
    return repaired if changed else None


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
        retry=retry_if_exception(_retryable),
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

        turns = await self._send(kwargs)
        response = turns[-1]

        text = _text(response)
        if not text and response.stop_reason in ("max_tokens", "refusal"):
            raise IncompleteLLMOutputError(effective_model, response.stop_reason, "no text written")

        tokens = _tokens(turns)
        result = LLMResponse(content=text, model=response.model, **tokens)
        logger.info("llm.generate", model=response.model, requested_model=model_override, **tokens)
        return result

    async def _send(self, kwargs: dict[str, Any]) -> list[Any]:
        """Send one request and return its billed turns, the answer last.

        A turn stopped at ``max_tokens`` below the model's output limit is sent once more at
        that limit (streamed: the SDK refuses a non-streamed request that large). Thinking
        counts toward the ceiling, and some answers outgrow the 16k floor: live 2026-10-22,
        ``clustering`` (every finding in the corpus, one call) stopped with no JSON."""
        response = await self._create(kwargs)
        limit = max_output_tokens(kwargs["model"])
        if response.stop_reason != "max_tokens" or kwargs["max_tokens"] >= limit:
            return [response]
        logger.warning(
            "llm.max_tokens.raised",
            model=kwargs["model"],
            stopped_at=kwargs["max_tokens"],
            raised_to=limit,
        )
        return [response, await self._create({**kwargs, "max_tokens": limit})]

    async def _create(self, kwargs: dict[str, Any]) -> Any:
        """One turn, streamed when the ceiling is too large for the SDK to send unstreamed."""
        if kwargs["max_tokens"] <= NON_STREAMED_MAX_TOKENS:
            return await self.client.messages.create(**kwargs)
        async with self.client.messages.stream(**kwargs) as stream:
            return await stream.get_final_message()

    @retry(
        retry=retry_if_exception(_retryable),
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
        schema = response_model.model_json_schema()
        forced = forced_tool_choice_supported(effective_model)
        # Where the tool cannot be forced, a closed, non-recursive schema goes through the
        # API's JSON output format, which guarantees schema-shaped JSON, and so does one
        # whose only open objects are top-level properties, sent as JSON text; any other
        # open or recursive schema keeps ``auto`` tool use plus an instruction naming the
        # tool.
        json_schema: dict[str, Any] | None = None
        texted: frozenset[str] = frozenset()
        if not forced and not schema_is_recursive(schema):
            if schema_is_closed(schema):
                json_schema = schema
            elif (as_text := _text_open_objects(schema)) is not None:
                json_schema, texted = as_text
        json_format = json_schema is not None
        if not forced and not json_format:
            system = f"{system}\n\n{_STRUCTURED_INSTRUCTION}" if system else _STRUCTURED_INSTRUCTION
        if system:
            kwargs["system"] = [
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ]

        if json_schema is not None:
            kwargs["output_config"] = {
                "format": {"type": "json_schema", "schema": anthropic.transform_schema(json_schema)}
            }
            # A texted property can still hold text that is not its object; that answer is
            # asked again up to the attempt limit, as on the tool path it replaces. The JSON
            # format guarantees the rest of the shape, so a closed schema is asked once.
            attempts = STRUCTURED_AUTO_ATTEMPTS if texted else 1
            turns: list[Any] = []
            for attempt in range(1, attempts + 1):
                turns += await self._send(kwargs)
                response = turns[-1]
                if response.stop_reason in ("max_tokens", "refusal"):
                    raise IncompleteLLMOutputError(effective_model, response.stop_reason, "no JSON")
                try:
                    if texted:
                        data = _untext_open_objects(json.loads(_text(response)), texted)
                        parsed = response_model.model_validate(data)
                    else:
                        parsed = response_model.model_validate_json(_text(response))
                except ValueError as exc:  # ValidationError and JSONDecodeError alike
                    if attempt == attempts:
                        raise
                    logger.warning(
                        "llm.generate_structured.invalid_json_text",
                        model=effective_model,
                        response_model=response_model.__name__,
                        attempt=attempt,
                        attempts=attempts,
                        error=str(exc)[:300],
                    )
                    continue
                return self._structured_result(turns, parsed, response_model, model_override)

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

        # Unforced, an answer may name no tool, or call it with input that is not the
        # schema (one list field arriving as a pseudo tool call in text); both are asked
        # again, up to the attempt limit.
        attempts = 1 if forced else STRUCTURED_AUTO_ATTEMPTS
        turns = []
        for attempt in range(1, attempts + 1):
            turns += await self._send(kwargs)
            response = turns[-1]
            tool_block = next(
                (
                    b
                    for b in response.content
                    if b.type == "tool_use" and b.name == STRUCTURED_TOOL_NAME
                ),
                None,
            )
            if tool_block is not None and response.stop_reason not in _TOOL_ANSWER_STOP_REASONS:
                # Cut off (``max_tokens`` after ``_send``'s re-send at the model's limit, where
                # that limit is known) or stopped for any other reason: asking again would cut
                # it off again, and a cut-off list can still validate as a shorter, silently
                # incomplete answer.
                raise IncompleteLLMOutputError(
                    effective_model,
                    response.stop_reason,
                    f"{STRUCTURED_TOOL_NAME} input cut off",
                )
            if tool_block is not None:
                try:
                    parsed = self._parse_tool_input(
                        tool_block.input, response_model, effective_model
                    )
                except ValidationError as exc:
                    if attempt == attempts:
                        raise
                    logger.warning(
                        "llm.generate_structured.invalid_tool_input",
                        model=effective_model,
                        response_model=response_model.__name__,
                        attempt=attempt,
                        attempts=attempts,
                        error=str(exc)[:300],
                    )
                    continue
                return self._structured_result(turns, parsed, response_model, model_override)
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

        raise ValueError("No tool use block in response")

    @staticmethod
    def _parse_tool_input(data: Any, response_model: type[T], model: str) -> T:
        """The tool input as ``response_model``, decoding fields sent as JSON strings."""
        try:
            return response_model.model_validate(data)
        except ValidationError as exc:
            repaired = _decode_stringified(data, exc)
            if repaired is None:
                raise
            logger.warning(
                "llm.generate_structured.decoded_stringified_json",
                model=model,
                response_model=response_model.__name__,
            )
            return response_model.model_validate(repaired)

    @staticmethod
    def _structured_result(
        turns: list[Any],
        parsed: BaseModel,
        response_model: type[BaseModel],
        model_override: str | None,
    ) -> LLMStructuredResponse:
        model = turns[-1].model
        tokens = _tokens(turns)
        result = LLMStructuredResponse(parsed=parsed, model=model, **tokens)
        logger.info(
            "llm.generate_structured",
            model=model,
            requested_model=model_override,
            response_model=response_model.__name__,
            **tokens,
        )
        return result
