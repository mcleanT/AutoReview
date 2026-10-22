"""ClaudeLLMProvider on current models: forced tool use, thinking blocks, output ceilings.

Requests go through the real Anthropic SDK with only the HTTP transport replaced, so the
assertions are on the JSON body the API would receive and on how real response shapes
(a leading ``thinking`` block, ``stop_reason`` values) are read back.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import anthropic
import httpx
import pytest
from pydantic import BaseModel, ValidationError

from autoreview.llm import model_capabilities as mc
from autoreview.llm.claude import (
    NON_STREAMED_MAX_TOKENS,
    STRUCTURED_AUTO_ATTEMPTS,
    STRUCTURED_TOOL_NAME,
    ClaudeLLMProvider,
    IncompleteLLMOutputError,
    _retryable,
    schema_is_closed,
    schema_is_recursive,
)


class _Answer(BaseModel):
    value: str


class _Scores(BaseModel):
    """A free-form dict property, which the JSON output format carries as JSON text."""

    value: str
    scores: dict[str, float] = {}


class _Rows(BaseModel):
    """Open below the top level: free-form dicts in a list, which only the tool path carries."""

    value: str
    scores: list[dict[str, float]] = []


class _Queries(BaseModel):
    pubmed_queries: list[str]
    note: str = ""


class _Section(BaseModel):
    """Self-referencing, like AutoReview's OutlineSection."""

    value: str
    subsections: list[_Section] = []


class _Outline(BaseModel):
    value: str
    sections: list[_Section] = []


_THINKING = {"type": "thinking", "thinking": "", "signature": "sig"}
_TOOL = {"type": "tool_use", "id": "toolu_1", "name": STRUCTURED_TOOL_NAME, "input": {"value": "x"}}
_JSON = {"type": "text", "text": '{"value": "x"}'}


def _body(model: str, content: list[dict[str, Any]], stop_reason: str | None = "end_turn") -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }


def _sse(model: str, content: list[dict[str, Any]], stop_reason: str) -> str:
    """The same reply as a server-sent event stream, as ``messages.stream`` receives it."""
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": {**_body(model, [], None), "id": "msg_2"}}
    ]
    for i, block in enumerate(content):
        kind = block["type"]
        if kind == "text":
            start, delta = {**block, "text": ""}, {"type": "text_delta", "text": block["text"]}
        elif kind == "thinking":
            start = {**block, "signature": ""}
            delta = {"type": "signature_delta", "signature": block["signature"]}
        else:
            start = {**block, "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events += [
            {"type": "content_block_start", "index": i, "content_block": start},
            {"type": "content_block_delta", "index": i, "delta": delta},
            {"type": "content_block_stop", "index": i},
        ]
    events += [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def _provider(
    model: str,
    captured: list[dict[str, Any]],
    replies: list[tuple[list[dict[str, Any]], str]],
) -> ClaudeLLMProvider:
    """A provider whose n-th request gets ``replies[n]`` (content, stop_reason)."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        content, stop = replies[min(len(captured), len(replies)) - 1]
        if body.get("stream"):
            return httpx.Response(
                200,
                text=_sse(body["model"], content, stop),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=_body(body["model"], content, stop))

    provider = ClaudeLLMProvider(model=model, api_key="test-key")
    provider.client = anthropic.AsyncAnthropic(
        api_key="test-key",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return provider


NO_FORCED = ["claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-1"]
FORCED_OK = ["claude-sonnet-4-6", "claude-sonnet-4-20250514", "claude-opus-5", "claude-haiku-4-5"]


@pytest.mark.parametrize("model", NO_FORCED)
async def test_a_closed_schema_uses_the_json_output_format_where_the_tool_cannot_be_forced(
    model: str,
) -> None:
    captured: list[dict[str, Any]] = []
    provider = _provider(model, captured, [([_THINKING, _JSON], "end_turn")])
    result = await provider.generate_structured("q", _Answer, system="sys")
    assert result.parsed.value == "x"
    body = captured[0]
    assert "tools" not in body and "tool_choice" not in body
    fmt = body["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert fmt["schema"]["additionalProperties"] is False
    assert body["system"][0]["text"] == "sys"


@pytest.mark.parametrize("model", NO_FORCED)
async def test_an_open_object_below_the_top_level_keeps_auto_tool_use(model: str) -> None:
    captured: list[dict[str, Any]] = []
    tool = {**_TOOL, "input": {"value": "x", "scores": [{"clarity": 7.0}]}}
    provider = _provider(model, captured, [([_THINKING, tool], "tool_use")])
    result = await provider.generate_structured("q", _Rows, system="sys")
    assert result.parsed.scores == [{"clarity": 7.0}]
    assert captured[0]["tool_choice"] == {"type": "auto"}
    assert "output_config" not in captured[0]
    system_text = captured[0]["system"][0]["text"]
    assert system_text.startswith("sys") and STRUCTURED_TOOL_NAME in system_text


@pytest.mark.parametrize("model", FORCED_OK)
async def test_structured_call_still_forces_the_tool_where_accepted(model: str) -> None:
    captured: list[dict[str, Any]] = []
    provider = _provider(model, captured, [([_TOOL], "tool_use")])
    await provider.generate_structured("q", _Answer, system="sys")
    assert captured[0]["tool_choice"] == {"type": "tool", "name": STRUCTURED_TOOL_NAME}
    assert captured[0]["system"][0]["text"] == "sys"
    assert "output_config" not in captured[0]


def test_an_unknown_model_is_never_sent_forced_tool_use() -> None:
    assert not mc.forced_tool_choice_supported("claude-next-9")
    assert not mc.forced_tool_choice_supported("claude-sonnet-5-5[1m]")


def test_schema_is_closed_only_when_no_object_admits_free_form_keys() -> None:
    assert schema_is_closed(_Answer.model_json_schema())
    assert schema_is_closed(_Queries.model_json_schema())
    assert not schema_is_closed(_Scores.model_json_schema())

    class _Nested(BaseModel):
        items: list[_Scores]

    assert not schema_is_closed(_Nested.model_json_schema())

    class _Any(BaseModel):
        extra: dict = {}

    assert not schema_is_closed(_Any.model_json_schema())


class _Ping(BaseModel):
    pong: _Pong | None = None


class _Pong(BaseModel):
    ping: _Ping | None = None


def test_schema_is_recursive_finds_self_and_mutual_references_only() -> None:
    assert schema_is_recursive(_Section.model_json_schema())
    assert schema_is_recursive(_Outline.model_json_schema())
    assert schema_is_recursive(_Ping.model_json_schema())

    class _Twice(BaseModel):
        first: _Queries
        second: list[_Queries]

    assert not schema_is_recursive(_Twice.model_json_schema())
    assert not schema_is_recursive(_Answer.model_json_schema())


@pytest.mark.parametrize("model", NO_FORCED)
async def test_a_recursive_schema_keeps_auto_tool_use(model: str) -> None:
    """Live 2026-10-22: the JSON output format refused ReviewOutline with a 400."""
    assert schema_is_closed(_Outline.model_json_schema())
    captured: list[dict[str, Any]] = []
    tool = {**_TOOL, "input": {"value": "x", "sections": [{"value": "a", "subsections": []}]}}
    provider = _provider(model, captured, [([_THINKING, tool], "tool_use")])
    result = await provider.generate_structured("q", _Outline, system="sys")
    assert result.parsed.sections[0].value == "a"
    assert captured[0]["tool_choice"] == {"type": "auto"}
    assert "output_config" not in captured[0]


async def test_a_prose_answer_is_resent_once_then_refused() -> None:
    captured: list[dict[str, Any]] = []
    prose = ([_THINKING, {"type": "text", "text": "Here is the answer..."}], "end_turn")
    provider = _provider("claude-sonnet-5-5", captured, [prose, ([_TOOL], "tool_use")])
    result = await provider.generate_structured("q", _Rows)
    assert result.parsed.value == "x"
    assert len(captured) == 2

    captured.clear()
    provider = _provider("claude-sonnet-5-5", captured, [prose])
    with pytest.raises(ValueError, match="No tool use block"):
        await provider.generate_structured("q", _Rows)
    assert len(captured) == STRUCTURED_AUTO_ATTEMPTS


async def test_an_unusable_tool_input_is_asked_again_up_to_the_attempt_limit() -> None:
    """Live 2026-10-22: about one Sonnet 5.5 extraction call in seven put a pseudo tool call,
    as text, where a list or dict belonged, and the paper was dropped."""
    garbled = {**_TOOL, "input": {"value": "x", "scores": '\n<invoke name="structured_output">'}}
    captured: list[dict[str, Any]] = []
    provider = _provider(
        "claude-sonnet-5-5", captured, [([garbled], "tool_use"), ([_TOOL], "tool_use")]
    )
    result = await provider.generate_structured("q", _Rows)
    assert result.parsed.value == "x"
    assert len(captured) == 2
    assert (result.input_tokens, result.output_tokens) == (6, 4)

    captured.clear()
    provider = _provider("claude-sonnet-5-5", captured, [([garbled], "tool_use")])
    with pytest.raises(ValidationError):
        await provider.generate_structured("q", _Rows)
    assert len(captured) == STRUCTURED_AUTO_ATTEMPTS


async def test_a_tool_input_cut_off_at_the_model_limit_is_typed_not_asked_again() -> None:
    """A cut-off input is re-sent once at the limit, then fails typed; even a cut-off input
    that validates is refused, since a truncated list reads as a shorter, complete one."""
    for content in ([_TOOL], [{**_TOOL, "input": {"value": "x", "scores": '{"a": 1'}}]):
        captured: list[dict[str, Any]] = []
        provider = _provider("claude-sonnet-5-5", captured, [(content, "max_tokens")])
        with pytest.raises(IncompleteLLMOutputError, match="input cut off") as exc:
            await provider.generate_structured("q", _Rows)
        assert exc.value.stop_reason == "max_tokens"
        assert [c["max_tokens"] for c in captured] == [mc.THINKING_MIN_MAX_TOKENS, 128_000]


@pytest.mark.parametrize("model_cls", [_Answer, _Rows], ids=["json_format", "tool"])
@pytest.mark.parametrize(("stop", "calls"), [("max_tokens", 2), ("refusal", 1)])
async def test_a_stopped_structured_turn_is_typed(
    stop: str, calls: int, model_cls: type[BaseModel]
) -> None:
    """A refusal is never re-sent; a ceiling stop is re-sent once at the model's limit."""
    captured: list[dict[str, Any]] = []
    provider = _provider("claude-sonnet-5-5", captured, [([_THINKING], stop)])
    with pytest.raises(IncompleteLLMOutputError) as exc:
        await provider.generate_structured("q", model_cls)
    assert exc.value.stop_reason == stop
    assert len(captured) == calls


_RAISE_CASES = [
    ("json_format", lambda p: p.generate_structured("q", _Answer), [_THINKING, _JSON]),
    ("tool", lambda p: p.generate_structured("q", _Rows), [_THINKING, _TOOL]),
    ("text", lambda p: p.generate("q"), [_THINKING, {"type": "text", "text": "x"}]),
]


@pytest.mark.parametrize(("name", "call", "answer"), _RAISE_CASES, ids=[c[0] for c in _RAISE_CASES])
async def test_a_ceiling_stop_is_resent_streamed_at_the_model_limit(
    name: str, call: Any, answer: list[dict[str, Any]]
) -> None:
    """Live 2026-10-22: AutoReview's clustering call stopped at the 16k floor with no JSON."""
    captured: list[dict[str, Any]] = []
    replies = [([_THINKING], "max_tokens"), (answer, "end_turn")]
    result = await call(_provider("claude-sonnet-5-5", captured, replies))
    assert [c["max_tokens"] for c in captured] == [mc.THINKING_MIN_MAX_TOKENS, 128_000]
    assert "stream" not in captured[0] and captured[1]["stream"] is True
    assert captured[1]["messages"] == captured[0]["messages"]
    # Both turns were billed, so both are counted.
    assert (result.input_tokens, result.output_tokens) == (6, 7)
    value = result.content if name == "text" else result.parsed.value
    assert value == "x"


async def test_a_ceiling_at_or_above_the_limit_or_an_unknown_limit_is_not_resent() -> None:
    for model, ceiling in (("claude-sonnet-5-5", 128_000), ("claude-next-9", 16_000)):
        captured: list[dict[str, Any]] = []
        provider = _provider(model, captured, [([_THINKING], "max_tokens")])
        with pytest.raises(IncompleteLLMOutputError):
            await provider.generate_structured("q", _Answer, max_tokens=ceiling)
        assert len(captured) == 1


async def test_a_ceiling_too_large_to_send_unstreamed_is_streamed() -> None:
    """The SDK raises ValueError for a non-streamed request above ~21k output tokens."""
    captured: list[dict[str, Any]] = []
    provider = _provider("claude-sonnet-5-5", captured, [([_THINKING, _JSON], "end_turn")])
    result = await provider.generate_structured("q", _Answer, max_tokens=NON_STREAMED_MAX_TOKENS)
    assert result.parsed.value == "x" and "stream" not in captured[0]
    result = await provider.generate_structured(
        "q", _Answer, max_tokens=NON_STREAMED_MAX_TOKENS + 1
    )
    assert result.parsed.value == "x" and captured[1]["stream"] is True


def _status_error(cls: type[anthropic.APIStatusError], status: int, body: Any) -> Exception:
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.test"))
    return cls("e", response=response, body=body)


def test_streamed_overload_and_server_errors_are_retried() -> None:
    def stream_error(kind: str) -> Exception:
        return _status_error(anthropic.APIStatusError, 200, {"error": {"type": kind}})

    assert _retryable(stream_error("overloaded_error"))
    assert _retryable(stream_error("api_error"))
    assert _retryable(_status_error(anthropic.RateLimitError, 429, None))
    assert _retryable(_status_error(anthropic.InternalServerError, 529, None))
    assert not _retryable(stream_error("invalid_request_error"))
    assert not _retryable(_status_error(anthropic.BadRequestError, 400, {"error": {}}))
    assert not _retryable(ValueError("x"))


def test_max_output_tokens_knows_only_documented_limits() -> None:
    assert mc.max_output_tokens("claude-sonnet-5-5") == 128_000
    assert mc.max_output_tokens("claude-sonnet-5-5[1m]") == 128_000
    assert mc.max_output_tokens("claude-haiku-4-5-20251001") == 64_000
    assert mc.max_output_tokens("claude-next-9") == 0


async def test_a_list_sent_as_json_text_is_decoded_and_validated_again() -> None:
    """Live 2026-10-22: Sonnet 5.5 put a list of PubMed queries in a tool input as JSON text."""
    tool = {**_TOOL, "input": {"pubmed_queries": '["(IPF[tiab]) AND AT2", "bronchiolization"]'}}
    provider = _provider("claude-opus-5", [], [([tool], "tool_use")])
    result = await provider.generate_structured("q", _Queries)
    assert result.parsed.pubmed_queries == ["(IPF[tiab]) AND AT2", "bronchiolization"]

    tool = {**_TOOL, "input": {"value": "x", "scores": '{"clarity": 7}'}}
    provider = _provider("claude-opus-5", [], [([tool], "tool_use")])
    result = await provider.generate_structured("q", _Scores)
    assert result.parsed.scores == {"clarity": 7.0}

    for bad in ('{"clarity": "high"}', "not json", '"a string"'):
        tool = {**_TOOL, "input": {"value": "x", "scores": bad}}
        provider = _provider("claude-opus-5", [], [([tool], "tool_use")])
        with pytest.raises(ValidationError):
            await provider.generate_structured("q", _Scores)


async def test_text_is_read_from_text_blocks_not_the_leading_thinking_block() -> None:
    captured: list[dict[str, Any]] = []
    content = [_THINKING, {"type": "text", "text": "hel"}, {"type": "text", "text": "lo"}]
    provider = _provider("claude-sonnet-5-5", captured, [(content, "end_turn")])
    result = await provider.generate("q")
    assert result.content == "hello"


@pytest.mark.parametrize("stop", ["max_tokens", "refusal"])
async def test_a_text_turn_with_no_text_is_typed(stop: str) -> None:
    provider = _provider("claude-sonnet-5-5", [], [([_THINKING], stop)])
    with pytest.raises(IncompleteLLMOutputError):
        await provider.generate("q")


Call = Callable[[ClaudeLLMProvider], Any]
CALLS: list[tuple[str, Call, list[dict[str, Any]]]] = [
    ("generate", lambda p: p.generate("q", max_tokens=2048), [{"type": "text", "text": "a"}]),
    (
        "structured",
        lambda p: p.generate_structured("q", _Answer, max_tokens=2048),
        [_JSON, _TOOL],  # the JSON-format path reads the text, the tool path the tool call
    ),
]


@pytest.mark.parametrize(("name", "call", "content"), CALLS, ids=[c[0] for c in CALLS])
@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "claude-opus-5-5", "claude-next-9"])
async def test_thinking_models_get_the_output_floor(
    name: str, call: Call, content: list[dict[str, Any]], model: str
) -> None:
    captured: list[dict[str, Any]] = []
    await call(_provider(model, captured, [(content, "end_turn")]))
    assert captured[0]["max_tokens"] == mc.THINKING_MIN_MAX_TOKENS


@pytest.mark.parametrize(("name", "call", "content"), CALLS, ids=[c[0] for c in CALLS])
@pytest.mark.parametrize("model", ["claude-sonnet-4-6", "claude-opus-4-8", "claude-haiku-4-5"])
async def test_non_thinking_models_keep_the_callers_ceiling(
    name: str, call: Call, content: list[dict[str, Any]], model: str
) -> None:
    captured: list[dict[str, Any]] = []
    await call(_provider(model, captured, [(content, "end_turn")]))
    assert captured[0]["max_tokens"] == 2048


async def test_a_ceiling_above_the_floor_is_kept() -> None:
    captured: list[dict[str, Any]] = []
    provider = _provider(
        "claude-sonnet-5-5", captured, [([{"type": "text", "text": "a"}], "end_turn")]
    )
    await provider.generate("q", max_tokens=20_000)
    assert captured[0]["max_tokens"] == 20_000


@pytest.mark.parametrize("model", NO_FORCED)
async def test_a_dict_property_rides_the_json_format_as_json_text(model: str) -> None:
    """Live 2026-10-22: the tool path garbled 79 of 457 extractions even after three asks;
    PaperExtraction's one dict field was all that kept it off the JSON output format."""
    captured: list[dict[str, Any]] = []
    answer = {"type": "text", "text": json.dumps({"value": "x", "scores": '{"clarity": 7}'})}
    provider = _provider(model, captured, [([_THINKING, answer], "end_turn")])
    result = await provider.generate_structured("q", _Scores, system="sys")
    assert result.parsed.scores == {"clarity": 7.0}
    body = captured[0]
    assert "tools" not in body and body["system"][0]["text"] == "sys"
    sent = body["output_config"]["format"]["schema"]["properties"]["scores"]
    assert sent["type"] == "string" and "JSON text of an object" in sent["description"]


async def test_an_empty_json_text_is_an_absent_field_and_bad_text_is_refused() -> None:
    def answer(scores: str) -> list[tuple[list[dict[str, Any]], str]]:
        text = json.dumps({"value": "x", "scores": scores})
        return [([{"type": "text", "text": text}], "end_turn")]

    for empty in ("", "  "):
        result = await _provider("claude-sonnet-5-5", [], answer(empty)).generate_structured(
            "q", _Scores
        )
        assert result.parsed.scores == {}
    for bad in ("not json", '["a list"]', '{"clarity": "high"}'):
        captured: list[dict[str, Any]] = []
        with pytest.raises(ValidationError):
            await _provider("claude-sonnet-5-5", captured, answer(bad)).generate_structured(
                "q", _Scores
            )
        # Asked again up to the attempt limit, as the tool path it replaces was.
        assert len(captured) == STRUCTURED_AUTO_ATTEMPTS


async def test_bad_json_text_is_asked_again_and_a_good_second_answer_is_kept() -> None:
    def text(scores: str) -> tuple[list[dict[str, Any]], str]:
        return (
            [{"type": "text", "text": json.dumps({"value": "x", "scores": scores})}],
            "end_turn",
        )

    captured: list[dict[str, Any]] = []
    provider = _provider("claude-sonnet-5-5", captured, [text("{oops"), text('{"clarity": 7}')])
    result = await provider.generate_structured("q", _Scores)
    assert result.parsed.scores == {"clarity": 7.0} and len(captured) == 2
    assert (result.input_tokens, result.output_tokens) == (6, 4)


class _Required(BaseModel):
    scores: dict[str, float]


async def test_a_required_texted_field_is_never_invited_empty_and_empty_is_refused() -> None:
    """Review 2026-10-22: a blank score map must not read as a measured empty one."""
    from autoreview.llm.claude import _text_open_objects

    sent, _ = _text_open_objects(_Required.model_json_schema())
    assert "empty" not in sent["properties"]["scores"]["description"]
    assert sent["required"] == ["scores"]
    reply = [([{"type": "text", "text": json.dumps({"scores": ""})}], "end_turn")]
    with pytest.raises(ValidationError, match="scores"):
        await _provider("claude-sonnet-5-5", [], reply).generate_structured("q", _Required)


@pytest.mark.parametrize("stop", ["model_context_window_exceeded", "pause_turn", None])
async def test_a_tool_answer_after_any_other_stop_reason_is_typed(stop: str | None) -> None:
    """Only tool_use / end_turn / stop_sequence end a whole tool answer."""
    for model, model_cls in (("claude-sonnet-4-6", _Answer), ("claude-sonnet-5-5", _Rows)):
        provider = _provider(model, [], [([_TOOL], stop)])
        with pytest.raises(IncompleteLLMOutputError, match="input cut off"):
            await provider.generate_structured("q", model_cls)


def test_the_evaluation_score_models_ride_the_json_format_too() -> None:
    from autoreview.llm.claude import _text_open_objects
    from autoreview.llm.prompts.evaluation import SynthesisScoreResult, WritingQualityResult

    for model_cls in (SynthesisScoreResult, WritingQualityResult):
        schema = model_cls.model_json_schema()
        assert not schema_is_closed(schema)
        assert _text_open_objects(schema) is not None, model_cls.__name__


def test_paper_extraction_is_sent_through_the_json_format() -> None:
    from autoreview.extraction.models import PaperExtraction
    from autoreview.llm.claude import _text_open_objects

    sent, texted = _text_open_objects(PaperExtraction.model_json_schema())
    assert texted == {"domain_specific_fields"}
    assert anthropic.transform_schema(sent)["additionalProperties"] is False
    assert _text_open_objects(_Rows.model_json_schema()) is None
    assert _text_open_objects(_Answer.model_json_schema()) is None
