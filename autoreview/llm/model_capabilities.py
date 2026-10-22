"""Per-model request capabilities for the Anthropic Messages API.

Newer Claude models return HTTP 400 when sampling parameters are sent:
Opus 4.7 / 4.8 / 5 / 5.5 and Fable 5 / 5.1 reject ``temperature``, ``top_p`` and
``top_k`` outright; Sonnet 5 / 5.5 reject any non-default value (omitting them is
accepted). Sonnet <= 4.6, Opus <= 4.6 and Haiku 4.5 still accept ``temperature``.

An unrecognised model id is treated as not accepting sampling parameters: omitting
them can only lose a tuning knob, while sending them can fail the whole request.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any

import structlog

logger = structlog.get_logger()


class SamplingSupport(Enum):
    ACCEPTED = "accepted"  # temperature/top_p/top_k are sent as requested
    DEFAULT_ONLY = "default_only"  # non-default values 400; omit them
    REJECTED = "rejected"  # any value 400s; omit them
    UNKNOWN = "unknown"  # not in the table; omit them (safe choice) and warn


_ACCEPTED = SamplingSupport.ACCEPTED
_DEFAULT_ONLY = SamplingSupport.DEFAULT_ONLY
_REJECTED = SamplingSupport.REJECTED

# Keys are model ids with any ``-YYYYMMDD`` snapshot suffix and ``[1m]`` suffix removed.
SAMPLING_SUPPORT: dict[str, SamplingSupport] = {
    # Fable / Mythos: no sampling parameters.
    "claude-fable-5-1": _REJECTED,
    "claude-fable-5": _REJECTED,
    "claude-mythos-5-1": _REJECTED,
    "claude-mythos-5": _REJECTED,
    # Opus 4.7 and later: sampling parameters removed.
    "claude-opus-5-5": _REJECTED,
    "claude-opus-5": _REJECTED,
    "claude-opus-4-8": _REJECTED,
    "claude-opus-4-7": _REJECTED,
    # Sonnet 5.x and Haiku 5.5: only default values accepted.
    "claude-sonnet-5-5": _DEFAULT_ONLY,
    "claude-sonnet-5": _DEFAULT_ONLY,
    "claude-haiku-5-5": _DEFAULT_ONLY,
    # Older models that accept temperature.
    "claude-opus-4-6": _ACCEPTED,
    "claude-opus-4-5": _ACCEPTED,
    "claude-opus-4-1": _ACCEPTED,
    "claude-opus-4-0": _ACCEPTED,
    "claude-opus-4": _ACCEPTED,
    "claude-sonnet-4-6": _ACCEPTED,
    "claude-sonnet-4-5": _ACCEPTED,
    "claude-sonnet-4-0": _ACCEPTED,
    "claude-sonnet-4": _ACCEPTED,
    "claude-haiku-4-5": _ACCEPTED,
    "claude-3-haiku": _ACCEPTED,
}

_SNAPSHOT_SUFFIX = re.compile(r"-\d{8}$")
_warned_unknown: set[str] = set()


def normalize_model_id(model: str) -> str:
    """Strip the ``[1m]`` context suffix and a ``-YYYYMMDD`` snapshot suffix."""
    base = model.strip()
    if base.endswith("[1m]"):
        base = base[: -len("[1m]")]
    return _SNAPSHOT_SUFFIX.sub("", base)


def sampling_support(model: str) -> SamplingSupport:
    return SAMPLING_SUPPORT.get(normalize_model_id(model), SamplingSupport.UNKNOWN)


def sampling_params(
    model: str,
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Return the sampling kwargs that may be sent to ``model``.

    Parameters left as ``None`` are never sent. For any model not known to accept
    sampling parameters, all of them are omitted.
    """
    requested = {
        name: value
        for name, value in (("temperature", temperature), ("top_p", top_p), ("top_k", top_k))
        if value is not None
    }
    support = sampling_support(model)
    if support is SamplingSupport.ACCEPTED:
        return requested
    if support is SamplingSupport.UNKNOWN and model not in _warned_unknown:
        _warned_unknown.add(model)
        logger.warning(
            "llm.sampling.unknown_model",
            model=model,
            omitted=sorted(requested),
            reason="model not in sampling capability table; omitting sampling parameters",
        )
    elif requested:
        logger.debug(
            "llm.sampling.omitted", model=model, support=support.value, omitted=sorted(requested)
        )
    return {}


# --- Forced tool use -----------------------------------------------------------------------
#
# Claude Fable 5.1 / Mythos 5.1 / Opus 5.5 / Sonnet 5.5 return HTTP 400 ("tool_choice: type
# "tool" and "any" are not supported for this model") for a forced ``tool_choice``. Forced
# use is sent only to a model known to accept it; any other model gets ``auto`` plus an
# instruction naming the tool, which every model accepts.
FORCED_TOOL_CHOICE_REJECTED: frozenset[str] = frozenset(
    {"claude-fable-5-1", "claude-mythos-5-1", "claude-opus-5-5", "claude-sonnet-5-5"}
)


def forced_tool_choice_supported(model: str) -> bool:
    base = normalize_model_id(model)
    return base in SAMPLING_SUPPORT and base not in FORCED_TOOL_CHOICE_REJECTED


# --- Output ceiling on always-thinking models ----------------------------------------------
#
# These models think adaptively when the request omits ``thinking``, and thinking tokens
# count toward ``max_tokens``: a 2048- or 4096-token ceiling sized for a non-thinking model
# is spent before any answer is written (``stop_reason == "max_tokens"`` with no text or
# tool call). Opus 4.7 / 4.8 run without thinking when it is omitted, so they keep the
# caller's value. An unrecognised model gets the floor too: raising a ceiling costs nothing
# unless the tokens are used, while a ceiling too low fails the call.
THINKING_BY_DEFAULT: frozenset[str] = frozenset(
    {
        "claude-fable-5-1",
        "claude-fable-5",
        "claude-mythos-5-1",
        "claude-mythos-5",
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
        "claude-sonnet-5",
        "claude-haiku-5-5",
    }
)
#: Minimum ``max_tokens`` for a model that thinks by default (kept non-streaming).
THINKING_MIN_MAX_TOKENS = 16_000


def min_max_tokens(model: str) -> int:
    """The smallest ``max_tokens`` worth sending to *model* (0 = no floor)."""
    base = normalize_model_id(model)
    if base in THINKING_BY_DEFAULT or base not in SAMPLING_SUPPORT:
        return THINKING_MIN_MAX_TOKENS
    return 0


# --- Output limit -----------------------------------------------------------------------------
#
# The largest ``max_tokens`` each model accepts (Anthropic models overview, 2026-10). A turn
# that stops at a lower ceiling is sent once more at this limit; a model missing here never
# is, because a ceiling above its real limit fails the request.
MAX_OUTPUT_TOKENS: dict[str, int] = {
    **dict.fromkeys(
        (
            "claude-fable-5-1",
            "claude-fable-5",
            "claude-mythos-5-1",
            "claude-mythos-5",
            "claude-opus-5-5",
            "claude-opus-5",
            "claude-opus-4-8",
            "claude-opus-4-7",
            "claude-opus-4-6",
            "claude-sonnet-5-5",
            "claude-sonnet-5",
            "claude-sonnet-4-6",
            "claude-haiku-5-5",
        ),
        128_000,
    ),
    "claude-haiku-4-5": 64_000,
}


def max_output_tokens(model: str) -> int:
    """The largest ``max_tokens`` *model* accepts (0 = not known)."""
    return MAX_OUTPUT_TOKENS.get(normalize_model_id(model), 0)
