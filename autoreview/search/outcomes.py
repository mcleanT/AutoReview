"""What each search actually returned, as data.

A failed search must never read as a search that found nothing. Every query to every source ends
in one of five outcomes: ``HITS``, ``EMPTY``, ``FAILED``, ``TIMEOUT``, ``UNSUPPORTED``. Hits are
``None`` on the last three, because a failure is not zero. The rows live on
``KnowledgeBase.search_outcomes``, beside the per-stage yields, so the review's snapshot says which
sources answered and what each stage added.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

import httpx
from pydantic import model_validator

from autoreview.models.base import AutoReviewModel

#: Prefix on ``detail`` when a query returned papers and then failed part way through its pages.
PARTIAL_DETAIL_PREFIX = "PARTIAL"


class SearchOutcome(StrEnum):
    HITS = "HITS"
    EMPTY = "EMPTY"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"
    UNSUPPORTED = "UNSUPPORTED"


class QueryOutcome(AutoReviewModel):
    """One query to one source, in one stage."""

    stage: str = "search"
    source: str
    #: ``None`` for a row about the source as a whole (it raised, or was never asked).
    query: str | None = None
    outcome: SearchOutcome
    #: Papers returned. ``None`` unless the source answered.
    hits: int | None = None
    #: What the source says it holds for the query. ``None`` when it does not say.
    total: int | None = None
    detail: str | None = None

    @model_validator(mode="after")
    def _hits_match_outcome(self) -> QueryOutcome:
        if self.outcome == SearchOutcome.HITS and not self.hits:
            raise ValueError("HITS needs at least one hit")
        if self.outcome == SearchOutcome.EMPTY and self.hits != 0:
            raise ValueError("EMPTY means the source answered with zero hits")
        if self.outcome not in (SearchOutcome.HITS, SearchOutcome.EMPTY) and self.hits is not None:
            raise ValueError(f"{self.outcome} carries no hit count: a failure is not zero")
        return self


class StageYield(AutoReviewModel):
    """What one searching stage added, so the stage can be judged afterwards."""

    stage: str
    #: Before the year filter, and after it; ``None`` where the stage did not search.
    n_raw: int | None = None
    n_after_year_filter: int | None = None
    n_candidates_added: int = 0
    n_screened_added: int = 0
    n_extractions_added: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    seconds: float | None = None
    #: Screened papers this stage added, for later comparison against a target list.
    paper_ids: list[str] = []


def failure_outcome(exc: BaseException) -> SearchOutcome:
    """``TIMEOUT`` for a timeout, ``FAILED`` for anything else."""
    if isinstance(exc, TimeoutError | httpx.TimeoutException):
        return SearchOutcome.TIMEOUT
    return SearchOutcome.FAILED


def answered_outcome(hits: int) -> SearchOutcome:
    return SearchOutcome.HITS if hits else SearchOutcome.EMPTY


def stated_total(value: Any) -> int | None:
    """What a body says the source holds. ``None`` when it does not say."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def body_failure(rows: Any, total: int | None, *, first_page: bool = True) -> str | None:
    """Why a 200 body is not an answer, or ``None`` when it is. A body with no result list answers
    only by stating zero. A first page with an empty list and a positive total contradicts itself;
    on a later page it is just the end of the results."""
    if isinstance(rows, list):
        if rows or not total or not first_page:
            return None
        return f"source states {total} results and returned an empty list"
    if total == 0:
        return None
    stated = f"source states {total} results" if total is not None else "source states no total"
    return f"no result list in the response body; {stated}"


class RecordsOutcomes:
    """Mixin for a search source: note each query's outcome for the aggregator to collect."""

    def record_answer(
        self, query: str, hits: int, *, total: int | None = None, detail: str | None = None
    ) -> None:
        self._rows().append(
            QueryOutcome(
                source=self._source_label(),
                query=query,
                outcome=answered_outcome(hits),
                hits=hits,
                total=total,
                detail=detail,
            )
        )

    def record_failure(self, query: str, exc: BaseException | str) -> None:
        outcome = SearchOutcome.FAILED if isinstance(exc, str) else failure_outcome(exc)
        self._rows().append(
            QueryOutcome(
                source=self._source_label(),
                query=query,
                outcome=outcome,
                detail=str(exc)[:300] or type(exc).__name__,
            )
        )

    def record_stopped(self, query: str, hits: int, exc: BaseException | str, **kw: Any) -> None:
        """A query's pages stopped on a failure: papers in hand are kept and marked partial;
        with none in hand the query simply failed."""
        if hits:
            self.record_answer(query, hits, detail=f"{PARTIAL_DETAIL_PREFIX}: {exc}"[:300], **kw)
        else:
            self.record_failure(query, exc)

    def drain_outcomes(self) -> list[QueryOutcome]:
        rows = self._rows()
        self.__dict__["_query_outcomes"] = []
        return rows

    def _rows(self) -> list[QueryOutcome]:
        rows: list[QueryOutcome] = self.__dict__.setdefault("_query_outcomes", [])
        return rows

    def _source_label(self) -> str:
        return str(getattr(self, "source_name", type(self).__name__))


def unbuilt_source_rows(
    requested: list[str], sources: list[Any], *, stage: str
) -> list[QueryOutcome]:
    """A row for each requested database with no working source, so its absence is on record."""
    built = {getattr(s, "source_name", None) for s in sources}
    return [
        QueryOutcome(
            stage=stage,
            source=db,
            outcome=SearchOutcome.UNSUPPORTED,
            detail="no search source available for this database",
        )
        for db in dict.fromkeys(requested)
        if db not in built
    ]


def record_stage(
    kb: Any,
    stage: str,
    aggregator: Any | None = None,
    *,
    requested: list[str] | None = None,
    sources: list[Any] | None = None,
    n_candidates_added: int = 0,
    screened: list[Any] | None = None,
    n_extractions_added: int = 0,
    usage: dict[str, int] | None = None,
    seconds: float | None = None,
) -> None:
    """Put one stage's source answers and what it added on the knowledge base."""
    if aggregator is not None:
        kb.search_outcomes.extend(aggregator.outcomes)
    if requested is not None:
        kb.search_outcomes.extend(unbuilt_source_rows(requested, sources or [], stage=stage))
    usage = usage or {}
    kb.stage_yields.append(
        StageYield(
            stage=stage,
            n_raw=aggregator.n_raw if aggregator is not None else None,
            n_after_year_filter=(
                aggregator.n_after_year_filter if aggregator is not None else None
            ),
            n_candidates_added=n_candidates_added,
            n_screened_added=len(screened or []),
            n_extractions_added=n_extractions_added,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            seconds=round(seconds, 3) if seconds is not None else None,
            paper_ids=[sp.paper.id for sp in screened or []],
        )
    )
