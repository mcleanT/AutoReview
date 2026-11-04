"""An HTTP 200 whose body holds no result list is a failed search unless it states zero."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import httpx
import pytest

from autoreview.search.crossref import CrossRefSearch
from autoreview.search.europe_pmc import EuropePMCSearch
from autoreview.search.outcomes import PARTIAL_DETAIL_PREFIX, SearchOutcome, body_failure
from autoreview.search.pubmed import PubMedSearch
from autoreview.search.semantic_scholar import SemanticScholarSearch

_REAL_CLIENT = httpx.AsyncClient


@pytest.fixture
def answer(monkeypatch):
    """Serve the given JSON bodies in order; the last one repeats."""

    def install(*bodies: Any) -> None:
        queue = list(bodies)

        def handler(request: httpx.Request) -> httpx.Response:
            body = queue.pop(0) if len(queue) > 1 else queue[0]
            return httpx.Response(200, json=body, request=request)

        class Client(_REAL_CLIENT):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs["transport"] = httpx.MockTransport(handler)
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", Client)

    return install


_S2_PAPER = {"paperId": "a", "title": "A paper", "authors": []}
_EPMC_PAPER = {"id": "1", "pmid": "1", "title": "A paper"}
_NOT_ANSWERS = [
    pytest.param(SemanticScholarSearch, {"data": None, "total": 120}, id="s2-null-total"),
    pytest.param(SemanticScholarSearch, {"message": "Internal"}, id="s2-error-body"),
    pytest.param(SemanticScholarSearch, {"data": [], "total": 120}, id="s2-empty-total"),
    pytest.param(SemanticScholarSearch, {"data": "oops"}, id="s2-not-a-list"),
    pytest.param(EuropePMCSearch, {"hitCount": 50, "resultList": None}, id="epmc-null-total"),
    pytest.param(EuropePMCSearch, {"errCode": 500, "errMsg": "backend"}, id="epmc-error"),
    pytest.param(
        EuropePMCSearch, {"hitCount": 50, "resultList": {"result": []}}, id="epmc-empty-total"
    ),
    pytest.param(CrossRefSearch, {"status": "ok"}, id="crossref-no-items"),
    pytest.param(
        CrossRefSearch, {"message": {"total-results": 99, "items": None}}, id="crossref-null"
    ),
    pytest.param(
        CrossRefSearch, {"status": "failed", "message": [{"type": "x"}]}, id="crossref-failed"
    ),
    pytest.param(CrossRefSearch, ["not", "an", "object"], id="crossref-array"),
]


@pytest.mark.parametrize(("source_class", "body"), _NOT_ANSWERS)
async def test_a_body_with_no_answer_is_failed(answer, source_class, body) -> None:
    answer(body)
    source = source_class()
    assert await source.search(["q"], 10) == []
    [row] = source.drain_outcomes()
    assert row.outcome == SearchOutcome.FAILED
    assert row.hits is None
    assert row.detail


_STATED_ZERO = [
    pytest.param(SemanticScholarSearch, {"total": 0}, id="s2-total-zero"),
    pytest.param(SemanticScholarSearch, {"data": None, "total": 0}, id="s2-null-zero"),
    pytest.param(SemanticScholarSearch, {"data": [], "total": 0}, id="s2-empty-zero"),
    pytest.param(SemanticScholarSearch, {"data": []}, id="s2-empty-list"),
    pytest.param(EuropePMCSearch, {"hitCount": 0, "resultList": None}, id="epmc-null-zero"),
    pytest.param(EuropePMCSearch, {"hitCount": 0, "resultList": {"result": []}}, id="epmc-zero"),
    pytest.param(CrossRefSearch, {"message": {"total-results": 0, "items": []}}, id="cr-zero"),
    pytest.param(CrossRefSearch, {"message": {"total-results": 0}}, id="cr-zero-no-items"),
    pytest.param(CrossRefSearch, {"message": {"items": []}}, id="cr-empty-list"),
]


@pytest.mark.parametrize(("source_class", "body"), _STATED_ZERO)
async def test_a_body_stating_zero_stays_empty(answer, source_class, body) -> None:
    answer(body)
    source = source_class()
    assert await source.search(["q"], 10) == []
    [row] = source.drain_outcomes()
    assert row.outcome == SearchOutcome.EMPTY
    assert row.hits == 0


async def test_all_duplicates_of_an_earlier_query_is_an_answer_not_a_failure(answer) -> None:
    answer({"data": [_S2_PAPER], "total": 1})
    source = SemanticScholarSearch()
    assert len(await source.search(["q1", "q2"], 40)) == 1
    first, second = source.drain_outcomes()
    assert first.outcome == SearchOutcome.HITS
    assert second.outcome == SearchOutcome.EMPTY
    assert second.total == 1


async def test_s2_bad_second_page_keeps_the_papers_and_says_partial(answer) -> None:
    answer({"data": [_S2_PAPER], "total": 300}, {"data": None, "total": 300})
    source = SemanticScholarSearch()
    assert len(await source.search(["q"], 40)) == 1
    [row] = source.drain_outcomes()
    assert row.outcome == SearchOutcome.HITS
    assert row.detail.startswith(PARTIAL_DETAIL_PREFIX)


async def test_epmc_bad_second_page_keeps_the_papers_and_says_partial(answer) -> None:
    answer(
        {"hitCount": 300, "nextCursorMark": "n", "resultList": {"result": [_EPMC_PAPER]}},
        {"errCode": 500},
    )
    source = EuropePMCSearch()
    assert len(await source.search(["q"], 40)) == 1
    [row] = source.drain_outcomes()
    assert row.outcome == SearchOutcome.HITS
    assert row.detail.startswith(PARTIAL_DETAIL_PREFIX)


async def test_epmc_running_out_on_a_later_page_is_not_a_failure(answer) -> None:
    answer(
        {"hitCount": 2, "nextCursorMark": "n", "resultList": {"result": [_EPMC_PAPER]}},
        {"hitCount": 2, "nextCursorMark": "m", "resultList": {"result": []}},
    )
    source = EuropePMCSearch()
    assert len(await source.search(["q"], 40)) == 1
    [row] = source.drain_outcomes()
    assert row.outcome == SearchOutcome.HITS
    assert row.detail is None


@pytest.mark.parametrize(
    ("body", "outcome"),
    [
        ({"Count": "50", "IdList": []}, SearchOutcome.FAILED),
        ({"Count": "50"}, SearchOutcome.FAILED),
        ({"ERROR": "backend"}, SearchOutcome.FAILED),
        ({"Count": "0", "IdList": []}, SearchOutcome.EMPTY),
    ],
)
async def test_pubmed_esearch_applies_the_same_rule(body, outcome) -> None:
    source = PubMedSearch(email="t@example.org")
    with (
        patch("Bio.Entrez.esearch"),
        patch("Bio.Entrez.read", return_value=body),
        patch("autoreview.search.pubmed._RETRY_BACKOFF", [0, 0, 0, 0, 0]),
    ):
        assert await source.search(["q"], 10) == []
    [row] = source.drain_outcomes()
    assert row.outcome == outcome


@pytest.mark.parametrize(
    ("rows", "total", "first_page", "failed"),
    [
        (None, 120, True, True),
        (None, None, True, True),
        (None, 0, True, False),
        ("oops", None, True, True),
        ([], 120, True, True),
        ([], 120, False, False),
        ([], None, True, False),
        ([{}], 120, True, False),
    ],
)
def test_body_failure_rule(rows, total, first_page, failed) -> None:
    assert bool(body_failure(rows, total, first_page=first_page)) is failed
