"""A failed search is its own outcome; it never reads as a search that found nothing."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from pydantic import ValidationError

from autoreview.analysis.comprehensiveness import (
    BenchmarkLookupError,
    BenchmarkValidator,
    SemanticScholarBenchmarkClient,
)
from autoreview.config.models import SearchConfig
from autoreview.llm.prompts.query_expansion import (
    build_query_expansion_prompt,
    build_targeted_query_expansion_prompt,
    complete_search_queries,
    europe_pmc_title_abstract,
    strip_date_limits,
)
from autoreview.models.knowledge_base import KnowledgeBase
from autoreview.models.paper import CandidatePaper
from autoreview.search.aggregator import SearchAggregator, drop_known_papers
from autoreview.search.crossref import CrossRefSearch
from autoreview.search.europe_pmc import EuropePMCSearch
from autoreview.search.openalex import OpenAlexSearch
from autoreview.search.outcomes import QueryOutcome, SearchOutcome, unbuilt_source_rows
from autoreview.search.pubmed import PubMedSearch
from autoreview.search.semantic_scholar import SemanticScholarSearch
from autoreview.search.snowballing import SnowballConfig, _fetch_related, snowball_papers


def paper(
    title: str = "T", doi: str | None = None, year: int | None = 2020, **kw
) -> CandidatePaper:
    return CandidatePaper(
        title=title, authors=[], year=year, doi=doi, source_database="pubmed", **kw
    )


STORED = (
    '("Idiopathic Pulmonary Fibrosis"[Mesh] AND senescence) AND '
    '("2015"[Date - Publication] : "2025"[Date - Publication])'
)


class TestNoDateWhenNoneIsSet:
    def test_prompt_has_no_years_when_empty(self):
        for prompt in (
            build_query_expansion_prompt("t", "biomedical", ""),
            build_query_expansion_prompt("t", "biomedical"),
            build_targeted_query_expansion_prompt(["x"], "biomedical", ""),
        ):
            assert "2015" not in prompt and "2025" not in prompt
            assert "Do not restrict any query by date" in prompt

    def test_prompt_keeps_a_range_that_was_set(self):
        assert "2015-2025" in build_query_expansion_prompt("t", "biomedical", "2015-2025")

    def test_stored_query_form_is_stripped(self):
        assert strip_date_limits(STORED) == '("Idiopathic Pulmonary Fibrosis"[Mesh] AND senescence)'

    @pytest.mark.parametrize(
        "query,expected",
        [
            ("A AND 2015:2025[dp]", "A"),
            ("(2015:2025[dp]) AND B", "B"),
            ('"2015/01/01"[pdat] : "2025/12/31"[pdat] AND C', "C"),
            ("telomere 2020 cohort", "telomere 2020 cohort"),
        ],
    )
    def test_other_forms(self, query, expected):
        assert strip_date_limits(query) == expected

    def test_complete_queries_strip_only_without_a_range(self):
        queries = {"pubmed": [STORED], "openalex": ["q"]}
        assert "2015" not in complete_search_queries(queries, date_range="")["pubmed"][0]
        assert "2015" in complete_search_queries(queries, date_range="2015-2025")["pubmed"][0]

    @pytest.mark.parametrize("value", ["", None, "  "])
    def test_empty_range_parses_as_no_limit(self, value):
        config = SearchConfig(date_range=value)
        assert config.date_range == ""
        old = paper("old", year=1990)
        unknown = paper("unknown", year=None)
        agg = SearchAggregator(date_range=config.date_range)
        assert agg._year_from is None and agg._year_to is None
        assert old.year == 1990 and unknown.year is None


class TestFirstPassQueries:
    def test_europe_pmc_and_crossref_get_queries_when_model_wrote_none(self):
        out = complete_search_queries(
            {"pubmed": ["p"], "openalex": ["general term"], "europe_pmc": [], "crossref": []},
            date_range="",
        )
        assert out["crossref"] == ["general term"]
        assert out["europe_pmc"] == ["TITLE_ABS:(general term)"]

    def test_model_queries_are_kept_and_restricted_to_title_and_abstract(self):
        out = complete_search_queries(
            {"openalex": ["g"], "europe_pmc": ["own"], "crossref": ["cr"]}, date_range=""
        )
        assert out["europe_pmc"] == ["TITLE_ABS:(own)"] and out["crossref"] == ["cr"]

    def test_query_naming_its_own_fields_is_left_alone(self):
        assert europe_pmc_title_abstract('TITLE:"x"') == 'TITLE:"x"'

    def test_no_general_queries_leaves_nothing_invented(self):
        out = complete_search_queries({"pubmed": ["p"]}, date_range="")
        assert out["crossref"] == [] and out["europe_pmc"] == []


class _Source:
    source_name = "fake"

    def __init__(self, result=None, exc=None):
        self.result, self.exc = result or [], exc

    async def search(self, queries, max_results=100):
        if self.exc:
            raise self.exc
        return self.result


class TestAggregatorOutcomes:
    async def test_source_that_raises_is_failed_not_empty(self):
        agg = SearchAggregator(sources=[_Source(exc=RuntimeError("boom"))], stage="gap_search")
        assert await agg.search({"fake": ["q"]}) == []
        row = agg.outcomes[0]
        assert row.outcome == SearchOutcome.FAILED and row.hits is None
        assert row.stage == "gap_search"

    async def test_timeout_is_its_own_outcome(self):
        agg = SearchAggregator(sources=[_Source(exc=httpx.ReadTimeout("slow"))])
        await agg.search({"fake": ["q"]})
        assert agg.outcomes[0].outcome == SearchOutcome.TIMEOUT

    async def test_source_with_no_queries_is_recorded(self):
        agg = SearchAggregator(sources=[_Source()])
        await agg.search({"other": ["q"]})
        assert agg.outcomes[0].outcome == SearchOutcome.UNSUPPORTED

    async def test_silent_source_returning_nothing_is_not_called_empty(self):
        agg = SearchAggregator(sources=[_Source()])
        await agg.search({"fake": ["q"]})
        assert agg.outcomes[0].outcome == SearchOutcome.UNSUPPORTED
        assert agg.outcomes[0].hits is None

    async def test_year_filter_counts_are_kept(self):
        agg = SearchAggregator(
            sources=[_Source([paper("a", year=2020), paper("b", year=1990)])],
            date_range="2015-2025",
        )
        await agg.search({"fake": ["q"]})
        assert (agg.n_raw, agg.n_after_year_filter) == (2, 1)

    def test_unbuilt_database_is_on_record(self):
        rows = unbuilt_source_rows(["core", "fake"], [_Source()], stage="search")
        assert [r.source for r in rows] == ["core"]
        assert rows[0].outcome == SearchOutcome.UNSUPPORTED


class TestOutcomeRow:
    @pytest.mark.parametrize("outcome", ["FAILED", "TIMEOUT", "UNSUPPORTED"])
    def test_failure_cannot_carry_a_zero(self, outcome):
        with pytest.raises(ValidationError):
            QueryOutcome(source="s", outcome=outcome, hits=0)

    def test_empty_needs_a_real_zero(self):
        with pytest.raises(ValidationError):
            QueryOutcome(source="s", outcome="EMPTY")

    def test_old_snapshot_without_rows_loads_empty(self):
        kb = KnowledgeBase.model_validate({"topic": "t"})
        assert kb.search_outcomes == [] and kb.stage_yields == []


def _response(status=200, body=None, text=None):
    request = httpx.Request("GET", "https://example.org")
    if text is not None:
        return httpx.Response(status, text=text, request=request)
    return httpx.Response(status, json=body, request=request)


def _client(*responses):
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.get = AsyncMock(side_effect=list(responses))
    return client


class TestSourcesReportFailure:
    async def test_pubmed_exhausted_retries_read_failed(self):
        source = PubMedSearch()
        with patch.object(source, "_sync_search_with_retry", side_effect=OSError("down")):
            assert await source.search(["q"]) == []
        assert source.drain_outcomes()[0].outcome == SearchOutcome.FAILED

    async def test_pubmed_zero_hits_reads_empty(self):
        source = PubMedSearch()
        with patch.object(source, "_sync_search_with_retry", return_value=[]):
            await source.search(["q"])
        row = source.drain_outcomes()[0]
        assert row.outcome == SearchOutcome.EMPTY and row.hits == 0

    def test_pubmed_retry_raises_when_exhausted(self):
        source = PubMedSearch()
        entrez = MagicMock()
        entrez.esearch.side_effect = OSError("down")
        with (
            patch.object(source, "_setup_entrez", return_value=entrez),
            patch("autoreview.search.pubmed.time.sleep"),
            pytest.raises(OSError),
        ):
            source._sync_search_with_retry("q", 5)

    async def test_openalex_failure_reads_failed(self):
        source = OpenAlexSearch()
        with patch.object(source, "_sync_search_with_retry", side_effect=OSError("down")):
            assert await source.search(["q"]) == []
        assert source.drain_outcomes()[0].outcome == SearchOutcome.FAILED

    @pytest.mark.parametrize(
        "cls,module",
        [
            (SemanticScholarSearch, "semantic_scholar"),
            (EuropePMCSearch, "europe_pmc"),
            (CrossRefSearch, "crossref"),
        ],
    )
    async def test_http_500_and_bad_body_read_failed(self, cls, module):
        for response in (_response(500, {}), _response(200, text="<html>not json</html>")):
            source = cls()
            with patch(
                f"autoreview.search.{module}.httpx.AsyncClient", return_value=_client(response)
            ):
                assert await source.search(["q"]) == []
            row = source.drain_outcomes()[0]
            assert row.outcome == SearchOutcome.FAILED and row.hits is None

    @pytest.mark.parametrize(
        "cls,module", [(SemanticScholarSearch, "semantic_scholar"), (EuropePMCSearch, "europe_pmc")]
    )
    async def test_endless_429_ends_failed(self, cls, module):
        source = cls()
        client = _client(*[_response(429, {}) for _ in range(20)])
        with (
            patch(f"autoreview.search.{module}.httpx.AsyncClient", return_value=client),
            patch(f"autoreview.search.{module}.asyncio.sleep", new=AsyncMock()),
        ):
            assert await source.search(["q"]) == []
        assert source.drain_outcomes()[0].outcome == SearchOutcome.FAILED
        assert client.get.await_count == 5

    async def test_null_data_with_zero_results_reads_empty_not_crash(self):
        source = SemanticScholarSearch()
        with patch(
            "autoreview.search.semantic_scholar.httpx.AsyncClient",
            return_value=_client(_response(200, {"total": 0, "data": None})),
        ):
            assert await source.search(["q"]) == []
        row = source.drain_outcomes()[0]
        assert row.outcome == SearchOutcome.EMPTY and row.total == 0


class TestSnowballSeedGuard:
    async def test_data_null_marks_that_seed_and_the_others_continue(self):
        rows: list[QueryOutcome] = []
        good = {
            "data": [
                {"citedPaper": {"paperId": "x", "title": "Found", "authors": [], "year": 2020}}
            ]
        }
        client = _client(_response(200, {"data": None}), _response(200, good))
        limiter = MagicMock(acquire=AsyncMock())
        with (
            patch("autoreview.search.snowballing.httpx.AsyncClient", return_value=client),
            patch("autoreview.search.snowballing.RateLimiter", return_value=limiter),
        ):
            found = await snowball_papers(
                [paper("A", doi="10.1/a"), paper("B", doi="10.1/b")],
                SnowballConfig(enable_forward=False),
                outcomes=rows,
            )
        assert [p.title for p in found] == ["Found"]
        assert [r.outcome for r in rows] == [SearchOutcome.FAILED, SearchOutcome.HITS]
        assert rows[0].hits is None and "10.1/a" in rows[0].query

    async def test_a_raising_seed_costs_only_that_seed(self):
        rows: list[QueryOutcome] = []
        calls = {"n": 0}

        async def fake(paper_id, endpoint, limit, client, limiter, outcomes=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise TypeError("'NoneType' object is not iterable")
            return [{"paperId": "x", "title": "Kept", "authors": [], "year": 2020}]

        with patch("autoreview.search.snowballing._fetch_related", side_effect=fake):
            found = await snowball_papers(
                [paper("A", doi="10.1/a"), paper("B", doi="10.1/b")],
                SnowballConfig(enable_forward=False),
                outcomes=rows,
            )
        assert [p.title for p in found] == ["Kept"]
        assert rows[0].outcome == SearchOutcome.FAILED

    async def test_empty_list_is_a_real_empty(self):
        rows: list[QueryOutcome] = []
        await _fetch_related(
            "p",
            "references",
            5,
            _client(_response(200, {"data": []})),
            MagicMock(acquire=AsyncMock()),
            rows,
        )
        assert rows[0].outcome == SearchOutcome.EMPTY and rows[0].hits == 0


class TestBenchmark:
    async def test_failed_lookup_is_not_a_pass(self):
        class Client:
            async def find_review(self, topic):
                raise BenchmarkLookupError("429")

        result = await BenchmarkValidator(s2_client=Client()).check("t", set())
        assert result.status == "cannot_evaluate" and result.score is None
        assert result.metrics["benchmark_found"] is None

    async def test_failed_references_are_not_a_pass(self):
        class Client:
            async def find_review(self, topic):
                return {"paperId": "p", "title": "R", "citationCount": 100}

            async def get_references(self, paper_id):
                raise BenchmarkLookupError("503")

        result = await BenchmarkValidator(s2_client=Client()).check("t", set())
        assert result.status == "cannot_evaluate" and result.score is None

    async def test_http_429_raises_from_real_client(self):
        with (
            patch(
                "autoreview.analysis.comprehensiveness.httpx.AsyncClient",
                return_value=_client(_response(429, {})),
            ),
            pytest.raises(BenchmarkLookupError),
        ):
            await SemanticScholarBenchmarkClient().find_review("t")


class TestRetriesDedupeAgainstCorpus:
    def test_matches_on_doi_pmid_and_title(self):
        corpus = [
            paper("Held by DOI", doi="10.1/A"),
            paper("Held by pmid", external_ids={"pmid": "77"}),
            paper("Held: by title!"),
        ]
        new = [
            paper("Different title", doi="10.1/a"),
            paper("Other title", external_ids={"pmid": "77"}),
            paper("held by TITLE"),
            paper("Genuinely new", doi="10.1/new"),
            paper("New without DOI"),
        ]
        kept = drop_known_papers(new, corpus)
        assert [p.title for p in kept] == ["Genuinely new", "New without DOI"]


@pytest.mark.parametrize(
    "query",
    [
        "IPF AND 2015[dp]",
        "IPF AND (2015:2025[Publication Date])",
        'IPF AND "last 5 years"[dp]',
        "IPF AND y_5[Filter]",
        "IPF AND (2015[dp] OR 2016[dp])",
        "IPF AND 2015:2025[Date - Entry]",
        "IPF AND 2015/01/01:2025/12/31[EDAT]",
        "IPF since 2015",
        "IPF 2015-2025",
        "(2015:2025[dp]) AND IPF",
    ],
)
def test_every_date_limit_a_model_writes_is_removed_when_no_range_is_set(query):
    assert strip_date_limits(query) == "IPF"


@pytest.mark.parametrize(
    "query",
    [
        '"pulmonary fibrosis"[MeSH] AND AT2[Title/Abstract]',
        "COVID-19 lung AND fibrosis",
        "2019 novel coronavirus",
    ],
)
def test_a_query_with_no_date_limit_is_left_alone(query):
    assert strip_date_limits(query) == query
