"""Search nodes record what each source answered and what each stage added."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from autoreview.analysis.comprehensiveness import ComprehensiveCheckResult
from autoreview.config import load_config
from autoreview.llm.provider import LLMStructuredResponse
from autoreview.models.knowledge_base import KnowledgeBase
from autoreview.models.paper import CandidatePaper
from autoreview.pipeline.nodes import PipelineNodes
from autoreview.pipeline.remediation import RemediationDispatcher
from autoreview.search.outcomes import RecordsOutcomes, SearchOutcome


def _paper(title: str, doi: str | None = None) -> CandidatePaper:
    return CandidatePaper(title=title, authors=[], year=2020, doi=doi, source_database="pubmed")


class _Source(RecordsOutcomes):
    def __init__(self, name, papers=None, fail=False):
        self.source_name = name
        self.papers, self.fail = papers or [], fail

    async def search(self, queries, max_results=100):
        for q in queries:
            if self.fail:
                self.record_failure(q, "HTTP 503")
            else:
                self.record_answer(q, len(self.papers))
        return [] if self.fail else self.papers


class _QueryLLM:
    def __init__(self):
        self.prompts = []

    async def generate_structured(self, prompt, response_model, **kw):
        self.prompts.append(prompt)
        if response_model.__name__ == "QueryExpansionResult":
            parsed = response_model(
                pubmed_queries=[
                    '(IPF) AND ("2015"[Date - Publication] : "2025"[Date - Publication])'
                ],
                semantic_scholar_queries=["s"],
                openalex_queries=["general"],
                scope_document="scope",
            )
        else:
            raise AssertionError(response_model.__name__)
        return LLMStructuredResponse(parsed=parsed, input_tokens=1, output_tokens=1)


def _config():
    return load_config(domain="biomedical").model_copy(deep=True)


async def test_query_expansion_with_no_range_writes_no_date_and_fills_every_source():
    config = _config()
    config.search.date_range = ""
    llm = _QueryLLM()
    kb = KnowledgeBase(topic="t", domain="biomedical")
    checker = MagicMock()
    checker.return_value.check = AsyncMock(
        return_value=ComprehensiveCheckResult(check_name="q", status="passed")
    )
    with patch("autoreview.pipeline.nodes.QueryCoverageChecker", checker):
        await PipelineNodes(llm, config).query_expansion(kb)
    assert "2015" not in llm.prompts[0] and "Do not restrict" in llm.prompts[0]
    assert kb.search_queries["pubmed"] == ["(IPF)"]
    assert kb.search_queries["crossref"] == ["general"]
    assert kb.search_queries["europe_pmc"] == ["TITLE_ABS:(general)"]


async def test_search_node_records_failure_and_yield():
    config = _config()
    config.search.date_range = ""
    kb = KnowledgeBase(
        topic="t",
        domain="biomedical",
        search_queries={"pubmed": ["q"], "openalex": ["q"], "crossref": ["q"]},
    )
    sources = [
        _Source("pubmed", [_paper("A", "10.1/a")]),
        _Source("openalex", fail=True),
        _Source("crossref"),
    ]
    with patch("autoreview.pipeline.search_factory.build_search_sources", return_value=sources):
        await PipelineNodes(MagicMock(), config).search(kb)
    by_source = {r.source: r for r in kb.search_outcomes}
    assert by_source["pubmed"].outcome == SearchOutcome.HITS
    assert by_source["openalex"].outcome == SearchOutcome.FAILED
    assert by_source["openalex"].hits is None
    assert by_source["crossref"].outcome == SearchOutcome.EMPTY
    # Asked of the config but no source built for them: on record, not silent.
    assert by_source["semantic_scholar"].outcome == SearchOutcome.UNSUPPORTED
    assert kb.stage_yields[0].stage == "search"
    assert kb.stage_yields[0].n_candidates_added == 1


async def test_gap_retry_does_not_rescreen_what_the_corpus_holds():
    config = _config()
    held = _paper("Already held no doi")
    kb = KnowledgeBase(topic="t", domain="biomedical", candidate_papers=[held])
    new = _paper("Brand new", "10.1/new")
    llm = MagicMock()
    llm.generate_structured = AsyncMock(
        return_value=MagicMock(parsed=MagicMock(queries=["q"]), input_tokens=1, output_tokens=1)
    )
    sources = [_Source("pubmed", [_paper("already HELD, no doi"), new])]
    screener = MagicMock()
    screener.return_value.screen = AsyncMock(return_value=[])
    extractor = MagicMock()
    extractor.return_value.extract_batch = AsyncMock(return_value={})
    with (
        patch("autoreview.pipeline.search_factory.build_search_sources", return_value=sources),
        patch("autoreview.extraction.extractor.PaperScreener", screener),
        patch("autoreview.extraction.extractor.PaperExtractor", extractor),
    ):
        await RemediationDispatcher(llm, config)._retry_gap_search(
            kb,
            {
                "remaining_gaps": [{"expected_topic": "x", "description": "d"}],
                "previous_queries": [],
            },
        )
    screened_input = screener.return_value.screen.await_args.args[0]
    assert [p.title for p in screened_input] == ["Brand new"]
    assert [p.title for p in kb.candidate_papers] == ["Already held no doi", "Brand new"]
    assert any(y.stage == "gap_search_retry" for y in kb.stage_yields)
