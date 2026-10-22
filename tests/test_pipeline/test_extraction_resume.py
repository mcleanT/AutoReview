"""A resume that asks to keep extractions extracts only the papers it does not yet have.

Opt-in (review 2026-10-22): a snapshot's extractions may predate the full texts that a
resume from full_text_retrieval adds, so keeping them by default would freeze
abstract-only extractions into the review.
"""

from __future__ import annotations

from unittest.mock import patch

from autoreview.config import load_config
from autoreview.extraction.models import EvidenceStrength, Finding, PaperExtraction
from autoreview.models.knowledge_base import KnowledgeBase
from autoreview.models.paper import CandidatePaper, ScreenedPaper
from autoreview.pipeline.nodes import PipelineNodes


def _screened(title: str) -> ScreenedPaper:
    paper = CandidatePaper(
        title=title, authors=["A"], year=2020, doi=f"10.1/{title}", source_database="pubmed"
    )
    return ScreenedPaper(paper=paper, relevance_score=4, rationale="r", include=True)


def _extraction(pid: str) -> PaperExtraction:
    return PaperExtraction(
        paper_id=pid,
        key_findings=[Finding(claim="c", evidence_strength=EvidenceStrength.WEAK, paper_id=pid)],
        methods_summary="m",
        limitations="l",
    )


async def test_resumed_extraction_keeps_finished_papers_and_extracts_the_rest() -> None:
    kb = KnowledgeBase(topic="t", domain="biomedical", output_dir="/tmp/autoreview_test")
    kb.screened_papers = [_screened(t) for t in ("done", "failed", "new")]
    done = kb.screened_papers[0].paper.id
    kb.extractions = {done: _extraction(done)}
    sent: list[list[str]] = []

    async def extract_batch_safe(self, papers):
        sent.append([sp.paper.title for sp in papers])
        return [_extraction(sp.paper.id) for sp in papers], []

    nodes = PipelineNodes(object(), load_config(domain="biomedical"), keep_extractions=True)
    with patch(
        "autoreview.extraction.extractor.PaperExtractor.extract_batch_safe", extract_batch_safe
    ):
        await nodes.extraction(kb)

    assert sent == [["failed", "new"]]
    assert set(kb.extractions) == {sp.paper.id for sp in kb.screened_papers}
    assert kb.extractions[done].key_findings[0].claim == "c"


async def test_without_asking_every_paper_is_extracted_again() -> None:
    """A paper whose new extraction fails has none, not the snapshot's possibly stale one."""
    kb = KnowledgeBase(topic="t", domain="biomedical", output_dir="/tmp/autoreview_test")
    kb.screened_papers = [_screened(t) for t in ("done", "new")]
    done, new = (sp.paper.id for sp in kb.screened_papers)
    kb.extractions = {done: _extraction(done)}
    sent: list[list[str]] = []

    async def extract_batch_safe(self, papers):
        sent.append([sp.paper.title for sp in papers])
        return [_extraction(sp.paper.id) for sp in papers if sp.paper.title == "new"], []

    with patch(
        "autoreview.extraction.extractor.PaperExtractor.extract_batch_safe", extract_batch_safe
    ):
        await PipelineNodes(object(), load_config(domain="biomedical")).extraction(kb)

    assert sent == [["done", "new"]]
    assert set(kb.extractions) == {new}
