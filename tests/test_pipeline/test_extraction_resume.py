"""A run resumed at the extraction node extracts only the papers it does not yet have."""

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

    nodes = PipelineNodes(object(), load_config(domain="biomedical"))
    with patch(
        "autoreview.extraction.extractor.PaperExtractor.extract_batch_safe", extract_batch_safe
    ):
        await nodes.extraction(kb)

    assert sent == [["failed", "new"]]
    assert set(kb.extractions) == {sp.paper.id for sp in kb.screened_papers}
    assert kb.extractions[done].key_findings[0].claim == "c"
