"""Evidence chains run in their own node after gap_search, side by side per theme.

Live 2026-10-22 (Autonomous Science rehearsal attempt 6): once contradiction detection
started finding papers, the clustering node's sequential per-theme calls outran its
1200 s limit. Chains and enrichment feed only the writing nodes, so a run stopped
after gap_search should not pay for them at all.
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

from autoreview.analysis.evidence_chains import EvidenceChainBuilder
from autoreview.analysis.evidence_map import Contradiction, EvidenceMap, Theme
from autoreview.config import load_config
from autoreview.extraction.models import EvidenceStrength, Finding, PaperExtraction
from autoreview.llm.provider import LLMStructuredResponse
from autoreview.models.knowledge_base import KnowledgeBase
from autoreview.pipeline.nodes import PipelineNodes


def _extraction(pid: str) -> PaperExtraction:
    return PaperExtraction(
        paper_id=pid,
        key_findings=[
            Finding(claim=f"{pid} a", evidence_strength=EvidenceStrength.WEAK, paper_id=pid),
            Finding(claim=f"{pid} b", evidence_strength=EvidenceStrength.WEAK, paper_id=pid),
        ],
        methods_summary=f"{pid} methods",
        limitations="l",
    )


_EXTRACTIONS = {pid: _extraction(pid) for pid in ("p1", "p2", "p3")}


class _Slow:
    """Answers later themes first and records how many calls are in flight."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.in_flight = 0
        self.peak = 0
        self.fail_on = fail_on

    async def generate_structured(self, prompt, response_model, **kwargs):
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        tag = next(t for t in ("T0", "T1", "T2", "T3", "T4", "T5") if t in prompt)
        await asyncio.sleep(0.01 * (6 - int(tag[1])))
        self.in_flight -= 1
        if tag == self.fail_on:
            raise RuntimeError("provider failed")
        fields = response_model.model_fields
        if "chains" in fields:
            parsed = response_model(
                chains=[{"description": f"{tag} chain", "paper_ids": ["p1", "p2"]}]
            )
        else:
            parsed = response_model(
                methodological_differences=f"{tag} differs", framing_strategy="f"
            )
        return LLMStructuredResponse(parsed=parsed, input_tokens=1, output_tokens=1)


async def test_chains_are_built_side_by_side_and_numbered_in_theme_order() -> None:
    llm = _Slow(fail_on="T2")
    themes = [Theme(name=f"T{i}", description="d", paper_ids=["p1", "p2"]) for i in range(5)]
    chains = await EvidenceChainBuilder(llm, max_concurrent=2).build_chains(
        _EXTRACTIONS, themes, {}
    )
    assert llm.peak == 2
    assert [(c.chain_id, c.theme) for c in chains] == [
        ("chain_1", "T0"),
        ("chain_2", "T1"),
        ("chain_3", "T3"),
        ("chain_4", "T4"),
    ]


async def test_contradictions_are_enriched_side_by_side_in_order_and_a_failure_keeps_the_claim():
    llm = _Slow(fail_on="T1")
    contradictions = [
        Contradiction(
            claim_a=f"T{i} up", claim_b="down", paper_ids_a=["p1"], paper_ids_b=["p2"], theme="x"
        )
        for i in range(4)
    ]
    enriched = await EvidenceChainBuilder(llm, max_concurrent=3).enrich_contradictions(
        contradictions, _EXTRACTIONS
    )
    assert llm.peak == 3
    assert [e.claim_a for e in enriched] == ["T0 up", "T1 up", "T2 up", "T3 up"]
    assert [e.methodological_differences for e in enriched] == [
        "T0 differs",
        "",
        "T2 differs",
        "T3 differs",
    ]


def _kb(tmp_path) -> KnowledgeBase:
    kb = KnowledgeBase(topic="t", domain="biomedical", output_dir=str(tmp_path))
    kb.extractions = dict(_EXTRACTIONS)
    return kb


async def test_the_clustering_node_builds_no_chains(tmp_path) -> None:
    kb = _kb(tmp_path)
    themes = [Theme(name="T0", description="d", paper_ids=["p1", "p2"])]

    async def build_evidence_map(self, extractions, scope):
        return EvidenceMap(themes=themes)

    async def detect_gaps(self, themes, scope):
        return [], 0.5

    async def must_not_run(*args, **kwargs):
        raise AssertionError("clustering must not build evidence chains")

    with (
        patch(
            "autoreview.analysis.clustering.ThematicClusterer.build_evidence_map",
            build_evidence_map,
        ),
        patch("autoreview.analysis.gap_detector.GapDetector.detect_gaps", detect_gaps),
        patch("autoreview.figures.generators.generate_all_figures", return_value=[]),
        patch.object(EvidenceChainBuilder, "build_chains", must_not_run),
        patch.object(EvidenceChainBuilder, "enrich_contradictions", must_not_run),
    ):
        await PipelineNodes(object(), load_config(domain="biomedical")).clustering(kb)

    assert kb.evidence_map.themes == themes
    assert kb.evidence_map.evidence_chains == []


async def test_the_evidence_chains_node_fills_the_writing_inputs(tmp_path) -> None:
    kb = _kb(tmp_path)
    kb.evidence_map = EvidenceMap(
        themes=[Theme(name="T0", description="d", paper_ids=["p1", "p2"])],
        contradictions=[
            Contradiction(
                claim_a="T0 up", claim_b="down", paper_ids_a=["p1"], paper_ids_b=["p2"], theme="T0"
            )
        ],
    )
    await PipelineNodes(_Slow(), load_config(domain="biomedical")).evidence_chains(kb)
    assert [c["theme"] for c in kb.evidence_map.evidence_chains] == ["T0"]
    assert kb.evidence_map.enriched_contradictions[0]["methodological_differences"] == (
        "T0 differs"
    )
    assert kb.audit_log[-1].node_name == "evidence_chains"
    assert kb.audit_log[-1].action == "complete"


async def test_the_evidence_chains_node_is_skipped_when_chains_are_off(tmp_path) -> None:
    kb = _kb(tmp_path)
    kb.evidence_map = EvidenceMap(themes=[Theme(name="T0", description="d", paper_ids=["p1"])])
    config = load_config(domain="biomedical")
    config.writing.evidence_chains = False

    class _NoCalls:
        async def generate_structured(self, *args, **kwargs):
            raise AssertionError("no model call expected")

    await PipelineNodes(_NoCalls(), config).evidence_chains(kb)
    assert kb.evidence_map.evidence_chains == []
    assert kb.audit_log[-1].action == "skipped"
