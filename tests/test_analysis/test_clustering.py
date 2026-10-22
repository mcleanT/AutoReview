from __future__ import annotations

import pytest

from autoreview.analysis.clustering import (
    CLUSTERING_ATTEMPTS,
    IncompleteClusteringError,
    ThematicClusterer,
    _format_findings_for_clustering,
    _prefix_index,
    _resolve_ids,
)
from autoreview.analysis.evidence_map import (
    EvidenceMap,
    Theme,
)
from autoreview.analysis.gap_detector import GapDetector
from autoreview.extraction.models import EvidenceStrength, Finding, PaperExtraction
from autoreview.llm.prompts.clustering import (
    ClusteringResult,
    ConsensusClaimResult,
    ContradictionItem,
    ContradictionResult,
    GapAnalysisResult,
    GapItem,
    SubThemeCluster,
    ThemeCluster,
)
from autoreview.llm.provider import LLMStructuredResponse


class MockClusteringLLM:
    """Mock LLM for clustering tests."""

    async def generate_structured(
        self,
        prompt,
        response_model,
        system="",
        max_tokens=4096,
        temperature=0.0,
        model_override=None,
    ):
        if response_model == ClusteringResult:
            return LLMStructuredResponse(
                parsed=ClusteringResult(
                    themes=[
                        ThemeCluster(
                            name="Gut-Brain Axis",
                            description="Mechanisms linking gut to brain",
                            paper_ids=["p1", "p2"],
                            sub_themes=[
                                SubThemeCluster(
                                    name="Vagal Pathways",
                                    description="Via vagus nerve",
                                    paper_ids=["p1"],
                                ),
                            ],
                        ),
                        ThemeCluster(
                            name="Microbiome Composition",
                            description="Changes in microbial composition",
                            paper_ids=["p2", "p3"],
                        ),
                    ]
                ),
                input_tokens=800,
                output_tokens=400,
            )
        elif response_model == ContradictionResult:
            return LLMStructuredResponse(
                parsed=ContradictionResult(
                    consensus_claims=[
                        ConsensusClaimResult(
                            claim="Gut dysbiosis is common in PD",
                            supporting_paper_ids=["p1", "p2"],
                            strength="moderate",
                            evidence_count=2,
                        ),
                    ],
                    contradictions=[
                        ContradictionItem(
                            claim_a="Diversity decreases",
                            claim_b="Diversity unchanged",
                            paper_ids_a=["p1"],
                            paper_ids_b=["p2"],
                            possible_explanation="Different disease stages",
                        ),
                    ],
                ),
                input_tokens=600,
                output_tokens=300,
            )
        elif response_model == GapAnalysisResult:
            return LLMStructuredResponse(
                parsed=GapAnalysisResult(
                    gaps=[
                        GapItem(
                            expected_topic="Viral microbiome",
                            current_coverage="No papers",
                            severity="major",
                            suggested_queries=["viral metagenomics neurodegeneration"],
                        ),
                    ],
                    coverage_score=0.75,
                ),
                input_tokens=400,
                output_tokens=200,
            )
        raise ValueError(f"Unexpected: {response_model}")


def _make_extractions() -> dict[str, PaperExtraction]:
    return {
        "p1": PaperExtraction(
            paper_id="p1",
            key_findings=[
                Finding(claim="Claim A", evidence_strength=EvidenceStrength.STRONG, paper_id="p1")
            ],
            methods_summary="Methods A",
            limitations="Limits A",
        ),
        "p2": PaperExtraction(
            paper_id="p2",
            key_findings=[
                Finding(claim="Claim B", evidence_strength=EvidenceStrength.MODERATE, paper_id="p2")
            ],
            methods_summary="Methods B",
            limitations="Limits B",
        ),
        "p3": PaperExtraction(
            paper_id="p3",
            key_findings=[
                Finding(claim="Claim C", evidence_strength=EvidenceStrength.WEAK, paper_id="p3")
            ],
            methods_summary="Methods C",
            limitations="Limits C",
        ),
    }


class TestFormatFindings:
    def test_formats_all_papers(self):
        extractions = _make_extractions()
        text = _format_findings_for_clustering(extractions)
        assert "p1" in text
        assert "Claim A" in text
        assert "strong" in text.lower()


class TestThematicClusterer:
    async def test_cluster(self):
        llm = MockClusteringLLM()
        clusterer = ThematicClusterer(llm)
        themes = await clusterer.cluster(_make_extractions(), "Test scope")
        assert len(themes) == 2
        assert themes[0].name == "Gut-Brain Axis"
        assert len(themes[0].sub_themes) == 1

    async def test_detect_contradictions(self):
        llm = MockClusteringLLM()
        clusterer = ThematicClusterer(llm)
        themes = [
            Theme(name="Test Theme", description="Desc", paper_ids=["p1", "p2"]),
        ]
        consensus, contradictions = await clusterer.detect_contradictions(
            themes, _make_extractions()
        )
        assert len(consensus) == 1
        assert consensus[0].claim == "Gut dysbiosis is common in PD"
        assert len(contradictions) == 1
        assert contradictions[0].theme == "Test Theme"

    async def test_build_evidence_map(self):
        llm = MockClusteringLLM()
        clusterer = ThematicClusterer(llm)
        em = await clusterer.build_evidence_map(_make_extractions(), "Test scope")
        assert isinstance(em, EvidenceMap)
        assert len(em.themes) == 2
        assert len(em.consensus_claims) >= 1
        assert "p1" in em.paper_theme_mapping


class TestGapDetector:
    async def test_detect_gaps(self):
        llm = MockClusteringLLM()
        detector = GapDetector(llm)
        themes = [Theme(name="Theme A", description="Desc", paper_ids=["p1"])]
        gaps, score = await detector.detect_gaps(themes, "Test scope")
        assert len(gaps) == 1
        assert gaps[0].expected_topic == "Viral microbiome"
        assert gaps[0].severity == "major"
        assert score == 0.75


# Attempt 5 of the IPF rehearsal (2026-10-22): the prompt names each paper by its first
# eight characters, the answer put papers only under sub-themes, and one re-sent answer
# held a single theme with no papers at all.
_LONG = ["a5aa76f9" + "0" * 24, "a81d84e8" + "1" * 24, "041665a4" + "2" * 24, "77c0ffee" + "3" * 24]


def _long_extractions() -> dict[str, PaperExtraction]:
    return {
        pid: PaperExtraction(
            paper_id=pid,
            key_findings=[
                Finding(
                    claim=f"Claim {i}", evidence_strength=EvidenceStrength.MODERATE, paper_id=pid
                )
            ],
            methods_summary="m",
            limitations="l",
        )
        for i, pid in enumerate(_LONG)
    }


def _answer(*themes: ThemeCluster) -> LLMStructuredResponse:
    return LLMStructuredResponse(
        parsed=ClusteringResult(themes=list(themes)), input_tokens=1, output_tokens=1
    )


_EMPTY = _answer(ThemeCluster(name="Genetic determinants", description="Only required fields"))
_SHORT_IDS = _answer(
    ThemeCluster(
        name="AT2 failure",
        description="d",
        sub_themes=[
            SubThemeCluster(name="Telomeres", description="d", paper_ids=["a5aa76f9", "a81d84e8"]),
            SubThemeCluster(name="Senescence", description="d", paper_ids=["a81d84e8", "zzzzzzzz"]),
        ],
    ),
    ThemeCluster(name="Niche", description="d", paper_ids=["041665a4"]),
)


class _Scripted:
    """Answers clustering calls in order; contradiction calls name papers by short id."""

    def __init__(self, *clusterings: LLMStructuredResponse) -> None:
        self.clusterings = list(clusterings)
        self.calls = 0

    async def generate_structured(self, prompt, response_model, **kwargs):
        if response_model is ClusteringResult:
            self.calls += 1
            return self.clusterings.pop(0)
        return LLMStructuredResponse(
            parsed=ContradictionResult(
                consensus_claims=[
                    ConsensusClaimResult(
                        claim="c",
                        supporting_paper_ids=["a5aa76f9"],
                        strength="weak",
                        evidence_count=1,
                    )
                ],
                contradictions=[
                    ContradictionItem(
                        claim_a="up",
                        claim_b="down",
                        paper_ids_a=["a5aa76f9"],
                        paper_ids_b=["a81d84e8"],
                    )
                ],
            ),
            input_tokens=1,
            output_tokens=1,
        )


class TestClusteringIds:
    async def test_short_ids_resolve_and_a_theme_holds_its_sub_themes_papers(self):
        themes = await ThematicClusterer(_Scripted(_SHORT_IDS)).cluster(_long_extractions(), "s")
        assert themes[0].paper_ids == [_LONG[0], _LONG[1]]
        assert themes[0].sub_themes[1].paper_ids == [_LONG[1]]
        assert themes[1].paper_ids == [_LONG[2]]

    def test_an_ambiguous_or_unknown_id_resolves_to_no_paper(self):
        extractions = _long_extractions()
        twin = "a5aa76f9" + "f" * 24
        extractions[twin] = extractions[_LONG[0]].model_copy(update={"paper_id": twin})
        index = _prefix_index(extractions)
        named = ["a5aa76f9", "a81d84e8", _LONG[2], "zzzzzzzz", "a81d84e8" + "9" * 24, "a81d"]
        assert _resolve_ids(named, index) == [_LONG[1], _LONG[2]]

    async def test_contradiction_ids_resolve_so_both_sides_reach_the_resolver(self):
        clusterer = ThematicClusterer(_Scripted())
        theme = Theme(name="T", description="d", paper_ids=_LONG[:2])
        consensus, contradictions = await clusterer.detect_contradictions(
            [theme], _long_extractions()
        )
        assert consensus[0].supporting_paper_ids == [_LONG[0]]
        assert (contradictions[0].paper_ids_a, contradictions[0].paper_ids_b) == (
            [_LONG[0]],
            [_LONG[1]],
        )


class TestIncompleteClustering:
    async def test_an_empty_answer_is_asked_again(self):
        llm = _Scripted(_EMPTY, _SHORT_IDS)
        themes = await ThematicClusterer(llm).cluster(_long_extractions(), "s")
        assert llm.calls == 2
        assert [t.name for t in themes] == ["AT2 failure", "Niche"]

    async def test_two_empty_answers_fail_the_node(self):
        llm = _Scripted(_EMPTY, _EMPTY)
        with pytest.raises(IncompleteClusteringError, match="2 clustering answers"):
            await ThematicClusterer(llm).cluster(_long_extractions(), "s")
        assert llm.calls == CLUSTERING_ATTEMPTS

    async def test_one_theme_covering_most_papers_is_still_not_enough(self):
        one = _answer(ThemeCluster(name="All", description="d", paper_ids=_LONG))
        with pytest.raises(IncompleteClusteringError):
            await ThematicClusterer(_Scripted(one, one)).cluster(_long_extractions(), "s")

    async def test_themes_covering_under_half_the_papers_are_asked_again(self):
        thin = _answer(
            ThemeCluster(name="A", description="d", paper_ids=["a5aa76f9"]),
            ThemeCluster(name="B", description="d", paper_ids=["a5aa76f9"]),
        )
        llm = _Scripted(thin, _SHORT_IDS)
        await ThematicClusterer(llm).cluster(_long_extractions(), "s")
        assert llm.calls == 2


class TestConcurrentContradictions:
    async def test_themes_are_checked_side_by_side_up_to_the_limit_in_theme_order(self):
        """Live 2026-10-22: sequential per-theme calls outran the clustering node's limit."""
        import asyncio

        class _Slow:
            def __init__(self) -> None:
                self.in_flight = 0
                self.peak = 0

            async def generate_structured(self, prompt, response_model, **kwargs):
                self.in_flight += 1
                self.peak = max(self.peak, self.in_flight)
                # Later themes answer first, so the result order is not the finish order.
                await asyncio.sleep(0.01 * (7 - int(prompt.split("Theme ")[1][0])))
                self.in_flight -= 1
                n = prompt.split("Theme ")[1][0]
                return LLMStructuredResponse(
                    parsed=ContradictionResult(
                        consensus_claims=[
                            ConsensusClaimResult(
                                claim=f"claim {n}",
                                supporting_paper_ids=["a5aa76f9"],
                                strength="weak",
                                evidence_count=1,
                            )
                        ]
                    ),
                    input_tokens=1,
                    output_tokens=1,
                )

        llm = _Slow()
        themes = [Theme(name=f"Theme {i}", description="d", paper_ids=_LONG[:2]) for i in range(6)]
        consensus, _ = await ThematicClusterer(llm, max_concurrent=3).detect_contradictions(
            themes, _long_extractions()
        )
        assert llm.peak == 3
        assert [c.claim for c in consensus] == [f"claim {i}" for i in range(6)]

    def test_an_id_copied_with_the_prompt_decoration_still_resolves(self):
        index = _prefix_index(_long_extractions())
        named = ["Paper a5aa76f9", "[a81d84e8]", "[Paper 041665a4]", " paper 77c0ffee "]
        assert _resolve_ids(named, index) == _LONG
