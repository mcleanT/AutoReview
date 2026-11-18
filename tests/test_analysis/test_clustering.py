from __future__ import annotations

import pytest

from autoreview.analysis.clustering import (
    CLUSTERING_ATTEMPTS,
    MAX_REMAINDER_ROUNDS,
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
    build_clustering_prompt,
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
_LAST = _answer(ThemeCluster(name="Leftover", description="d", paper_ids=["77c0ffee"]))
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
        self.prompts: list[str] = []

    async def generate_structured(self, prompt, response_model, **kwargs):
        if response_model is ClusteringResult:
            self.calls += 1
            self.prompts.append(prompt)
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
        themes = await ThematicClusterer(_Scripted(_SHORT_IDS, _LAST)).cluster(
            _long_extractions(), "s"
        )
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
        llm = _Scripted(_EMPTY, _SHORT_IDS, _LAST)
        themes = await ThematicClusterer(llm).cluster(_long_extractions(), "s")
        assert llm.calls == 3  # the empty answer, its re-ask, then the one paper left over
        assert [t.name for t in themes] == ["AT2 failure", "Niche", "Leftover"]

    async def test_two_empty_answers_fail_the_node(self):
        llm = _Scripted(_EMPTY, _EMPTY)
        with pytest.raises(IncompleteClusteringError, match="2 clustering answers"):
            await ThematicClusterer(llm).cluster(_long_extractions(), "s")
        assert llm.calls == CLUSTERING_ATTEMPTS

    async def test_one_theme_holding_every_paper_is_kept_not_failed(self):
        """Was: raised IncompleteClusteringError (needed 2 themes). Nothing is left to ask."""
        one = _answer(ThemeCluster(name="All", description="d", paper_ids=_LONG))
        llm = _Scripted(one)
        themes = await ThematicClusterer(llm).cluster(_long_extractions(), "s")
        assert [t.name for t in themes] == ["All"]
        assert llm.calls == 1

    async def test_themes_covering_under_half_the_papers_are_kept_and_the_rest_clustered(self):
        thin = _answer(
            ThemeCluster(name="A", description="d", paper_ids=["a5aa76f9"]),
            ThemeCluster(name="B", description="d", paper_ids=["a5aa76f9"]),
        )
        rest = _answer(
            ThemeCluster(name="a", description="d", paper_ids=["a81d84e8", "041665a4"]),
            ThemeCluster(name="C", description="d", paper_ids=["77c0ffee"]),
        )
        llm = _Scripted(thin, rest)
        themes = await ThematicClusterer(llm).cluster(_long_extractions(), "s")
        assert llm.calls == 2
        assert {p for t in themes for p in t.paper_ids} == set(_LONG)


def _many(n: int) -> dict[str, PaperExtraction]:
    pids = [f"{i:08x}" + "0" * 24 for i in range(n)]
    return {
        pid: PaperExtraction(
            paper_id=pid,
            key_findings=[
                Finding(claim=f"C{i}", evidence_strength=EvidenceStrength.MODERATE, paper_id=pid)
            ],
            methods_summary="m",
            limitations="l",
        )
        for i, pid in enumerate(pids)
    }


def _ids(*idx: int) -> list[str]:
    return [f"{i:08x}" for i in idx]


class TestRemainderRounds:
    """Live 2026-11-17: two answers named 61 and 63 of 438 papers and the node failed."""

    async def test_partial_answer_keeps_themes_and_clusters_the_remainder(self):
        first = _answer(
            ThemeCluster(name="AT2 failure", description="d", paper_ids=_ids(0, 1)),
            ThemeCluster(name="Niche", description="d", paper_ids=_ids(2)),
        )
        rest = _answer(
            ThemeCluster(name="Niche", description="d", paper_ids=_ids(3, 4)),
            ThemeCluster(name="Fibroblasts", description="new", paper_ids=_ids(5, 6, 7)),
        )
        llm = _Scripted(first, rest)
        ext = _many(8)
        themes = await ThematicClusterer(llm).cluster(ext, "s")
        assert llm.calls == 2
        assert {p[:8] for t in themes for p in t.paper_ids} == set(_ids(*range(8)))
        assert [t.name for t in themes] == ["AT2 failure", "Niche", "Fibroblasts"]

    async def test_remainder_prompt_contains_only_unassigned_papers_and_existing_theme_names(self):
        first = _answer(
            ThemeCluster(name="AT2 failure", description="d", paper_ids=_ids(0, 1, 2)),
            ThemeCluster(name="Niche", description="d", paper_ids=_ids(3)),
        )
        rest = _answer(ThemeCluster(name="Niche", description="d", paper_ids=_ids(4, 5)))
        llm = _Scripted(first, rest)
        await ThematicClusterer(llm).cluster(_many(6), "s")
        second = llm.prompts[1]
        assert "AT2 failure" in second and "Niche" in second
        for covered in _ids(0, 1, 2, 3):
            assert f"Paper {covered}" not in second
        for left in _ids(4, 5):
            assert f"Paper {left}" in second

    async def test_papers_the_model_never_assigns_are_disclosed_not_dropped_or_invented(self):
        first = _answer(
            ThemeCluster(name="A", description="d", paper_ids=_ids(0, 1, 2)),
            ThemeCluster(name="B", description="d", paper_ids=_ids(3, 4)),
        )
        nothing = _answer(ThemeCluster(name="A", description="d", paper_ids=_ids(0)))
        llm = _Scripted(first, *[nothing] * 20)
        evidence_map = await ThematicClusterer(llm).build_evidence_map(_many(8), "s")
        assert sorted(p[:8] for p in evidence_map.unthemed_paper_ids) == _ids(5, 6, 7)
        assert [t.name for t in evidence_map.themes] == ["A", "B"]
        assert not any(p[:8] in _ids(5, 6, 7) for p in evidence_map.paper_theme_mapping)
        assert llm.calls <= 1 + MAX_REMAINDER_ROUNDS
        cov = evidence_map.clustering_coverage
        assert (cov["papers"], cov["themed"], cov["unthemed"]) == (8, 5, 3)

    async def test_a_round_that_adds_nothing_stops_the_loop(self):
        first = _answer(
            ThemeCluster(name="A", description="d", paper_ids=_ids(0)),
            ThemeCluster(name="B", description="d", paper_ids=_ids(1)),
        )
        stale = _answer(ThemeCluster(name="A", description="d", paper_ids=_ids(0, 1)))
        llm = _Scripted(first, *[stale] * 20)
        await ThematicClusterer(llm).cluster(_many(4), "s")
        assert llm.calls == 3  # first + the stale round + one retry with a halved batch

    async def test_degenerate_first_answer_still_reasked(self):
        llm = _Scripted(_EMPTY, _SHORT_IDS, _LAST)
        await ThematicClusterer(llm).cluster(_long_extractions(), "s")
        assert llm.calls == 3

    async def test_merge_by_theme_name_is_case_insensitive_and_dedupes_ids(self):
        first = _answer(
            ThemeCluster(
                name="AT2 failure",
                description="d",
                sub_themes=[SubThemeCluster(name="Tel", description="d", paper_ids=_ids(0))],
            ),
            ThemeCluster(name="Niche", description="d", paper_ids=_ids(1)),
        )
        rest = _answer(
            ThemeCluster(
                name="at2 failure",
                description="d",
                paper_ids=_ids(2, 2),
                sub_themes=[SubThemeCluster(name="TEL", description="d", paper_ids=_ids(2))],
            )
        )
        themes = await ThematicClusterer(_Scripted(first, rest)).cluster(_many(3), "s")
        assert [t.name for t in themes] == ["AT2 failure", "Niche"]
        assert [p[:8] for p in themes[0].paper_ids] == _ids(0, 2)
        assert [(s.name, [p[:8] for p in s.paper_ids]) for s in themes[0].sub_themes] == [
            ("Tel", _ids(0, 2))
        ]

    async def test_old_snapshots_without_the_new_fields_still_load(self):
        em = EvidenceMap.model_validate({"themes": []})
        assert em.unthemed_paper_ids == [] and em.clustering_coverage == {}

    def test_first_pass_prompt_requires_every_paper(self):
        assert "every paper" in build_clustering_prompt("s", "f").lower()


class TestClusteringNodeDisclosure:
    async def test_the_node_records_the_unthemed_count_in_the_audit_entry(self, tmp_path):
        from unittest.mock import patch

        from autoreview.config import load_config
        from autoreview.models.knowledge_base import KnowledgeBase
        from autoreview.pipeline.nodes import PipelineNodes

        kb = KnowledgeBase(topic="t", domain="biomedical", output_dir=str(tmp_path))
        kb.extractions = _many(3)
        pids = list(kb.extractions)

        async def build(self, extractions, scope):
            return EvidenceMap(
                themes=[Theme(name="T", description="d", paper_ids=pids[:1])],
                unthemed_paper_ids=pids[1:],
                clustering_coverage={"papers": 3, "themed": 1, "unthemed": 2, "rounds": 1},
            )

        async def gaps(self, themes, scope):
            return [], 0.5

        with (
            patch("autoreview.analysis.clustering.ThematicClusterer.build_evidence_map", build),
            patch("autoreview.analysis.gap_detector.GapDetector.detect_gaps", gaps),
            patch("autoreview.figures.generators.generate_all_figures", return_value=[]),
        ):
            await PipelineNodes(object(), load_config(domain="biomedical")).clustering(kb)
        assert "2 unthemed" in kb.audit_log[-1].details
        assert kb.evidence_map.unthemed_paper_ids == pids[1:]

    def test_the_narrative_prompt_tells_the_writer_to_disclose_unthemed_papers(self):
        from autoreview.llm.prompts.narrative import build_narrative_planning_prompt
        from autoreview.llm.prompts.outline import ReviewOutline

        em = EvidenceMap(unthemed_paper_ids=["x", "y", "z"])
        text = build_narrative_planning_prompt(ReviewOutline(title="T", sections=[]), em, "s")
        assert "Unthemed papers" in text and "3 papers" in text
        clean = build_narrative_planning_prompt(
            ReviewOutline(title="T", sections=[]), EvidenceMap(), "s"
        )
        assert "Unthemed papers" not in clean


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
