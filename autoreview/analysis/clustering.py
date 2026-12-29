from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any

import structlog

from autoreview.analysis.contradiction_resolver import resolve_contradiction
from autoreview.analysis.evidence_map import (
    ConsensusClaim,
    Contradiction,
    EvidenceMap,
    SubTheme,
    Theme,
)
from autoreview.extraction.models import PaperExtraction
from autoreview.llm.prompts.clustering import (
    CLUSTERING_SYSTEM_PROMPT,
    CONTRADICTION_SYSTEM_PROMPT,
    ClusteringResult,
    ContradictionResult,
    build_clustering_prompt,
    build_clustering_remainder_prompt,
    build_contradiction_prompt,
)

logger = structlog.get_logger()


def _format_findings_for_clustering(extractions: dict[str, PaperExtraction]) -> str:
    """Format all findings into a text block for the clustering prompt."""
    blocks = []
    for paper_id, ext in extractions.items():
        findings_text = "; ".join(f"[{f.evidence_strength}] {f.claim}" for f in ext.key_findings)
        blocks.append(f"Paper {paper_id[:8]}:\n  Findings: {findings_text}")
    return "\n\n".join(blocks)


def _format_theme_findings(
    theme_paper_ids: list[str],
    extractions: dict[str, PaperExtraction],
) -> str:
    """Format findings for a specific theme's papers."""
    blocks = []
    for pid in theme_paper_ids:
        ext = extractions.get(pid)
        if not ext:
            continue
        for f in ext.key_findings:
            blocks.append(f"[Paper {pid[:8]}] [{f.evidence_strength}] {f.claim}")
    return "\n".join(blocks)


CLUSTERING_ATTEMPTS = 2
#: Bounded rounds that cluster the papers an answer left without a theme.
MAX_REMAINDER_ROUNDS = 8


#: Papers per remainder round (about 475 tokens of findings each).
REMAINDER_BATCH_SIZE = 70


@dataclass
class ClusterOutcome:
    """Themes, the papers no round gave a theme, and how the clustering ended."""

    themes: list[Theme]
    unthemed_paper_ids: list[str] = field(default_factory=list)
    coverage: dict[str, Any] = field(default_factory=dict)


class IncompleteClusteringError(RuntimeError):
    """Every clustering answer left most extracted papers without a theme.

    A structurally valid answer can still be empty: on Claude 5.5 a re-sent clustering
    call once returned one theme with no papers and no sub-themes. Downstream that reads
    as "the literature has one theme", so the node fails instead.
    """


def _prefix_index(extractions: dict[str, PaperExtraction]) -> dict[str, str | None]:
    """Map the eight-character id the prompts show back to the full paper id.

    A prefix shared by two papers maps to None, so it resolves to neither.
    """
    index: dict[str, str | None] = {}
    for pid in extractions:
        prefix = pid[:8]
        index[prefix] = None if prefix in index and index[prefix] != pid else pid
    return index


#: The prompt's decoration around an id ("[Paper a5aa76f9]"), which an answer may copy.
_ID_DECORATION = re.compile(r"^\[?\s*(?:paper\s+)?|\s*\]?$", re.IGNORECASE)


def _resolve_ids(ids: list[str], index: dict[str, str | None]) -> list[str]:
    """Full paper ids for the ids an answer names, in order, without repeats or unknowns."""
    resolved: list[str] = []
    for named in ids:
        pid = _ID_DECORATION.sub("", named.strip())
        full = index.get(pid[:8])
        if full is not None and full.startswith(pid) and full not in resolved:
            resolved.append(full)
    return resolved


class ThematicClusterer:
    """Clusters findings into themes using LLM-based analysis."""

    def __init__(self, llm: Any, max_concurrent: int = 5) -> None:
        self.llm = llm
        self.max_concurrent = max(1, max_concurrent)

    async def cluster(
        self,
        extractions: dict[str, PaperExtraction],
        scope_document: str,
    ) -> list[Theme]:
        """Cluster findings into themes and sub-themes (see ``cluster_with_coverage``)."""
        return (await self.cluster_with_coverage(extractions, scope_document)).themes

    async def cluster_with_coverage(
        self,
        extractions: dict[str, PaperExtraction],
        scope_document: str,
    ) -> ClusterOutcome:
        """Themes plus the papers no round assigned to one.

        Papers appear in the prompt by their first eight characters, so the ids in the
        answer are resolved back to full ids, and a theme's papers include its
        sub-themes' papers. An answer is kept even when it names only some papers (live
        2026-11-17: 61 and 63 of 438): the papers it left out are clustered in further
        bounded batches against the themes so far, and the model may name new themes for
        them. Papers still unthemed afterwards are returned, never dropped or given a
        fallback theme. Only an answer with no theme holding any paper is asked again,
        then raises ``IncompleteClusteringError``.
        """
        index = _prefix_index(extractions)
        themes: list[Theme] = []
        stop_reason = "complete"

        prompt = build_clustering_prompt(
            scope_document, _format_findings_for_clustering(extractions)
        )
        for attempt in range(1, CLUSTERING_ATTEMPTS + 1):
            response = await self.llm.generate_structured(
                prompt=prompt,
                response_model=ClusteringResult,
                system=CLUSTERING_SYSTEM_PROMPT,
            )
            result: ClusteringResult = response.parsed
            themes = self._themes(result, index)
            covered = {pid for t in themes for pid in t.paper_ids}
            self._log_answer(
                "clustering.complete",
                result,
                themes,
                covered,
                extractions,
                response,
                attempt=attempt,
            )
            if covered or not extractions:
                break
            logger.warning(
                "clustering.incomplete_answer",
                attempt=attempt,
                attempts=CLUSTERING_ATTEMPTS,
                themes=len(themes),
                papers=len(extractions),
            )
        else:
            raise IncompleteClusteringError(
                f"{CLUSTERING_ATTEMPTS} clustering answers each left all "
                f"{len(extractions)} papers without a theme (last: {len(themes)} themes "
                f"covering 0 papers)"
            )

        rounds = 0
        batch_size = REMAINDER_BATCH_SIZE
        halved = False
        while True:
            remaining = [pid for pid in extractions if pid not in covered]
            if not remaining:
                break
            if rounds >= MAX_REMAINDER_ROUNDS:
                stop_reason = "max_remainder_rounds"
                break
            rounds += 1
            batch = remaining[:batch_size]
            response = await self.llm.generate_structured(
                prompt=build_clustering_remainder_prompt(
                    scope_document,
                    [(t.name, t.description) for t in themes],
                    _format_findings_for_clustering({pid: extractions[pid] for pid in batch}),
                ),
                response_model=ClusteringResult,
                system=CLUSTERING_SYSTEM_PROMPT,
            )
            answer = self._themes(response.parsed, index, only=set(batch))
            added = self._merge(themes, answer)
            covered = {pid for t in themes for pid in t.paper_ids}
            logger.info(
                "clustering.remainder_round",
                round=rounds,
                batch=len(batch),
                papers_added=added,
                still_unthemed=len(extractions) - len(covered),
                stop_reason=getattr(response, "stop_reason", None),
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
            )
            if added == 0:
                if halved or batch_size <= 1:
                    stop_reason = "no_progress"
                    break
                batch_size = max(1, batch_size // 2)
                halved = True

        unthemed = [pid for pid in extractions if pid not in covered]
        if unthemed:
            logger.warning(
                "clustering.unthemed_papers",
                count=len(unthemed),
                papers=len(extractions),
                rounds=rounds,
                stop_reason=stop_reason,
            )
        return ClusterOutcome(
            themes=themes,
            unthemed_paper_ids=unthemed,
            coverage={
                "papers": len(extractions),
                "themed": len(extractions) - len(unthemed),
                "unthemed": len(unthemed),
                "rounds": rounds,
                "stop_reason": stop_reason if unthemed else "complete",
            },
        )

    @staticmethod
    def _log_answer(
        event: str,
        result: Any,
        themes: Any,
        covered: Any,
        extractions: Any,
        response: Any,
        **extra: Any,
    ) -> None:
        named = [
            pid
            for tc in result.themes
            for pid in list(tc.paper_ids) + [p for st in tc.sub_themes for p in st.paper_ids]
        ]
        logger.info(
            event,
            themes=len(result.themes),
            themes_with_papers=sum(1 for t in themes if t.paper_ids),
            papers_covered=len(covered),
            papers=len(extractions),
            ids_named=len(set(named)),
            ids_unresolved=len(set(named)) - len(covered),
            stop_reason=getattr(response, "stop_reason", None),
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            **extra,
        )

    @staticmethod
    def _merge(themes: list[Theme], answer: list[Theme]) -> int:
        """Fold a remainder answer into ``themes`` by case-insensitive name; new names append.

        Returns how many papers gained a theme.
        """
        before = {pid for t in themes for pid in t.paper_ids}
        by_name = {t.name.casefold(): t for t in themes}
        for new in answer:
            if not new.paper_ids:
                continue
            target = by_name.get(new.name.casefold())
            if target is None:
                themes.append(new)
                by_name[new.name.casefold()] = new
                continue
            target.paper_ids.extend(p for p in new.paper_ids if p not in target.paper_ids)
            subs = {st.name.casefold(): st for st in target.sub_themes}
            for st in new.sub_themes:
                have = subs.get(st.name.casefold())
                if have is None:
                    target.sub_themes.append(st)
                    subs[st.name.casefold()] = st
                else:
                    have.paper_ids.extend(p for p in st.paper_ids if p not in have.paper_ids)
        return len({pid for t in themes for pid in t.paper_ids} - before)

    @staticmethod
    def _themes(
        result: ClusteringResult,
        index: dict[str, str | None],
        only: set[str] | None = None,
    ) -> list[Theme]:
        """Domain themes with full paper ids; a theme holds its sub-themes' papers too.

        ``only`` keeps just those papers, so a remainder answer cannot re-assign others.
        """

        def resolve(ids: list[str]) -> list[str]:
            found = _resolve_ids(ids, index)
            return found if only is None else [p for p in found if p in only]

        themes: list[Theme] = []
        for tc in result.themes:
            sub_themes = [
                SubTheme(
                    name=st.name,
                    description=st.description,
                    paper_ids=resolve(st.paper_ids),
                    finding_claims=st.finding_claims,
                )
                for st in tc.sub_themes
            ]
            named = list(tc.paper_ids) + [pid for st in sub_themes for pid in st.paper_ids]
            themes.append(
                Theme(
                    name=tc.name,
                    description=tc.description,
                    paper_ids=resolve(named),
                    sub_themes=sub_themes,
                )
            )
        return themes

    async def detect_contradictions(
        self,
        themes: list[Theme],
        extractions: dict[str, PaperExtraction],
    ) -> tuple[list[ConsensusClaim], list[Contradiction]]:
        """Detect consensus claims and contradictions within each theme.

        One call per theme, up to ``max_concurrent`` at once: sequential calls over a
        large corpus outran the clustering node's time limit (live 2026-10-22, about
        60-130 s per theme). Results keep theme order.
        """
        index = _prefix_index(extractions)
        gate = asyncio.Semaphore(self.max_concurrent)

        async def one(theme: Theme) -> tuple[list[ConsensusClaim], list[Contradiction]]:
            findings_text = _format_theme_findings(theme.paper_ids, extractions)
            if not findings_text:
                return [], []
            prompt = build_contradiction_prompt(theme.name, findings_text)
            async with gate:
                response = await self.llm.generate_structured(
                    prompt=prompt,
                    response_model=ContradictionResult,
                    system=CONTRADICTION_SYSTEM_PROMPT,
                )
            result: ContradictionResult = response.parsed

            consensus = [
                ConsensusClaim(
                    claim=cc.claim,
                    supporting_paper_ids=_resolve_ids(cc.supporting_paper_ids, index),
                    strength=cc.strength,
                    evidence_count=cc.evidence_count,
                )
                for cc in result.consensus_claims
            ]
            contradictions: list[Contradiction] = []
            for ci in result.contradictions:
                ids_a = _resolve_ids(ci.paper_ids_a, index)
                ids_b = _resolve_ids(ci.paper_ids_b, index)
                resolution = resolve_contradiction(
                    claim_a=ci.claim_a,
                    claim_b=ci.claim_b,
                    side_a_extractions=[extractions[pid] for pid in ids_a],
                    side_b_extractions=[extractions[pid] for pid in ids_b],
                )
                contradictions.append(
                    Contradiction(
                        claim_a=ci.claim_a,
                        claim_b=ci.claim_b,
                        paper_ids_a=ids_a,
                        paper_ids_b=ids_b,
                        possible_explanation=ci.possible_explanation,
                        theme=theme.name,
                        resolution=resolution,
                    )
                )

            logger.info(
                "contradiction_detection.theme",
                theme=theme.name,
                consensus=len(consensus),
                contradictions=len(contradictions),
            )
            return consensus, contradictions

        per_theme = await asyncio.gather(*(one(theme) for theme in themes))
        all_consensus = [c for consensus, _ in per_theme for c in consensus]
        all_contradictions = [c for _, contradictions in per_theme for c in contradictions]
        return all_consensus, all_contradictions

    async def build_evidence_map(
        self,
        extractions: dict[str, PaperExtraction],
        scope_document: str,
        gaps: list[Any] | None = None,
        coverage_score: float = 0.0,
    ) -> EvidenceMap:
        """Full pipeline: cluster → detect contradictions → build evidence map."""
        outcome = await self.cluster_with_coverage(extractions, scope_document)
        themes = outcome.themes
        consensus, contradictions = await self.detect_contradictions(themes, extractions)

        # Build paper-theme mapping
        paper_theme_mapping: dict[str, list[str]] = {}
        for theme in themes:
            for pid in theme.paper_ids:
                paper_theme_mapping.setdefault(pid, []).append(theme.name)

        return EvidenceMap(
            themes=themes,
            consensus_claims=consensus,
            contradictions=contradictions,
            gaps=gaps or [],
            paper_theme_mapping=paper_theme_mapping,
            unthemed_paper_ids=outcome.unthemed_paper_ids,
            clustering_coverage=outcome.coverage,
            coverage_score=coverage_score,
        )
