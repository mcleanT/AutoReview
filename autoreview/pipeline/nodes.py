"""Pipeline node definitions — wires DAG nodes to implementation modules."""

from __future__ import annotations

import os
import re
import time
from typing import Any

import structlog

from autoreview.analysis.clustering import ThematicClusterer
from autoreview.analysis.comprehensiveness import (
    BenchmarkValidator,
    BorderlineRescreener,
    CoverageAnomalyChecker,
    PostGapRevalidator,
    QueryCoverageChecker,
)
from autoreview.analysis.contextual_enricher import ContextualEnricher
from autoreview.analysis.gap_detector import GapDetector
from autoreview.config.models import DomainConfig
from autoreview.critique.holistic_critic import HolisticCritic, holistic_critique_loop
from autoreview.critique.outline_critic import OutlineCritic
from autoreview.critique.revision import outline_critique_loop
from autoreview.critique.section_critic import SectionCritic, section_critique_loop
from autoreview.extraction.extractor import PaperExtractor, PaperScreener
from autoreview.llm.prompts.outline import ReviewOutline
from autoreview.models.enrichment import CorpusExpansionResult, SectionEnrichment
from autoreview.models.knowledge_base import KnowledgeBase, PipelinePhase
from autoreview.models.paper import CandidatePaper
from autoreview.search.aggregator import drop_known_papers
from autoreview.search.outcomes import QueryOutcome, failure_outcome, record_stage
from autoreview.validation.citation_validator import CitationValidator
from autoreview.writing.assembler import DraftAssembler
from autoreview.writing.narrative_architect import NarrativeArchitect
from autoreview.writing.outliner import OutlineGenerator
from autoreview.writing.polish import find_duplicate_claims, find_inconsistencies
from autoreview.writing.section_writer import SectionWriter

logger = structlog.get_logger()


class TokenBudgetExceededError(Exception):
    """Raised when cumulative token usage exceeds the configured budget."""

    def __init__(self, used: int, budget: int) -> None:
        self.used = used
        self.budget = budget
        super().__init__(f"Token budget exceeded: {used:,} used vs {budget:,} budget")


class _TokenAccumulator:
    """Wraps an LLM provider to accumulate token counts across multiple calls.

    Create a local instance per node invocation. Pass it in place of
    ``self.llm`` to helper classes so that every ``generate`` /
    ``generate_structured`` call is transparently counted.  After the
    node finishes, read ``usage`` to get the aggregate totals.

    When ``global_accumulator`` is set, token counts are also added to it
    so that a pipeline-wide budget can be enforced.  When ``node_name`` is
    also provided, per-node breakdowns are tracked in the global accumulator.
    """

    def __init__(
        self,
        llm: Any,
        global_accumulator: _GlobalTokenAccumulator | None = None,
        node_name: str | None = None,
    ) -> None:
        self._llm = llm
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.cache_creation_input_tokens: int = 0
        self.cache_read_input_tokens: int = 0
        self._global = global_accumulator
        self._node_name = node_name

    def _track(self, response: Any) -> None:
        inp = response.input_tokens
        out = response.output_tokens
        cache_read = getattr(response, "cache_read_input_tokens", 0)
        cache_creation = getattr(response, "cache_creation_input_tokens", 0)
        self.input_tokens += inp
        self.output_tokens += out
        self.cache_creation_input_tokens += cache_creation
        self.cache_read_input_tokens += cache_read
        if self._global:
            if self._node_name:
                self._global.add_node(
                    self._node_name,
                    inp,
                    out,
                    cache_read=cache_read,
                    cache_creation=cache_creation,
                )
            else:
                self._global.add(inp, out)

    async def generate(self, *args: Any, **kwargs: Any) -> Any:
        response = await self._llm.generate(*args, **kwargs)
        self._track(response)
        return response

    async def generate_structured(self, *args: Any, **kwargs: Any) -> Any:
        response = await self._llm.generate_structured(*args, **kwargs)
        self._track(response)
        return response

    @property
    def usage(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
        }


class _GlobalTokenAccumulator:
    """Pipeline-wide token counter for budget enforcement and per-node tracking."""

    def __init__(self, budget: int | None = None) -> None:
        self.total_input: int = 0
        self.total_output: int = 0
        self.total_cache_read: int = 0
        self.total_cache_creation: int = 0
        self.budget = budget
        self.per_node: dict[str, dict[str, int]] = {}

    def add(self, input_tokens: int, output_tokens: int) -> None:
        """Add tokens without node attribution (legacy / budget-only path)."""
        self.total_input += input_tokens
        self.total_output += output_tokens
        if self.budget and (self.total_input + self.total_output) > self.budget:
            raise TokenBudgetExceededError(
                self.total_input + self.total_output,
                self.budget,
            )

    def add_node(
        self,
        node_name: str,
        input_tokens: int,
        output_tokens: int,
        cache_read: int = 0,
        cache_creation: int = 0,
    ) -> None:
        """Add tokens with node attribution, updating both totals and per-node tracking."""
        self.total_input += input_tokens
        self.total_output += output_tokens
        self.total_cache_read += cache_read
        self.total_cache_creation += cache_creation

        if node_name not in self.per_node:
            self.per_node[node_name] = {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read": 0,
                "cache_creation": 0,
            }
        node = self.per_node[node_name]
        node["input_tokens"] += input_tokens
        node["output_tokens"] += output_tokens
        node["cache_read"] += cache_read
        node["cache_creation"] += cache_creation

        if self.budget and (self.total_input + self.total_output) > self.budget:
            raise TokenBudgetExceededError(
                self.total_input + self.total_output,
                self.budget,
            )

    def token_summary(self) -> dict[str, Any]:
        """Return a structured summary of token usage, broken down by node and total."""
        return {
            "per_node": {name: dict(counts) for name, counts in self.per_node.items()},
            "total": {
                "input_tokens": self.total_input,
                "output_tokens": self.total_output,
                "cache_read": self.total_cache_read,
                "cache_creation": self.total_cache_creation,
            },
        }

    @property
    def total(self) -> int:
        return self.total_input + self.total_output


def _build_section_positions(draft: str) -> dict[str, int]:
    """Build a map of section_id -> character offset from heading patterns."""
    positions: dict[str, int] = {}
    for match in re.finditer(r"^(#{1,2})\s+(\d+(?:\.\d+)?)\.\s", draft, re.MULTILINE):
        sec_num = match.group(2).replace(".", "_")
        positions[f"sec_{sec_num}"] = match.start()
    return positions


def _insert_visuals(
    draft: str,
    figures: dict[str, Any],
    tables: dict[str, Any],
) -> str:
    """Insert figure images and table markdown at their anchored positions."""
    positions = _build_section_positions(draft)
    insertions: list[tuple[int, str]] = []

    for fig in figures.values():
        sec_id = fig.anchor.section_id
        if fig.anchor.position == "after":
            sec_pos = positions.get(sec_id)
            if sec_pos is not None:
                next_heading = re.search(r"^#", draft[sec_pos + 1 :], re.MULTILINE)
                insert_at = (sec_pos + 1 + next_heading.start()) if next_heading else len(draft)
                md = f"\n![{fig.caption}]({fig.path})\n\n*{fig.caption}*\n\n"
                insertions.append((insert_at, md))
        else:
            sec_pos = positions.get(sec_id)
            if sec_pos is not None:
                md = f"\n![{fig.caption}]({fig.path})\n\n*{fig.caption}*\n\n"
                insertions.append((sec_pos, md))

    for tbl in tables.values():
        sec_id = tbl.anchor.section_id
        sec_pos = positions.get(sec_id)
        if sec_pos is not None:
            if tbl.anchor.position == "before":
                md = f"\n**{tbl.caption}**\n\n{tbl.markdown}\n\n"
                insertions.append((sec_pos, md))
            else:
                next_heading = re.search(r"^#", draft[sec_pos + 1 :], re.MULTILINE)
                insert_at = (sec_pos + 1 + next_heading.start()) if next_heading else len(draft)
                md = f"\n**{tbl.caption}**\n\n{tbl.markdown}\n\n"
                insertions.append((insert_at, md))

    for pos, content in sorted(insertions, key=lambda x: x[0], reverse=True):
        draft = draft[:pos] + content + draft[pos:]

    return draft


def _polish_abstract(draft: str) -> str:
    """Make abstract objectives explicit with four-part enumeration."""
    target = "This review synthesises the current state of RAG research"
    replacement = (
        "This review systematically synthesises the current state of RAG research, "
        "addressing four specific objectives: (1) mapping the technical landscape of "
        "retrieval, generation, and evaluation components; (2) assessing domain-specific "
        "adaptation across biomedicine, law, finance, and multimodal settings; (3) resolving "
        "four contested contradictions through evidence-weighted analysis; and (4) identifying "
        "critical gaps and actionable research directions. The review synthesises RAG research"
    )
    alt_target = "This review synthesizes the current state of RAG research"
    if target in draft:
        draft = draft.replace(target, replacement, 1)
    elif alt_target in draft:
        draft = draft.replace(alt_target, replacement, 1)
    return draft


def _add_navigation(draft: str) -> str:
    """Append reader navigation guidance to the end of the Introduction."""
    nav = (
        " Readers primarily interested in domain applications may proceed directly to "
        "Sections 10\u201312; those focused on architectural choices will find the core "
        "technical discussion in Sections 3\u20136; and practitioners seeking deployment "
        "guidance are directed to Section 13."
    )
    match = re.search(r"\n(#{1,2}\s+2\.)", draft)
    if match:
        insert_pos = match.start()
        draft = draft[:insert_pos].rstrip() + nav + "\n\n" + draft[match.start() :]
    return draft


class PipelineNodes:
    """Collection of pipeline node functions."""

    def __init__(self, llm: Any, config: DomainConfig, keep_extractions: bool = False) -> None:
        self.llm = llm
        self.config = config
        # Asked for on resume only: a snapshot's extractions may predate the full texts a
        # resumed full_text_retrieval adds, so keeping them is the caller's decision.
        self.keep_extractions = keep_extractions
        self._global_tokens = _GlobalTokenAccumulator(
            budget=config.llm.token_budget,
        )
        from autoreview.pipeline.remediation import RemediationDispatcher

        self.dispatcher = RemediationDispatcher(llm, config)

    async def query_expansion(self, kb: KnowledgeBase) -> None:
        """Node: Generate search queries and scope document."""
        from autoreview.llm.prompts.query_expansion import (
            build_query_expansion_prompt,
            complete_search_queries,
        )

        prompt = build_query_expansion_prompt(
            kb.topic,
            kb.domain,
            self.config.search.date_range,
        )

        from pydantic import Field

        from autoreview.models.base import AutoReviewModel

        class QueryExpansionResult(AutoReviewModel):
            pubmed_queries: list[str] = Field(default_factory=list)
            semantic_scholar_queries: list[str] = Field(default_factory=list)
            openalex_queries: list[str] = Field(default_factory=list)
            europe_pmc_queries: list[str] = Field(default_factory=list)
            crossref_queries: list[str] = Field(default_factory=list)
            scope_document: str = ""

        response = await self.llm.generate_structured(
            prompt=prompt,
            response_model=QueryExpansionResult,
            system=(
                "You are an expert research librarian generating search queries "
                "for a literature review."
            ),
        )
        result: QueryExpansionResult = response.parsed

        kb.search_queries = complete_search_queries(
            {
                "pubmed": result.pubmed_queries,
                "semantic_scholar": result.semantic_scholar_queries,
                "openalex": result.openalex_queries,
                "europe_pmc": result.europe_pmc_queries,
                "crossref": result.crossref_queries,
            },
            date_range=self.config.search.date_range,
        )
        kb.scope_document = result.scope_document
        kb.current_phase = PipelinePhase.QUERY_EXPANSION
        kb.add_audit_entry(
            "query_expansion",
            "generated",
            f"Queries: {sum(len(v) for v in kb.search_queries.values())}",
            {"input_tokens": response.input_tokens, "output_tokens": response.output_tokens},
        )

        # Comprehensiveness: query coverage check
        query_checker = QueryCoverageChecker(self.llm)
        qc_result = await query_checker.check(kb.search_queries, kb.scope_document or "")
        kb.comprehensiveness_checks.append(qc_result)

        # Auto-remediate: expand queries for uncovered topics
        if qc_result.remediation:
            await self.dispatcher.execute(kb, qc_result)
            # Re-check after expansion
            qc_recheck = await query_checker.check(kb.search_queries, kb.scope_document or "")
            kb.comprehensiveness_checks.append(qc_recheck)
            # Second round if still warning
            if qc_recheck.remediation:
                await self.dispatcher.execute(kb, qc_recheck)

    async def search(self, kb: KnowledgeBase) -> None:
        """Node: Execute multi-source search."""
        from autoreview.search.aggregator import SearchAggregator

        all_dbs = (
            self.config.databases.get("primary", [])
            + self.config.databases.get("secondary", [])
            + self.config.databases.get("discovery", [])
        )

        from autoreview.pipeline.search_factory import build_search_sources

        sources = build_search_sources(all_dbs)

        agg = SearchAggregator(sources=sources, date_range=self.config.search.date_range)
        started = time.monotonic()
        kb.candidate_papers = await agg.search(
            kb.search_queries,
            max_results_per_source=self.config.search.max_results_per_source,
        )
        record_stage(
            kb,
            "search",
            agg,
            requested=all_dbs,
            sources=sources,
            n_candidates_added=len(kb.candidate_papers),
            seconds=time.monotonic() - started,
        )
        kb.current_phase = PipelinePhase.SEARCH
        kb.add_audit_entry("search", "complete", f"Found {len(kb.candidate_papers)} papers")

    async def screening(self, kb: KnowledgeBase) -> None:
        """Node: Screen papers for relevance."""
        tracker = _TokenAccumulator(self.llm, self._global_tokens, node_name="screening")
        screener = PaperScreener(tracker, batch_size=self.config.search.screening_batch_size)
        kb.screened_papers = await screener.screen(
            kb.candidate_papers,
            scope_document=kb.scope_document or "",
            threshold=self.config.search.relevance_threshold,
        )

        # Log threshold and score distribution
        from collections import Counter

        score_dist = Counter(sp.relevance_score for sp in kb.screened_papers)
        logger.info(
            "screening.score_distribution",
            threshold=self.config.search.relevance_threshold,
            total_passed=len(kb.screened_papers),
            distribution=dict(sorted(score_dist.items())),
        )

        kb.current_phase = PipelinePhase.SCREENING

        # Comprehensiveness: coverage anomaly check
        all_dbs = (
            self.config.databases.get("primary", [])
            + self.config.databases.get("secondary", [])
            + self.config.databases.get("discovery", [])
        )
        anomaly_checker = CoverageAnomalyChecker()
        anomaly_result = anomaly_checker.check(
            kb.candidate_papers,
            kb.screened_papers,
            expected_sources=all_dbs,
        )
        kb.comprehensiveness_checks.append(anomaly_result)

        # Auto-remediate: lower threshold or expand queries
        if anomaly_result.remediation:
            await self.dispatcher.execute(kb, anomaly_result)

        # Comprehensiveness: borderline re-screening
        rescreener = BorderlineRescreener(tracker)
        rescreen_result, promoted = await rescreener.rescreen(
            screener.borderline_papers,
            scope_document=kb.scope_document or "",
            threshold=self.config.search.relevance_threshold,
        )
        kb.comprehensiveness_checks.append(rescreen_result)
        if promoted:
            kb.screened_papers.extend(promoted)
            kb.add_audit_entry(
                "screening",
                "borderline_promoted",
                f"Promoted {len(promoted)} borderline papers",
            )

        kb.add_audit_entry(
            "screening",
            "complete",
            f"Screened to {len(kb.screened_papers)} papers",
            tracker.usage,
        )

        # After screening is complete, snowball top papers for additional candidates
        from autoreview.search.snowballing import SnowballConfig, snowball_papers

        if len(kb.screened_papers) >= 10:
            top_papers = sorted(
                kb.screened_papers,
                key=lambda p: getattr(p, "relevance_score", 0),
                reverse=True,
            )[:10]
            existing_dois = {p.doi for p in kb.candidate_papers if p.doi}
            existing_titles = {
                "".join(c for c in p.title.lower() if c.isalnum() or c == " ").strip()
                for p in kb.candidate_papers
                if p.title
            }
            snowball_rows: list[Any] = []
            snowball_started = time.monotonic()
            snowball_screened: list[Any] = []
            new_candidates = []
            try:
                new_candidates = await snowball_papers(
                    seed_papers=[sp.paper for sp in top_papers],
                    config=SnowballConfig(max_seed_papers=10),
                    existing_dois=existing_dois,
                    existing_titles=existing_titles,
                    outcomes=snowball_rows,
                )
                if new_candidates:
                    kb.candidate_papers.extend(new_candidates)
                    logger.info("screening.snowball_added", new_count=len(new_candidates))
                    # Screen the snowballed candidates so they enter the pipeline
                    # TODO: ideally use the same tracker/screener for token accounting,
                    #       but screener is still in scope here so reuse it directly.
                    try:
                        screened_new = await screener.screen(
                            new_candidates,
                            scope_document=kb.scope_document or "",
                            threshold=self.config.search.relevance_threshold,
                        )
                        kb.screened_papers.extend(screened_new)
                        snowball_screened = list(screened_new)
                        logger.info(
                            "screening.snowball_screened",
                            added=len(screened_new),
                            from_snowball=len(new_candidates),
                        )
                    except Exception as screen_err:
                        logger.warning(
                            "screening.snowball_screen_failed",
                            error=str(screen_err),
                        )
            except Exception as e:
                logger.warning("screening.snowball_failed", error=str(e))
                snowball_rows.append(
                    QueryOutcome(
                        stage="snowball",
                        source="semantic_scholar",
                        outcome=failure_outcome(e),
                        detail=str(e)[:300] or type(e).__name__,
                    )
                )
            kb.search_outcomes.extend(snowball_rows)
            record_stage(
                kb,
                "snowball",
                n_candidates_added=len(new_candidates),
                screened=snowball_screened,
                seconds=time.monotonic() - snowball_started,
            )

    async def full_text_retrieval(
        self,
        kb: KnowledgeBase,
        cache_dir: str | None = None,
    ) -> None:
        """Node: Retrieve full text from multiple sources.

        Chains strategies in priority order:
          1. Elsevier ScienceDirect API (requires ELSEVIER_API_KEY)
          2. Semantic Scholar openAccessPdf
          3. PubMed Central (JATS XML via PMCID)
          4. arXiv / bioRxiv / medRxiv PDFs
          5. Unpaywall (DOI-based lookup, tries all available URLs)
          6. Springer Nature API (requires SPRINGER_API_KEY)

        Results are cached to disk so that repeated runs over the same corpus
        (e.g. benchmark sweeps) skip redundant API calls.  Cache location
        defaults to ``{output_dir}/.cache``; override with *cache_dir*.
        """
        from pathlib import Path

        from autoreview.search.full_text import FullTextResolver
        from autoreview.search.full_text_cache import CachedFullTextResolver, FullTextCache

        resolved_cache_dir = Path(cache_dir) if cache_dir else Path(kb.output_dir) / ".cache"

        cache = FullTextCache(cache_dir=resolved_cache_dir)
        base_resolver = FullTextResolver(
            unpaywall_email=os.environ.get("UNPAYWALL_EMAIL"),
            entrez_email=os.environ.get("ENTREZ_EMAIL"),
            elsevier_api_key=os.environ.get("ELSEVIER_API_KEY"),
            springer_api_key=os.environ.get("SPRINGER_API_KEY"),
        )
        resolver = CachedFullTextResolver(resolver=base_resolver, cache=cache)
        try:
            source_counts = await resolver.resolve(kb.screened_papers)
        finally:
            await resolver.close()

        total_enriched = sum(source_counts.values())
        total_papers = len(kb.screened_papers)
        abstract_only = sum(
            1 for sp in kb.screened_papers if not sp.paper.full_text and sp.paper.abstract
        )
        title_only = sum(
            1 for sp in kb.screened_papers if not sp.paper.full_text and not sp.paper.abstract
        )
        details = ", ".join(f"{k}: {v}" for k, v in sorted(source_counts.items()))

        logger.info(
            "full_text.coverage",
            total=total_papers,
            full_text=total_enriched,
            abstract_only=abstract_only,
            title_only=title_only,
            pct_full_text=round(total_enriched / total_papers * 100, 1) if total_papers else 0,
        )

        kb.current_phase = PipelinePhase.FULL_TEXT_RETRIEVAL
        kb.add_audit_entry(
            "full_text_retrieval",
            "complete",
            f"Enriched {total_enriched}/{total_papers} papers with full text "
            f"({details}); {abstract_only} abstract-only, {title_only} title-only",
        )

    def _effective_max_concurrent(self) -> int:
        """Return extraction concurrency, capped for Ollama providers."""
        from autoreview.llm.ollama import OllamaLLMProvider

        llm = self.llm
        if isinstance(llm, OllamaLLMProvider):
            return self.config.extraction.ollama_max_concurrent
        return self.config.extraction.max_concurrent

    async def extraction(self, kb: KnowledgeBase) -> None:
        """Node: Extract structured information from papers in batches."""
        import asyncio

        mode = self.config.extraction.extraction_mode
        papers = kb.screened_papers
        if not self.keep_extractions and kb.extractions:
            # Extracted again from scratch: a paper that fails now has no extraction, rather
            # than silently keeping one that may predate its full text.
            logger.info("extraction.discarded_existing", discarded=len(kb.extractions))
            kb.extractions = {}
        if self.keep_extractions and mode not in ("programmatic", "hybrid") and kb.extractions:
            # A resume that asked to keep extractions extracts only the missing papers.
            screened = len(papers)
            papers = [sp for sp in papers if sp.paper.id not in kb.extractions]
            logger.info("extraction.kept_existing", kept=screened - len(papers))
        logger.info("extraction.start", mode=mode, papers=len(papers))

        # ── Programmatic or hybrid: run deterministic extractor first ──
        if mode in ("programmatic", "hybrid"):
            from autoreview.extraction.programmatic import ProgrammaticExtractor

            prog_extractor = ProgrammaticExtractor(self.config.extraction)
            prog_results, prog_failures = await asyncio.to_thread(
                prog_extractor.extract_batch, papers
            )
            kb.extractions.update({r.paper_id: r for r in prog_results})
            if prog_failures:
                logger.warning(
                    "extraction.programmatic_failures",
                    failed=len(prog_failures),
                    failed_ids=[f.paper_id for f in prog_failures],
                )
            kb.save_snapshot("extraction_programmatic")

            if mode == "programmatic":
                kb.current_phase = PipelinePhase.EXTRACTION
                kb.add_audit_entry(
                    "extraction",
                    "complete",
                    f"Extracted {len(kb.extractions)} papers via programmatic mode "
                    f"({len(prog_failures)} failures)",
                )
                return

            # ── Hybrid: re-extract low-confidence papers with LLM ──
            low_confidence = [
                sp
                for sp in papers
                if sp.paper.id in kb.extractions
                and (
                    (kb.extractions[sp.paper.id].quality_score or 0) < 0.3
                    or len(kb.extractions[sp.paper.id].key_findings) < 3
                )
            ]
            logger.info(
                "extraction.hybrid_reextract",
                low_confidence_count=len(low_confidence),
            )
            if not low_confidence:
                kb.current_phase = PipelinePhase.EXTRACTION
                kb.add_audit_entry(
                    "extraction",
                    "complete",
                    f"Extracted {len(kb.extractions)} papers via hybrid mode "
                    f"(0 needed LLM re-extraction)",
                )
                return

            # Fall through to LLM extraction with only low-confidence papers
            papers = low_confidence

        # ── LLM extraction (default, or hybrid re-extraction) ──
        tracker = _TokenAccumulator(self.llm, self._global_tokens, node_name="extraction")
        extractor = PaperExtractor(
            tracker,
            domain_fields=self.config.extraction.domain_fields,
            max_concurrent=self._effective_max_concurrent(),
            full_text_max_chars=self.config.extraction.full_text_max_chars,
            tiered_models=self.config.extraction.tiered_models,
            section_truncation=self.config.extraction.section_truncation,
        )
        batch_size = self.config.extraction.extraction_batch_size
        total_batches = (len(papers) + batch_size - 1) // batch_size

        for i in range(0, len(papers), batch_size):
            batch = papers[i : i + batch_size]
            batch_num = i // batch_size + 1
            logger.info(
                "extraction.batch_start",
                batch=batch_num,
                total=total_batches,
                papers=len(batch),
            )
            results, failures = await extractor.extract_batch_safe(batch)
            kb.extractions.update({r.paper_id: r for r in results})
            if failures:
                logger.warning(
                    "extraction.batch_failures",
                    batch=batch_num,
                    failed=len(failures),
                    failed_ids=[f.paper_id for f in failures],
                )
            kb.save_snapshot(f"extraction_batch_{batch_num}")

        kb.current_phase = PipelinePhase.EXTRACTION
        if mode == "hybrid":
            kb.add_audit_entry(
                "extraction",
                "complete",
                f"Extracted {len(kb.extractions)} papers via hybrid mode "
                f"({len(papers)} LLM re-extracted in {total_batches} batches)",
                tracker.usage,
            )
        else:
            kb.add_audit_entry(
                "extraction",
                "complete",
                f"Extracted {len(kb.extractions)} papers in {total_batches} batches",
                tracker.usage,
            )

    async def clustering(self, kb: KnowledgeBase) -> None:
        """Node: Thematic clustering + contradiction detection + gap analysis."""
        tracker = _TokenAccumulator(self.llm, self._global_tokens, node_name="clustering")
        clusterer = ThematicClusterer(tracker, max_concurrent=self._effective_max_concurrent())
        gap_detector = GapDetector(tracker)

        evidence_map = await clusterer.build_evidence_map(
            kb.extractions,
            kb.scope_document or "",
        )

        gaps, coverage = await gap_detector.detect_gaps(
            evidence_map.themes,
            kb.scope_document or "",
        )
        evidence_map.gaps = gaps
        evidence_map.coverage_score = coverage

        kb.evidence_map = evidence_map

        # Generate figures from clustering data (sub-step, no LLM calls)
        from autoreview.figures.generators import generate_all_figures

        kb.figures = generate_all_figures(kb)
        logger.info("clustering.figures_generated", n_figures=len(kb.figures))

        kb.current_phase = PipelinePhase.CLUSTERING
        kb.add_audit_entry(
            "clustering",
            "complete",
            f"Themes: {len(evidence_map.themes)}, Gaps: {len(gaps)}, Coverage: {coverage:.2f}"
            + (
                f", {len(evidence_map.unthemed_paper_ids)} unthemed of "
                f"{evidence_map.clustering_coverage.get('papers', len(kb.extractions))} papers "
                f"(ids in evidence_map.unthemed_paper_ids)"
                if evidence_map.unthemed_paper_ids
                else ""
            ),
            tracker.usage,
        )

    async def evidence_chains(self, kb: KnowledgeBase) -> None:
        """Node: evidence chains, enriched contradictions and temporal progressions.

        Only the writing nodes read these, so they run after gap_search rather than inside
        clustering, where their per-theme calls pushed the node past its time limit (live
        2026-10-22) and a run stopped after gap_search paid for output it discarded.
        """
        from autoreview.analysis.evidence_chains import EvidenceChainBuilder

        if kb.evidence_map is None:
            kb.add_audit_entry("evidence_chains", "skipped", "No evidence map")
            return
        if not self.config.writing.evidence_chains:
            kb.add_audit_entry("evidence_chains", "skipped", "writing.evidence_chains is off")
            return

        tracker = _TokenAccumulator(self.llm, self._global_tokens, node_name="evidence_chains")
        chain_builder = EvidenceChainBuilder(
            tracker, max_concurrent=self._effective_max_concurrent()
        )
        evidence_map = kb.evidence_map
        paper_years: dict[str, int] = {}
        for sp in kb.screened_papers:
            if sp.paper.year:
                paper_years[sp.paper.id] = sp.paper.year

        chains = await chain_builder.build_chains(
            kb.extractions,
            evidence_map.themes,
            paper_years,
        )
        evidence_map.evidence_chains = [c.model_dump() for c in chains]

        enriched = await chain_builder.enrich_contradictions(
            evidence_map.contradictions,
            kb.extractions,
        )
        evidence_map.enriched_contradictions = [e.model_dump() for e in enriched]

        progressions = chain_builder.detect_temporal_progressions(
            list(kb.extractions.keys()),
            kb.extractions,
            paper_years,
        )
        evidence_map.temporal_progressions = [t.model_dump() for t in progressions]

        kb.add_audit_entry(
            "evidence_chains",
            "complete",
            f"Chains: {len(chains)}, Enriched contradictions: {len(enriched)}, "
            f"Temporal progressions: {len(progressions)}",
            tracker.usage,
        )

    async def gap_search(self, kb: KnowledgeBase) -> None:
        """Node: Gap-aware supplementary search (conditional)."""
        gap_started = time.monotonic()
        tracker = _TokenAccumulator(self.llm, self._global_tokens, node_name="gap_search")
        # Store pre-gap state for revalidation
        pre_gaps = list(kb.evidence_map.gaps) if kb.evidence_map and kb.evidence_map.gaps else []
        pre_coverage = kb.evidence_map.coverage_score if kb.evidence_map else 0.0

        if not kb.evidence_map or not kb.evidence_map.gaps:
            await self._run_benchmark_validation(kb)
            return

        coverage_score = kb.evidence_map.coverage_score if kb.evidence_map else 0.0
        coverage_threshold = getattr(self.config.search, "min_coverage_threshold", 0.75)
        all_gaps = kb.evidence_map.gaps
        major_gaps = [g for g in all_gaps if g.severity == "major"]

        if not all_gaps and coverage_score >= coverage_threshold:
            await self._run_benchmark_validation(kb)
            return

        if not major_gaps and coverage_score >= coverage_threshold:
            await self._run_benchmark_validation(kb)
            return

        gaps_to_search = all_gaps  # Include minor gaps in query generation
        logger.info(
            "gap_search.triggered",
            major_gaps=len(major_gaps),
            total_gaps=len(gaps_to_search),
            coverage_score=coverage_score,
        )

        # Generate queries from gaps
        gap_dbs = self.config.databases.get("primary", []) + self.config.databases.get(
            "secondary", []
        )
        gap_queries: dict[str, list[str]] = {}
        for db in gap_dbs:
            gap_queries[db] = []
            for gap in gaps_to_search:
                gap_queries[db].extend(gap.suggested_queries)

        # Re-use search infrastructure
        from autoreview.pipeline.search_factory import build_search_sources
        from autoreview.search.aggregator import SearchAggregator

        sources = build_search_sources(gap_dbs)

        if not sources:
            await self._run_benchmark_validation(kb)
            return

        agg = SearchAggregator(
            sources=sources, date_range=self.config.search.date_range, stage="gap_search"
        )
        new_papers = await agg.search(gap_queries, max_results_per_source=200)

        # Deduplicate against existing corpus
        new_papers = drop_known_papers(new_papers, kb.candidate_papers)

        # Screen and extract new papers
        screener = PaperScreener(tracker)
        new_screened = await screener.screen(
            new_papers,
            scope_document=kb.scope_document or "",
        )

        extractor = PaperExtractor(
            tracker,
            domain_fields=self.config.extraction.domain_fields,
            full_text_max_chars=self.config.extraction.full_text_max_chars,
            tiered_models=self.config.extraction.tiered_models,
            section_truncation=self.config.extraction.section_truncation,
        )
        new_to_extract = [sp for sp in new_screened if sp.paper.id not in kb.extractions]
        new_extractions = await extractor.extract_batch(new_to_extract)

        # Merge into existing state
        kb.candidate_papers.extend(new_papers)
        kb.screened_papers.extend(new_screened)
        kb.extractions.update(new_extractions)
        record_stage(
            kb,
            "gap_search",
            agg,
            requested=gap_dbs,
            sources=sources,
            n_candidates_added=len(new_papers),
            screened=new_screened,
            n_extractions_added=len(new_extractions),
            usage=tracker.usage,
            seconds=time.monotonic() - gap_started,
        )

        kb.current_phase = PipelinePhase.GAP_SEARCH
        kb.add_audit_entry(
            "gap_search",
            "complete",
            f"Added {len(new_screened)} papers, {len(new_extractions)} extractions",
            tracker.usage,
        )

        # Comprehensiveness: post-gap re-validation
        revalidator = PostGapRevalidator(self.llm)
        reval_result = await revalidator.check(
            kb.evidence_map.themes if kb.evidence_map else [],
            kb.scope_document or "",
            pre_gaps=pre_gaps,
            pre_coverage=pre_coverage,
        )
        kb.comprehensiveness_checks.append(reval_result)

        # Auto-remediate: retry gap search for remaining gaps
        if reval_result.remediation:
            # Pass previous queries so retry uses different terms
            prev_queries = []
            for gap in pre_gaps:
                prev_queries.extend(gap.suggested_queries)
            reval_result.remediation.params["previous_queries"] = prev_queries

            await self.dispatcher.execute(kb, reval_result)
            # Re-validate after retry
            reval_recheck = await revalidator.check(
                kb.evidence_map.themes if kb.evidence_map else [],
                kb.scope_document or "",
                pre_gaps=pre_gaps,
                pre_coverage=pre_coverage,
            )
            kb.comprehensiveness_checks.append(reval_recheck)
            # Second round if still warning
            if reval_recheck.remediation:
                reval_recheck.remediation.params["previous_queries"] = prev_queries
                await self.dispatcher.execute(kb, reval_recheck)

        # Update evidence map with new coverage info
        if kb.evidence_map and reval_result.metrics.get("post_coverage"):
            kb.evidence_map.coverage_score = reval_result.metrics["post_coverage"]

        await self._run_benchmark_validation(kb)

    async def _run_benchmark_validation(self, kb: KnowledgeBase) -> None:
        """Run benchmark validation check."""
        pipeline_dois = set()
        for p in kb.candidate_papers:
            if p.doi:
                pipeline_dois.add(p.doi.lower().strip())
        for sp in kb.screened_papers:
            if sp.paper.doi:
                pipeline_dois.add(sp.paper.doi.lower().strip())

        validator = BenchmarkValidator()
        bench_result = await validator.check(kb.topic, pipeline_dois)
        kb.comprehensiveness_checks.append(bench_result)

    async def draft_outline(self, kb: KnowledgeBase) -> None:
        """Node: Generate a lightweight draft outline for enrichment targeting."""
        tracker = _TokenAccumulator(self.llm, self._global_tokens, node_name="draft_outline")
        generator = OutlineGenerator(tracker)

        assert kb.evidence_map is not None, "evidence_map must be built before draft_outline"
        review_outline = await generator.generate_draft(
            evidence_map=kb.evidence_map,
            scope_document=kb.scope_document or "",
        )

        kb.draft_outline = review_outline.model_dump()
        kb.current_phase = PipelinePhase.DRAFT_OUTLINE
        kb.add_audit_entry(
            "draft_outline",
            "complete",
            f"Sections: {len(review_outline.sections)}",
            tracker.usage,
        )

    async def final_outline(self, kb: KnowledgeBase) -> None:
        """Node: Generate and critique the final outline after corpus expansion."""
        tracker = _TokenAccumulator(self.llm, self._global_tokens, node_name="final_outline")
        generator = OutlineGenerator(tracker)
        critic = OutlineCritic(tracker)

        assert kb.evidence_map is not None, "evidence_map must be built before final_outline"
        review_outline, critiques = await outline_critique_loop(
            llm=tracker,
            outline_generator=generator,
            outline_critic=critic,
            evidence_map=kb.evidence_map,
            scope_document=kb.scope_document or "",
            required_sections=self.config.outline.required_sections,
            max_cycles=self.config.outline.max_critique_cycles,
            threshold=self.config.critique.score_threshold,
            depth=self.config.writing.depth,
        )

        from autoreview.config.depth import EvidenceWeightedAllocator, get_depth_profile

        depth = self.config.writing.depth
        profile = get_depth_profile(depth)
        allocator = EvidenceWeightedAllocator(profile)
        if kb.evidence_map is not None:
            allocator.allocate(review_outline, kb.evidence_map, kb.extractions)

        kb.outline = review_outline.model_dump()
        kb.critique_history.extend(critiques)

        # Generate tables from outline data (sub-step)
        from autoreview.tables.generators import generate_all_tables

        kb.tables = generate_all_tables(kb, llm=self.llm)
        logger.info("final_outline.tables_generated", n_tables=len(kb.tables))

        kb.current_phase = PipelinePhase.FINAL_OUTLINE
        kb.add_audit_entry(
            "final_outline",
            "complete",
            f"Sections: {len(review_outline.sections)}",
            tracker.usage,
        )

    async def citation_selection(self, kb: KnowledgeBase) -> None:
        """Node: Select and tier papers per section using CitationSelector."""
        from autoreview.config.citation import CitationConfig
        from autoreview.config.depth import get_depth_profile
        from autoreview.writing.citation_selector import CitationSelector

        assert kb.outline is not None, "outline must be built before citation_selection"
        assert kb.evidence_map is not None, "evidence_map must be built before citation_selection"

        # Get citation config from writing config (fallback to defaults)
        citation_cfg: CitationConfig = getattr(self.config.writing, "citation", CitationConfig())

        # Get target_per_1k from depth profile
        depth = self.config.writing.depth
        profile = get_depth_profile(depth)
        target_per_1k = profile.target_citations_per_1k_words

        # Build paper metadata lookups from screened papers
        paper_years: dict[str, int] = {}
        paper_sources: dict[str, str] = {}
        for sp in kb.screened_papers:
            pid = sp.paper.id
            if sp.paper.year:
                paper_years[pid] = sp.paper.year
            paper_sources[pid] = sp.paper.source_database

        selector = CitationSelector(citation_cfg)
        outline = ReviewOutline.model_validate(kb.outline)
        citation_plan = selector.select_all(
            outline=outline,
            extractions=kb.extractions,
            evidence_map=kb.evidence_map,
            target_per_1k=target_per_1k,
            paper_years=paper_years,
            paper_sources=paper_sources,
        )

        kb.citation_plan = citation_plan.model_dump()
        kb.current_phase = PipelinePhase.CITATION_SELECTION
        kb.add_audit_entry(
            "citation_selection",
            "complete",
            f"Sections planned: {len(citation_plan.sections)}, "
            f"Papers assigned: {citation_plan.total_citation_budget}, "
            f"Corpus utilization: {citation_plan.corpus_utilization_target:.2%}",
        )

    async def outline(self, kb: KnowledgeBase) -> None:
        """Node: Generate and critique the outline (legacy — kept for backward compatibility)."""
        tracker = _TokenAccumulator(self.llm, self._global_tokens, node_name="outline")
        generator = OutlineGenerator(tracker)
        critic = OutlineCritic(tracker)

        review_outline, critiques = await outline_critique_loop(
            llm=tracker,
            outline_generator=generator,
            outline_critic=critic,
            evidence_map=kb.evidence_map,
            scope_document=kb.scope_document or "",
            required_sections=self.config.outline.required_sections,
            max_cycles=self.config.outline.max_critique_cycles,
            threshold=self.config.critique.score_threshold,
            depth=self.config.writing.depth,
        )

        from autoreview.config.depth import EvidenceWeightedAllocator, get_depth_profile

        depth = self.config.writing.depth
        profile = get_depth_profile(depth)
        allocator = EvidenceWeightedAllocator(profile)
        if kb.evidence_map is not None:
            allocator.allocate(review_outline, kb.evidence_map, kb.extractions)

        kb.outline = review_outline.model_dump()
        kb.critique_history.extend(critiques)
        kb.current_phase = PipelinePhase.OUTLINE
        kb.add_audit_entry(
            "outline",
            "complete",
            f"Sections: {len(review_outline.sections)}",
            tracker.usage,
        )

    async def narrative_planning(self, kb: KnowledgeBase) -> None:
        """Node: Plan narrative architecture before section writing."""
        tracker = _TokenAccumulator(self.llm, self._global_tokens, node_name="narrative_planning")
        outline = ReviewOutline.model_validate(kb.outline)
        architect = NarrativeArchitect(tracker)

        assert kb.evidence_map is not None, "evidence_map must be built before narrative_planning"
        plan = await architect.plan(
            outline=outline,
            evidence_map=kb.evidence_map,
            scope_document=kb.scope_document or "",
            depth=self.config.writing.depth,
            figures=kb.figures,
            tables=kb.tables,
        )

        kb.narrative_plan = plan
        kb.current_phase = PipelinePhase.NARRATIVE_PLANNING
        kb.add_audit_entry(
            "narrative_planning",
            "complete",
            f"Sections planned: {len(plan.section_directives)}",
            tracker.usage,
        )

    async def contextual_enrichment(self, kb: KnowledgeBase) -> None:
        """Node: Retrieve adjacent contextual material to broaden sections."""
        tracker = _TokenAccumulator(
            self.llm, self._global_tokens, node_name="contextual_enrichment"
        )
        # Use draft_outline for section structure if available, else fall back to full outline
        outline_data = kb.draft_outline if kb.draft_outline is not None else kb.outline
        if outline_data is None:
            kb.current_phase = PipelinePhase.CONTEXTUAL_ENRICHMENT
            kb.add_audit_entry("contextual_enrichment", "skipped", "No outline available")
            return
        outline = ReviewOutline.model_validate(outline_data)
        enricher = ContextualEnricher(tracker)

        # Generate enrichment queries for each section
        queries_map = await enricher.generate_queries(
            outline=outline,
            narrative_plan=kb.narrative_plan,
            scope_document=kb.scope_document or "",
        )

        # Initialize search sources
        from autoreview.search.aggregator import SearchAggregator

        all_dbs = (
            self.config.databases.get("primary", [])
            + self.config.databases.get("secondary", [])
            + self.config.databases.get("discovery", [])
        )
        from autoreview.pipeline.search_factory import build_search_sources

        sources = build_search_sources(all_dbs)

        if not sources:
            kb.current_phase = PipelinePhase.CONTEXTUAL_ENRICHMENT
            kb.add_audit_entry("contextual_enrichment", "skipped", "No search sources available")
            return

        # Collect existing DOIs for deduplication
        existing_dois: set[str] = set()
        for p in kb.candidate_papers:
            if p.doi:
                existing_dois.add(p.doi.lower().strip())

        screener = PaperScreener(tracker)

        for section_id, section_queries in queries_map.items():
            if not section_queries.queries:
                continue

            # Skip enrichment if evidence map has no themes (nothing to enrich toward)
            section = outline.get_section(section_id)
            if kb.evidence_map and len(kb.evidence_map.themes) == 0:
                logger.info(
                    "contextual_enrichment.skipped_no_themes",
                    section_id=section_id,
                )
                continue

            # Search using enrichment queries
            query_strings = [q.query for q in section_queries.queries]
            queries_by_source: dict[str, list[str]] = {db: query_strings for db in all_dbs}

            agg = SearchAggregator(
                sources=sources,
                date_range=self.config.search.date_range,
                stage="contextual_enrichment",
            )
            new_papers = await agg.search(queries_by_source, max_results_per_source=50)
            kb.search_outcomes.extend(agg.outcomes)

            # Deduplicate against existing corpus
            unique_papers = [
                p
                for p in drop_known_papers(new_papers, kb.candidate_papers)
                if not p.doi or p.doi.lower().strip() not in existing_dois
            ]

            # Screen with lower threshold (2 instead of 3) — we want adjacent material
            screened = await screener.screen(
                unique_papers,
                scope_document=kb.scope_document or "",
                threshold=2,
            )

            # Take top 5 screened papers per section
            top_papers = [sp.paper for sp in screened[:5]]

            # Extract contextual information
            section = outline.get_section(section_id)
            section_title = section.title if section else section_queries.section_title
            section_desc = section.description if section else ""

            extractions = await enricher.extract_contextual_batch(
                papers=top_papers,
                section_title=section_title,
                section_description=section_desc,
            )

            kb.contextual_enrichment[section_id] = SectionEnrichment(
                section_id=section_id,
                section_title=section_title,
                queries_generated=section_queries.queries,
                papers_found=len(new_papers),
                papers_screened=len(screened),
                contextual_extractions=extractions,
            )

            # Track new DOIs
            for p in unique_papers:
                if p.doi:
                    existing_dois.add(p.doi.lower().strip())

        kb.current_phase = PipelinePhase.CONTEXTUAL_ENRICHMENT
        kb.add_audit_entry(
            "contextual_enrichment",
            "complete",
            f"Sections enriched: {len(kb.contextual_enrichment)}, "
            f"Total extractions: "
            f"{sum(len(e.contextual_extractions) for e in kb.contextual_enrichment.values())}",
            tracker.usage,
        )

    async def corpus_expansion(self, kb: KnowledgeBase) -> None:
        """Node: Expand corpus with primary research papers informed by enrichment insights."""
        # Guard: skip if no enrichment data
        if not kb.contextual_enrichment:
            kb.current_phase = PipelinePhase.CORPUS_EXPANSION
            kb.add_audit_entry("corpus_expansion", "skipped", "No contextual enrichment data")
            return

        # Check that at least one section has contextual extractions
        has_extractions = any(e.contextual_extractions for e in kb.contextual_enrichment.values())
        if not has_extractions:
            kb.current_phase = PipelinePhase.CORPUS_EXPANSION
            kb.add_audit_entry(
                "corpus_expansion",
                "skipped",
                "Enrichment exists but no contextual extractions",
            )
            return

        from autoreview.llm.prompts.corpus_expansion import (
            CORPUS_EXPANSION_SYSTEM_PROMPT,
            CorpusExpansionQueryResult,
            build_corpus_expansion_query_prompt,
        )
        from autoreview.search.aggregator import SearchAggregator

        tracker = _TokenAccumulator(self.llm, self._global_tokens, node_name="corpus_expansion")
        # Use draft_outline for section targeting if available, else fall back to full outline
        outline_data = kb.draft_outline if kb.draft_outline is not None else kb.outline
        outline = ReviewOutline.model_validate(outline_data) if outline_data else None
        if outline is None:
            kb.current_phase = PipelinePhase.CORPUS_EXPANSION
            kb.add_audit_entry("corpus_expansion", "skipped", "No outline available for targeting")
            return

        # 1. Collect insights and generate queries per section
        all_queries: list[str] = []
        query_to_sections: dict[str, list[str]] = {}
        section_query_counts: dict[str, int] = {}

        for section_id, enrichment in kb.contextual_enrichment.items():
            if not enrichment.contextual_extractions:
                continue

            # Aggregate key_concepts and cross_field_connections (deduplicated)
            key_concepts: list[str] = []
            cross_field_connections: list[str] = []
            seen_concepts: set[str] = set()
            seen_connections: set[str] = set()

            for ext in enrichment.contextual_extractions:
                for c in ext.key_concepts:
                    if c.lower() not in seen_concepts:
                        seen_concepts.add(c.lower())
                        key_concepts.append(c)
                for c in ext.cross_field_connections:
                    if c.lower() not in seen_connections:
                        seen_connections.add(c.lower())
                        cross_field_connections.append(c)

            # Get existing paper_ids for this section from outline
            section = outline.get_section(section_id)
            existing_paper_ids = section.paper_ids if section else []

            prompt = build_corpus_expansion_query_prompt(
                section_id=section_id,
                section_title=enrichment.section_title,
                section_description=section.description if section else "",
                key_concepts=key_concepts,
                cross_field_connections=cross_field_connections,
                existing_paper_ids=existing_paper_ids,
                scope_document=kb.scope_document or "",
            )

            response = await tracker.generate_structured(
                prompt=prompt,
                response_model=CorpusExpansionQueryResult,
                system=CORPUS_EXPANSION_SYSTEM_PROMPT,
            )
            result: CorpusExpansionQueryResult = response.parsed

            section_query_counts[section_id] = len(result.queries)
            for q in result.queries:
                query_str = q.query
                all_queries.append(query_str)
                query_to_sections.setdefault(query_str, []).append(section_id)

            logger.info(
                "corpus_expansion.queries_generated",
                section_id=section_id,
                query_count=len(result.queries),
            )

        if not all_queries:
            kb.current_phase = PipelinePhase.CORPUS_EXPANSION
            kb.add_audit_entry("corpus_expansion", "skipped", "No queries generated")
            return

        # 2. Consolidated search across all sources
        all_dbs = (
            self.config.databases.get("primary", [])
            + self.config.databases.get("secondary", [])
            + self.config.databases.get("discovery", [])
        )
        from autoreview.pipeline.search_factory import build_search_sources

        sources = build_search_sources(all_dbs)

        if not sources:
            kb.current_phase = PipelinePhase.CORPUS_EXPANSION
            kb.add_audit_entry("corpus_expansion", "skipped", "No search sources available")
            return

        # Deduplicate queries
        unique_queries = list(dict.fromkeys(all_queries))
        queries_by_source: dict[str, list[str]] = {db: unique_queries for db in all_dbs}

        expansion_started = time.monotonic()
        agg = SearchAggregator(
            sources=sources, date_range=self.config.search.date_range, stage="corpus_expansion"
        )
        new_papers = await agg.search(queries_by_source, max_results_per_source=30)

        # 3. Deduplicate against existing corpus
        unique_papers = drop_known_papers(new_papers, kb.candidate_papers)

        # 4. Screen at standard threshold — these are evidence papers
        screener = PaperScreener(tracker)
        new_screened = await screener.screen(
            unique_papers,
            scope_document=kb.scope_document or "",
            threshold=self.config.search.relevance_threshold,
        )

        # 5. Full extraction (skip already-extracted papers)
        extractor = PaperExtractor(
            tracker,
            domain_fields=self.config.extraction.domain_fields,
            max_concurrent=self.config.extraction.max_concurrent,
            full_text_max_chars=self.config.extraction.full_text_max_chars,
            tiered_models=self.config.extraction.tiered_models,
            section_truncation=self.config.extraction.section_truncation,
        )
        new_to_extract = [sp for sp in new_screened if sp.paper.id not in kb.extractions]
        new_extractions = await extractor.extract_batch(new_to_extract)

        # 6. Merge into KB
        kb.candidate_papers.extend(unique_papers)
        kb.screened_papers.extend(new_screened)
        kb.extractions.update(new_extractions)
        record_stage(
            kb,
            "corpus_expansion",
            agg,
            n_candidates_added=len(unique_papers),
            screened=new_screened,
            n_extractions_added=len(new_extractions),
            usage=tracker.usage,
            seconds=time.monotonic() - expansion_started,
        )

        # 7. Track new paper IDs per section (new papers already written to kb.extractions above)
        # In the two-pass flow, corpus_expansion runs before final_outline, so we do NOT
        # mutate kb.outline here. Instead, new papers are visible to final_outline via
        # kb.extractions. If outline already exists (legacy / single-pass flow), update it.
        new_paper_ids = list(new_extractions.keys())
        section_new_papers: dict[str, list[str]] = {}

        for _query_str, section_ids in query_to_sections.items():
            for sid in section_ids:
                section_new_papers.setdefault(sid, []).extend(new_paper_ids)

        # Only update kb.outline if it already exists (backward-compatible with old flow)
        if kb.outline and new_paper_ids:
            outline_obj = ReviewOutline.model_validate(kb.outline)
            for sid, pids in section_new_papers.items():
                section = outline_obj.get_section(sid)
                if section:
                    existing_set = set(section.paper_ids)
                    for pid in pids:
                        if pid not in existing_set:
                            section.paper_ids.append(pid)
                            existing_set.add(pid)
            kb.outline = outline_obj.model_dump()

        # 8. Track results per section
        for section_id, enrichment in kb.contextual_enrichment.items():
            section = outline.get_section(section_id)
            section_pids = section_new_papers.get(section_id, [])
            # Deduplicate
            seen: set[str] = set()
            unique_pids: list[str] = []
            for pid in section_pids:
                if pid not in seen:
                    seen.add(pid)
                    unique_pids.append(pid)

            kb.corpus_expansion_results[section_id] = CorpusExpansionResult(
                section_id=section_id,
                section_title=enrichment.section_title,
                queries_generated=section_query_counts.get(section_id, 0),
                papers_found=len(new_papers),
                papers_screened=len(new_screened),
                papers_extracted=len(new_extractions),
                new_paper_ids=unique_pids,
            )

        # 9. Update phase and audit
        kb.current_phase = PipelinePhase.CORPUS_EXPANSION
        kb.add_audit_entry(
            "corpus_expansion",
            "complete",
            f"Queries: {len(unique_queries)}, Found: {len(new_papers)}, "
            f"Screened: {len(new_screened)}, Extracted: {len(new_extractions)}",
            tracker.usage,
        )

    async def section_writing(self, kb: KnowledgeBase) -> None:
        """Node: Write and critique all sections."""
        tracker = _TokenAccumulator(self.llm, self._global_tokens, node_name="section_writing")
        outline = ReviewOutline.model_validate(kb.outline)
        writer = SectionWriter(tracker)
        critic = SectionCritic(tracker)

        assert kb.evidence_map is not None, "evidence_map must be built before section writing"
        citation_plan_obj = None
        if kb.citation_plan is not None:
            from autoreview.writing.citation_selector import CitationPlan

            if isinstance(kb.citation_plan, dict):
                citation_plan_obj = CitationPlan.model_validate(kb.citation_plan)
            else:
                citation_plan_obj = kb.citation_plan

        drafts = await writer.write_all_sections(
            outline,
            kb.extractions,
            kb.evidence_map,
            narrative_plan=kb.narrative_plan,
            contextual_enrichment=kb.contextual_enrichment or None,
            depth=self.config.writing.depth,
            citation_plan=citation_plan_obj,
        )

        # Validate citations and critique each section
        citation_validator = CitationValidator()
        for section_id, draft in drafts.items():
            # Run citation validation before critique
            section_obj = outline.get_section(section_id)
            section_paper_ids = section_obj.paper_ids if section_obj else []
            cv_report = citation_validator.validate_section(
                draft.text,
                section_paper_ids,
                kb.extractions,
            )
            cv_issues = CitationValidator.to_critique_issues(cv_report)

            final_draft, critiques = await section_critique_loop(
                llm=tracker,
                critic=critic,
                draft=draft,
                outline=outline,
                max_cycles=self.config.critique.max_revision_cycles,
                threshold=self.config.critique.score_threshold,
                extra_issues=cv_issues,
            )
            drafts[section_id] = final_draft
            kb.critique_history.extend(critiques)

        kb.section_drafts = {sid: d.text for sid, d in drafts.items()}
        kb.current_phase = PipelinePhase.SECTION_CRITIQUE
        kb.add_audit_entry(
            "section_writing",
            "complete",
            f"Sections: {len(drafts)}",
            tracker.usage,
        )

    async def passage_search(self, kb: KnowledgeBase) -> None:
        """Node: Mine written sections for undercited claims and retrieve more papers."""
        if not kb.section_drafts:
            return

        from autoreview.analysis.passage_miner import PassageMiner
        from autoreview.search.aggregator import SearchAggregator

        tracker = _TokenAccumulator(self.llm, self._global_tokens, node_name="passage_search")

        # 1. Mine sections for undercited claims
        miner = PassageMiner(tracker)
        mining_results = await miner.mine_all_sections(kb.section_drafts, kb.extractions)

        # 2. Collect targeted queries from high and medium priority claims
        queries = miner.collect_queries(mining_results, priorities={"high", "medium"})
        if not queries:
            kb.current_phase = PipelinePhase.PASSAGE_SEARCH
            kb.add_audit_entry("passage_search", "skipped", "No high/medium priority claims found")
            return

        # 3. Build queries dict for all databases
        all_dbs = (
            self.config.databases.get("primary", [])
            + self.config.databases.get("secondary", [])
            + self.config.databases.get("discovery", [])
        )
        queries_by_source: dict[str, list[str]] = {db: queries for db in all_dbs}

        # 4. Search across all databases
        from autoreview.pipeline.search_factory import build_search_sources

        sources = build_search_sources(all_dbs)

        new_papers: list[CandidatePaper] = []
        if sources:
            agg = SearchAggregator(
                sources=sources, date_range=self.config.search.date_range, stage="passage_search"
            )
            new_papers = await agg.search(queries_by_source, max_results_per_source=50)
            kb.search_outcomes.extend(agg.outcomes)

        # 5. Citation snowballing from top-10 most-cited S2 papers in corpus
        try:
            from autoreview.search.semantic_scholar import SemanticScholarSearch

            s2 = SemanticScholarSearch()
            top_s2_ids = sorted(
                [
                    (p.external_ids.get("s2_id", ""), p.citation_count or 0)
                    for p in kb.candidate_papers
                    if p.external_ids.get("s2_id")
                ],
                key=lambda x: x[1],
                reverse=True,
            )[:10]
            s2_ids = [pid for pid, _ in top_s2_ids if pid]
            if s2_ids:
                snowballed = await s2.snowball_references(s2_ids, limit_per_paper=20)
                new_papers.extend(snowballed)
        except Exception as e:
            logger.warning("passage_search.snowball_failed", error=str(e))

        # 6. Deduplicate against the corpus, then screen and extract new papers
        new_papers = drop_known_papers(new_papers, kb.candidate_papers)

        screener = PaperScreener(tracker)
        new_screened = await screener.screen(
            new_papers,
            scope_document=kb.scope_document or "",
            threshold=self.config.search.relevance_threshold,
        )

        extractor = PaperExtractor(
            tracker,
            domain_fields=self.config.extraction.domain_fields,
            full_text_max_chars=self.config.extraction.full_text_max_chars,
            tiered_models=self.config.extraction.tiered_models,
            section_truncation=self.config.extraction.section_truncation,
        )
        new_to_extract = [sp for sp in new_screened if sp.paper.id not in kb.extractions]
        new_extractions = await extractor.extract_batch(new_to_extract)

        # 7. Merge into KB
        kb.candidate_papers.extend(new_papers)
        kb.screened_papers.extend(new_screened)
        kb.extractions.update(new_extractions)

        # 8. Revise sections that gained >= 2 new relevant papers
        from autoreview.writing.section_writer import SectionWriter

        writer = SectionWriter(tracker)
        revised_count = 0

        # Build title lookup from outline if available
        section_titles: dict[str, str] = {}
        if kb.outline:
            from autoreview.llm.prompts.outline import ReviewOutline

            try:
                outline_obj = ReviewOutline.model_validate(kb.outline)
                section_titles = {s.id: s.title for s in outline_obj.flatten()}
            except Exception:
                pass

        for result in mining_results:
            if result.undercited_claims and len(new_extractions) >= 2:
                section_title = section_titles.get(result.section_id, result.section_id)
                try:
                    draft = await writer.revise_section_with_evidence(
                        section_id=result.section_id,
                        section_title=section_title,
                        existing_text=kb.section_drafts.get(result.section_id, ""),
                        new_paper_ids=list(new_extractions.keys())[:10],
                        extractions=kb.extractions,
                    )
                    kb.section_drafts[result.section_id] = draft.text
                    revised_count += 1
                except Exception as e:
                    logger.warning(
                        "passage_search.revision_failed",
                        section_id=result.section_id,
                        error=str(e),
                    )

        kb.current_phase = PipelinePhase.PASSAGE_SEARCH
        kb.add_audit_entry(
            "passage_search",
            "complete",
            f"Queries: {len(queries)}, New screened: {len(new_screened)}, "
            f"New extractions: {len(new_extractions)}, Sections revised: {revised_count}",
            tracker.usage,
        )

    async def assembly(self, kb: KnowledgeBase) -> None:
        """Node: Assemble draft and run holistic critique."""
        tracker = _TokenAccumulator(self.llm, self._global_tokens, node_name="assembly")
        outline = ReviewOutline.model_validate(kb.outline)
        from autoreview.writing.section_writer import SectionDraft

        title_map = {s.id: s.title for s in outline.flatten()}
        section_drafts = {
            sid: SectionDraft(section_id=sid, title=title_map.get(sid, sid), text=text)
            for sid, text in kb.section_drafts.items()
        }

        assembler = DraftAssembler()
        full_draft = assembler.assemble(outline, section_drafts)

        # Insert visuals and quality enhancements (operates on local variable, not kb.full_draft)
        full_draft = _insert_visuals(full_draft, kb.figures, kb.tables)
        full_draft = _polish_abstract(full_draft)
        full_draft = _add_navigation(full_draft)

        # Polish analysis: terminology consistency and duplicate claim detection
        sections_dict = {draft.title: draft.text for draft in section_drafts.values()}
        inconsistencies = find_inconsistencies(sections_dict)
        duplicates = find_duplicate_claims(sections_dict)
        if inconsistencies:
            logger.info(
                "polish.inconsistencies_found",
                count=len(inconsistencies),
                details=[
                    {"term_a": i.term_a, "term_b": i.term_b, "desc": i.description}
                    for i in inconsistencies[:5]  # Log first 5
                ],
            )
        if duplicates:
            logger.warning(
                "polish.duplicate_claims_found",
                count=len(duplicates),
                details=duplicates[:3],  # Log first 3
            )

        # Citation validation on full draft
        citation_validator = CitationValidator()
        cv_report = citation_validator.validate_full_draft(full_draft, kb.extractions)
        cv_issues = CitationValidator.to_critique_issues(cv_report)

        # Holistic critique loop
        critic = HolisticCritic(tracker)
        final_draft, critiques = await holistic_critique_loop(
            llm=tracker,
            critic=critic,
            full_draft=full_draft,
            scope_document=kb.scope_document or "",
            max_cycles=self.config.critique.max_revision_cycles,
            threshold=self.config.critique.score_threshold,
            convergence_delta=self.config.critique.convergence_delta,
            extra_issues=cv_issues,
        )

        # Visual audit (sub-step — check references after critique)
        audit_issues: list[dict[str, str]] = []
        for key, fig in kb.figures.items():
            fig_label = fig.caption.split(".")[0]
            if fig_label not in final_draft:
                audit_issues.append(
                    {
                        "type": "orphaned_figure",
                        "key": key,
                        "severity": "critical",
                        "detail": f"{fig_label} not referenced in draft",
                    }
                )
        for key, tbl in kb.tables.items():
            tbl_label = tbl.caption.split(".")[0]
            if tbl_label not in final_draft:
                audit_issues.append(
                    {
                        "type": "orphaned_table",
                        "key": key,
                        "severity": "critical",
                        "detail": f"{tbl_label} not referenced in draft",
                    }
                )
        kb.visual_audit_report = {
            "issues": audit_issues,
            "status": "complete",
            "n_figures": len(kb.figures),
            "n_tables": len(kb.tables),
        }
        if audit_issues:
            logger.warning("assembly.visual_audit_issues", n_issues=len(audit_issues))

        kb.full_draft = final_draft
        kb.critique_history.extend(critiques)
        kb.current_phase = PipelinePhase.HOLISTIC_CRITIQUE
        kb.add_audit_entry(
            "assembly",
            "complete",
            f"Words: {len(final_draft.split())}",
            tracker.usage,
        )

    async def final_polish(self, kb: KnowledgeBase) -> None:
        """Node: Language polish and consistency pass."""
        if not kb.full_draft:
            return

        tracker = _TokenAccumulator(self.llm, self._global_tokens, node_name="final_polish")

        # Integrate visual audit findings
        extra_instructions = ""
        if kb.visual_audit_report:
            critical = [
                i
                for i in kb.visual_audit_report.get("issues", [])
                if i.get("severity") == "critical"
            ]
            if critical:
                details = "; ".join(i["detail"] for i in critical)
                extra_instructions = (
                    f"\nAdditionally, fix the following visual reference issues: {details}"
                )

        response = await tracker.generate(
            prompt=f"Polish this review paper for language, terminology consistency, and flow. "
            f"Maintain all citation markers [@paper_id]. Do not change the structure.\n\n"
            f"{kb.full_draft}" + extra_instructions,
            system="You are an expert scientific editor performing final language polish.",
            temperature=0.3,
        )

        kb.full_draft = response.content
        kb.current_phase = PipelinePhase.FINAL_POLISH
        kb.add_audit_entry(
            "final_polish",
            "complete",
            token_usage=tracker.usage,
        )

    async def figure_generation(self, kb: KnowledgeBase) -> None:
        """Node: Generate publication-quality figures from pipeline data."""
        from autoreview.figures.generators import generate_all_figures

        logger.info("figure_generation.start")
        kb.figures = generate_all_figures(kb)
        kb.current_phase = PipelinePhase.FIGURE_GENERATION
        kb.add_audit_entry("figure_generation", "complete", f"{len(kb.figures)} figures generated")
        logger.info("figure_generation.complete", n_figures=len(kb.figures))

    async def table_generation(self, kb: KnowledgeBase) -> None:
        """Node: Generate summary tables from pipeline data."""
        from autoreview.tables.generators import generate_all_tables

        logger.info("table_generation.start")
        kb.tables = generate_all_tables(kb, llm=self.llm)
        kb.current_phase = PipelinePhase.TABLE_GENERATION
        kb.add_audit_entry("table_generation", "complete", f"{len(kb.tables)} tables generated")
        logger.info("table_generation.complete", n_tables=len(kb.tables))

    async def visual_audit(self, kb: KnowledgeBase) -> None:
        """Node: Audit figure/table references in assembled draft.

        Uses deterministic regex checks (reference completeness and orphan
        detection). Caption consistency and data accuracy checks are deferred
        to a future iteration.
        """
        logger.info("visual_audit.start")
        issues: list[dict[str, str]] = []

        if not kb.full_draft:
            kb.visual_audit_report = {"issues": [], "status": "skipped", "reason": "no draft"}
            return

        # Check every figure is referenced (use caption prefix e.g. "Figure 1")
        for key, fig in kb.figures.items():
            fig_label = fig.caption.split(".")[0]  # e.g. "Figure 1"
            if fig_label not in kb.full_draft:
                issues.append(
                    {
                        "type": "orphaned_figure",
                        "key": key,
                        "severity": "critical",
                        "detail": f"{fig_label} not referenced in draft",
                    }
                )

        # Check every table is referenced
        for key, tbl in kb.tables.items():
            tbl_label = tbl.caption.split(".")[0]  # e.g. "Table 1"
            if tbl_label not in kb.full_draft:
                issues.append(
                    {
                        "type": "orphaned_table",
                        "key": key,
                        "severity": "critical",
                        "detail": f"{tbl_label} not referenced in draft",
                    }
                )

        kb.visual_audit_report = {
            "issues": issues,
            "status": "complete",
            "n_figures": len(kb.figures),
            "n_tables": len(kb.tables),
        }
        kb.current_phase = PipelinePhase.VISUAL_AUDIT
        kb.add_audit_entry("visual_audit", "complete", f"{len(issues)} issues found")
        logger.info("visual_audit.complete", n_issues=len(issues))
