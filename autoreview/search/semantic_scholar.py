from __future__ import annotations

import asyncio
import os
from typing import Any

import httpx
import structlog

from autoreview.models.paper import CandidatePaper
from autoreview.search.outcomes import RecordsOutcomes, body_failure, stated_total
from autoreview.search.rate_limiter import RateLimiter

logger = structlog.get_logger()

#: A query that keeps answering 429 ends here as FAILED rather than waiting forever.
_MAX_RATE_LIMITED = 5

S2_API_BASE = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = "paperId,title,abstract,year,authors,journal,externalIds,citationCount,openAccessPdf"


class SemanticScholarSearch(RecordsOutcomes):
    """Semantic Scholar search via REST API (httpx)."""

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key or os.environ.get("S2_API_KEY")
        rate = 1.0 if self._api_key else 0.5
        self._limiter = RateLimiter(rate)
        self._headers: dict[str, str] = {}
        if self._api_key:
            self._headers["x-api-key"] = self._api_key

    @property
    def source_name(self) -> str:
        return "semantic_scholar"

    def _parse_paper(self, data: dict[str, Any]) -> CandidatePaper | None:
        try:
            title = data.get("title")
            if not title:
                return None

            authors = [a["name"] for a in data.get("authors", []) if a.get("name")]

            ext_raw = data.get("externalIds") or {}
            doi = ext_raw.get("DOI")
            external_ids: dict[str, str] = {}
            if ext_raw.get("PubMed"):
                external_ids["pmid"] = str(ext_raw["PubMed"])
            if ext_raw.get("ArXiv"):
                external_ids["arxiv"] = str(ext_raw["ArXiv"])
            if data.get("paperId"):
                external_ids["s2_id"] = data["paperId"]

            oa_pdf = data.get("openAccessPdf") or {}
            if oa_pdf.get("url"):
                external_ids["s2_pdf_url"] = oa_pdf["url"]

            journal = (data.get("journal") or {}).get("name")

            return CandidatePaper(
                title=title,
                authors=authors,
                year=data.get("year"),
                journal=journal,
                doi=doi,
                abstract=data.get("abstract"),
                source_database="semantic_scholar",
                external_ids=external_ids,
                citation_count=data.get("citationCount"),
            )
        except Exception as e:
            logger.warning("s2.parse_error", error=str(e))
            return None

    async def search(self, queries: list[str], max_results: int = 100) -> list[CandidatePaper]:
        papers: list[CandidatePaper] = []
        per_query_max = max(max_results // len(queries), 20) if queries else max_results
        seen_ids: set[str] = set()

        async with httpx.AsyncClient(timeout=30.0, headers=self._headers) as client:
            for query in queries:
                offset = 0
                query_papers: list[CandidatePaper] = []
                rate_limited = 0
                failure: BaseException | str | None = None
                total: int | None = None

                while len(query_papers) < per_query_max:
                    await self._limiter.acquire()
                    limit = min(100, per_query_max - len(query_papers))

                    try:
                        resp = await client.get(
                            f"{S2_API_BASE}/paper/search",
                            params={
                                "query": query,
                                "offset": offset,
                                "limit": limit,
                                "fields": S2_FIELDS,
                            },
                        )
                        if resp.status_code == 429:
                            logger.warning("s2.rate_limited", query=query[:80])
                            rate_limited += 1
                            if rate_limited >= _MAX_RATE_LIMITED:
                                failure = f"HTTP 429 on {rate_limited} attempts"
                                break
                            await asyncio.sleep(5)
                            continue
                        resp.raise_for_status()
                        data = resp.json()
                    except httpx.HTTPStatusError as e:
                        logger.warning(
                            "s2.search_error", status=e.response.status_code, query=query[:80]
                        )
                        failure = f"HTTP {e.response.status_code}"
                        break
                    except httpx.RequestError as e:
                        logger.warning("s2.request_error", error=str(e), query=query[:80])
                        failure = e
                        break
                    except ValueError as e:
                        logger.warning("s2.bad_body", error=str(e), query=query[:80])
                        failure = f"unreadable body: {e}"
                        break

                    if not isinstance(data, dict):
                        failure = "response body is not an object"
                        break
                    page_total = stated_total(data.get("total"))
                    if page_total is not None:
                        total = page_total
                    results = data.get("data")
                    failure = body_failure(results, page_total, first_page=offset == 0)
                    if failure is not None or not results:
                        break

                    for r in results:
                        s2_id = r.get("paperId", "")
                        if s2_id in seen_ids:
                            continue
                        seen_ids.add(s2_id)
                        paper = self._parse_paper(r)
                        if paper:
                            query_papers.append(paper)

                    offset += limit
                    if offset >= (page_total or 0):
                        break

                logger.info("s2.search", query=query[:80], results=len(query_papers))
                if failure is not None:
                    self.record_stopped(query, len(query_papers), failure, total=total)
                else:
                    self.record_answer(query, len(query_papers), total=total)
                papers.extend(query_papers)

        logger.info("s2.search.complete", total_papers=len(papers))
        return papers[:max_results]

    async def get_paper_details(self, paper_id: str) -> CandidatePaper | None:
        await self._limiter.acquire()
        async with httpx.AsyncClient(timeout=30.0, headers=self._headers) as client:
            try:
                resp = await client.get(
                    f"{S2_API_BASE}/paper/{paper_id}", params={"fields": S2_FIELDS}
                )
                resp.raise_for_status()
                return self._parse_paper(resp.json())
            except (httpx.HTTPStatusError, httpx.RequestError) as e:
                logger.warning("s2.details_error", paper_id=paper_id, error=str(e))
                return None

    async def get_references(
        self,
        paper_id: str,
        limit: int = 50,
    ) -> list[CandidatePaper]:
        """Retrieve papers cited by a given paper (backward snowballing).

        Args:
            paper_id: Semantic Scholar paper ID.
            limit: Maximum references to return.

        Returns:
            List of CandidatePapers found in the reference list.
        """
        await self._limiter.acquire()
        async with httpx.AsyncClient(timeout=30.0, headers=self._headers) as client:
            try:
                resp = await client.get(
                    f"{S2_API_BASE}/paper/{paper_id}/references",
                    params={"fields": f"citedPaper.{S2_FIELDS}", "limit": limit},
                )
                resp.raise_for_status()
                data = resp.json()
            except (httpx.HTTPStatusError, httpx.RequestError) as e:
                logger.warning("s2.references_error", paper_id=paper_id, error=str(e))
                return []

        papers: list[CandidatePaper] = []
        for item in data.get("data", []):
            cited = item.get("citedPaper")
            if not cited:
                continue
            paper = self._parse_paper(cited)
            if paper:
                papers.append(paper)
        return papers

    async def snowball_references(
        self,
        paper_ids: list[str],
        limit_per_paper: int = 30,
    ) -> list[CandidatePaper]:
        """Collect references from multiple papers concurrently (backward snowballing).

        Args:
            paper_ids: Semantic Scholar paper IDs of source papers.
            limit_per_paper: Max references to retrieve per source paper.

        Returns:
            Deduplicated list of CandidatePapers from all reference lists.
        """
        tasks = [self.get_references(pid, limit=limit_per_paper) for pid in paper_ids]
        results = await asyncio.gather(*tasks)

        seen_dois: set[str] = set()
        seen_titles: set[str] = set()
        unique: list[CandidatePaper] = []
        for batch in results:
            for paper in batch:
                key = (paper.doi or "").lower().strip()
                title_key = paper.title.lower().strip()[:60]
                if key and key in seen_dois:
                    continue
                if title_key in seen_titles:
                    continue
                if key:
                    seen_dois.add(key)
                seen_titles.add(title_key)
                unique.append(paper)

        logger.info("s2.snowball_complete", source_papers=len(paper_ids), new_papers=len(unique))
        return unique
