from __future__ import annotations

import re

SYSTEM_PROMPT = """\
You are an expert research librarian and systematic review specialist. Your task is to \
generate comprehensive search queries for a scientific literature review.

You must produce:
1. Boolean queries optimized for PubMed (using MeSH terms where appropriate)
2. Semantic search queries for Semantic Scholar (natural language, concept-focused)
3. General academic queries for OpenAlex
4. Queries for Europe PMC and Crossref
5. A scope document that defines the review's boundaries, expected sub-topics, and exclusion criteria
"""


def date_range_instruction(date_range: str | None) -> str:
    """The prompt's date line. With no range set it says not to add one, since a model given
    an empty slot or a stale default writes the years into its queries."""
    if date_range:
        return f"**Date range:** {date_range}"
    return "**Date range:** none. Do not restrict any query by date or year."


# PubMed date clauses as a model writes them: "2015"[Date - Publication] : "2025"[Date - Publication]
# or 2015:2025[dp], bracketed or not, with the AND that joined them.
_DATE_FIELD = r"(?:Date\s*-\s*[A-Za-z]+|Publication Date|Entry Date|dp|pdat|edat|crdt|mhda)"
_DATE_VALUE = r'(?:"[^"\[\]]*"|\d{4}(?:/\d{1,2}(?:/\d{1,2})?)?)'
_DATE_TERM = (
    rf"{_DATE_VALUE}(?:\s*\[{_DATE_FIELD}\])?\s*:\s*{_DATE_VALUE}\s*\[{_DATE_FIELD}\]"
    rf"|{_DATE_VALUE}\s*\[{_DATE_FIELD}\]"
    r"|y_\d+\s*\[Filter\]"
)
_DATE_ANY = rf"(?:\(\s*(?:{_DATE_TERM})(?:\s+OR\s+(?:{_DATE_TERM}))*\s*\)|{_DATE_TERM})"
_PUBMED_DATE_CLAUSE = re.compile(
    rf"\s*\bAND\s+{_DATE_ANY}|{_DATE_ANY}\s*\bAND\s+",
    re.IGNORECASE,
)
#: A year limit written as plain words at the end of a query.
_TRAILING_YEARS = re.compile(
    r"\s+(?:since\s+(?:19|20)\d{2}|(?:19|20)\d{2}\s*[-\u2013]\s*(?:19|20)\d{2})\s*$",
    re.IGNORECASE,
)


def strip_date_limits(query: str) -> str:
    """Remove a PubMed date clause from a query, for use when no date range is set."""
    return _TRAILING_YEARS.sub("", _PUBMED_DATE_CLAUSE.sub("", query)).strip()


def europe_pmc_title_abstract(query: str) -> str:
    """Restrict a plain query to title and abstract. Europe PMC otherwise searches full text,
    which matches passing mentions. A query that names its own fields is left alone."""
    if re.search(r"\b[A-Z_]+:", query):
        return query
    return f"TITLE_ABS:({query})"


def complete_search_queries(
    queries: dict[str, list[str]], *, date_range: str | None
) -> dict[str, list[str]]:
    """Every source gets queries, in the form it searches, with no date unless one is set.

    Europe PMC and Crossref had no first-pass queries, so the aggregator skipped them and they
    were reached only through gap rounds. A model that writes none for them gets the general
    OpenAlex queries in their place.
    """
    out = {db: list(qs) for db, qs in queries.items()}
    general = out.get("openalex") or out.get("semantic_scholar") or []
    for db in ("europe_pmc", "crossref"):
        if not out.get(db):
            out[db] = list(general)
    out["europe_pmc"] = [europe_pmc_title_abstract(q) for q in out.get("europe_pmc", [])]
    if not date_range:
        out = {db: [strip_date_limits(q) for q in qs] for db, qs in out.items()}
    return {db: list(dict.fromkeys(q for q in qs if q)) for db, qs in out.items()}


def build_query_expansion_prompt(topic: str, domain: str, date_range: str = "") -> str:
    """Build the prompt for query expansion."""
    return f"""\
Generate search queries and a scope document for a scientific literature review on the following topic:

**Topic:** {topic}
**Domain:** {domain}
{date_range_instruction(date_range)}

Produce structured output with:
- pubmed_queries: list of Boolean/MeSH queries for PubMed (3-5 queries)
- semantic_scholar_queries: list of semantic search queries (3-5 queries)
- openalex_queries: list of general academic queries (3-5 queries)
- europe_pmc_queries: list of keyword queries for Europe PMC (3-5 queries)
- crossref_queries: list of short plain keyword queries for Crossref (3-5 queries)
- scope_document: a detailed paragraph defining what this review should cover, its boundaries, expected sub-topics (at least 5), and what is explicitly out of scope
"""


TARGETED_EXPANSION_SYSTEM_PROMPT = """\
You are an expert research librarian. You previously generated search queries for a \
literature review, but some sub-topics were not adequately covered. Generate additional \
targeted queries to fill these specific gaps. Use different terminology, synonyms, and \
broader formulations than your initial queries.
"""


def build_targeted_query_expansion_prompt(
    uncovered_topics: list[str],
    domain: str,
    date_range: str = "",
) -> str:
    """Build a prompt to generate queries for specific uncovered sub-topics."""
    topics_list = "\n".join(f"- {t}" for t in uncovered_topics)
    return f"""\
The following sub-topics were NOT adequately covered by the initial search queries \
and need additional targeted queries:

**Uncovered Sub-Topics:**
{topics_list}

**Domain:** {domain}
{date_range_instruction(date_range)}

For EACH uncovered sub-topic, generate:
- pubmed_queries: 1-2 Boolean/MeSH queries targeting this specific sub-topic
- semantic_scholar_queries: 1-2 semantic search queries
- openalex_queries: 1-2 general academic queries
- europe_pmc_queries: 1-2 keyword queries
- crossref_queries: 1-2 short plain keyword queries

Use different terminology than typical queries for these topics — try synonyms, \
related concepts, and broader formulations to maximize discovery.
"""
