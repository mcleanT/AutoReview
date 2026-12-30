"""--stop-after ends a run at a named node; nothing it does not depend on runs.

Owner ruling 2026-10-22 (Autonomous Science): its pipeline reads only the screened papers and
the evidence map, so its AutoReview runs stop after gap_search instead of writing a review
text it discards.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from autoreview.cli import _save_review
from autoreview.config import load_config
from autoreview.models.knowledge_base import KnowledgeBase
from autoreview.pipeline.dag import DAGRunner
from autoreview.pipeline.runner import build_pipeline, run_pipeline

_WRITING = {
    "evidence_chains",
    "draft_outline",
    "contextual_enrichment",
    "corpus_expansion",
    "final_outline",
    "narrative_planning",
    "citation_selection",
    "section_writing",
    "passage_search",
    "assembly",
    "final_polish",
}


def test_stopping_after_gap_search_skips_exactly_the_writing_nodes() -> None:
    dag, _ = build_pipeline(object(), load_config(domain="biomedical"))
    assert set(dag.nodes) - dag.upstream_nodes("gap_search") == _WRITING


def test_an_unknown_stop_node_is_refused() -> None:
    with pytest.raises(ValueError, match="Stop node 'gap_serch' not found"):
        DAGRunner().upstream_nodes("gap_serch")


async def test_a_run_stopped_after_a_node_runs_it_and_its_dependencies_only(tmp_path) -> None:
    ran: list[str] = []
    dag = DAGRunner()

    def node(name: str):
        async def run(kb) -> None:
            ran.append(name)

        return run

    dag.add_node("search", node("search"))
    dag.add_node("screening", node("screening"), dependencies=["search"])
    dag.add_node("gap_search", node("gap_search"), dependencies=["screening"])
    dag.add_node("draft_outline", node("draft_outline"), dependencies=["gap_search"])
    dag.add_node("other_branch", node("other_branch"), dependencies=["search"])
    tokens = SimpleNamespace(token_summary=lambda: {})
    kb = KnowledgeBase(topic="t", domain="biomedical", output_dir=str(tmp_path))

    with patch(
        "autoreview.pipeline.runner.build_pipeline",
        return_value=(dag, SimpleNamespace(_global_tokens=tokens)),
    ):
        await run_pipeline(object(), load_config(domain="biomedical"), kb, stop_after="gap_search")

    assert ran == ["search", "screening", "gap_search"]
    assert kb.audit_log[0].action == "stop_after"
    assert "draft_outline, other_branch" in kb.audit_log[0].details


def test_a_stopped_run_writes_no_review_text(tmp_path, capsys) -> None:
    kb = KnowledgeBase(topic="t", domain="biomedical", output_dir=str(tmp_path))
    with patch("autoreview.output.formatter.OutputFormatter.save") as save:
        _save_review(kb, str(tmp_path), "markdown", load_config(domain="biomedical"), "gap_search")
    save.assert_not_called()
    assert "Stopped after gap_search" in capsys.readouterr().out


@pytest.mark.parametrize("start", ["draft_outline", "evidence_chains"])
async def test_a_start_past_the_stop_is_refused_before_anything_runs(tmp_path, start) -> None:
    kb = KnowledgeBase(topic="t", domain="biomedical", output_dir=str(tmp_path))
    with pytest.raises(ValueError, match=f"Start node '{start}' is neither stop node"):
        await run_pipeline(
            object(),
            load_config(domain="biomedical"),
            kb,
            start_from=start,
            stop_after="gap_search",
        )
    assert kb.audit_log == []


@pytest.mark.parametrize(("flag", "kept"), [([], False), (["--keep-extractions"], True)])
def test_resume_passes_keep_extractions_to_the_pipeline(flag, kept) -> None:
    from typer.testing import CliRunner

    from autoreview.cli import app

    kb = KnowledgeBase(topic="t", domain="biomedical", output_dir="/tmp/autoreview_test")
    with (
        patch("autoreview.models.knowledge_base.KnowledgeBase.load_snapshot", return_value=kb),
        patch("autoreview.llm.factory.create_llm_provider"),
        patch("autoreview.pipeline.runner.run_pipeline", return_value=kb) as run,
    ):
        result = CliRunner().invoke(
            app,
            ["resume", "s.json", "--start-from", "extraction", "--stop-after", "gap_search"] + flag,
        )
    assert result.exit_code == 0, result.output
    assert run.call_args.kwargs["keep_extractions"] is kept
