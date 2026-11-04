from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from typer.testing import CliRunner

from autoreview.cli import app

runner = CliRunner()


class TestDateRangeCLI:
    @patch("autoreview.pipeline.runner.run_pipeline")
    @patch("autoreview.llm.factory.create_llm_provider")
    @patch("autoreview.config.load_config")
    @patch("autoreview.pipeline.preflight.check_api_keys")
    def test_run_passes_date_range_to_config(self, mock_preflight, mock_load, mock_llm, mock_run):
        mock_config = MagicMock()
        mock_config.llm = MagicMock()
        mock_config.writing.citation_format = "apa"
        mock_load.return_value = mock_config
        mock_llm.return_value = MagicMock()
        mock_kb = MagicMock()
        mock_kb.output_dir = "output"
        mock_run.return_value = mock_kb

        runner.invoke(app, ["run", "test topic", "--date-range", "-2019"])

        # Verify date_range was set on config
        assert mock_config.search.date_range == "-2019"

    @patch("autoreview.pipeline.runner.run_pipeline")
    @patch("autoreview.llm.factory.create_llm_provider")
    @patch("autoreview.config.load_config")
    @patch("autoreview.models.knowledge_base.KnowledgeBase.load_snapshot")
    def test_resume_passes_date_range(self, mock_snap, mock_load, mock_llm, mock_run):
        mock_kb = MagicMock()
        mock_kb.topic = "test"
        mock_kb.domain = "general"
        mock_kb.current_phase = "search"
        mock_kb.candidate_papers = []
        mock_kb.screened_papers = []
        mock_kb.output_dir = "output"
        mock_snap.return_value = mock_kb

        mock_config = MagicMock()
        mock_config.llm = MagicMock()
        mock_config.writing.citation_format = "apa"
        mock_load.return_value = mock_config
        mock_llm.return_value = MagicMock()
        mock_run.return_value = mock_kb

        runner.invoke(app, ["resume", "snapshot.json", "--date-range", "2015-2019"])

        assert mock_config.search.date_range == "2015-2019"


class TestEmptyDateRange:
    """The pipeline passes ``--date-range ""``: no cap, whatever the domain default says."""

    @patch("autoreview.pipeline.runner.run_pipeline", new_callable=AsyncMock)
    @patch("autoreview.llm.factory.create_llm_provider")
    @patch("autoreview.pipeline.preflight.check_api_keys")
    def test_empty_flag_clears_the_yaml_default(self, mock_preflight, mock_llm, mock_run, tmp_path):
        from autoreview.config import load_config

        assert load_config(domain="biomedical").search.date_range == "2015-2025"
        seen = {}

        async def capture(*, llm, config, kb, stop_after=None):
            seen["date_range"] = config.search.date_range
            return kb

        mock_run.side_effect = capture
        runner.invoke(
            app,
            [
                "run",
                "t",
                "--date-range",
                "",
                "--output-dir",
                str(tmp_path),
                "--domain",
                "biomedical",
            ],
        )
        assert seen.get("date_range") == ""
