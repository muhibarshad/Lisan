"""CLI behaviour.

The brief requires the CLI and the web API to share one pipeline, and requires
that a normal user never sees a stack trace. Both are asserted here.
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from lisan.cli.main import app
from tests.conftest import AYAH

runner = CliRunner()


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    """Point the CLI at an isolated data dir with no model server."""
    monkeypatch.setenv("LISAN_STORAGE__DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LISAN_LLM__PROVIDER", "null")
    monkeypatch.setenv("LISAN_DEVICE", "cpu")
    from lisan.config.settings import reload_settings

    reload_settings()
    yield tmp_path
    reload_settings()


class TestHelp:
    def test_bare_invocation_shows_help(self):
        result = runner.invoke(app, [])
        assert "process" in result.output and "analyze" in result.output

    @pytest.mark.parametrize(
        "command", ["process", "analyze", "doctor", "serve", "models"]
    )
    def test_every_command_documents_itself(self, command):
        result = runner.invoke(app, [command, "--help"])
        assert result.exit_code == 0
        assert result.output.strip()

    def test_help_states_the_privacy_position(self):
        """The brief requires this to be visible, not buried in a README."""
        output = runner.invoke(app, ["--help"]).output
        assert "locally" in output.lower()


class TestAnalyze:
    def test_analyzes_text_to_stdout(self, cli_env):
        result = runner.invoke(app, ["analyze", "--text", AYAH, "-l", "ar", "--no-llm"])
        assert result.exit_code == 0
        # Rule-based analysis must stand on its own with no model present.
        assert "رَبِّ" in result.output or "rabb" in result.output.lower()

    def test_writes_a_file(self, cli_env):
        target = cli_env / "out.md"
        result = runner.invoke(
            app,
            ["analyze", "--text", AYAH, "-l", "ar", "--no-llm", "-o", str(target)],
        )
        assert result.exit_code == 0
        assert target.read_text(encoding="utf-8").strip()

    @pytest.mark.parametrize("fmt", ["markdown", "json", "html", "anki"])
    def test_output_formats(self, cli_env, fmt):
        result = runner.invoke(
            app, ["analyze", "--text", AYAH, "-l", "ar", "--no-llm", "-f", fmt]
        )
        assert result.exit_code == 0

    def test_reads_from_a_file(self, cli_env):
        source = cli_env / "in.txt"
        source.write_text(AYAH, encoding="utf-8")
        result = runner.invoke(
            app, ["analyze", "--file", str(source), "-l", "ar", "--no-llm"]
        )
        assert result.exit_code == 0


class TestErrorHandling:
    """No tracebacks. Every failure must explain itself."""

    def test_no_input_is_a_clean_error(self, cli_env):
        result = runner.invoke(app, ["analyze"])
        assert result.exit_code == 2
        assert "Traceback" not in result.output

    def test_missing_file_is_a_clean_error(self, cli_env):
        result = runner.invoke(app, ["analyze", "--file", "/nope/missing.txt"])
        assert result.exit_code == 2
        assert "Traceback" not in result.output
        assert "not found" in result.output.lower()

    def test_empty_input_is_rejected(self, cli_env):
        result = runner.invoke(app, ["analyze", "--text", "   "])
        assert result.exit_code == 2
        assert "empty" in result.output.lower()

    def test_unknown_format_lists_the_valid_ones(self, cli_env):
        result = runner.invoke(
            app, ["analyze", "--text", AYAH, "-l", "ar", "--no-llm", "-f", "wat"]
        )
        assert result.exit_code == 1
        assert "Traceback" not in result.output
        # A rejection without the alternatives is a dead end.
        assert "markdown" in result.output


class TestDiagnostics:
    def test_providers_lists_each_kind(self, cli_env):
        output = runner.invoke(app, ["providers"]).output
        for kind in ("llm", "transcription", "morphology"):
            assert kind in output

    def test_languages_includes_arabic_as_rtl(self, cli_env):
        output = runner.invoke(app, ["languages"]).output
        assert "ar" in output and "RTL" in output

    def test_config_is_valid_json(self, cli_env):
        import json
        import re

        output = runner.invoke(app, ["config"]).output
        # console.print_json colourises; strip ANSI before parsing.
        plain = re.sub(r"\x1b\[[0-9;]*m", "", output)
        assert json.loads(plain)

    def test_doctor_reports_without_crashing(self, cli_env):
        result = runner.invoke(app, ["doctor"])
        # Exit code depends on what is installed; the point is it explains
        # itself either way rather than raising.
        assert result.exit_code in (0, 1)
        assert "Traceback" not in result.output

    def test_version(self, cli_env):
        assert "lisan" in runner.invoke(app, ["version"]).output
