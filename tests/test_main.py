"""Entrypoint wiring: the processor contract is honoured before any LLM work."""
from __future__ import annotations

import pytest

from hypothesize import main as entry


@pytest.fixture(autouse=True)
def processor_env(monkeypatch, tmp_path):
    monkeypatch.setenv("INPUT_DIR", str(tmp_path / "in"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("LLM_GOVERNOR_FUNCTION_NAME", "governor-test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:8765")
    monkeypatch.delenv("DEPLOYMENT_MODE", raising=False)


def test_missing_upstream_blackboard_exits_2(capsys):
    assert entry.main() == 2
    assert "Scout did not produce" in capsys.readouterr().err


def test_exit_zero_on_error_keeps_a_failed_run_uploadable(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("VP_EXIT_ZERO_ON_ERROR", "true")
    assert entry.run() == 0
    marker = (tmp_path / "out" / "FAILED.txt").read_text()
    assert "stage: hypothesize" in marker and "exit_code: 2" in marker
    assert "Scout did not produce" in capsys.readouterr().err


def test_a_failed_run_exits_non_zero_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("VP_EXIT_ZERO_ON_ERROR", raising=False)
    assert entry.run() == 2
    assert not (tmp_path / "out" / "FAILED.txt").exists()


def test_a_failed_scout_run_is_refused(monkeypatch, tmp_path, capsys):
    from pennsieve_ai_utils.blackboard import Blackboard

    upstream = tmp_path / "in"
    upstream.mkdir()
    Blackboard("q", "s").save(upstream / "blackboard.json")
    (upstream / "FAILED.txt").write_text("stage: scout\nexit_code: 1\n")
    assert entry.main() == 2
    assert "Scout failed" in capsys.readouterr().err
