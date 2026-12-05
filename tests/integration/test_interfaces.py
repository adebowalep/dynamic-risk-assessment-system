"""CLI and dashboard smoke tests against a real pipeline run."""

from pathlib import Path

import pytest

from risk_assessment import cli

ROOT = Path(__file__).resolve().parents[2]


def profile(tmp_path: Path) -> Path:
    (tmp_path / "configs").mkdir()
    path = tmp_path / "configs" / "t.toml"
    path.write_text(
        '[paths]\ninput_dirs=["demo/incoming"]\nworkspace="demo"\n'
        '[training]\ncandidates=["logistic_regression"]\n'
        "[promotion]\nmax_latency_ms=1000.0\n"
    )
    return path


def test_cli_and_dashboard(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("RISK_WORKSPACE", raising=False)
    config = ["--config", str(profile(tmp_path))]
    assert cli.main([*config, "generate", "batch-001"]) == 0
    assert cli.main([*config, "generate", "batch-001"]) == 1  # refuses to overwrite
    assert cli.main([*config, "run"]) == 0
    assert cli.main([*config, "status"]) == 0
    assert cli.main([*config, "traffic"]) == 0
    assert cli.main([*config, "rollback", "--reason", "none to restore"]) == 1
    assert '"production": "v0001"' in capsys.readouterr().out

    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setenv("RISK_CONFIG", config[1])
    app = app_test.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert len(app.tabs) == 6
