"""Phase 8 tests for CLI parsing/validation and Streamlit simulator rendering."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from reconciler.cli import main as cli_main
from reconciler.config import load_config
from reconciler.exceptions import ConfigurationError


def test_cli_validate_command(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["--config", "configs/config.yaml", "validate"])
    assert rc == 0
    out = capsys.readouterr().out
    assert '"status": "ok"' in out
    assert '"seed": 42' in out


def test_invalid_config_raises_configuration_error(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("forecasting:\n  horizon: -3\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="horizon"):
        load_config(bad_cfg)

    bad_q = tmp_path / "bad_q.yaml"
    bad_q.write_text("forecasting:\n  quantiles: [0.5, 1.2]\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="quantile"):
        load_config(bad_q)

    with pytest.raises(ConfigurationError, match="not found"):
        load_config(tmp_path / "missing.yaml")


def test_streamlit_simulator_renders_without_exception() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app" / "simulator.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception
    # Missing report falls back gracefully with info message, or renders full tabs if present
    assert len(at.title) >= 1
