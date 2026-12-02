"""CLI smoke tests that do not require the Lendt archive."""

from __future__ import annotations

from pathlib import Path

import pytest

from imu_gait_events import __version__
from imu_gait_events.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_demo_recovers_synthetic_events(tmp_path, capsys):
    code = main(["demo", "--figure-dir", str(tmp_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "smoke test" in out
    assert "Gurchiek" in out
    assert "TKEO" in out
    assert (tmp_path / "demo_synthetic.png").is_file()
    # Both methods should report a numeric F1 on the designed events.
    assert "F1=" in out
