"""Exercise the release validator at its command-line entry point."""

import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest


# Value: protects=CI rejects package or changelog version drift;
# fails_when=the validator accepts mismatched metadata or missing Unreleased;
# why_new=the release validator had no behavioral tests; seam=none;
# no_claim=tests run against a synthetic manifest and changelog with the local installed package
@pytest.mark.parametrize(
    ("scenario", "error"),
    [
        ("matching", ""),
        ("package_mismatch", "Reinstall the package"),
        ("latest_heading_mismatch", "CHANGELOG.md: expected"),
        ("unreleased_missing", "single '## Unreleased'"),
    ],
)
def test_release_metadata_check(tmp_path: Path, scenario: str, error: str) -> None:
    source = Path(__file__).resolve().parents[2] / "scripts" / "check_release.py"
    script = tmp_path / "scripts" / source.name
    script.parent.mkdir()
    shutil.copyfile(source, script)

    installed = version("mai-gram")
    expected = "987.0.0" if scenario == "package_mismatch" else installed
    latest = "987.0.0" if scenario == "latest_heading_mismatch" else expected
    unreleased = "## Unreleased\n\n" if scenario != "unreleased_missing" else ""
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nversion = "{expected}"\n', encoding="utf-8"
    )
    (tmp_path / "CHANGELOG.md").write_text(
        f"{unreleased}## [{latest}] - 2026-12-07\n", encoding="utf-8"
    )

    result = subprocess.run(  # noqa: S603
        [sys.executable, script], capture_output=True, text=True, check=False
    )

    assert result.returncode == (1 if error else 0), result.stderr
    assert error in result.stderr
