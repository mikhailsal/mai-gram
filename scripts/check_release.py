"""Verify that the changelog and installed package match pyproject.toml."""

import re
from pathlib import Path

from mai_gram import __version__

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    with (root / "pyproject.toml").open("rb") as manifest:
        expected = tomllib.load(manifest)["project"]["version"]
    if __version__ != expected:
        raise SystemExit(
            f"Installed mai-gram version is {__version__}, expected {expected}. "
            "Reinstall the package."
        )

    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    headings = re.findall(r"^## (.+)$", changelog, re.MULTILINE)
    if not headings or headings[0] != "Unreleased" or headings.count("Unreleased") != 1:
        raise SystemExit("CHANGELOG.md must start with a single '## Unreleased' section.")

    latest = headings[1] if len(headings) > 1 else "no release heading"
    if not re.fullmatch(rf"\[{re.escape(expected)}\] - \d{{4}}-\d{{2}}-\d{{2}}", latest):
        raise SystemExit(f"CHANGELOG.md: expected '## [{expected}] - YYYY-MM-DD', found {latest}.")


if __name__ == "__main__":
    main()
