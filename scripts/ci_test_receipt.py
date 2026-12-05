"""Write the tested tree and passing test results for gstack's CI carry."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from xml.etree import ElementTree


def revision(ref: str) -> str:
    return subprocess.check_output(["git", "rev-parse", ref], text=True).strip()  # noqa: S603, S607


def passing_tests(report: Path) -> list[ElementTree.Element]:
    # These JUnit files are created by pytest in the same CI job.
    cases = ElementTree.parse(report).findall(".//testcase")  # noqa: S314
    if any(case.find("failure") is not None or case.find("error") is not None for case in cases):
        raise SystemExit(f"{report}: contains failing tests")

    passed = [case for case in cases if case.find("skipped") is None]
    if not passed:
        raise SystemExit(f"{report}: no passing tests")
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()

    event = os.environ["GITHUB_EVENT_NAME"]
    commit = revision("HEAD")
    head = commit
    if event == "pull_request":
        payload = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        head = payload["pull_request"]["head"]["sha"]

    passed = [case for report in args.reports for case in passing_tests(report)]
    receipt = {
        "event": event,
        "run_id": int(os.environ["GITHUB_RUN_ID"]),
        "run_attempt": int(os.environ["GITHUB_RUN_ATTEMPT"]),
        "sha": commit,
        "head_sha": head,
        "tree": revision("HEAD^{tree}"),
        "files": sorted({case.attrib["file"] for case in passed if "file" in case.attrib}),
        "tests": len(passed),
    }
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
