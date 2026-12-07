"""Regression coverage for the deployment script's local failure handling."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

GIT = shutil.which("git")
BASH = shutil.which("bash")


def _run_command(*args, **kwargs):
    """Run a test-controlled local command without suppressing Git hooks."""
    return subprocess.run(*args, **kwargs)  # noqa: S603


# Value: protects=deploy syncs a clean Git archive rather than local ignored files;
# fails_when=the archive source is replaced with the checkout; why_new=deploy.sh had no
# executable coverage; seam=none; no_claim=real SSH, LXD, rsync, and Docker behavior
# are mocked
def _checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    root = tmp_path / "checkout"
    (root / "scripts").mkdir(parents=True)
    shutil.copy2(Path(__file__).resolve().parents[2] / "scripts" / "deploy.sh", root / "scripts")
    (root / ".gitignore").write_text("ignored.txt\ndeploy.env\n", encoding="utf-8")
    (root / "tracked.txt").write_text("tracked\n", encoding="utf-8")
    (root / "ignored.txt").write_text("local secret\n", encoding="utf-8")
    (root / "deploy.env").write_text(
        "\n".join(
            (
                "DEPLOY_SSH_HOST=test-host",
                "DEPLOY_LXD_CONTAINER=test-container",
                "DEPLOY_APP_DIR=/srv/mai-telegram",
                "DEPLOY_SNAPSHOT_TIMEOUT=0",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    assert GIT is not None
    _run_command([GIT, "init", "-q"], cwd=root, check=True)
    _run_command([GIT, "config", "user.email", "tests@example.invalid"], cwd=root, check=True)
    _run_command([GIT, "config", "user.name", "Deploy tests"], cwd=root, check=True)
    _run_command(
        [GIT, "add", "scripts/deploy.sh", ".gitignore", "tracked.txt"],
        cwd=root,
        check=True,
    )
    _run_command([GIT, "commit", "-qm", "test checkout"], cwd=root, check=True)

    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    log = tmp_path / "calls.log"
    manifest = tmp_path / "archive-files.txt"
    _write_mock_commands(mock_bin)
    monkeypatch.setenv("PATH", f"{mock_bin}:{os.environ['PATH']}")
    monkeypatch.setenv("DEPLOY_TEST_LOG", str(log))
    monkeypatch.setenv("DEPLOY_TEST_MANIFEST", str(manifest))
    return root, log


def _write_mock_commands(mock_bin: Path) -> None:
    (mock_bin / "ssh").write_text(
        """#!/usr/bin/env bash
set -eu
command="${!#}"
printf 'ssh %s\\n' "$command" >> "$DEPLOY_TEST_LOG"
if [[ -n "${DEPLOY_TEST_FAIL:-}" && "$command" == *"$DEPLOY_TEST_FAIL"* ]]; then
  exit 1
fi
case "$command" in
  *"lxc list"*) printf 'RUNNING\\n' ;;
  *"ps -q --status running"*) printf 'service-id\\n' ;;
  *"ps --format"*) printf 'running\\n' ;;
  *"logs --tail"*) printf '%s\\n' "${DEPLOY_TEST_LOGS:-clean logs}" ;;
  *"ps -q mai-gram"*) printf 'service-id\\n' ;;
  *"docker inspect"*) printf 'image-id\\n' ;;
esac
""",
        encoding="utf-8",
    )
    (mock_bin / "rsync").write_text(
        """#!/usr/bin/env bash
set -eu
printf 'rsync %s\\n' "$*" >> "$DEPLOY_TEST_LOG"
if [[ "${DEPLOY_TEST_FAIL:-}" == "rsync" ]]; then exit 1; fi
source_dir="${@: -2:1}"
find "$source_dir" -type f -printf '%P\\n' | sort > "$DEPLOY_TEST_MANIFEST"
""",
        encoding="utf-8",
    )
    for command in ("ssh", "rsync"):
        (mock_bin / command).chmod(0o755)


def _run_deploy(root: Path) -> subprocess.CompletedProcess[str]:
    assert BASH is not None
    return _run_command(
        [BASH, "scripts/deploy.sh"],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
        env=os.environ.copy(),
    )


def test_clean_checkout_archives_only_tracked_deploy_files(tmp_path, monkeypatch) -> None:
    root, _ = _checkout(tmp_path, monkeypatch)

    result = _run_deploy(root)

    assert result.returncode == 0, result.stderr
    archive_files = (tmp_path / "archive-files.txt").read_text(encoding="utf-8").splitlines()
    assert "tracked.txt" in archive_files
    assert "ignored.txt" not in archive_files
    assert "deploy.env" not in archive_files


# Value: protects=dirty checkouts stop before any SSH connection; fails_when=the dirty
# guard moves after preflight; why_new=new clean-archive policy needs boundary coverage;
# seam=none; no_claim=Git's status command is real but remote connectivity is mocked
def test_dirty_checkout_fails_before_ssh(tmp_path, monkeypatch) -> None:
    root, log = _checkout(tmp_path, monkeypatch)
    (root / "tracked.txt").write_text("changed\n", encoding="utf-8")

    result = _run_deploy(root)

    assert result.returncode != 0
    assert "Working tree is dirty" in result.stderr
    assert not log.exists()


@pytest.mark.parametrize(
    ("failure", "expected_backup", "unexpected_backup"),
    (
        ("lxc file pull", "Rollback options (snapshot:", "Data backup:"),
        ("rsync", "Data backup:", "no LXD snapshot was captured"),
    ),
)
# Value: protects=pre-copy failures restore a previously running service and advertise
# only captured backups; fails_when=ERR recovery or backup state tracking regresses;
# why_new=both backup and staging failures share a new rollback branch; seam=none;
# no_claim=remote commands are simulated, not executed against LXD
def test_pre_copy_failure_restarts_service_and_lists_available_backup(
    tmp_path, monkeypatch, failure, expected_backup, unexpected_backup
) -> None:
    root, log = _checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("DEPLOY_TEST_FAIL", failure)

    result = _run_deploy(root)

    assert result.returncode != 0
    assert "Starting the previous service" in result.stderr
    assert expected_backup in result.stderr
    assert unexpected_backup not in result.stderr
    assert "docker compose start mai-gram" in log.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("failure", "logs"),
    (("docker compose build", "clean logs"), ("logs --tail", "Traceback")),
)
# Value: protects=post-copy build and verification failures retain rollback guidance without
# starting an obsolete service; fails_when=restart state is not cleared after copy; why_new=
# build and log checks are distinct new failure boundaries; seam=none; no_claim=real
# Compose lifecycle and log parsing are mocked
def test_post_copy_failure_shows_restore_point_without_restart(
    tmp_path, monkeypatch, failure, logs
) -> None:
    root, log = _checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("DEPLOY_TEST_FAIL", failure)
    monkeypatch.setenv("DEPLOY_TEST_LOGS", logs)

    result = _run_deploy(root)

    assert result.returncode != 0
    assert "Rollback options (snapshot:" in result.stderr
    assert "Data backup:" in result.stderr
    assert "Starting the previous service" not in result.stderr
    assert "docker compose start mai-gram" not in log.read_text(encoding="utf-8")
