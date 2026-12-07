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
    for name in (
        "GIT_DIR",
        "GIT_COMMON_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ):
        monkeypatch.delenv(name, raising=False)
    for name in tuple(os.environ):
        if name.startswith("DEPLOY_"):
            monkeypatch.delenv(name)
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
                'DEPLOY_HDD_BACKUP_DIR="$DEPLOY_TEST_BACKUPS"',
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
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    app_dir.chmod(0o755)
    (app_dir / "server-only.txt").write_text("preserve\n", encoding="utf-8")
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    backups = tmp_path / "backups"
    backups.mkdir()
    _write_mock_commands(mock_bin)
    monkeypatch.setenv("PATH", f"{mock_bin}:{os.environ['PATH']}")
    monkeypatch.setenv("DEPLOY_TEST_LOG", str(log))
    monkeypatch.setenv("DEPLOY_TEST_MANIFEST", str(manifest))
    monkeypatch.setenv("DEPLOY_TEST_APP", str(app_dir))
    monkeypatch.setenv("DEPLOY_TEST_BUILD", str(build_dir))
    monkeypatch.setenv("DEPLOY_TEST_ARCHIVE", str(tmp_path / "archive.tar"))
    monkeypatch.setenv("DEPLOY_TEST_BACKUPS", str(backups))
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
  *"mktemp -d "*"/mai-gram-stage."*)
    printf '.deploy-staging/mai-telegram/mai-gram-stage.testTEST\\n'
    ;;
  *"mktemp -d /tmp/mai-gram-build."*) printf '/tmp/mai-gram-build.testTEST\\n' ;;
  *"tar -C "*"/tmp/mai-gram-build.testTEST"*"-cf - ."*)
    flags=(-xof -)
    if [[ "$command" == *"--no-overwrite-dir"* ]]; then flags+=(--no-overwrite-dir); fi
    tar -C "$DEPLOY_TEST_BUILD" -cf - . | tar -C "$DEPLOY_TEST_APP" "${flags[@]}"
    ;;
  *" -cf - . | sudo lxc exec "*)
    if [[ "$command" == *"bash -o pipefail"* ]]; then set -o pipefail; fi
    target="$DEPLOY_TEST_APP"
    if [[ "$command" == *"/tmp/mai-gram-build.testTEST"* ]]; then
      target="$DEPLOY_TEST_BUILD"
    fi
    (
      cat "$DEPLOY_TEST_ARCHIVE"
      if [[ "${DEPLOY_TEST_FAIL:-}" == "tar producer" ]]; then exit 2; fi
    ) | tar -C "$target" -xof -
    ;;
  *"ps -q --status running"*) printf 'service-id\\n' ;;
  *"ps --format"*) printf 'running\\n' ;;
  *"docker compose config"*)
    build_context=/tmp/mai-gram-build.testTEST
    if [[ "${DEPLOY_TEST_FAIL:-}" == "context override" ]]; then
      build_context=/srv/mai-telegram
    fi
    printf '%s\\n' '{"services":{"mai-gram":{"build":{'
    printf '  "context": "%s"\\n' "$build_context"
    printf '%s\\n' '}'
    if [[ -n "${DEPLOY_TEST_CONTEXT_LABEL:-}" ]]; then
      printf '%s\\n' ',"labels":{'
      printf '  "context": "%s"\\n' "$DEPLOY_TEST_CONTEXT_LABEL"
      printf '%s\\n' '}'
    fi
    printf '%s\\n' '}}}'
    ;;
  *"sha256sum /tmp/data-"*) printf 'synthetic backup\\n' | sha256sum ;;
  *"lxc file pull"*|*"ls -1t data-"*)
    sudo() { "$@"; }
    lxc() {
      if [[ "$1 $2" == "file pull" ]]; then
        if [[ "${DEPLOY_TEST_FAIL:-}" == "reject-backup" ]]; then
          printf 'corrupt transfer\\n' > "$4"
        else
          printf 'synthetic backup\\n' > "$4"
        fi
      fi
    }
    export -f sudo lxc
    bash -c "$command"
    ;;
  *"logs --tail"*) printf '%s\\n' "${DEPLOY_TEST_LOGS:-clean logs}" >&2 ;;
  *"ps -q mai-gram"*) printf '%s\\n' "${DEPLOY_TEST_CONTAINER_ID-abcdef123456}" ;;
  *"docker inspect"*)
    if [[ -v DEPLOY_TEST_IMAGE_ID ]]; then
      printf '%s\\n' "$DEPLOY_TEST_IMAGE_ID"
    else
      printf 'sha256:%064d\\n' 1
    fi
    ;;
esac
""",
        encoding="utf-8",
    )
    (mock_bin / "rsync").write_text(
        """#!/usr/bin/env bash
set -eu
printf 'rsync %s\\n' "$*" >> "$DEPLOY_TEST_LOG"
if [[ "${DEPLOY_TEST_FAIL:-}" == "rsync" ]]; then exit 1; fi
if [[ "${DEPLOY_TEST_FAIL:-}" == "signal" ]]; then kill -TERM "$PPID"; exit 0; fi
source_dir="${@: -2:1}"
find "$source_dir" -type f -printf '%P\\n' | sort > "$DEPLOY_TEST_MANIFEST"
tar -C "$source_dir" -cf "$DEPLOY_TEST_ARCHIVE" .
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
    monkeypatch.setenv("DEPLOY_TEST_CONTEXT_LABEL", "production")

    result = _run_deploy(root)

    assert result.returncode == 0, result.stderr
    archive_files = (tmp_path / "archive-files.txt").read_text(encoding="utf-8").splitlines()
    assert "tracked.txt" in archive_files
    assert "ignored.txt" not in archive_files
    assert "deploy.env" not in archive_files
    assert (tmp_path / "app").stat().st_mode & 0o777 == 0o755
    assert (tmp_path / "app" / "server-only.txt").is_file()
    assert (tmp_path / "build" / "tracked.txt").is_file()
    assert not (tmp_path / "build" / "server-only.txt").exists()
    assert "Uploaded Git commit " in result.stdout
    assert f"Running image: sha256:{1:064d}" in result.stdout
    calls = (tmp_path / "calls.log").read_text(encoding="utf-8")
    assert "test-host:.deploy-staging/mai-telegram/mai-gram-stage.testTEST/" in calls
    assert "DEPLOY_BUILD_CONTEXT=/tmp/mai-gram-build.testTEST docker compose build" in calls
    assert "ls -1t data-" in calls
    assert "rm -r -- /tmp/mai-gram-build.testTEST" in calls
    assert "rm -r -- '.deploy-staging/mai-telegram/mai-gram-stage.testTEST'" in calls


# Value: protects=dirty checkouts and invalid retention stop before SSH; fails_when=a
# validation moves after preflight; why_new=the deploy needs coverage at the SSH boundary;
# seam=none; no_claim=Git's status command is real but remote connectivity is mocked
@pytest.mark.parametrize(
    ("condition", "message"),
    (
        ("dirty", "Working tree is dirty"),
        ("retention", "DEPLOY_KEEP_BACKUPS must be a positive integer"),
    ),
)
def test_invalid_deploy_fails_before_ssh(tmp_path, monkeypatch, condition, message) -> None:
    root, log = _checkout(tmp_path, monkeypatch)
    if condition == "dirty":
        (root / "tracked.txt").write_text("changed\n", encoding="utf-8")
    else:
        with (root / "deploy.env").open("a", encoding="utf-8") as config:
            config.write("DEPLOY_KEEP_BACKUPS=0\n")

    result = _run_deploy(root)

    assert result.returncode != 0
    assert message in result.stderr
    assert not log.exists()


# Value: protects=backup retention only sees verified transfers and keeps the requested count;
# fails_when=bad data appears under a final name or a large count wraps the pruning offset;
# why_new=the publish and prune boundaries were only covered through command stubs;
# seam=none; no_claim=backup files and SHA validation are local, not produced by real LXD
@pytest.mark.parametrize("corrupt_transfer", (True, False))
def test_backup_publication_and_retention(tmp_path, monkeypatch, corrupt_transfer) -> None:
    root, _ = _checkout(tmp_path, monkeypatch)
    backups = tmp_path / "backups"
    existing = backups / "data-20260101T000000Z.tar.gz"
    existing.write_text("previous valid backup\n", encoding="utf-8")
    with (root / "deploy.env").open("a", encoding="utf-8") as config:
        config.write("DEPLOY_KEEP_BACKUPS=18446744073709551615\n")
    if corrupt_transfer:
        monkeypatch.setenv("DEPLOY_TEST_FAIL", "reject-backup")

    result = _run_deploy(root)

    assert existing.is_file()
    if corrupt_transfer:
        assert result.returncode != 0
        assert list(backups.iterdir()) == [existing]
    else:
        assert result.returncode == 0, result.stderr
        archives = set(backups.glob("data-*.tar.gz"))
        assert len(archives) == 2
        (current,) = archives - {existing}
        assert current.with_name(f"{current.name}.sha256").is_file()


@pytest.mark.parametrize(
    ("failure", "expected_backup", "unexpected_backup"),
    (
        ("lxc file pull", "Rollback options (snapshot:", "Data backup:"),
        ("sha256sum -c", "Rollback options (snapshot:", "Data backup:"),
        ("rsync", "Data backup:", "no LXD snapshot was captured"),
        ("tar producer", "Data backup:", "no LXD snapshot was captured"),
        ("signal", "Data backup:", "no LXD snapshot was captured"),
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
    ("failure", "logs", "diagnostic"),
    (
        ("docker compose build", "clean logs", "Deploy failed"),
        ("context override", "clean logs", "Resolved build context does not match"),
        ("logs --tail", "clean logs", "Deploy failed"),
        ("", "Traceback", "Post-deploy log check failed"),
    ),
)
# Value: protects=post-copy build and verification failures retain rollback guidance without
# starting an obsolete service; fails_when=restart state is not cleared after copy; why_new=
# build and log checks are distinct new failure boundaries; seam=none; no_claim=real
# Compose lifecycle and log parsing are mocked
def test_post_copy_failure_shows_restore_point_without_restart(
    tmp_path, monkeypatch, failure, logs, diagnostic
) -> None:
    root, log = _checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("DEPLOY_TEST_FAIL", failure)
    monkeypatch.setenv("DEPLOY_TEST_LOGS", logs)

    result = _run_deploy(root)

    assert result.returncode != 0
    assert diagnostic in result.stderr
    assert "Rollback options (snapshot:" in result.stderr
    assert "Data backup:" in result.stderr
    assert "Starting the previous service" not in result.stderr
    calls = log.read_text(encoding="utf-8")
    assert "docker compose start mai-gram" not in calls
    assert "ls -1t data-" not in calls


# Value: protects=only one validated container ID reaches the inspection command;
# fails_when=the script interpolates an unvalidated response from Compose;
# why_new=successful inspection did not exercise missing or malformed identifiers;
# seam=none; no_claim=SSH and Docker remain test fixtures
@pytest.mark.parametrize("container_id", ("", "unknown", "abcdef123456\nfedcba654321"))
def test_invalid_container_id_never_reaches_inspect(tmp_path, monkeypatch, container_id) -> None:
    root, log = _checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("DEPLOY_TEST_CONTAINER_ID", container_id)

    result = _run_deploy(root)

    assert result.returncode != 0
    assert "Expected a single Docker container ID" in result.stderr
    assert "docker inspect" not in log.read_text(encoding="utf-8")


def test_invalid_image_id_is_not_reported_as_running_image(tmp_path, monkeypatch) -> None:
    root, _ = _checkout(tmp_path, monkeypatch)
    monkeypatch.setenv("DEPLOY_TEST_IMAGE_ID", "unverified-image-id")

    result = _run_deploy(root)

    assert result.returncode != 0
    assert "Unexpected Docker image ID" in result.stderr
    assert "unverified-image-id" not in result.stdout
