"""Choosing a self-managed context while a chat is created, and removing it again."""

from __future__ import annotations

import contextlib
import os
import shutil
import time
import zipfile
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import select

from mai_gram.bot import context_setup
from mai_gram.bot.import_workflow import ImportSession, ImportState, ImportWorkflow
from mai_gram.bot.reset_workflow import ResetWorkflow
from mai_gram.bot.setup_finalizer import handle_guest_start
from mai_gram.bot.setup_workflow import SetupSession, SetupState, SetupWorkflow
from mai_gram.config_loaders import BotConfig, BotsConfigLoader
from mai_gram.context.files import ContextPaths, unlock_directories
from mai_gram.db.models import Chat
from mai_gram.messenger.base import IncomingMessage, MessageType, SendResult

if TYPE_CHECKING:
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession


def _message(callback_data: str | None = None, **fields: Any) -> IncomingMessage:
    values: dict[str, Any] = {
        "platform": "telegram",
        "user_id": "test-user",
        "chat_id": "test-chat",
        "message_id": "1",
        "message_type": MessageType.CALLBACK if callback_data else MessageType.COMMAND,
        "text": "",
        "callback_data": callback_data,
    }
    return IncomingMessage(**{**values, **fields})


def _bot(mode: str) -> BotConfig:
    return BotConfig(token="tok-" + "a", self_managed_context=mode)


def _sent(messenger: MagicMock) -> list[str]:
    return [call.args[0].text for call in messenger.send_message.await_args_list]


@pytest.fixture
def messenger() -> MagicMock:
    result = MagicMock()
    result.send_message = AsyncMock(return_value=SendResult(success=True, message_id="1"))
    result.delete_callback_source_message = AsyncMock(return_value=True)
    return result


@pytest.fixture
def settings() -> MagicMock:
    result = MagicMock(default_timezone="UTC")
    result.get_allowed_models.return_value = ["openrouter/free"]
    result.get_prompt_config.return_value = None
    result.get_available_templates.return_value = ["empty"]
    result.get_model_title.return_value = None
    result.get_model_id.side_effect = lambda key: key
    return result


@pytest.fixture
def problem(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    result = AsyncMock(return_value=None)
    monkeypatch.setattr(context_setup, "sandbox_problem", result)
    return result


@pytest.fixture
def database(session: AsyncSession) -> Any:
    with patch("mai_gram.bot.setup_workflow.get_session") as factory:
        factory.return_value.__aenter__ = AsyncMock(return_value=session)
        factory.return_value.__aexit__ = AsyncMock(return_value=False)
        yield session


async def _choose_template(
    messenger: MagicMock, settings: MagicMock, mode: str, **session_fields: Any
) -> SetupWorkflow:
    workflow = SetupWorkflow(
        messenger, settings, bot_config=_bot(mode), resolve_chat_id=lambda message: message.chat_id
    )
    workflow._sessions["test-user"] = SetupSession(
        user_id="test-user",
        chat_id="test-chat",
        state=SetupState.CHOOSING_TEMPLATE_GROUP,
        selected_model="openrouter/free",
        selected_prompt_text="Test prompt",
        **session_fields,
    )
    await workflow.handle_setup_callback(_message("tpl_group:__single__:empty"))
    return workflow


async def _created(database: AsyncSession) -> Chat | None:
    return (await database.execute(select(Chat))).scalar_one_or_none()


@pytest.mark.parametrize("choice", ["on", "off"])
async def test_ask_waits_for_the_answer(
    messenger: MagicMock,
    settings: MagicMock,
    problem: AsyncMock,
    database: AsyncSession,
    choice: str,
) -> None:
    workflow = await _choose_template(messenger, settings, "ask")
    assert await _created(database) is None
    assert "Who manages the model's context?" in _sent(messenger)[-1]

    await workflow.handle_setup_callback(_message(f"context:{choice}"))
    chat = await _created(database)
    assert chat is not None
    assert chat.self_managed_context is (choice == "on")
    assert ("managed by the model" in _sent(messenger)[-1]) is (choice == "on")
    assert not workflow.is_in_setup("test-user")


@pytest.mark.parametrize(
    ("mode", "missing", "enabled"),
    [("off", None, False), ("ask", None, False), ("on", None, True), ("on", "no bwrap", False)],
)
async def test_guest_chat_follows_the_bot_mode(
    messenger: MagicMock,
    settings: MagicMock,
    problem: AsyncMock,
    database: AsyncSession,
    mode: str,
    missing: str | None,
    enabled: bool,
) -> None:
    problem.return_value = missing
    settings.get_available_prompts.return_value = {"default": "Be brief."}
    await handle_guest_start(
        messenger,
        _message(),
        chat=None,
        chat_id="test-user@guest-bot",
        bot_config=_bot(mode),
        settings=settings,
        allowed_models=["openrouter/free"],
        allowed_prompts={"default": "Be brief."},
        session_factory=lambda: contextlib.nullcontext(database),
    )
    chat = await _created(database)
    assert chat is not None
    assert chat.self_managed_context is enabled


@pytest.mark.parametrize(
    ("mode", "missing", "enabled", "shown"),
    [
        ("off", None, False, None),
        ("on", None, True, "managed by the model"),
        ("on", "no bwrap", False, "unavailable here"),
        ("ask", "no bwrap", False, "unavailable here"),
    ],
)
async def test_modes_without_a_question(
    messenger: MagicMock,
    settings: MagicMock,
    problem: AsyncMock,
    database: AsyncSession,
    mode: str,
    missing: str | None,
    enabled: bool,
    shown: str | None,
) -> None:
    problem.return_value = missing
    await _choose_template(messenger, settings, mode)
    chat = await _created(database)
    assert chat is not None
    assert chat.self_managed_context is enabled
    if shown is None:
        assert "Context:" not in _sent(messenger)[-1]
        problem.assert_not_awaited()
    else:
        assert shown in _sent(messenger)[-1]


@pytest.mark.parametrize(("mode", "enabled"), [("on", True), ("ask", False), ("off", False)])
async def test_import_follows_the_bot_default(
    messenger: MagicMock, settings: MagicMock, problem: AsyncMock, mode: str, enabled: bool
) -> None:
    messenger.download_file = AsyncMock(return_value=b'[{"role": "user", "content": "hi"}]')
    workflow = ImportWorkflow(
        messenger,
        settings,
        get_allowed_models=lambda: ["openrouter/free"],
        resolve_chat_id=lambda message: message.chat_id,
        bot_config=_bot(mode),
    )
    workflow._sessions["test-user"] = ImportSession(
        user_id="test-user",
        chat_id="test-chat",
        state=ImportState.AWAITING_FILE,
        selected_model="openrouter/free",
        created_at=time.monotonic(),
    )
    save = AsyncMock(return_value=None)
    with patch("mai_gram.bot.import_workflow.save_imported_chat", save):
        await workflow.handle_document(
            _message(
                message_type=MessageType.DOCUMENT,
                document_file_id="file",
                document_file_name="import.json",
                document_file_size=10,
            )
        )
    assert save.await_args is not None
    assert save.await_args.kwargs["self_managed_context"] is enabled


def test_config_values(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    values = ['"ask"', '"on"', '"off"', "true", '"always"']
    entries = [
        f"[[bots]]\ntoken = 'tok-{index}'\nself_managed_context = {value}\n"
        for index, value in enumerate(values)
    ]
    path = tmp_path / "bots.toml"
    path.write_text("\n".join([*entries, "[[bots]]\ntoken = 'tok-none'\n"]), encoding="utf-8")

    configs = BotsConfigLoader(str(path)).get_bot_configs()
    modes = [config.self_managed_context for config in configs]
    assert modes == ["ask", "on", "off", "off", "off", "off"]
    assert "Ignoring self_managed_context = 'always'" in caplog.text


@pytest.fixture
def reset(messenger: MagicMock, tmp_path: Path) -> ResetWorkflow:
    return ResetWorkflow(
        messenger,
        presenter=MagicMock(),
        resolve_chat_id=lambda message: message.chat_id,
        clear_setup_session=MagicMock(),
        is_in_setup=MagicMock(return_value=False),
        is_in_import=MagicMock(return_value=False),
        clear_import_session=MagicMock(),
        memory_data_dir=str(tmp_path),
    )


async def test_reset_backs_up_the_transcript_and_deletes_locked_directories(
    reset: ResetWorkflow, session: AsyncSession, tmp_path: Path
) -> None:
    session.add(
        Chat(
            id="test-chat",
            user_id="test-user",
            bot_id="test-bot",
            llm_model="test/model",
            system_prompt="test",
        )
    )
    await session.flush()
    paths = ContextPaths.for_chat(tmp_path, "test-chat")
    paths.prepare()
    paths.write(paths.transcript, b'{"items": []}')
    image = paths.add_image(b"photo").rpartition("/")[2]
    locked = paths.context / "locked"
    (locked / "inner").mkdir(parents=True)
    (locked / "inner" / "notes.md").write_text("notes")
    locked.chmod(0)

    with patch("mai_gram.bot.reset_workflow.get_session") as factory:
        factory.return_value.__aenter__ = AsyncMock(return_value=session)
        factory.return_value.__aexit__ = AsyncMock(return_value=False)
        await reset.execute_reset(_message(), "test-chat")

    assert not paths.root.exists()
    (archive,) = (tmp_path / "backups").iterdir()
    with zipfile.ZipFile(archive) as backup:
        contents = {name.partition("/")[2]: backup.read(name) for name in backup.namelist()}
    assert contents["context/transcript.json"] == b'{"items": []}'
    assert contents["context/locked/inner/notes.md"] == b"notes"
    assert contents[f"images/{image}"] == b"photo"


async def test_a_path_too_long_to_copy_does_not_stop_the_reset(
    reset: ResetWorkflow, tmp_path: Path
) -> None:
    paths = ContextPaths.for_chat(tmp_path, "test-chat")
    paths.prepare()
    paths.write(paths.transcript, b'{"items": []}')
    directory = os.open(paths.context, os.O_RDONLY)
    for _ in range(20):
        os.mkdir("d" * 250, dir_fd=directory)
        child = os.open("d" * 250, os.O_RDONLY, dir_fd=directory)
        os.close(directory)
        directory = child
    os.close(os.open("deep", os.O_CREAT | os.O_WRONLY, dir_fd=directory))
    os.close(directory)

    archive = await reset.create_reset_backup("test-chat")
    assert archive is not None
    with zipfile.ZipFile(archive) as backup:
        assert any(name.endswith("context/transcript.json") for name in backup.namelist())
    unlock_directories(paths.context)
    shutil.rmtree(paths.root)


async def test_backup_does_not_follow_a_link_the_model_made(
    reset: ResetWorkflow, tmp_path: Path
) -> None:
    (tmp_path / "secret").write_text("secret")
    paths = ContextPaths.for_chat(tmp_path, "test-chat")
    paths.prepare()
    paths.transcript.symlink_to(tmp_path / "secret")
    (paths.context / "outside").symlink_to(tmp_path)
    (paths.context / os.fsdecode(b"\xff")).write_text("a name no archive can hold")
    os.mkfifo(paths.context / "pipe")

    archive = await reset.create_reset_backup("test-chat")
    assert archive is not None
    with zipfile.ZipFile(archive) as backup:
        assert not any("/context/" in name for name in backup.namelist())
