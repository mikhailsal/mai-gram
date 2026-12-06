"""Regression tests for rich draft Markdown."""

import pytest

from mai_gram.core.md_to_telegram_rich import prepare_draft_markdown


def test_preview_keeps_table_and_closes_a_top_level_code_fence() -> None:
    text = "| Example |\n| --- |\n| row |\n\n````python\nif a < b:"

    assert prepare_draft_markdown(text) == text + "\n````"


def test_preview_leaves_indented_fence_placement_to_telegram() -> None:
    text = "- Compare:\n  ```python\n  if a < b:"

    assert prepare_draft_markdown(text) == text


def test_final_checks_fences_after_an_indented_code_block() -> None:
    text = " ```py\n print(1)\n ```\n\n```py\nprint(2)"

    assert prepare_draft_markdown(text, close_indented_fences=True) == text + "\n```"


@pytest.mark.parametrize(
    "text",
    [
        "<b>Note</b>",
        "![Diagram](https://example.invalid/diagram.png)",
        "- Sample:\n  ```text\n  Example\n\n<b>Note</b>",
        "  ```text\nExample\n```\n<b>Note</b>",
        "`<b>Example</b>`",
    ],
)
def test_preview_rejects_raw_markup_regardless_of_code_boundaries(text: str) -> None:
    assert prepare_draft_markdown(text) is None
