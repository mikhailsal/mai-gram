"""Regression tests for rich draft Markdown."""

from mai_gram.core.md_to_telegram_rich import prepare_draft_markdown


def test_preview_keeps_table_and_closes_a_nested_code_fence() -> None:
    text = "| Example |\n| --- |\n| row |\n\n- Compare:\n  ````python\n  if a < b:"

    assert prepare_draft_markdown(text) == text + "\n  ````"


def test_preview_treats_html_and_media_syntax_as_text_outside_code() -> None:
    code = "```html\n<b>example</b>\n```"
    inline = "Use `x < y` and ``![x]``."
    text = code + "\n\n" + inline + "\n<b>Text</b> ![Diagram](https://example.invalid/diagram.png)"

    assert prepare_draft_markdown(text) == (
        code
        + "\n\n"
        + inline
        + "\n&lt;b>Text&lt;/b> &#33;[Diagram](https://example.invalid/diagram.png)"
    )


def test_preview_escapes_markup_after_an_indented_fence_ends() -> None:
    code = "- Sample:\n  ```html\n  <b>Example</b>\n\n"
    assert prepare_draft_markdown(code + "<b>Note</b>") == code + "&lt;b>Note&lt;/b>"
