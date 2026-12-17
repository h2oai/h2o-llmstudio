import pytest
from bs4 import BeautifulSoup

from llm_studio.src.utils.plot_utils import format_for_markdown_visualization

CODE = 'if a < b && c > d:\n\n    print("<b>&lt;</b>")'
IMG = "<img src=x onerror=alert(1)>"


@pytest.mark.parametrize(
    "text, expected",
    [
        (f"text\n```\n{CODE}\n```\ntext", CODE),
        (f"```python\n{CODE}\n```", CODE),
        (f"```\n{CODE}", CODE),
        (f"~~~\n{CODE}\n~~~", CODE),
        (f"````\n```\n{CODE}\n```\n````", f"```\n{CODE}\n```"),
        ('1. item\n   ```\n   a < "b"\n   ```', 'a < "b"'),
        ('text\n\n    a < "b"', 'a < "b"'),
        ('inline `a < "b"` code', 'a < "b"'),
        ('inline ``a < "`"`` code', 'a < "`"'),
        ('mid ```a < "b"``` line', 'a < "b"'),
    ],
)
def test_format_for_markdown_visualization_shows_code_as_written(text, expected):
    soup = BeautifulSoup(format_for_markdown_visualization(text), "html.parser")

    assert [code.text.rstrip("\n") for code in soup.find_all("code")] == [expected]


def test_format_for_markdown_visualization_shows_prose_as_written():
    text = 'a < b & "c" <div>\n[x](http://localhost)'

    soup = BeautifulSoup(format_for_markdown_visualization(text), "html.parser")

    assert list(soup.p.stripped_strings) == text.split("\n")


def test_format_for_markdown_visualization_renders_markdown():
    text = "**bold**\n\n| a |\n|---|\n| b |\n\n```\ncode\n```"

    soup = BeautifulSoup(format_for_markdown_visualization(text), "html.parser")

    assert soup.strong.text == "bold"
    assert soup.td.text == "b"
    assert soup.select_one("pre > code.hljs").text == "code\n"


@pytest.mark.parametrize(
    "text",
    [
        IMG,
        "<script>alert(1)</script>",
        "<svg onload=alert(1)></svg>",
        f"```\n{IMG}\n```",
        f"```html\n{IMG}",
        f"~~~\n```\n~~~\n{IMG}\n```",
        f"````\n```\n{IMG}\n```\n````\n{IMG}",
        f"```\nx\n`````\n{IMG}",
        f"see ```\n{IMG}\n```\n{IMG}",
        f"```{IMG}\nx\n```",
        f'```"><svg/onload=alert(1)>\n{IMG}\n```',
        f"`{IMG}`",
        f"`` {IMG} `",
        f"it`s {IMG}",
        f"text\n\n    {IMG}\n\n{IMG}",
        f"</code></pre>\n\n{IMG}",
        f"a&#10;&#10;{IMG}&#13;&#13;{IMG}",
        "[x](javascript:alert(1)) [y](&#106;avascript:alert(1)) <javascript:alert(1)>",
        '![x](http://localhost "a\\" onerror=\\"alert(1)")',
    ],
)
def test_format_for_markdown_visualization_neutralizes_html(text):
    soup = BeautifulSoup(format_for_markdown_visualization(text), "html.parser")

    assert not soup.find_all(["script", "svg", "img"])
    for tag in soup.find_all(True):
        assert not [name for name in tag.attrs if name.startswith("on")]
        assert not str(tag.get("href")).startswith("javascript:")


@pytest.mark.parametrize("block", ["text", "# title", "- a", "1. a", "> a", "---"])
def test_format_for_markdown_visualization_is_a_single_html_block_for_wave(block):
    text = f"{block}\n\n```\na\n\nb\n```\n\n&#13;&#13;&#10;&#10;"

    rendered = format_for_markdown_visualization(text)

    assert rendered.startswith("<")
    assert "\n" not in rendered
    assert "\r" not in rendered
