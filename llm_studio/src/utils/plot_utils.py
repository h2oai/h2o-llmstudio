import html
from dataclasses import dataclass

from markdown_it import MarkdownIt

PLOT_ENCODINGS = ["image", "html", "df"]


@dataclass
class PlotData:
    """
    Data to plot.

    Args:
        data: the data to plot:
            - a base64 encoded PNG if `encoding` is `png`.
            - a string in HTML if `encoding` is `html`.
            - a path to a parquet file if `encoding` is `df`.
        encoding: the encoding of the data, one of PLOT_ENCODINGS.
    """

    data: str
    encoding: str

    def __post_init__(self):
        assert self.encoding in PLOT_ENCODINGS, f"Unknown plot encoding {self.encoding}"


def get_line_separator_html():
    return (
        "<div style='height: 1px; width: 100%; margin: 1em 0; "
        "background-color: white; background-color: var(--text);'></div>"
    )


def decode_bytes(chunks: list[bytes]):
    """Decodes bytes to string

    Args:
        chunks: byte chunks

    Returns:
        list of decoded strings
    """
    decoded_tokens = []
    buffer = b""

    for chunk in chunks:
        combined = buffer + chunk
        try:
            # Try to decode the combined bytes
            decoded_tokens.append(combined.decode("utf-8"))
            # If successful, clear the buffer
            buffer = b""
        except UnicodeDecodeError:
            # If decoding failed, keep the current chunk in the buffer
            # and attempt to combine it with the next chunk
            buffer = chunk

    # Attempt to decode any remaining bytes in the buffer
    try:
        decoded_tokens.append(buffer.decode("utf-8"))
    except UnicodeDecodeError:
        pass

    return decoded_tokens


def _render_code_block(code: str, *_: str) -> str:
    return f'<pre><code class="hljs">{html.escape(code)}</code></pre>'


def format_for_markdown_visualization(text: str) -> str:
    """
    Renders Markdown to HTML, with any HTML in the text escaped.

    Wave cannot do this safely: it renders HTML in Markdown cells, inserts fenced code
    unescaped, and escapes already escaped code a second time.
    """
    markdown = MarkdownIt(
        "js-default",
        {"html": False, "breaks": True, "highlight": _render_code_block},
    )
    # These rules are about 20x slower on unmatched brackets, which stalls validation
    markdown.disable(["link", "image"])
    # Wave keeps an HTML block as it is, but ends the block at the first blank line
    return markdown.render(text).translate({ord("\n"): "&#10;", ord("\r"): "&#13;"})


def list_to_markdown_representation(
    tokens: list[str], masks: list[bool], pad_token: int, num_chars: int = 65
):
    """
    Creates a markdown representation string from a list of tokens,
    with HTML line breaks after 'num_chars' characters.
    Masked tokens will be emphasized in HTML representation.

    """
    x = []
    sublist: list[str] = []
    raw_sublist: list[str] = []
    for token, mask in zip(tokens, masks, strict=False):
        if len(token) + len(", ".join(raw_sublist)) > num_chars:
            x.append(", ".join(sublist))
            sublist = []
            raw_sublist = []

        raw_sublist.append(token)
        token_formatted = html.escape(token)
        if mask:
            token_formatted = f"""***{token_formatted}***"""
        elif token == pad_token:
            token_formatted = f"""<span style="color: rgba(70, 70, 70, 0.5);">{
                token_formatted
            }</span>"""
        sublist.append(token_formatted)

    if sublist:  # add any remaining items in sublist
        x.append(", ".join(sublist))

    list_representation = "\n[" + "<br />".join(x) + "]\n"
    return list_representation
