#!/usr/bin/env python3
"""Build a standalone, self-contained HTML report from the experiment markdown.

Run with:  uv run python experiments/build_report_html.py

Reads (fresh at runtime, never hardcoded):
  - outputs/reports/experiment_report.md   (main content)
  - outputs/reports/data_profile.md        (optional appendix)
  - outputs/figures/*.png                  (embedded inline as base64)

Writes:
  - outputs/reports/experiment_report.html (single self-contained file)

Standard library only (base64, pathlib, html, re, glob). No third-party deps.
"""

from __future__ import annotations

import base64
import glob
import html
import re
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "outputs" / "reports"
FIGURES_DIR = ROOT / "outputs" / "figures"
MAIN_MD = REPORTS_DIR / "experiment_report.md"
PROFILE_MD = REPORTS_DIR / "data_profile.md"
OUT_HTML = REPORTS_DIR / "experiment_report.html"

DATASET_NOTE = (
    "Public-benchmark ML comparison (Z-Alizadeh Sani CAD dataset). "
    "For research only — not clinical advice and no claim of diagnostic validity."
)


# --------------------------------------------------------------------------- #
# Figure embedding
# --------------------------------------------------------------------------- #
def load_figures() -> dict[str, str]:
    """Return {filename: data-uri} for every PNG in the figures dir.

    Missing directory -> empty dict (graceful skip).
    """
    figs: dict[str, str] = {}
    if not FIGURES_DIR.is_dir():
        return figs
    for path in sorted(glob.glob(str(FIGURES_DIR / "*.png"))):
        p = Path(path)
        try:
            data = p.read_bytes()
        except OSError:
            continue
        b64 = base64.b64encode(data).decode("ascii")
        figs[p.name] = f"data:image/png;base64,{b64}"
    return figs


def img_tag(filename: str, data_uri: str, *, klass: str = "fig") -> str:
    alt = html.escape(filename, quote=True)
    return (
        f'<figure class="{klass}">'
        f'<img src="{data_uri}" alt="{alt}" loading="lazy">'
        f'<figcaption>{html.escape(filename)}</figcaption>'
        f"</figure>"
    )


# --------------------------------------------------------------------------- #
# Inline markdown -> HTML
# --------------------------------------------------------------------------- #
_CODE_TOKEN = "\x00CODE{}\x00"


def render_inline(text: str) -> str:
    """Convert inline markdown to HTML on a single line of text.

    Order matters: protect inline code spans first (so their contents are not
    re-processed), escape HTML, then apply links / bold / italic, then restore
    code spans.
    """
    code_spans: list[str] = []

    def _stash_code(m: re.Match) -> str:
        code_spans.append(m.group(2))
        return _CODE_TOKEN.format(len(code_spans) - 1)

    # Stash `inline code` before escaping so backticked text is literal.
    # Support one-or-more backtick fences (``x``) and empty spans (``).
    text = re.sub(r"(`+)(.*?)\1", _stash_code, text)

    # Escape everything else.
    text = html.escape(text, quote=False)

    # Links: [text](url)  -- text may contain already-escaped chars.
    def _link(m: re.Match) -> str:
        label = m.group(1)
        url = m.group(2).strip()
        safe_url = html.escape(url, quote=True)
        return f'<a href="{safe_url}">{label}</a>'

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link, text)

    # Bold (**x**) before italic so the ** delimiters are consumed first and a
    # single-* italic can still wrap text that contains bold.
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    # Italic: a single * not adjacent to another *, content may not contain *.
    text = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<em>\1</em>", text)

    # Restore code spans, escaping their literal contents.
    def _restore(m: re.Match) -> str:
        idx = int(m.group(1))
        return f"<code>{html.escape(code_spans[idx], quote=False)}</code>"

    text = re.sub(r"\x00CODE(\d+)\x00", _restore, text)
    return text


# --------------------------------------------------------------------------- #
# Block-level markdown -> HTML
# --------------------------------------------------------------------------- #
def slugify(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)  # strip any inline html
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-+", "-", text).strip("-")
    return text or "section"


def is_table_separator(line: str) -> bool:
    """True for rows like |---|:--:|---| used under a table header."""
    s = line.strip().strip("|")
    if not s:
        return False
    cells = [c.strip() for c in s.split("|")]
    if not cells:
        return False
    return all(re.fullmatch(r":?-{1,}:?", c) is not None for c in cells)


def split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


class MarkdownConverter:
    """Convert the markdown subset used by these reports into HTML.

    Supported: ATX headings, pipe tables, unordered lists, blockquotes,
    fenced code blocks, inline code/bold/italic/links, paragraphs.
    Also rewrites mentions of known figure filenames into inline images.
    """

    def __init__(self, figures: dict[str, str], heading_offset: int = 0):
        self.figures = figures
        self.heading_offset = heading_offset  # bump heading levels for appendix
        self.used_inline_figs: set[str] = set()
        self.slugs: set[str] = set()
        self.toc: list[tuple[str, str]] = []  # (slug, title) for H2 headings

    def _unique_slug(self, base: str) -> str:
        slug = base
        i = 2
        while slug in self.slugs:
            slug = f"{base}-{i}"
            i += 1
        self.slugs.add(slug)
        return slug

    def _inline_figures_for(self, line: str) -> str:
        """If a line mentions known figure filenames, return inline <img> html."""
        out = []
        for name in self.figures:
            if name in line and name not in self.used_inline_figs:
                out.append(img_tag(name, self.figures[name], klass="fig inline-fig"))
                self.used_inline_figs.add(name)
        return "".join(out)

    def convert(self, text: str) -> str:
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        html_parts: list[str] = []
        i = 0
        n = len(lines)

        while i < n:
            line = lines[i]
            stripped = line.strip()

            # Blank line -> separator
            if not stripped:
                i += 1
                continue

            # Fenced code block
            fence = re.match(r"^(```+|~~~+)(.*)$", stripped)
            if fence:
                lang = fence.group(2).strip()
                code_lines: list[str] = []
                i += 1
                while i < n and not re.match(r"^(```+|~~~+)\s*$", lines[i].strip()):
                    code_lines.append(lines[i])
                    i += 1
                i += 1  # skip closing fence
                code = html.escape("\n".join(code_lines), quote=False)
                cls = f' class="lang-{html.escape(lang, quote=True)}"' if lang else ""
                html_parts.append(f"<pre><code{cls}>{code}</code></pre>")
                continue

            # ATX heading
            heading = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", stripped)
            if heading:
                level = min(6, len(heading.group(1)) + self.heading_offset)
                inner = render_inline(heading.group(2))
                base = slugify(heading.group(2))
                slug = self._unique_slug(base)
                if level == 2:
                    self.toc.append((slug, re.sub(r"<[^>]+>", "", inner)))
                html_parts.append(
                    f'<h{level} id="{slug}">{inner}</h{level}>'
                )
                # Inline any figures mentioned within the heading text (rare).
                figs = self._inline_figures_for(stripped)
                if figs:
                    html_parts.append(figs)
                i += 1
                continue

            # Pipe table: current line has a pipe and next line is a separator
            if "|" in line and i + 1 < n and is_table_separator(lines[i + 1]):
                header = split_row(line)
                i += 2  # skip header + separator
                rows: list[list[str]] = []
                while i < n and lines[i].strip() and "|" in lines[i]:
                    if is_table_separator(lines[i]):
                        i += 1
                        continue
                    rows.append(split_row(lines[i]))
                    i += 1
                html_parts.append(self._render_table(header, rows))
                continue

            # Blockquote (possibly multi-line)
            if stripped.startswith(">"):
                quote_lines: list[str] = []
                while i < n and lines[i].strip().startswith(">"):
                    quote_lines.append(re.sub(r"^\s*>\s?", "", lines[i]))
                    i += 1
                inner = render_inline(" ".join(q for q in quote_lines))
                html_parts.append(f"<blockquote><p>{inner}</p></blockquote>")
                continue

            # Unordered list (- or *), supports nested indentation lightly
            if re.match(r"^\s*[-*]\s+", line):
                list_html, i = self._render_list(lines, i)
                html_parts.append(list_html)
                continue

            # Paragraph: collect consecutive non-blank, non-special lines
            para_lines: list[str] = []
            while i < n:
                l = lines[i]
                s = l.strip()
                if not s:
                    break
                if (
                    re.match(r"^#{1,6}\s", s)
                    or s.startswith(">")
                    or re.match(r"^\s*[-*]\s+", l)
                    or re.match(r"^(```+|~~~+)", s)
                    or ("|" in l and i + 1 < n and is_table_separator(lines[i + 1]))
                ):
                    break
                para_lines.append(l)
                i += 1
            para_text = "\n".join(para_lines)
            inner = render_inline(para_text).replace("\n", "<br>\n")
            html_parts.append(f"<p>{inner}</p>")
            # Inline figures referenced in this paragraph.
            figs = self._inline_figures_for(para_text)
            if figs:
                html_parts.append(figs)

        return "\n".join(html_parts)

    def _render_list(self, lines: list[str], i: int) -> tuple[str, int]:
        items: list[str] = []
        n = len(lines)
        # Determine base indent of this list.
        base_indent = len(lines[i]) - len(lines[i].lstrip())
        out = ["<ul>"]
        while i < n:
            l = lines[i]
            if not l.strip():
                # allow a single blank line inside list, then check continuation
                if i + 1 < n and re.match(r"^\s*[-*]\s+", lines[i + 1]):
                    i += 1
                    continue
                break
            m = re.match(r"^(\s*)[-*]\s+(.*)$", l)
            if not m:
                break
            indent = len(m.group(1))
            if indent < base_indent:
                break
            if indent > base_indent:
                # nested list
                nested, i = self._render_list(lines, i)
                # attach to previous item
                if out and out[-1].endswith("</li>"):
                    out[-1] = out[-1][: -len("</li>")] + nested + "</li>"
                else:
                    out.append(nested)
                continue
            content = render_inline(m.group(2))
            out.append(f"<li>{content}</li>")
            i += 1
        out.append("</ul>")
        return "\n".join(out), i

    def _render_table(self, header: list[str], rows: list[list[str]]) -> str:
        ncols = len(header)
        thead = "".join(f"<th>{render_inline(h)}</th>" for h in header)
        body_rows = []
        for r in rows:
            cells = list(r) + [""] * (ncols - len(r))  # pad short rows
            cells = cells[:ncols] if len(cells) > ncols else cells
            tds = "".join(f"<td>{render_inline(c)}</td>" for c in cells)
            body_rows.append(f"<tr>{tds}</tr>")
        body = "\n".join(body_rows)
        return (
            '<div class="table-wrap"><table>'
            f"<thead><tr>{thead}</tr></thead>"
            f"<tbody>{body}</tbody>"
            "</table></div>"
        )


# --------------------------------------------------------------------------- #
# Page assembly
# --------------------------------------------------------------------------- #
CSS = """
:root {
  --accent: #0e7c86;          /* medical teal */
  --accent-dark: #0a5b63;
  --accent-soft: #e3f3f4;
  --bg: #f6f8f9;
  --surface: #ffffff;
  --text: #1c2b2d;
  --muted: #5d6f72;
  --border: #d8e1e3;
  --code-bg: #f0f3f4;
  --zebra: #f3f8f8;
  --maxw: 860px;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
    Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji", sans-serif;
  color: var(--text);
  background: var(--bg);
  line-height: 1.65;
  font-size: 16px;
}
a { color: var(--accent-dark); }
a:hover { color: var(--accent); }

.banner {
  background: linear-gradient(135deg, var(--accent) 0%, var(--accent-dark) 100%);
  color: #fff;
  padding: 2.4rem 1.5rem;
}
.banner-inner { max-width: 1180px; margin: 0 auto; }
.banner h1 { margin: 0 0 .35rem; font-size: 1.9rem; line-height: 1.25; }
.banner .subtitle { margin: 0; opacity: .92; font-size: 1rem; max-width: 760px; }

.layout {
  max-width: 1180px;
  margin: 0 auto;
  display: grid;
  grid-template-columns: 250px minmax(0, 1fr);
  gap: 2rem;
  padding: 1.75rem 1.5rem 3rem;
}
nav.toc {
  position: sticky;
  top: 1rem;
  align-self: start;
  max-height: calc(100vh - 2rem);
  overflow: auto;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1rem 1.1rem;
  font-size: .9rem;
}
nav.toc h2 {
  margin: 0 0 .6rem;
  font-size: .78rem;
  letter-spacing: .08em;
  text-transform: uppercase;
  color: var(--muted);
}
nav.toc ol { list-style: none; margin: 0; padding: 0; counter-reset: toc; }
nav.toc li { margin: .15rem 0; }
nav.toc a {
  display: block;
  padding: .25rem .5rem;
  border-radius: 6px;
  text-decoration: none;
  color: var(--text);
  border-left: 3px solid transparent;
}
nav.toc a:hover { background: var(--accent-soft); border-left-color: var(--accent); }

main.content {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 2rem 2.4rem 2.6rem;
  min-width: 0;
}
.article { max-width: var(--maxw); margin: 0 auto; }

main h1 { font-size: 1.7rem; margin-top: 0; }
main h2 {
  font-size: 1.35rem;
  margin-top: 2.2rem;
  padding-bottom: .35rem;
  border-bottom: 2px solid var(--accent-soft);
  scroll-margin-top: 1rem;
}
main h3 { font-size: 1.12rem; margin-top: 1.6rem; }
main h4 { font-size: 1rem; margin-top: 1.3rem; color: var(--accent-dark); }
p { margin: .75rem 0; }

code {
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
  background: var(--code-bg);
  padding: .12em .4em;
  border-radius: 5px;
  font-size: .88em;
}
pre {
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1rem 1.1rem;
  overflow-x: auto;
}
pre code { background: none; padding: 0; font-size: .85rem; }

blockquote {
  margin: 1rem 0;
  padding: .6rem 1.1rem;
  border-left: 4px solid var(--accent);
  background: var(--accent-soft);
  border-radius: 0 8px 8px 0;
  color: var(--text);
}
blockquote p { margin: 0; }

.table-wrap { overflow-x: auto; margin: 1.1rem 0; }
table {
  border-collapse: collapse;
  width: 100%;
  font-size: .92rem;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
}
thead th {
  background: var(--accent);
  color: #fff;
  text-align: left;
  padding: .6rem .8rem;
  font-weight: 600;
  white-space: nowrap;
}
tbody td { padding: .5rem .8rem; border-top: 1px solid var(--border); }
tbody tr:nth-child(even) { background: var(--zebra); }
tbody tr:hover { background: var(--accent-soft); }

figure.fig { margin: 1.4rem 0; text-align: center; }
figure.fig img {
  max-width: 100%;
  height: auto;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: #fff;
}
figure.fig figcaption {
  margin-top: .5rem;
  font-size: .82rem;
  color: var(--muted);
  font-family: "SFMono-Regular", Consolas, monospace;
}
.inline-fig { margin-top: .8rem; }

.gallery {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
  gap: 1.2rem;
}
.gallery figure.fig { margin: 0; }

ul { padding-left: 1.4rem; }
li { margin: .2rem 0; }

footer.report-footer {
  max-width: 1180px;
  margin: 0 auto;
  padding: 1.5rem;
  color: var(--muted);
  font-size: .85rem;
  text-align: center;
}
footer.report-footer .note { max-width: 760px; margin: .4rem auto 0; }

@media (max-width: 820px) {
  .layout { grid-template-columns: 1fr; }
  nav.toc { position: static; max-height: none; }
  main.content { padding: 1.4rem 1.2rem; }
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg: #11181a;
    --surface: #182123;
    --text: #e7eded;
    --muted: #9fb1b3;
    --border: #2a3a3d;
    --code-bg: #10191b;
    --zebra: #1d292b;
    --accent-soft: #163036;
  }
  body { background: var(--bg); }
  thead th { background: var(--accent-dark); }
  figure.fig img { background: #fff; }
  blockquote { color: var(--text); }
}
"""


def build_toc(toc: list[tuple[str, str]]) -> str:
    if not toc:
        return ""
    items = "\n".join(
        f'<li><a href="#{slug}">{html.escape(title)}</a></li>' for slug, title in toc
    )
    return (
        '<nav class="toc" aria-label="Table of contents">'
        "<h2>On this page</h2>"
        f"<ol>{items}</ol>"
        "</nav>"
    )


def build_gallery(figures: dict[str, str]) -> str:
    if not figures:
        return ""
    cards = "\n".join(
        img_tag(name, uri) for name, uri in figures.items()
    )
    return (
        '<section><h2 id="figures">Figures</h2>'
        '<p>All figures generated by the experiment, embedded inline.</p>'
        f'<div class="gallery">{cards}</div></section>'
    )


def extract_title(md_text: str) -> str:
    for line in md_text.splitlines():
        m = re.match(r"^#\s+(.*)", line.strip())
        if m:
            return re.sub(r"`", "", m.group(1)).strip()
    return "Experiment Report"


def main() -> int:
    if not MAIN_MD.is_file():
        raise SystemExit(f"Main report not found: {MAIN_MD}")

    main_md = MAIN_MD.read_text(encoding="utf-8")
    figures = load_figures()

    converter = MarkdownConverter(figures)
    body_html = converter.convert(main_md)

    # Optional appendix.
    appendix_html = ""
    if PROFILE_MD.is_file():
        profile_md = PROFILE_MD.read_text(encoding="utf-8")
        # Render the profile with its headings pushed down one level so the
        # appendix H2 stays the top-level entry in the TOC.
        appendix_conv = MarkdownConverter(figures, heading_offset=1)
        # Reuse already-inlined figures so the same image isn't injected twice.
        appendix_conv.used_inline_figs = converter.used_inline_figs
        profile_body = appendix_conv.convert(profile_md)
        converter.used_inline_figs = appendix_conv.used_inline_figs
        appendix_html = (
            '<section><h2 id="appendix-data-profile">Appendix: Data Profile</h2>'
            f"{profile_body}</section>"
        )
        # Add the appendix heading to the main TOC.
        converter.toc.append(("appendix-data-profile", "Appendix: Data Profile"))

    # Gallery + its TOC entry (placed last).
    gallery_html = build_gallery(figures)
    if gallery_html:
        converter.toc.append(("figures", "Figures"))

    toc_html = build_toc(converter.toc)
    title = extract_title(main_md)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{CSS}</style>
</head>
<body>
<header class="banner">
  <div class="banner-inner">
    <h1>{html.escape(title)}</h1>
    <p class="subtitle">{html.escape(DATASET_NOTE)}</p>
  </div>
</header>
<div class="layout">
  {toc_html}
  <main class="content">
    <div class="article">
      {body_html}
      {appendix_html}
      {gallery_html}
    </div>
  </main>
</div>
<footer class="report-footer">
  <div>Generated from <code>experiment_report.md</code></div>
  <div class="note">{html.escape(DATASET_NOTE)}</div>
</footer>
</body>
</html>
"""
    OUT_HTML.write_text(page, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")
    print(f"Embedded {len(figures)} figure(s): {', '.join(figures) or '(none)'}")
    print(f"TOC entries: {len(converter.toc)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
