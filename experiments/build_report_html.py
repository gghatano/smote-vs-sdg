#!/usr/bin/env python3
"""Build a standalone, self-contained *tabbed Japanese* HTML report.

Run with:  uv run python experiments/build_report_html.py

Reads (fresh at runtime, never hardcoded):
  - outputs/reports/experiment_report.md    (main content, split by H2 into tabs)
  - outputs/reports/engineering_notes.md    (engineering / preprocessing tab)
  - outputs/reports/data_profile.md         (appended to the engineering tab)
  - outputs/figures/*.png                   (embedded inline as base64)

Writes:
  - outputs/reports/experiment_report.html  (single self-contained file)

The report is organised into tabs (概要 / 実験設計 / 主要な結果 /
SMOTE vs 合成生成 / 解釈・制約 / エンジニアリング・前処理 / 図) so that the
core results, the interpretation, and the engineering detail each get their own
view. Tabs are progressive-enhancement: with JavaScript disabled every panel is
shown stacked, so the report is always fully readable.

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
GLOSSARY_MD = REPORTS_DIR / "method_glossary.md"
ENGINEERING_MD = REPORTS_DIR / "engineering_notes.md"
PROFILE_MD = REPORTS_DIR / "data_profile.md"
OUT_HTML = REPORTS_DIR / "experiment_report.html"

DATASET_NOTE = (
    "公開ベンチマークによる機械学習手法の比較（Z-Alizadeh Sani CAD データセット）。"
    "研究目的のみ — 臨床的助言ではなく、診断的有効性についてのいかなる主張も行いません。"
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
        self.heading_offset = heading_offset  # bump heading levels within a tab
        self.used_inline_figs: set[str] = set()
        self.slugs: set[str] = set()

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

            # Thematic break (horizontal rule): a line of only ---, ***, or ___.
            if re.fullmatch(r"-{3,}|\*{3,}|_{3,}", stripped):
                html_parts.append("<hr>")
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
                html_parts.append(f'<h{level} id="{slug}">{inner}</h{level}>')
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
# Section splitting for the main report
# --------------------------------------------------------------------------- #
def split_numbered_sections(md_text: str) -> tuple[str, dict[int, str]]:
    """Split the main report into a preamble and {section_number: markdown}.

    Sections are H2 headings of the form ``## <n>. <title>``.
    """
    lines = md_text.replace("\r\n", "\n").split("\n")
    preamble: list[str] = []
    sections: dict[int, list[str]] = {}
    cur: int | None = None
    for line in lines:
        m = re.match(r"^##\s+(\d+)\.\s+.*$", line.strip())
        if m:
            cur = int(m.group(1))
            sections[cur] = [line]
        elif cur is None:
            preamble.append(line)
        else:
            sections[cur].append(line)
    return "\n".join(preamble), {k: "\n".join(v) for k, v in sections.items()}


def extract_title(md_text: str) -> str:
    for line in md_text.splitlines():
        m = re.match(r"^#\s+(.*)", line.strip())
        if m:
            return re.sub(r"`", "", m.group(1)).strip()
    return "実験レポート"


def extract_subtitle(preamble: str) -> str:
    """The single italic line right under the H1, if any."""
    for line in preamble.splitlines():
        s = line.strip()
        if s.startswith("*") and s.endswith("*") and len(s) > 2:
            return s
    return ""


# --------------------------------------------------------------------------- #
# Tab assembly
# --------------------------------------------------------------------------- #
# (tab id, tab label, [section numbers from experiment_report.md])
TAB_LAYOUT: list[tuple[str, str, list[int]]] = [
    ("overview", "概要", [0, 1]),
    ("design", "実験設計", [2]),
    ("results", "主要な結果", [3]),
    ("compare", "SMOTE vs 合成生成", [4, 5, 6]),
    ("interpret", "解釈・制約", [7, 8, 9]),
]


def build_gallery(figures: dict[str, str]) -> str:
    if not figures:
        return "<p>図はありません。</p>"
    cards = "\n".join(img_tag(name, uri) for name, uri in figures.items())
    return (
        "<p>実験によって生成されたすべての図を、インラインで埋め込んで一覧表示します。</p>"
        f'<div class="gallery">{cards}</div>'
    )


def build_tabs(sections: dict[int, str], figures: dict[str, str]) -> tuple[str, str]:
    """Return (tab_buttons_html, tab_panels_html)."""
    buttons: list[str] = []
    panels: list[str] = []
    first = True

    def add_panel(tab_id: str, label: str, body_html: str) -> None:
        nonlocal first
        active = " active" if first else ""
        selected = "true" if first else "false"
        tabindex = "0" if first else "-1"
        buttons.append(
            f'<button class="tab-btn{active}" role="tab" id="tab-{tab_id}" '
            f'aria-controls="panel-{tab_id}" aria-selected="{selected}" '
            f'tabindex="{tabindex}" data-target="panel-{tab_id}">{html.escape(label)}</button>'
        )
        panels.append(
            f'<section class="panel{active}" role="tabpanel" id="panel-{tab_id}" '
            f'aria-labelledby="tab-{tab_id}"><div class="article">{body_html}</div></section>'
        )
        first = False

    # Content tabs from the main report. The method-glossary tab is inserted
    # just before the interpretation tab so that "how each method works" sits
    # next to the results that compare them.
    for tab_id, label, nums in TAB_LAYOUT:
        if tab_id == "interpret" and GLOSSARY_MD.is_file():
            conv = MarkdownConverter(figures)
            add_panel("methods", "手法の解説",
                      conv.convert(GLOSSARY_MD.read_text(encoding="utf-8")))
        md = "\n\n".join(sections[n] for n in nums if n in sections)
        if not md.strip():
            continue
        conv = MarkdownConverter(figures)
        add_panel(tab_id, label, conv.convert(md))

    # Engineering / preprocessing tab (engineering notes + data profile appendix).
    eng_parts: list[str] = []
    if ENGINEERING_MD.is_file():
        conv = MarkdownConverter(figures)
        eng_parts.append(conv.convert(ENGINEERING_MD.read_text(encoding="utf-8")))
    if PROFILE_MD.is_file():
        conv = MarkdownConverter(figures)
        eng_parts.append('<hr class="section-divider">')
        eng_parts.append(conv.convert(PROFILE_MD.read_text(encoding="utf-8")))
    if eng_parts:
        add_panel("engineering", "エンジニアリング・前処理", "\n".join(eng_parts))

    # Figures tab.
    add_panel("figures", "図", "<h2>図</h2>" + build_gallery(figures))

    tablist = (
        '<div class="tabs-bar" role="tablist" aria-label="レポートのセクション">'
        + "\n".join(buttons)
        + "</div>"
    )
    return tablist, "\n".join(panels)


# --------------------------------------------------------------------------- #
# Page CSS / JS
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
  --maxw: 900px;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
    "Hiragino Kaku Gothic ProN", "Hiragino Sans", "Noto Sans JP", Meiryo,
    Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji", sans-serif;
  color: var(--text);
  background: var(--bg);
  line-height: 1.75;
  font-size: 16px;
}
a { color: var(--accent-dark); }
a:hover { color: var(--accent); }

.banner {
  background: linear-gradient(135deg, var(--accent) 0%, var(--accent-dark) 100%);
  color: #fff;
  padding: 2.2rem 1.5rem 1.4rem;
}
.banner-inner { max-width: 1120px; margin: 0 auto; }
.banner h1 { margin: 0 0 .4rem; font-size: 1.7rem; line-height: 1.3; }
.banner .subtitle { margin: 0; opacity: .93; font-size: .95rem; max-width: 820px; }
.banner code {
  background: rgba(255, 255, 255, .18);
  color: #f4fbfb;
  border-radius: 4px;
}

.shell { max-width: 1120px; margin: 0 auto; padding: 0 1.5rem 3rem; }

/* Tab bar */
.tabs-bar {
  display: flex;
  flex-wrap: wrap;
  gap: .4rem;
  position: sticky;
  top: 0;
  z-index: 5;
  background: var(--bg);
  padding: .9rem 0 .7rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 1.4rem;
}
.tab-btn {
  appearance: none;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--muted);
  font: inherit;
  font-size: .92rem;
  font-weight: 600;
  padding: .5rem 1rem;
  border-radius: 999px;
  cursor: pointer;
  transition: background .15s, color .15s, border-color .15s;
  white-space: nowrap;
}
.tab-btn:hover { background: var(--accent-soft); color: var(--accent-dark); }
.tab-btn.active {
  background: var(--accent);
  color: #fff;
  border-color: var(--accent);
}
.tab-btn:focus-visible { outline: 2px solid var(--accent-dark); outline-offset: 2px; }

/* Panels: without JS, all panels are shown (progressive enhancement). */
.panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1.6rem 2rem 2.2rem;
  min-width: 0;
  margin-bottom: 1.4rem;
}
.js-tabs .panel { display: none; }
.js-tabs .panel.active { display: block; animation: fade .2s ease; }
@keyframes fade { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }
.article { max-width: var(--maxw); margin: 0 auto; }

h1 { font-size: 1.6rem; }
.panel h1 { font-size: 1.4rem; margin-top: .2rem; }
.panel h2 {
  font-size: 1.3rem;
  margin-top: 1.9rem;
  padding-bottom: .35rem;
  border-bottom: 2px solid var(--accent-soft);
  scroll-margin-top: 4.5rem;
}
.panel h2:first-child { margin-top: .2rem; }
.panel h3 { font-size: 1.1rem; margin-top: 1.5rem; }
.panel h4 { font-size: 1rem; margin-top: 1.2rem; color: var(--accent-dark); }
p { margin: .7rem 0; }

.section-divider {
  border: none;
  border-top: 2px dashed var(--border);
  margin: 2.4rem 0 1.6rem;
}
.panel hr {
  border: none;
  border-top: 1px solid var(--border);
  margin: 2rem 0;
}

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
  padding: .55rem .8rem;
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
  grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
  gap: 1.2rem;
}
.gallery figure.fig { margin: 0; }

ul { padding-left: 1.4rem; }
li { margin: .25rem 0; }

footer.report-footer {
  max-width: 1120px;
  margin: 0 auto;
  padding: 1.5rem;
  color: var(--muted);
  font-size: .85rem;
  text-align: center;
}
footer.report-footer .note { max-width: 820px; margin: .4rem auto 0; }

@media (max-width: 720px) {
  .panel { padding: 1.2rem 1.1rem 1.6rem; }
  .banner h1 { font-size: 1.4rem; }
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
  .tabs-bar { background: var(--bg); }
  thead th { background: var(--accent-dark); }
  figure.fig img { background: #fff; }
  blockquote { color: var(--text); }
}
"""

JS = """
(function () {
  var root = document.getElementById('report');
  if (!root) return;
  root.classList.add('js-tabs');
  var btns = Array.prototype.slice.call(root.querySelectorAll('.tab-btn'));
  var panels = Array.prototype.slice.call(root.querySelectorAll('.panel'));

  function activate(target, focus) {
    btns.forEach(function (b) {
      var on = b.getAttribute('data-target') === target;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
      b.setAttribute('tabindex', on ? '0' : '-1');
      if (on && focus) b.focus();
    });
    panels.forEach(function (p) {
      p.classList.toggle('active', p.id === target);
    });
    if (history.replaceState) {
      history.replaceState(null, '', '#' + target.replace(/^panel-/, ''));
    }
  }

  btns.forEach(function (b, idx) {
    b.addEventListener('click', function () {
      activate(b.getAttribute('data-target'), false);
    });
    b.addEventListener('keydown', function (e) {
      var i = null;
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') i = (idx + 1) % btns.length;
      else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') i = (idx - 1 + btns.length) % btns.length;
      else if (e.key === 'Home') i = 0;
      else if (e.key === 'End') i = btns.length - 1;
      if (i !== null) {
        e.preventDefault();
        activate(btns[i].getAttribute('data-target'), true);
      }
    });
  });

  // Honour a #hash on load (e.g. deep link to a specific tab).
  var hash = (location.hash || '').replace(/^#/, '');
  if (hash) {
    var match = btns.filter(function (b) {
      return b.getAttribute('data-target') === 'panel-' + hash ||
             b.getAttribute('data-target') === hash;
    })[0];
    if (match) activate(match.getAttribute('data-target'), false);
  }
})();
"""


# --------------------------------------------------------------------------- #
# Page assembly
# --------------------------------------------------------------------------- #
def main() -> int:
    if not MAIN_MD.is_file():
        raise SystemExit(f"Main report not found: {MAIN_MD}")

    main_md = MAIN_MD.read_text(encoding="utf-8")
    figures = load_figures()

    preamble, sections = split_numbered_sections(main_md)
    title = extract_title(main_md)
    subtitle = extract_subtitle(preamble)
    subtitle_html = render_inline(subtitle.strip("*")) if subtitle else DATASET_NOTE

    tab_buttons, tab_panels = build_tabs(sections, figures)

    page = f"""<!DOCTYPE html>
<html lang="ja">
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
    <p class="subtitle">{subtitle_html}</p>
  </div>
</header>
<div class="shell">
  <div id="report">
    {tab_buttons}
    {tab_panels}
  </div>
</div>
<footer class="report-footer">
  <div><code>experiment_report.md</code> ・ <code>method_glossary.md</code> ・ <code>engineering_notes.md</code> ・ <code>data_profile.md</code> から生成</div>
  <div class="note">{html.escape(DATASET_NOTE)}</div>
</footer>
<script>{JS}</script>
</body>
</html>
"""
    OUT_HTML.write_text(page, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")
    print(f"Embedded {len(figures)} figure(s): {', '.join(figures) or '(none)'}")
    print(f"Main sections: {sorted(sections)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
