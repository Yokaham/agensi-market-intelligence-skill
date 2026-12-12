"""Bounded stdlib HTML-to-text extraction and section-aware SEC excerpt selection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser

_IGNORED_TAGS: frozenset[str] = frozenset(
    {"script", "style", "noscript", "head", "nav", "footer", "svg", "ix:header", "ix:hidden"}
)
_BLOCK_TAGS: frozenset[str] = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "li",
        "tr",
        "br",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "table",
    }
)
_HEADING_TAGS: frozenset[str] = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_CELL_TAGS: frozenset[str] = frozenset({"td", "th"})

_SEC_10K_10Q_HEADING_RE = re.compile(
    r"^(?:part\s+[ivx]+[\s.:—-]*|item\s+\d+[a-z]?\.?\s*[-—.:]*\s*.*|"
    r"(?:business|risk\s+factors|management['’]?s\s+discussion\s+and\s+analysis|"
    r"financial\s+statements(?:\s+and\s+supplementary\s+data)?))$",
    re.IGNORECASE,
)
_SEC_8K_HEADING_RE = re.compile(r"^item\s+\d+\.\d+\b.*$", re.IGNORECASE)

_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:table\s+of\s+contents|skip\s+to\s+content|united\s+states\s+securities\s+and\s+exchange\s+commission|"
    r"washington,\s*d\.?c\.?\s*20549|page\s+\d+(?:\s+of\s+\d+)?)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedSection:
    """A single extracted filing passage with an optional observed heading."""

    heading: str
    text: str


@dataclass(frozen=True)
class SECExtractionResult:
    """Result of bounded HTML-to-text extraction and excerpt selection."""

    excerpt_text: str
    sections: tuple[ExtractedSection, ...]
    truncated: bool = False
    failure_reason: str | None = None


class _SECHTMLParser(HTMLParser):
    """Stdlib HTML parser that strips scripts/styles/nav/hidden elements and tracks lines."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._ignore_depth = 0
        self._hidden_stack: list[bool] = []
        self._in_heading = False
        self._current_parts: list[str] = []
        self.lines: list[tuple[bool, str]] = []  # (is_heading_tag, text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        style = attr_map.get("style", "").replace(" ", "").lower()
        is_hidden = (
            t in _IGNORED_TAGS
            or "hidden" in attr_map
            or "display:none" in style
            or "visibility:hidden" in style
        )
        self._hidden_stack.append(is_hidden)
        if is_hidden:
            self._ignore_depth += 1
            return
        if t in _CELL_TAGS:
            self._current_parts.append(" ")
        if t in _BLOCK_TAGS:
            self._flush()
            self._in_heading = False
        if t in _HEADING_TAGS:
            self._in_heading = True

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._hidden_stack:
            was_hidden = self._hidden_stack.pop()
            if was_hidden:
                self._ignore_depth = max(0, self._ignore_depth - 1)
                return
        if self._ignore_depth > 0:
            return
        if t in _HEADING_TAGS:
            self._flush(force_heading=True)
            self._in_heading = False
        elif t in _CELL_TAGS:
            self._current_parts.append(" ")
        elif t in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._ignore_depth > 0:
            return
        self._current_parts.append(data)

    def _flush(self, *, force_heading: bool = False) -> None:
        raw = " ".join("".join(self._current_parts).split())
        self._current_parts.clear()
        if raw:
            self.lines.append((force_heading or self._in_heading, raw))

    def finish(self) -> list[tuple[bool, str]]:
        self._flush()
        return self.lines


def _is_sec_heading(text: str, *, is_heading_tag: bool, form: str) -> bool:
    if len(text) > 160:
        return False
    if form.upper().startswith("8-K") and _SEC_8K_HEADING_RE.match(text):
        return True
    if _SEC_10K_10Q_HEADING_RE.match(text):
        return True
    return bool(is_heading_tag and len(text) >= 4 and not _BOILERPLATE_LINE_RE.match(text))


def _score_section(heading: str, body: str, *, form: str, question: str) -> float:
    q = question.casefold()
    h = heading.casefold()
    b = body.casefold()
    score = 1.0

    # Question-driven relevance boosts
    q_tokens = {tok for tok in re.findall(r"[a-z0-9]{3,}", q)}
    if q_tokens:
        overlap = sum(1 for tok in q_tokens if tok in h or tok in b)
        score += min(4.0, overlap * 0.8)

    if form.upper().startswith("8-K"):
        if re.search(r"item\s+(?:2\.02|1\.01|5\.02|7\.01|8\.01)", h):
            score += 2.0
    else:
        if "risk factor" in h or "item 1a" in h:
            score += 2.5 if ("risk" in q or "threat" in q or not q) else 1.5
        elif "management" in h or "md&a" in h or "item 7" in h or "item 2" in h:
            score += 2.5 if ("revenue" in q or "margin" in q or "outlook" in q or not q) else 1.5
        elif "business" in h or "item 1" in h:
            score += 2.0 if ("competit" in q or "business" in q or not q) else 1.2
        elif "financial statement" in h:
            score += 1.0
    return score


def extract_sec_excerpts(
    html_text: str,
    *,
    form: str,
    question: str = "",
    max_excerpt_chars: int = 4000,
) -> SECExtractionResult:
    """Extract clean, bounded, section-prioritized excerpts from SEC filing HTML.

    Never invents section headings: if no heading is present in the document,
    passages keep ``heading=""``.
    """
    if not html_text or not html_text.strip():
        return SECExtractionResult(
            excerpt_text="",
            sections=(),
            truncated=False,
            failure_reason="Filing document is empty.",
        )

    parser = _SECHTMLParser()
    try:
        parser.feed(html_text)
        parser.close()
    except (AssertionError, ValueError, TypeError) as exc:
        return SECExtractionResult(
            excerpt_text="",
            sections=(),
            truncated=False,
            failure_reason=f"Malformed filing HTML: {exc}",
        )

    raw_lines = parser.finish()
    sections_raw: list[tuple[int, str, list[str]]] = []
    cur_heading = ""
    cur_body: list[str] = []

    for idx, (is_htag, line) in enumerate(raw_lines):
        if _BOILERPLATE_LINE_RE.match(line):
            continue
        if _is_sec_heading(line, is_heading_tag=is_htag, form=form):
            if cur_body:
                sections_raw.append((idx, cur_heading, cur_body))
                cur_body = []
            cur_heading = line
        else:
            if len(line) >= 3:
                cur_body.append(line)

    if cur_body:
        sections_raw.append((len(raw_lines), cur_heading, cur_body))

    # Filter out empty/trivial sections
    non_empty = [
        (order_idx, heading, " ".join(body_parts).strip())
        for order_idx, heading, body_parts in sections_raw
        if len(" ".join(body_parts).strip()) >= 25
    ]
    if not non_empty:
        return SECExtractionResult(
            excerpt_text="",
            sections=(),
            truncated=False,
            failure_reason="No substantive text could be extracted from filing document.",
        )

    # Rank sections by relevance, select within budget, then restore original document order
    scored = [
        (
            _score_section(heading, body, form=form, question=question),
            order_idx,
            heading,
            body,
        )
        for order_idx, heading, body in non_empty
    ]
    scored.sort(key=lambda x: (-x[0], x[1]))

    selected: list[tuple[int, ExtractedSection]] = []
    used_chars = 0
    truncated = False
    budget = max(200, max_excerpt_chars)

    for _score, order_idx, heading, body in scored:
        if used_chars >= budget:
            truncated = True
            break
        remaining = budget - used_chars
        header_cost = (len(heading) + 4) if heading else 0
        if remaining <= header_cost + 40:
            truncated = True
            break
        avail_body = remaining - header_cost
        if len(body) > avail_body:
            clipped = body[: max(40, avail_body - 3)].rstrip() + "..."
            truncated = True
        else:
            clipped = body
        selected.append((order_idx, ExtractedSection(heading=heading, text=clipped)))
        used_chars += header_cost + len(clipped)

    if len(selected) < len(non_empty):
        truncated = True

    # Restore original document order
    selected.sort(key=lambda x: x[0])
    final_sections = tuple(sec for _, sec in selected)
    formatted_parts = [
        f"[{sec.heading}] {sec.text}" if sec.heading else sec.text for sec in final_sections
    ]
    excerpt_text = "\n\n".join(formatted_parts)
    if len(excerpt_text) > budget:
        excerpt_text = excerpt_text[: max(40, budget - 3)].rstrip() + "..."
        truncated = True

    return SECExtractionResult(
        excerpt_text=excerpt_text,
        sections=final_sections,
        truncated=truncated,
        failure_reason=None,
    )
