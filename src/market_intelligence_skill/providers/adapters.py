"""Initial source adapters for financial news, SEC filings, policy/regulatory, and macro."""

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

from market_intelligence_skill.models import ContentScope, CredibilityTier
from market_intelligence_skill.providers.base import (
    EvidenceItem,
    EvidenceProvider,
    EvidenceProviderError,
    EvidenceQuery,
)
from market_intelligence_skill.sec_extractor import extract_sec_excerpts


def _parse_utc(raw: str | None) -> datetime | None:
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y-%m-%d", "%Y%m%d%H%M%S"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC)
        except ValueError:
            pass
    try:
        dt = datetime.fromisoformat(text)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    except (ValueError, TypeError):
        return None


_CHUNK_BYTES = 65_536


def _decode_bytes(raw: bytes, charset: str | None) -> str:
    """Decode raw HTTP bytes: explicit charset -> UTF-8 -> CP1252 -> Latin-1."""
    if charset:
        try:
            return raw.decode(charset, errors="replace")
        except LookupError:
            pass
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass
    try:
        return raw.decode("cp1252")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def _validate_url_host(url: str, allowed_hosts: frozenset[str]) -> None:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https" or host not in allowed_hosts:
        raise EvidenceProviderError(
            f"Blocked URL '{url}': scheme must be https and host must be in {sorted(allowed_hosts)}"
        )


class _SafeHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that restricts redirects to explicit HTTPS hosts without leaking headers."""

    def __init__(self, allowed_hosts: frozenset[str]) -> None:
        self._allowed_hosts = allowed_hosts

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        _validate_url_host(newurl, self._allowed_hosts)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _http_get_text(
    url: str,
    *,
    headers: dict[str, str],
    timeout: float = 15.0,
    max_response_bytes: int = 2_000_000,
    expected_content_types: tuple[str, ...] | None = None,
    allowed_hosts: frozenset[str] | None = None,
) -> str:
    if allowed_hosts is not None:
        _validate_url_host(url, allowed_hosts)
    req = urllib.request.Request(url, headers=headers)
    try:
        if (
            allowed_hosts is not None
            and getattr(urllib.request.urlopen, "__module__", "") == "urllib.request"
        ):
            opener = urllib.request.build_opener(_SafeHostRedirectHandler(allowed_hosts))
            resp_ctx = opener.open(req, timeout=timeout)
        else:
            resp_ctx = urllib.request.urlopen(req, timeout=timeout)
        with resp_ctx as resp:
            if allowed_hosts is not None:
                final_url = str(getattr(resp, "geturl", lambda: url)())
                _validate_url_host(final_url, allowed_hosts)
            status = getattr(resp, "status", 200)
            if status != 200:
                raise EvidenceProviderError(f"Unexpected HTTP status {status} for {url}")
            resp_headers = getattr(resp, "headers", None)
            raw_ctype = (
                str(resp_headers.get("Content-Type", "")) if resp_headers is not None else ""
            )
            ctype = raw_ctype.split(";", 1)[0].strip().lower()
            charset: str | None = None
            if "charset=" in raw_ctype.lower():
                charset = raw_ctype.lower().split("charset=", 1)[1].split(";", 1)[0].strip()
            if expected_content_types is not None:
                if not ctype:
                    raise EvidenceProviderError(f"Missing Content-Type for {url}")
                if ctype not in expected_content_types:
                    raise EvidenceProviderError(f"Unexpected Content-Type '{ctype}' for {url}")
            chunks: list[bytes] = []
            total = 0
            while True:
                to_read = min(_CHUNK_BYTES, max_response_bytes + 1 - total)
                chunk: bytes = resp.read(to_read)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_response_bytes:
                    raise EvidenceProviderError(
                        f"Response exceeded {max_response_bytes} bytes limit for {url}"
                    )
                chunks.append(chunk)
                if len(chunk) < to_read:
                    break
            return _decode_bytes(b"".join(chunks), charset)
    except EvidenceProviderError:
        raise
    except urllib.error.HTTPError as exc:
        code = exc.code
        if code == 403:
            raise EvidenceProviderError(
                f"HTTP 403 Forbidden for {url} (verify SEC User-Agent contact policy)"
            ) from exc
        if code == 404:
            raise EvidenceProviderError(f"HTTP 404 Not Found for {url}") from exc
        if code == 429:
            raise EvidenceProviderError(f"HTTP 429 Rate Limited for {url}") from exc
        if 500 <= code < 600:
            raise EvidenceProviderError(f"HTTP {code} Server Error for {url}") from exc
        raise EvidenceProviderError(f"Unexpected HTTP status {code} for {url}") from exc
    except Exception as exc:
        raise EvidenceProviderError(f"HTTP request failed for {url}: {exc}") from exc


class YahooFinanceRSSProvider(EvidenceProvider):
    """Financial news RSS adapter using Yahoo Finance headline feeds."""

    BASE_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline"

    @property
    def provider_name(self) -> str:
        return "yahoo_finance_rss"

    def _fetch_raw(self, query: EvidenceQuery, retrieved_at: datetime) -> list[EvidenceItem]:
        qs = urllib.parse.urlencode(
            {"s": query.subject.strip().upper(), "region": "US", "lang": "en-US"}
        )
        timeout = max(0.05, query.timeout_seconds) if query.timeout_seconds is not None else 15.0
        xml_text = _http_get_text(
            f"{self.BASE_URL}?{qs}",
            headers={"User-Agent": "agensi-market-intelligence-skill/0.1"},
            timeout=timeout,
        )
        return self.parse_rss(xml_text, query.subject, retrieved_at)

    @staticmethod
    def parse_rss(xml_text: str, subject: str, retrieved_at: datetime) -> list[EvidenceItem]:
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise EvidenceProviderError(f"Invalid Yahoo RSS XML: {exc}") from exc

        items: list[EvidenceItem] = []
        for elem in root.findall(".//item"):
            title = (elem.findtext("title") or "").strip()
            pub_dt = _parse_utc(elem.findtext("pubDate"))
            if not title or pub_dt is None:
                continue  # Never invent missing publication dates
            link = (elem.findtext("link") or "").strip()
            desc = (elem.findtext("description") or "").strip()
            orig_pub = (elem.findtext("source") or "").strip() or "Yahoo Finance RSS"
            items.append(
                EvidenceItem(
                    canonical_url=link,
                    title=title,
                    summary=desc,
                    publisher=orig_pub,
                    category="financial_news",
                    published_at=pub_dt,
                    retrieved_at=retrieved_at,
                    credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
                    entities=(subject.upper(),),
                )
            )
        return items


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CIK_RE = re.compile(r"^\d{1,10}$")
_ACCESSION_RE = re.compile(r"^\d{10}-\d{2}-\d{6}$")
_SAFE_DOC_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_DISALLOWED_PLACEHOLDER_EMAILS: frozenset[str] = frozenset({"research@example.com"})
SEC_SUBMISSIONS_MAX_BYTES = 15_000_000
SEC_DOCUMENT_MAX_BYTES = 512_000
_SUPPORTED_SEC_DOC_FORMS: frozenset[str] = frozenset({"10-K", "10-Q", "8-K"})


def validate_sec_user_agent(user_agent: str | None) -> str:
    """Validate that SEC EDGAR User-Agent includes a real contact email, rejecting placeholders."""
    cleaned = (user_agent or "").strip()
    if not cleaned:
        raise ValueError("SEC EDGAR requires a descriptive User-Agent with contact email")
    match = _EMAIL_RE.search(cleaned)
    if match is None:
        raise ValueError("SEC EDGAR requires a descriptive User-Agent with a valid contact email")
    if match.group(0).casefold() in _DISALLOWED_PLACEHOLDER_EMAILS:
        raise ValueError(
            "Placeholder SEC User-Agent 'research@example.com' is not permitted; "
            "configure your own organization/contact email."
        )
    return cleaned


def _normalize_cik(cik: str) -> str:
    cleaned = cik.strip()
    if not cleaned or not _CIK_RE.fullmatch(cleaned) or int(cleaned) <= 0:
        raise EvidenceProviderError(
            f"Invalid SEC CIK '{cik}': must be a positive 1-10 digit integer"
        )
    return cleaned.zfill(10)


def _is_valid_primary_doc(doc: str) -> bool:
    if not doc or ".." in doc or "/" in doc or "\\" in doc:
        return False
    return bool(_SAFE_DOC_RE.fullmatch(doc))


def _parse_8k_items(raw_items: object) -> tuple[str, ...]:
    if isinstance(raw_items, str):
        parts = [p.strip() for p in raw_items.split(",") if p.strip()]
        return tuple(parts)
    if isinstance(raw_items, list):
        return tuple(str(p).strip() for p in raw_items if str(p).strip())
    return ()


class SECEdgarSubmissionsProvider(EvidenceProvider):
    """Company announcements & filings adapter via official SEC EDGAR submissions JSON."""

    BASE_URL = "https://data.sec.gov/submissions"

    def __init__(
        self,
        *,
        user_agent: str,
        fetch_documents: bool = False,
        max_documents: int = 10,
        max_excerpt_chars: int = 4000,
        **kwargs: Any,
    ) -> None:
        validated = validate_sec_user_agent(user_agent)
        super().__init__(**kwargs)
        self.user_agent = validated
        self.fetch_documents = fetch_documents
        self.max_documents = max(0, min(20, max_documents))
        self.max_excerpt_chars = max(200, max_excerpt_chars)

    @property
    def provider_name(self) -> str:
        return "sec_edgar_submissions"

    def _fetch_raw(self, query: EvidenceQuery, retrieved_at: datetime) -> list[EvidenceItem]:
        cik = query.extra.get("cik", "").strip()
        if not cik:
            raise EvidenceProviderError("SECEdgarSubmissionsProvider requires query.extra['cik']")
        padded = _normalize_cik(cik)
        url = f"{self.BASE_URL}/CIK{padded}.json"
        timeout = max(0.05, query.timeout_seconds) if query.timeout_seconds is not None else 15.0
        raw = _http_get_text(
            url,
            headers={"User-Agent": self.user_agent},
            timeout=timeout,
            max_response_bytes=SEC_SUBMISSIONS_MAX_BYTES,
            expected_content_types=("application/json", "text/json", "text/plain"),
            allowed_hosts=frozenset({"data.sec.gov"}),
        )
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise EvidenceProviderError(
                f"Invalid SEC submissions JSON for CIK {padded}: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise EvidenceProviderError(
                f"Unexpected SEC submissions payload type for CIK {padded}: expected JSON object"
            )
        items = self.parse_submissions_json(payload, padded, query.subject, retrieved_at)
        if self.fetch_documents and self.max_documents > 0 and items:
            return self._enrich_with_documents(items, query)
        return items

    def _enrich_with_documents(
        self, items: list[EvidenceItem], query: EvidenceQuery
    ) -> list[EvidenceItem]:
        question = query.extra.get("question", "")
        q_lower = question.casefold()
        op_deadline = (
            query.deadline_monotonic
            if query.deadline_monotonic is not None
            else (
                time.monotonic() + query.timeout_seconds
                if query.timeout_seconds is not None
                else None
            )
        )

        # Prioritize eligible supported forms (10-K, 10-Q, 8-K) respecting as_of
        candidates: list[tuple[float, float, int]] = []
        for idx, item in enumerate(items):
            form = (item.filing_form or "").upper()
            if form not in _SUPPORTED_SEC_DOC_FORMS:
                continue
            if (
                query.as_of is not None
                and item.published_at is not None
                and item.published_at > query.as_of
            ):
                continue
            if not item.canonical_url.startswith("https://www.sec.gov/Archives/"):
                continue
            priority = 2.0 if form in ("10-K", "10-Q") else 1.5
            if form.casefold() in q_lower:
                priority += 2.0
            if form == "8-K" and item.filing_items:
                priority += 0.5
            ts_score = item.published_at.timestamp() if item.published_at is not None else 0.0
            candidates.append((priority, ts_score, idx))

        candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))
        selected_indices = [idx for _, _, idx in candidates[: self.max_documents]]

        result = list(items)
        downloaded_urls: set[str] = set()
        deadline_exhausted = False

        for idx in selected_indices:
            item = result[idx]
            if item.canonical_url in downloaded_urls:
                continue
            if query.operation_guard is not None and query.operation_guard.is_abandoned:
                result[idx] = replace(
                    item,
                    retrieval_failure_reason=(
                        "Document retrieval skipped: operation abandoned after timeout."
                    ),
                )
                continue
            if deadline_exhausted or (op_deadline is not None and time.monotonic() >= op_deadline):
                deadline_exhausted = True
                result[idx] = replace(
                    item,
                    retrieval_failure_reason="Document retrieval skipped: research deadline exhausted.",
                )
                continue
            if not self._rate_limiter.acquire(deadline_monotonic=op_deadline):
                deadline_exhausted = True
                result[idx] = replace(
                    item,
                    retrieval_failure_reason="Document retrieval skipped: rate-limit wait exceeded deadline.",
                )
                continue

            downloaded_urls.add(item.canonical_url)
            doc_timeout = (
                max(0.05, min(15.0, op_deadline - time.monotonic()))
                if op_deadline is not None
                else 15.0
            )
            try:
                html_text = _http_get_text(
                    item.canonical_url,
                    headers={"User-Agent": self.user_agent},
                    timeout=doc_timeout,
                    max_response_bytes=SEC_DOCUMENT_MAX_BYTES,
                    expected_content_types=("text/html", "application/xhtml+xml", "text/plain"),
                    allowed_hosts=frozenset({"www.sec.gov"}),
                )
            except EvidenceProviderError as exc:
                result[idx] = replace(item, retrieval_failure_reason=str(exc))
                continue

            extraction = extract_sec_excerpts(
                html_text,
                form=item.filing_form or "",
                question=question,
                max_excerpt_chars=self.max_excerpt_chars,
            )
            if not extraction.excerpt_text:
                result[idx] = replace(
                    item,
                    retrieval_failure_reason=extraction.failure_reason
                    or "No substantive text extracted from filing.",
                )
                continue

            doc_ret_at = datetime.now(UTC)
            result[idx] = replace(
                item,
                summary=extraction.excerpt_text,
                content_scope=ContentScope.EXCERPT,
                document_retrieved_at=doc_ret_at,
                extracted_sections=tuple((s.heading, s.text) for s in extraction.sections),
                excerpt_truncated=extraction.truncated,
                retrieval_failure_reason=None,
            )

        return result

    @staticmethod
    def parse_submissions_json(
        payload: dict[str, Any], cik_padded: str, subject: str, retrieved_at: datetime
    ) -> list[EvidenceItem]:
        normalized_cik = _normalize_cik(cik_padded)
        filings_obj = payload.get("filings")
        if filings_obj is None:
            return []
        if not isinstance(filings_obj, dict):
            raise EvidenceProviderError(
                "Unexpected SEC submissions structure: 'filings' must be an object"
            )
        recent = filings_obj.get("recent")
        if recent is None:
            return []
        if not isinstance(recent, dict):
            raise EvidenceProviderError(
                "Unexpected SEC submissions structure: 'recent' must be an object"
            )

        forms = recent.get("form") or []
        dates = recent.get("filingDate") or []
        report_dates = recent.get("reportDate") or []
        acc_nums = recent.get("accessionNumber") or []
        docs = recent.get("primaryDocument") or []
        acc_dts = recent.get("acceptanceDateTime") or []
        raw_items_col = recent.get("items") or []
        if not all(isinstance(col, list) for col in (forms, dates, acc_nums, docs)):
            raise EvidenceProviderError(
                "Unexpected SEC submissions structure: filing arrays must be lists"
            )

        entity_name = str(payload.get("name") or subject)
        cik_num = str(int(normalized_cik))

        items: list[EvidenceItem] = []
        for idx, (form, fdate, acc, doc) in enumerate(
            zip(forms, dates, acc_nums, docs, strict=False)
        ):
            pub_dt = _parse_utc(str(fdate))
            if pub_dt is None:
                continue
            acc_str = str(acc).strip()
            doc_str = str(doc).strip()
            if not _ACCESSION_RE.fullmatch(acc_str) or not _is_valid_primary_doc(doc_str):
                continue

            acc_clean = acc_str.replace("-", "")
            url = f"https://www.sec.gov/Archives/edgar/data/{cik_num}/{acc_clean}/{doc_str}"
            raw_rdate = (
                report_dates[idx]
                if isinstance(report_dates, list) and idx < len(report_dates)
                else ""
            )
            rdate_str = str(raw_rdate).strip() or None
            raw_accdt = acc_dts[idx] if isinstance(acc_dts, list) and idx < len(acc_dts) else ""
            accepted_dt = _parse_utc(str(raw_accdt)) if raw_accdt else None
            form_str = str(form).strip()
            filing_items = (
                _parse_8k_items(raw_items_col[idx])
                if form_str.startswith("8-K")
                and isinstance(raw_items_col, list)
                and idx < len(raw_items_col)
                else ()
            )
            items.append(
                EvidenceItem(
                    canonical_url=url,
                    title=f"{entity_name} SEC Form {form_str} ({fdate})",
                    summary=f"Official SEC filing {form_str} submitted on {fdate} (metadata only).",
                    publisher="SEC EDGAR",
                    category="company_filing",
                    published_at=pub_dt,
                    accepted_at=accepted_dt,
                    retrieved_at=retrieved_at,
                    credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
                    content_scope=ContentScope.METADATA_ONLY,
                    accession_number=acc_str,
                    report_period=rdate_str,
                    filing_form=form_str or None,
                    filing_items=filing_items,
                    entities=(subject.upper(), entity_name),
                )
            )
        return items


class GDELTDocProvider(EvidenceProvider):
    """Global news, government policy, and industry developments via GDELT Doc 2.0 API."""

    BASE_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

    @property
    def provider_name(self) -> str:
        return "gdelt_doc_2"

    def _fetch_raw(self, query: EvidenceQuery, retrieved_at: datetime) -> list[EvidenceItem]:
        params = urllib.parse.urlencode(
            {
                "query": f"{query.subject} sourcelang:eng",
                "mode": "ArtList",
                "maxrecords": max(1, min(query.limit, 100)),
                "format": "json",
                "sort": "DateDesc",
            }
        )
        timeout = max(0.05, query.timeout_seconds) if query.timeout_seconds is not None else 15.0
        raw = _http_get_text(
            f"{self.BASE_URL}?{params}",
            headers={"User-Agent": "agensi-market-intelligence-skill/0.1"},
            timeout=timeout,
        )
        return self.parse_gdelt_json(json.loads(raw), query.subject, retrieved_at)

    @staticmethod
    def parse_gdelt_json(
        payload: dict[str, Any], subject: str, retrieved_at: datetime
    ) -> list[EvidenceItem]:
        items: list[EvidenceItem] = []
        for art in payload.get("articles") or []:
            title = str(art.get("title") or "").strip()
            seen_dt = _parse_utc(str(art.get("seendate") or ""))
            pub_dt = _parse_utc(str(art.get("pubdate") or art.get("published_at") or ""))
            if not title or (seen_dt is None and pub_dt is None):
                continue
            items.append(
                EvidenceItem(
                    canonical_url=str(art.get("url") or "").strip(),
                    title=title,
                    summary="",
                    publisher=str(art.get("domain") or "GDELT").strip(),
                    category="policy_and_macro",
                    published_at=pub_dt,
                    observed_at=seen_dt,
                    retrieved_at=retrieved_at,
                    credibility_tier=CredibilityTier.AGGREGATOR_OR_DISCOVERY,
                    entities=(subject.upper(),),
                )
            )
        return items


class FederalReserveRSSProvider(EvidenceProvider):
    """Macroeconomic & central-bank policy releases via official Federal Reserve RSS."""

    FEED_URL = "https://www.federalreserve.gov/feeds/press_all.xml"

    @property
    def provider_name(self) -> str:
        return "federal_reserve_rss"

    def _fetch_raw(self, query: EvidenceQuery, retrieved_at: datetime) -> list[EvidenceItem]:
        timeout = max(0.05, query.timeout_seconds) if query.timeout_seconds is not None else 15.0
        xml_text = _http_get_text(
            self.FEED_URL,
            headers={"User-Agent": "agensi-market-intelligence-skill/0.1"},
            timeout=timeout,
        )
        return self.parse_rss(xml_text, query.subject, retrieved_at)

    @staticmethod
    def parse_rss(xml_text: str, subject: str, retrieved_at: datetime) -> list[EvidenceItem]:
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise EvidenceProviderError(f"Invalid Federal Reserve RSS XML: {exc}") from exc

        items: list[EvidenceItem] = []
        for elem in root.findall(".//item"):
            title = (elem.findtext("title") or "").strip()
            pub_dt = _parse_utc(elem.findtext("pubDate"))
            if not title or pub_dt is None:
                continue
            items.append(
                EvidenceItem(
                    canonical_url=(elem.findtext("link") or "").strip(),
                    title=title,
                    summary=(elem.findtext("description") or "").strip(),
                    publisher="Federal Reserve",
                    category="macroeconomic",
                    published_at=pub_dt,
                    retrieved_at=retrieved_at,
                    credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
                    entities=(subject.upper(), "Federal Reserve"),
                )
            )
        return items
