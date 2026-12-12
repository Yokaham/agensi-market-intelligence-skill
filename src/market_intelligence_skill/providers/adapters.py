"""Initial source adapters for financial news, SEC filings, policy/regulatory, and macro."""

import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

from market_intelligence_skill.models import CredibilityTier
from market_intelligence_skill.providers.base import (
    EvidenceItem,
    EvidenceProvider,
    EvidenceProviderError,
    EvidenceQuery,
)


def _parse_utc(raw: str | None) -> datetime | None:
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y-%m-%d"):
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


def _http_get_text(
    url: str,
    *,
    headers: dict[str, str],
    timeout: float = 15.0,
    max_response_bytes: int = 2_000_000,
) -> str:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise EvidenceProviderError(f"Unexpected HTTP status {status} for {url}")
            raw: bytes = resp.read(max_response_bytes + 1)
            if len(raw) > max_response_bytes:
                raise EvidenceProviderError(
                    f"Response exceeded {max_response_bytes} bytes limit for {url}"
                )
            return raw.decode("utf-8", errors="replace")
    except EvidenceProviderError:
        raise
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


class SECEdgarSubmissionsProvider(EvidenceProvider):
    """Company announcements & filings adapter via official SEC EDGAR submissions JSON."""

    BASE_URL = "https://data.sec.gov/submissions"

    def __init__(self, *, user_agent: str, **kwargs: Any) -> None:
        if not user_agent or "@" not in user_agent:
            raise ValueError("SEC EDGAR requires a descriptive User-Agent with contact email")
        super().__init__(**kwargs)
        self.user_agent = user_agent

    @property
    def provider_name(self) -> str:
        return "sec_edgar_submissions"

    def _fetch_raw(self, query: EvidenceQuery, retrieved_at: datetime) -> list[EvidenceItem]:
        cik = query.extra.get("cik", "").strip()
        if not cik:
            raise EvidenceProviderError("SECEdgarSubmissionsProvider requires query.extra['cik']")
        padded = cik.zfill(10)
        url = f"{self.BASE_URL}/CIK{padded}.json"
        timeout = max(0.05, query.timeout_seconds) if query.timeout_seconds is not None else 15.0
        raw = _http_get_text(url, headers={"User-Agent": self.user_agent}, timeout=timeout)
        return self.parse_submissions_json(json.loads(raw), padded, query.subject, retrieved_at)

    @staticmethod
    def parse_submissions_json(
        payload: dict[str, Any], cik_padded: str, subject: str, retrieved_at: datetime
    ) -> list[EvidenceItem]:
        recent = (payload.get("filings") or {}).get("recent") or {}
        forms = recent.get("form") or []
        dates = recent.get("filingDate") or []
        acc_nums = recent.get("accessionNumber") or []
        docs = recent.get("primaryDocument") or []
        entity_name = str(payload.get("name") or subject)

        items: list[EvidenceItem] = []
        for form, fdate, acc, doc in zip(forms, dates, acc_nums, docs, strict=False):
            pub_dt = _parse_utc(str(fdate))
            if pub_dt is None:
                continue
            acc_clean = str(acc).replace("-", "")
            cik_num = str(int(cik_padded))
            url = f"https://www.sec.gov/Archives/edgar/data/{cik_num}/{acc_clean}/{doc}"
            items.append(
                EvidenceItem(
                    canonical_url=url,
                    title=f"{entity_name} SEC Form {form} ({fdate})",
                    summary=f"Official SEC filing {form} submitted on {fdate}.",
                    publisher="SEC EDGAR",
                    category="company_filing",
                    published_at=pub_dt,
                    retrieved_at=retrieved_at,
                    credibility_tier=CredibilityTier.PRIMARY_FILING_OR_POLICY,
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
