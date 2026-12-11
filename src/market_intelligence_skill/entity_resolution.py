"""Entity identification and ambiguity-aware resolution."""

from collections.abc import Sequence

from market_intelligence_skill.models import (
    EntityCandidate,
    EntityResolution,
    EntityType,
)

_DEFAULT_REGISTRY: tuple[EntityCandidate, ...] = (
    EntityCandidate(
        canonical_name="NVIDIA Corporation",
        entity_type=EntityType.COMPANY,
        canonical_id="CIK:0001045810",
        cik="0001045810",
        tickers=("NVDA",),
        exchange="NASDAQ",
        country="United States",
        sector="Information Technology",
        industry="Semiconductors",
        aliases=("NVIDIA", "NVDA", "Nvidia Corp", "NVIDIA Corp."),
        competitors=("AMD", "Intel", "Broadcom"),
        regulators=("SEC", "US Department of Commerce BIS"),
    ),
    EntityCandidate(
        canonical_name="Apple Inc.",
        entity_type=EntityType.COMPANY,
        canonical_id="CIK:0000320193",
        cik="0000320193",
        tickers=("AAPL",),
        exchange="NASDAQ",
        country="United States",
        sector="Information Technology",
        industry="Consumer Technology & Devices",
        aliases=("Apple", "AAPL", "Apple Computer"),
        competitors=("Samsung Electronics", "Microsoft", "Alphabet"),
        regulators=("SEC", "DOJ", "European Commission"),
    ),
    EntityCandidate(
        canonical_name="Microsoft Corporation",
        entity_type=EntityType.COMPANY,
        canonical_id="CIK:0000789019",
        cik="0000789019",
        tickers=("MSFT",),
        exchange="NASDAQ",
        country="United States",
        sector="Information Technology",
        industry="Enterprise Software & Cloud",
        aliases=("Microsoft", "MSFT", "Microsoft Corp"),
        competitors=("Alphabet", "Amazon", "Oracle"),
        regulators=("SEC", "FTC", "European Commission"),
    ),
    EntityCandidate(
        canonical_name="Advanced Micro Devices, Inc.",
        entity_type=EntityType.COMPANY,
        canonical_id="CIK:0000002488",
        cik="0000002488",
        tickers=("AMD",),
        exchange="NASDAQ",
        country="United States",
        sector="Information Technology",
        industry="Semiconductors",
        aliases=("AMD", "Advanced Micro Devices"),
        competitors=("NVIDIA", "Intel"),
        regulators=("SEC", "US Department of Commerce BIS"),
    ),
    EntityCandidate(
        canonical_name="Intel Corporation",
        entity_type=EntityType.COMPANY,
        canonical_id="CIK:0000050863",
        cik="0000050863",
        tickers=("INTC",),
        exchange="NASDAQ",
        country="United States",
        sector="Information Technology",
        industry="Semiconductors",
        aliases=("Intel", "INTC", "Intel Corp"),
        competitors=("NVIDIA", "AMD", "TSMC"),
        regulators=("SEC", "US Department of Commerce"),
    ),
    EntityCandidate(
        canonical_name="Taiwan Semiconductor Manufacturing Company Limited",
        entity_type=EntityType.COMPANY,
        canonical_id="CIK:0001046179",
        cik="0001046179",
        tickers=("TSM", "2330.TW"),
        exchange="NYSE",
        country="Taiwan",
        sector="Information Technology",
        industry="Semiconductor Manufacturing",
        aliases=("TSMC", "TSM", "Taiwan Semiconductor"),
        competitors=("Samsung Foundry", "Intel Foundry"),
        regulators=("SEC", "MOEA Taiwan", "US Department of Commerce"),
    ),
    EntityCandidate(
        canonical_name="Alphabet Inc.",
        entity_type=EntityType.COMPANY,
        canonical_id="CIK:0001652044",
        cik="0001652044",
        tickers=("GOOGL", "GOOG"),
        exchange="NASDAQ",
        country="United States",
        sector="Communication Services",
        industry="Internet & AI Platforms",
        aliases=("Alphabet", "Google", "GOOGL", "GOOG"),
        competitors=("Microsoft", "Meta Platforms", "Amazon"),
        regulators=("SEC", "DOJ", "European Commission"),
    ),
    EntityCandidate(
        canonical_name="Amazon.com, Inc.",
        entity_type=EntityType.COMPANY,
        canonical_id="CIK:0001018724",
        cik="0001018724",
        tickers=("AMZN",),
        exchange="NASDAQ",
        country="United States",
        sector="Consumer Discretionary",
        industry="E-Commerce & Cloud Computing",
        aliases=("Amazon", "AMZN", "AWS"),
        competitors=("Microsoft", "Alphabet", "Walmart"),
        regulators=("SEC", "FTC", "European Commission"),
    ),
    EntityCandidate(
        canonical_name="Bitcoin",
        entity_type=EntityType.CRYPTOCURRENCY,
        canonical_id="CRYPTO:BTC",
        tickers=("BTC", "BTC-USD"),
        sector="Digital Assets",
        industry="Cryptocurrency",
        aliases=("BTC", "Bitcoin", "XBT"),
        regulators=("SEC", "CFTC", "FinCEN"),
    ),
    EntityCandidate(
        canonical_name="Ethereum",
        entity_type=EntityType.CRYPTOCURRENCY,
        canonical_id="CRYPTO:ETH",
        tickers=("ETH", "ETH-USD"),
        sector="Digital Assets",
        industry="Smart Contract Platform",
        aliases=("ETH", "Ethereum", "Ether"),
        regulators=("SEC", "CFTC"),
    ),
    EntityCandidate(
        canonical_name="Indian Renewable Energy Industry",
        entity_type=EntityType.INDUSTRY,
        canonical_id="INDUSTRY:IN_RENEWABLE_ENERGY",
        country="India",
        sector="Energy & Utilities",
        industry="Renewable Energy",
        aliases=(
            "Indian renewable energy industry",
            "India renewable energy",
            "Indian clean energy",
        ),
        regulators=("MNRE India", "CERC", "SEBI"),
    ),
    EntityCandidate(
        canonical_name="Semiconductor Manufacturing Industry",
        entity_type=EntityType.INDUSTRY,
        canonical_id="INDUSTRY:SEMICONDUCTOR_MANUFACTURING",
        sector="Information Technology",
        industry="Semiconductor Manufacturing",
        aliases=(
            "Semiconductor manufacturing",
            "Semiconductor foundry industry",
            "Chip manufacturing",
        ),
        regulators=("US Department of Commerce BIS", "European Chips Act Authority"),
    ),
    EntityCandidate(
        canonical_name="US Monetary Policy",
        entity_type=EntityType.MACRO_POLICY,
        canonical_id="POLICY:US_MONETARY",
        country="United States",
        sector="Macroeconomics",
        industry="Central Banking & Monetary Policy",
        aliases=(
            "US monetary policy",
            "Federal Reserve policy",
            "FOMC policy",
            "US interest rates",
        ),
        regulators=("Federal Reserve", "FOMC"),
    ),
    EntityCandidate(
        canonical_name="Board of Governors of the Federal Reserve System",
        entity_type=EntityType.REGULATOR,
        canonical_id="REGULATOR:US_FED",
        country="United States",
        sector="Macroeconomics",
        industry="Central Bank",
        aliases=("Federal Reserve", "The Fed", "FOMC", "US Federal Reserve"),
    ),
    # Intentionally distinct similarly-named entities to enforce ambiguity surfacing
    EntityCandidate(
        canonical_name="Delta Air Lines, Inc.",
        entity_type=EntityType.COMPANY,
        canonical_id="CIK:0000027904",
        cik="0000027904",
        tickers=("DAL",),
        exchange="NYSE",
        country="United States",
        sector="Industrials",
        industry="Airlines",
        aliases=("Delta", "Delta Air Lines", "DAL"),
    ),
    EntityCandidate(
        canonical_name="Delta Electronics, Inc.",
        entity_type=EntityType.COMPANY,
        canonical_id="TWSE:2308",
        tickers=("2308.TW",),
        exchange="TWSE",
        country="Taiwan",
        sector="Information Technology",
        industry="Power & Thermal Management",
        aliases=("Delta", "Delta Electronics"),
    ),
    EntityCandidate(
        canonical_name="Arm Holdings plc",
        entity_type=EntityType.COMPANY,
        canonical_id="CIK:0001973239",
        cik="0001973239",
        tickers=("ARM",),
        exchange="NASDAQ",
        country="United Kingdom",
        sector="Information Technology",
        industry="Semiconductor IP",
        aliases=("ARM", "Arm Holdings"),
    ),
    EntityCandidate(
        canonical_name="Adjustable-Rate Mortgage (ARM) Market",
        entity_type=EntityType.INDUSTRY,
        canonical_id="INDUSTRY:US_ARM_MORTGAGE",
        country="United States",
        sector="Financials",
        industry="Mortgage Finance",
        aliases=("ARM", "Adjustable-Rate Mortgage"),
    ),
    EntityCandidate(
        canonical_name="Tata Consultancy Services Limited",
        entity_type=EntityType.COMPANY,
        canonical_id="NSE:TCS",
        tickers=("TCS.NS",),
        exchange="NSE",
        country="India",
        sector="Information Technology",
        industry="IT Services",
        aliases=("Tata", "TCS", "Tata Consultancy Services"),
    ),
    EntityCandidate(
        canonical_name="Tata Motors Limited",
        entity_type=EntityType.COMPANY,
        canonical_id="NSE:TATAMOTORS",
        tickers=("TATAMOTORS.NS",),
        exchange="NSE",
        country="India",
        sector="Consumer Discretionary",
        industry="Automotive",
        aliases=("Tata", "Tata Motors"),
    ),
)


class EntityResolver:
    """Identifies and resolves research subjects while exposing ambiguity explicitly."""

    def __init__(self, registry: Sequence[EntityCandidate] | None = None) -> None:
        self._registry: tuple[EntityCandidate, ...] = (
            tuple(registry) if registry is not None else _DEFAULT_REGISTRY
        )

    def resolve(
        self,
        subject: str,
        *,
        extra: dict[str, str] | None = None,
    ) -> EntityResolution:
        raw = subject.strip()
        if not raw:
            raise ValueError("Subject cannot be empty for entity resolution")

        hints = extra or {}
        norm = raw.casefold()
        cik_hint = hints.get("cik", "").strip().zfill(10) if hints.get("cik", "").strip() else None
        ticker_hint = hints.get("ticker", "").strip().upper() or None

        # 1. Exact CIK hint match if provided
        if cik_hint:
            cik_matches = [c for c in self._registry if c.cik == cik_hint]
            if len(cik_matches) == 1:
                return self._from_candidate(raw, cik_matches[0], confidence=0.98)

        # 2. Exact canonical name, ticker, or alias match (check together to catch collisions)
        exact_matches: list[EntityCandidate] = []
        for cand in self._registry:
            is_name = cand.canonical_name.casefold() == norm
            is_ticker = raw.upper() in cand.tickers or bool(
                ticker_hint and ticker_hint in cand.tickers
            )
            is_alias = any(a.casefold() == norm for a in cand.aliases)
            if is_name or is_ticker or is_alias:
                exact_matches.append(cand)

        if len(exact_matches) == 1:
            return self._from_candidate(raw, exact_matches[0], confidence=0.95)
        if len(exact_matches) > 1:
            if ticker_hint:
                ticker_filtered = [c for c in exact_matches if ticker_hint in c.tickers]
                if len(ticker_filtered) == 1:
                    return self._from_candidate(raw, ticker_filtered[0], confidence=0.95)
            return self._ambiguous_resolution(raw, exact_matches, confidence=0.50)

        # 4. Partial token overlap (careful not to merge distinct companies)
        tokens = {t for t in norm.replace(",", " ").replace(".", " ").split() if len(t) >= 3}
        partial_matches: list[EntityCandidate] = []
        if tokens:
            for cand in self._registry:
                cand_text = " ".join([cand.canonical_name, *cand.aliases]).casefold()
                if all(tok in cand_text for tok in tokens):
                    partial_matches.append(cand)
        if len(partial_matches) == 1:
            return self._from_candidate(raw, partial_matches[0], confidence=0.78)
        if len(partial_matches) > 1:
            return self._ambiguous_resolution(raw, partial_matches, confidence=0.40)

        # 5. Heuristic fallback for unknown / unverified subjects
        return self._heuristic_fallback(raw, cik_hint=cik_hint, ticker_hint=ticker_hint)

    @staticmethod
    def _from_candidate(
        query_name: str, cand: EntityCandidate, *, confidence: float
    ) -> EntityResolution:
        return EntityResolution(
            query_name=query_name,
            resolved_name=cand.canonical_name,
            canonical_id=cand.canonical_id,
            entity_type=cand.entity_type,
            country=cand.country,
            sector=cand.sector,
            industry=cand.industry,
            aliases=cand.aliases,
            tickers=cand.tickers,
            cik=cand.cik,
            confidence=confidence,
            is_ambiguous=False,
            ambiguity_warnings=(),
            candidates=(cand,),
        )

    @staticmethod
    def _ambiguous_resolution(
        query_name: str,
        matches: Sequence[EntityCandidate],
        *,
        confidence: float,
    ) -> EntityResolution:
        names = ", ".join(
            f"{m.canonical_name} ({m.canonical_id or m.entity_type.value})" for m in matches
        )
        warning = (
            f"Ambiguous entity '{query_name}' matches {len(matches)} distinct candidates: {names}. "
            "Specify a ticker, SEC CIK, or full legal name to disambiguate."
        )
        return EntityResolution(
            query_name=query_name,
            resolved_name=f"{query_name} [AMBIGUOUS]",
            canonical_id="",
            entity_type=matches[0].entity_type,
            confidence=confidence,
            is_ambiguous=True,
            ambiguity_warnings=(warning,),
            candidates=tuple(matches),
        )

    @staticmethod
    def _heuristic_fallback(
        raw: str,
        *,
        cik_hint: str | None,
        ticker_hint: str | None,
    ) -> EntityResolution:
        lower = raw.casefold()
        warnings: list[str] = []

        if any(
            kw in lower
            for kw in (
                "policy",
                "monetary",
                "tariff",
                "regulation",
                "central bank",
                "interest rate",
            )
        ):
            etype = EntityType.MACRO_POLICY
            conf = 0.60
            warnings.append(
                f"Subject '{raw}' classified heuristically as macro/policy without a curated registry match."
            )
        elif any(
            kw in lower
            for kw in ("industry", "sector", "manufacturing", "renewable", "market", "supply chain")
        ):
            etype = EntityType.INDUSTRY
            conf = 0.60
            warnings.append(
                f"Subject '{raw}' classified heuristically as an industry/sector topic."
            )
        elif cik_hint:
            etype = EntityType.COMPANY
            conf = 0.70
            warnings.append(
                f"Using user-supplied CIK {cik_hint}; entity metadata not verified in local registry."
            )
        elif ticker_hint or (raw.isalpha() and raw.isupper() and 1 <= len(raw) <= 5):
            etype = EntityType.COMPANY
            conf = 0.45
            warnings.append(
                f"'{raw}' resembles a ticker symbol but is not verified in the local entity registry; "
                "official CIK/exchange confirmation is unavailable."
            )
        else:
            etype = EntityType.UNKNOWN
            conf = 0.30
            warnings.append(
                f"Entity '{raw}' could not be matched to a canonical identifier (CIK/ticker/policy ID)."
            )

        tickers = (ticker_hint,) if ticker_hint else ()
        canonical_id = f"CIK:{cik_hint}" if cik_hint else ""
        return EntityResolution(
            query_name=raw,
            resolved_name=raw,
            canonical_id=canonical_id,
            entity_type=etype,
            tickers=tickers,
            cik=cik_hint,
            confidence=conf,
            is_ambiguous=False,
            ambiguity_warnings=tuple(warnings),
            candidates=(),
        )
