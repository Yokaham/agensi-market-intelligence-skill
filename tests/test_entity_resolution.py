"""Tests for entity identification, disambiguation, and fallback resolution."""

from market_intelligence_skill import EntityResolver, EntityType


def test_known_entity_resolution() -> None:
    resolver = EntityResolver()
    res = resolver.resolve("NVIDIA")
    assert res.resolved_name == "NVIDIA Corporation"
    assert res.canonical_id == "CIK:0001045810"
    assert res.cik == "0001045810"
    assert "NVDA" in res.tickers
    assert res.entity_type == EntityType.COMPANY
    assert res.confidence >= 0.9
    assert not res.is_ambiguous


def test_alternative_name_and_policy_resolution() -> None:
    resolver = EntityResolver()

    fed = resolver.resolve("The Fed")
    assert fed.entity_type == EntityType.REGULATOR
    assert fed.canonical_id == "REGULATOR:US_FED"
    assert not fed.is_ambiguous

    ind = resolver.resolve("Indian renewable energy industry")
    assert ind.entity_type == EntityType.INDUSTRY
    assert ind.country == "India"
    assert not ind.is_ambiguous

    btc = resolver.resolve("XBT")
    assert btc.entity_type == EntityType.CRYPTOCURRENCY
    assert btc.resolved_name == "Bitcoin"


def test_ambiguous_entity_exposes_candidates_and_warning() -> None:
    resolver = EntityResolver()

    delta = resolver.resolve("Delta")
    assert delta.is_ambiguous is True
    assert len(delta.candidates) == 2
    assert any("Ambiguous entity 'Delta'" in w for w in delta.ambiguity_warnings)

    arm = resolver.resolve("ARM")
    assert arm.is_ambiguous is True
    assert len(arm.candidates) == 2

    # Explicit disambiguation by CIK resolves cleanly
    delta_air = resolver.resolve("Delta", extra={"cik": "0000027904"})
    assert delta_air.is_ambiguous is False
    assert delta_air.resolved_name == "Delta Air Lines, Inc."


def test_unknown_entity_has_low_confidence_and_no_fabricated_id() -> None:
    resolver = EntityResolver()
    res = resolver.resolve("Acme Quantum Widgets Ltd")
    assert res.entity_type == EntityType.UNKNOWN
    assert res.canonical_id == ""
    assert res.cik is None
    assert res.tickers == ()
    assert res.confidence < 0.5
    assert len(res.ambiguity_warnings) >= 1
