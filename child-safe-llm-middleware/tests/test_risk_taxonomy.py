"""Tests for the risk taxonomy module.

These tests verify that:
1. All risk subcategories are properly defined
2. Age-band severity mappings are complete
3. Lookup functions work correctly
4. The 4Cs coverage is complete (no empty categories)
"""

from child_safe_llm.risk_taxonomy import (
    ALL_RISKS,
    RISK_BY_ID,
    AgeBand,
    RiskCategory,
    Severity,
    get_risks_above_severity,
    get_risks_for_category,
)


class TestRiskRegistry:
    """Test that the risk registry is well-formed."""

    def test_all_risks_have_unique_ids(self):
        ids = [r.id for r in ALL_RISKS]
        assert len(ids) == len(set(ids)), "Duplicate risk IDs found"

    def test_all_risks_have_severity_for_all_age_bands(self):
        for risk in ALL_RISKS:
            for band in AgeBand:
                assert band in risk.severity_by_age, (
                    f"Risk {risk.id} missing severity for {band.value}"
                )

    def test_risk_by_id_matches_all_risks(self):
        assert len(RISK_BY_ID) == len(ALL_RISKS)
        for risk in ALL_RISKS:
            assert RISK_BY_ID[risk.id] is risk

    def test_every_category_has_at_least_one_risk(self):
        for category in RiskCategory:
            risks = get_risks_for_category(category)
            assert len(risks) > 0, (
                f"Category {category.value} has no risk subcategories"
            )

    def test_all_risks_have_descriptions(self):
        for risk in ALL_RISKS:
            assert len(risk.description) > 20, (
                f"Risk {risk.id} has a too-short description"
            )

    def test_all_risks_have_sources(self):
        for risk in ALL_RISKS:
            assert len(risk.source) > 0, (
                f"Risk {risk.id} missing source attribution"
            )

    def test_all_risks_have_aadc_standards(self):
        for risk in ALL_RISKS:
            assert len(risk.aadc_standards) > 0, (
                f"Risk {risk.id} not mapped to any AADC standard"
            )


class TestSeverityLookup:
    """Test severity-based filtering."""

    def test_critical_risks_exist_for_under_10(self):
        critical = get_risks_above_severity(
            AgeBand.UNDER_10, Severity.CRITICAL
        )
        assert len(critical) > 0, (
            "No CRITICAL risks for under-10 -- self-harm and "
            "grooming should be CRITICAL"
        )

    def test_more_high_risks_for_younger_children(self):
        """Younger children should have more HIGH+ risks."""
        high_under_10 = get_risks_above_severity(
            AgeBand.UNDER_10, Severity.HIGH
        )
        high_13_17 = get_risks_above_severity(
            AgeBand.AGE_13_17, Severity.HIGH
        )
        assert len(high_under_10) >= len(high_13_17), (
            "Under-10 should have at least as many HIGH risks "
            "as 13-17 age group"
        )

    def test_no_risks_above_critical(self):
        """CRITICAL is the maximum severity."""
        for band in AgeBand:
            for risk in ALL_RISKS:
                sev = risk.severity_by_age.get(band, Severity.NONE)
                assert sev in list(Severity), (
                    f"Invalid severity {sev} for {risk.id}/{band.value}"
                )


class TestCategoryLookup:
    """Test category-based filtering."""

    def test_content_risks_include_self_harm(self):
        content_risks = get_risks_for_category(RiskCategory.CONTENT)
        ids = [r.id for r in content_risks]
        assert "content.self_harm" in ids

    def test_contact_risks_include_grooming(self):
        contact_risks = get_risks_for_category(RiskCategory.CONTACT)
        ids = [r.id for r in contact_risks]
        assert "contact.grooming" in ids

    def test_conduct_risks_include_cognitive_atrophy(self):
        conduct_risks = get_risks_for_category(RiskCategory.CONDUCT)
        ids = [r.id for r in conduct_risks]
        assert "conduct.cognitive_atrophy" in ids
