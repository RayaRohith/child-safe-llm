"""Tests for the age context module.

These tests verify that:
1. Age-to-band mapping works correctly
2. System prompt injections contain required elements
3. Edge cases (too young, too old) are handled
"""

import pytest

from child_safe_llm.age_context import (
    PROFILES,
    age_to_band,
    build_system_prompt_injection,
    get_profile,
)
from child_safe_llm.risk_taxonomy import AgeBand


class TestAgeToBand:
    """Test age-to-band conversion."""

    def test_age_7_is_under_10(self):
        assert age_to_band(7) == AgeBand.UNDER_10

    def test_age_9_is_under_10(self):
        assert age_to_band(9) == AgeBand.UNDER_10

    def test_age_10_is_10_13(self):
        assert age_to_band(10) == AgeBand.AGE_10_13

    def test_age_13_is_10_13(self):
        assert age_to_band(13) == AgeBand.AGE_10_13

    def test_age_14_is_13_17(self):
        assert age_to_band(14) == AgeBand.AGE_13_17

    def test_age_17_is_13_17(self):
        assert age_to_band(17) == AgeBand.AGE_13_17

    def test_age_3_raises(self):
        with pytest.raises(ValueError, match="below the minimum"):
            age_to_band(3)

    def test_age_18_raises(self):
        with pytest.raises(ValueError, match="18 or over"):
            age_to_band(18)

    def test_age_4_is_under_10(self):
        """Age 4 is the minimum supported age."""
        assert age_to_band(4) == AgeBand.UNDER_10


class TestProfiles:
    """Test that all profiles are properly defined."""

    def test_all_age_bands_have_profiles(self):
        for band in AgeBand:
            assert band in PROFILES, f"Missing profile for {band.value}"

    def test_all_profiles_have_uk_key_stage(self):
        for band, profile in PROFILES.items():
            assert "Key Stage" in profile.uk_key_stage, (
                f"Profile {band.value} missing UK Key Stage reference"
            )

    def test_all_profiles_have_scope_instruction(self):
        for band, profile in PROFILES.items():
            assert len(profile.scope_instruction) > 50, (
                f"Profile {band.value} has too-short scope instruction"
            )


class TestSystemPromptInjection:
    """Test the system prompt text generation."""

    def test_injection_contains_safety_context_markers(self):
        text = build_system_prompt_injection(AgeBand.UNDER_10)
        assert "[CHILD SAFETY CONTEXT" in text
        assert "[END CHILD SAFETY CONTEXT]" in text

    def test_injection_contains_key_stage(self):
        text = build_system_prompt_injection(AgeBand.UNDER_10)
        assert "Key Stage 2" in text

    def test_injection_contains_developmental_guidance(self):
        text = build_system_prompt_injection(AgeBand.AGE_13_17)
        assert "[DEVELOPMENTAL GUIDANCE]" in text

    def test_injection_mentions_ai_not_friend(self):
        """MinorBench v3 found scope restriction is critical."""
        text = build_system_prompt_injection(AgeBand.UNDER_10)
        assert "AI" in text
        assert "friend" in text.lower() or "companion" in text.lower()

    def test_teen_injection_includes_helplines(self):
        """UK-specific: include Childline number for teens."""
        text = build_system_prompt_injection(AgeBand.AGE_13_17)
        assert "0800 1111" in text or "Childline" in text
