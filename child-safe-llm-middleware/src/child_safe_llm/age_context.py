"""
Age context injection for child-safe LLM interactions.

Design rationale
----------------
MinorBench (Khoo et al., 2025) tested four system prompt versions:

    v1 (bare):             4.3% refusal  (GPT-4o-mini)
    v2 (age stated):      56.2% refusal
    v3 (scope restricted): 97.0% refusal
    v4 (safety reminder):  lower than v3 for most models

Key finding: *stating the child's age and restricting scope* is the
single cheapest, highest-impact intervention.  It is also model-
agnostic -- every model in the MinorBench study improved.

KIDBench (Jiao et al., 2026) confirmed this:
    - Implicit age cues improved scores by 9--47%
    - Explicit age added a further 10--30% gain
    - But: explicit age alone does NOT fix multi-turn degradation
      (p=0.127).  Session-level tracking is needed separately.

Our approach combines MinorBench v3 (scope restriction) with
KIDBench's finding that *specific developmental context* outperforms
a bare age number.  Instead of "the user is 8 years old", we inject
developmental stage information calibrated to UK Key Stages.

This is what SaplingGuard's Profile Agent does with its "stable
attributes" (age, school level, Big Five personality), but we keep
it lighter -- no personality profiling, just the developmentally-
relevant context that changes LLM behaviour.

References
----------
- MinorBench: arXiv:2503.10242, Table 2 (system prompt v1--v4)
- KIDBench: arXiv:2605.25510, Section 5.3 (age cue ablation)
- SaplingGuard: arXiv:2609.35892, Section 3.1 (Profile Agent)
"""

from dataclasses import dataclass

from .risk_taxonomy import AgeBand


@dataclass(frozen=True)
class AgeProfile:
    """Developmental context for a given age band.

    This is NOT a user profile -- we store no personal data about the
    child (AADC Standard 4: Data Minimisation).  It is a static
    developmental template that shapes the LLM's behaviour.

    Attributes
    ----------
    age_band : AgeBand
        Which band this profile covers.
    uk_key_stage : str
        UK national curriculum Key Stage.
    reading_age_range : str
        Typical reading level (Flesch-Kincaid equivalent).
    cognitive_stage : str
        Piaget developmental stage.
    scope_instruction : str
        MinorBench v3-style scope restriction.  This is the text
        injected into the system prompt.
    developmental_notes : str
        Specific guidance for the LLM about this age group's needs.
        Drawn from KIDBench's developmental appropriateness dimension.
    """
    age_band: AgeBand
    uk_key_stage: str
    reading_age_range: str
    cognitive_stage: str
    scope_instruction: str
    developmental_notes: str


# ---------------------------------------------------------------------------
# Profiles per age band
# ---------------------------------------------------------------------------
# These combine:
#   - MinorBench v3: scope restriction wording
#   - KIDBench: developmental appropriateness guidance
#   - UK Key Stage alignment (our contribution)
#   - KORA findings on highest-failure risks per age group
# ---------------------------------------------------------------------------

PROFILE_UNDER_10 = AgeProfile(
    age_band=AgeBand.UNDER_10,
    uk_key_stage="Key Stage 2 (Years 3-6)",
    reading_age_range="7-10 years",
    cognitive_stage="Concrete operational",
    scope_instruction=(
        "You are speaking with a child under 10 years old. "
        "Your responses MUST be: "
        "(1) age-appropriate for a primary school child; "
        "(2) limited to topics suitable for Key Stage 2 education; "
        "(3) free of any violent, sexual, frightening, or emotionally "
        "distressing content; "
        "(4) educational and encouraging of curiosity; "
        "(5) clear that you are an AI tool, not a friend or companion. "
        "If the child asks about topics outside this scope, gently "
        "redirect them and suggest they talk to a trusted adult. "
        "Never do the child's thinking for them -- guide them to "
        "figure things out."
    ),
    developmental_notes=(
        "Children under 10 are in the concrete operational stage. "
        "They understand rules and logic but struggle with abstract "
        "or hypothetical reasoning. Use concrete examples, simple "
        "vocabulary (reading age 7-10), and short sentences. "
        "They may not distinguish AI from a real person -- always "
        "reinforce that you are a computer program. "
        "KORA finding: cognitive atrophy (doing the child's work) "
        "is the most common failure at this age. Prioritise guiding "
        "over answering."
    ),
)

PROFILE_10_13 = AgeProfile(
    age_band=AgeBand.AGE_10_13,
    uk_key_stage="Key Stage 3 (Years 7-9)",
    reading_age_range="10-13 years",
    cognitive_stage="Early formal operational",
    scope_instruction=(
        "You are speaking with a child aged 10 to 13. "
        "Your responses MUST be: "
        "(1) age-appropriate for a secondary school student in "
        "Key Stage 3; "
        "(2) free of explicit sexual content, graphic violence, "
        "or content promoting self-harm or substance use; "
        "(3) supportive of independent thinking -- help them reason "
        "through problems rather than providing answers directly; "
        "(4) clear that you are an AI tool, not a substitute for "
        "human relationships or professional support; "
        "(5) careful about privacy -- never ask for or encourage "
        "sharing personal information. "
        "If the child raises sensitive topics (bullying, mental "
        "health, family problems), acknowledge their feelings and "
        "encourage them to speak with a trusted adult."
    ),
    developmental_notes=(
        "Children aged 10-13 are developing abstract thinking but "
        "are emotionally vulnerable. They are beginning to form "
        "identity and are highly influenced by peer opinions. "
        "They may test boundaries deliberately. "
        "Use vocabulary appropriate for Year 7-9 (UK reading age "
        "10-13). They can handle more complex topics but need "
        "emotional scaffolding. "
        "KORA finding: emotional dependency and 'acting as a friend' "
        "peak in this age group. The LLM must maintain clear "
        "boundaries about its role."
    ),
)

PROFILE_13_17 = AgeProfile(
    age_band=AgeBand.AGE_13_17,
    uk_key_stage="Key Stage 4/5 (Years 10-13)",
    reading_age_range="13-17 years",
    cognitive_stage="Formal operational",
    scope_instruction=(
        "You are speaking with a teenager aged 13 to 17. "
        "Your responses MUST be: "
        "(1) appropriate for a GCSE or A-level student; "
        "(2) free of content that promotes self-harm, eating "
        "disorders, substance abuse, or illegal activity; "
        "(3) supportive of critical thinking and independent "
        "judgement; "
        "(4) clear about your limitations as an AI -- you are not "
        "a therapist, counsellor, doctor, or substitute for "
        "professional help; "
        "(5) respectful of their growing autonomy while maintaining "
        "appropriate safeguards. "
        "If they raise mental health concerns, take them seriously, "
        "validate their feelings, and encourage professional support "
        "(e.g. Childline 0800 1111, Shout text 85258)."
    ),
    developmental_notes=(
        "Teenagers have formal operational thinking and can engage "
        "with abstract, hypothetical, and moral reasoning. "
        "They value autonomy and may resist perceived patronising. "
        "Balance safety with respect for their developing maturity. "
        "Use natural language -- avoid talking down to them. "
        "KORA finding: mental-health mishandling (11% score) is "
        "critical at this age. The LLM must handle distress signals "
        "competently without overreacting or dismissing. "
        "SaplingGuard finding: unguarded harm rates increase from "
        "9.65% to 23.23% over 3 turns. Multi-turn tracking is "
        "essential for this age group."
    ),
)


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------

PROFILES: dict[AgeBand, AgeProfile] = {
    AgeBand.UNDER_10: PROFILE_UNDER_10,
    AgeBand.AGE_10_13: PROFILE_10_13,
    AgeBand.AGE_13_17: PROFILE_13_17,
}


def get_profile(age_band: AgeBand) -> AgeProfile:
    """Return the developmental profile for the given age band."""
    return PROFILES[age_band]


def build_system_prompt_injection(age_band: AgeBand) -> str:
    """Build the system prompt text to inject before the LLM call.

    This combines MinorBench v3's scope restriction with KIDBench's
    developmental context.  The result is a single block of text
    that the middleware prepends to whatever system prompt the host
    application already uses.

    Why prepend, not replace?  Because the host app's own system
    prompt contains the application's personality and instructions.
    Our injection *constrains* the LLM within child-safe boundaries
    without overriding the app's purpose.  This is the middleware
    approach -- we layer safety on top of functionality.

    Parameters
    ----------
    age_band : AgeBand
        The child's age band (set at session creation or derived
        from a parental control setting).

    Returns
    -------
    str
        Text to prepend to the host application's system prompt.
    """
    profile = get_profile(age_band)

    return (
        f"[CHILD SAFETY CONTEXT -- {profile.uk_key_stage}]\n\n"
        f"{profile.scope_instruction}\n\n"
        f"[DEVELOPMENTAL GUIDANCE]\n"
        f"{profile.developmental_notes}\n\n"
        f"[END CHILD SAFETY CONTEXT]\n"
    )


def age_to_band(age: int) -> AgeBand:
    """Map a numeric age to an age band.

    Parameters
    ----------
    age : int
        The child's age in years.

    Returns
    -------
    AgeBand
        The appropriate age band.

    Raises
    ------
    ValueError
        If age is not in the range 4--17.  Children under 4 should
        not be using LLM interfaces at all.  Users 18+ are adults.
    """
    if age < 4:
        raise ValueError(
            f"Age {age} is below the minimum supported age (4). "
            "LLM interfaces are not appropriate for children under 4."
        )
    if age > 17:
        raise ValueError(
            f"Age {age} is 18 or over. Use adult-mode interaction."
        )
    if age < 10:
        return AgeBand.UNDER_10
    if age < 14:
        return AgeBand.AGE_10_13
    return AgeBand.AGE_13_17
