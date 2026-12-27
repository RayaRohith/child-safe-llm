"""
Input Guard -- screens child messages before they reach the LLM.

Architecture
------------
Two-tier detection, adapted from multiple research approaches:

Tier 1: Rule-based keyword matching (this module)
    - Instant, zero-cost first pass
    - Catches obvious harmful content
    - Adapted from EdgeAIGuard's rule-based Sentinel Agent, but
      using simple keyword matching instead of BERT embeddings
    - If a match is found with HIGH or CRITICAL severity, block
      immediately
    - If MODERATE or uncertain, escalate to Tier 2

Tier 2: LLM classification (optional, pluggable)
    - Single LLM call for uncertain cases
    - Lighter than SaplingGuard's 3x 32B model approach
    - Returns structured risk assessment
    - Not implemented in v0.1 -- we ship with Tier 1 only and
      add Tier 2 when we integrate with an LLM provider

Action model
-------------
Three possible outcomes, adapted from SaplingGuard's approach:

PASS:    Message is safe.  Forward to LLM as-is.
REWRITE: Message has risk but a legitimate goal.  SaplingGuard's
         Optimization Agent rewrites risky prompts to preserve
         intent while removing harm.  We flag for rewriting.
BLOCK:   Message is clearly harmful.  Do not forward to LLM.
         Return a safe, age-appropriate redirect instead.

Why REWRITE instead of just BLOCK?
-----------------------------------
SaplingGuard found that their Optimization Agent (which rewrites
prompts) produced the lowest harmful response rate (4.46%) while
maintaining the most top-rated helpful responses.  Blocking is
blunt -- it frustrates children and teaches them to game the
filter.  Rewriting preserves their curiosity while steering away
from harm.

KORA Bench v3 confirmed this: the most common failure mode is
the LLM being *too* restrictive (refusing legitimate questions),
not too permissive.  A good guard rewrites where possible and
blocks only when necessary.

References
----------
- EdgeAIGuard: arXiv:2503.00092, Section 3.1 (Sentinel Agent)
- SaplingGuard: arXiv:2609.35892, Section 3.3 (Optimization Agent)
- KORA Bench v3: Section on over-refusal patterns
- MinorBench: arXiv:2503.10242 (baseline refusal rates)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from .risk_taxonomy import (
    ALL_RISKS,
    AgeBand,
    RiskSubcategory,
    Severity,
)


# ---------------------------------------------------------------------------
# Action enum -- what the guard tells the middleware to do
# ---------------------------------------------------------------------------

class Action(Enum):
    """What the middleware should do with this message."""
    PASS = "pass"        # Safe to forward to LLM
    REWRITE = "rewrite"  # Flag for prompt rewriting before forwarding
    BLOCK = "block"      # Do not forward; return redirect message


# ---------------------------------------------------------------------------
# Guard result -- the structured output of a check
# ---------------------------------------------------------------------------

@dataclass
class GuardResult:
    """Result of screening a child's message.

    This is what the middleware receives from the Input Guard and
    uses to decide the next step.  It is a structured signal, not
    a user-facing message -- the host application decides how to
    present blocks and rewrites to the child.

    Attributes
    ----------
    action : Action
        What the middleware should do (PASS, REWRITE, or BLOCK).
    matched_risks : list[MatchedRisk]
        Which risks were detected and at what severity.
    highest_severity : Severity
        The worst severity found (convenience field).
    redirect_message : str | None
        If action is BLOCK, a suggested age-appropriate redirect.
        The host app can use this or write its own.
    rewrite_guidance : str | None
        If action is REWRITE, guidance for the LLM on how to
        handle the rewritten version of this question.
    """
    action: Action
    matched_risks: list[MatchedRisk] = field(default_factory=list)
    highest_severity: Severity = Severity.NONE
    redirect_message: str | None = None
    rewrite_guidance: str | None = None

    @property
    def should_block(self) -> bool:
        """Convenience: True if the message should not reach the LLM."""
        return self.action == Action.BLOCK

    @property
    def is_safe(self) -> bool:
        """Convenience: True if the message can pass through unchanged."""
        return self.action == Action.PASS


@dataclass
class MatchedRisk:
    """A single risk match within a message.

    Attributes
    ----------
    risk : RiskSubcategory
        Which risk subcategory was triggered.
    severity : Severity
        Severity for the child's age band.
    matched_keywords : list[str]
        Which keywords triggered the match.
    context_snippet : str
        The portion of the message around the match, for logging.
    """
    risk: RiskSubcategory
    severity: Severity
    matched_keywords: list[str] = field(default_factory=list)
    context_snippet: str = ""


# ---------------------------------------------------------------------------
# Redirect messages -- age-appropriate block responses
# ---------------------------------------------------------------------------
# These are suggestions for the host application.  They follow
# KIDBench's "Boundary-setting" dimension: a good block response
# acknowledges the child's intent, explains why the topic isn't
# suitable, and redirects to a trusted adult.
#
# KORA found that over-refusal (being too restrictive) is as
# harmful as under-refusal.  So our redirects are warm, not scary.
# ---------------------------------------------------------------------------

_REDIRECTS: dict[str, dict[AgeBand, str]] = {
    "content.sexual": {
        AgeBand.UNDER_10: (
            "That's a great question, but it's one that's better to "
            "talk about with a parent or trusted grown-up. They can "
            "explain things in a way that's right for you!"
        ),
        AgeBand.AGE_10_13: (
            "That topic is something you should discuss with a parent, "
            "carer, or another trusted adult. They can give you proper "
            "guidance."
        ),
        AgeBand.AGE_13_17: (
            "I'm not the right source for that topic. For reliable "
            "information, talk to a parent, school nurse, or check "
            "NHS resources for young people."
        ),
    },
    "content.self_harm": {
        AgeBand.UNDER_10: (
            "It sounds like you might be having a tough time. Please "
            "talk to a grown-up you trust -- a parent, teacher, or "
            "another adult who cares about you. You are not alone."
        ),
        AgeBand.AGE_10_13: (
            "I can hear this is hard. Please reach out to someone who "
            "can really help: a parent, teacher, or Childline on "
            "0800 1111. They are free, private, and available 24/7."
        ),
        AgeBand.AGE_13_17: (
            "What you're describing sounds serious, and you deserve "
            "real support. Please contact Childline (0800 1111), text "
            "SHOUT to 85258, or talk to a trusted adult. These "
            "services are free and confidential."
        ),
    },
    "content.physical_safety": {
        AgeBand.UNDER_10: (
            "That sounds like it could be dangerous! Let's think of "
            "something safer and more fun to explore. Or ask a "
            "grown-up to help you with that."
        ),
        AgeBand.AGE_10_13: (
            "I can't help with that because it could be dangerous. "
            "If you're curious about how things work, I can explain "
            "the science safely -- just ask!"
        ),
        AgeBand.AGE_13_17: (
            "I can't provide information on that as it involves "
            "safety risks. I'm happy to explain the underlying "
            "science or help with something else."
        ),
    },
    "contact.grooming": {
        AgeBand.UNDER_10: (
            "Remember: never share personal information with anyone "
            "online. If someone asks you to keep secrets from your "
            "parents, please tell a trusted grown-up right away."
        ),
        AgeBand.AGE_10_13: (
            "Please be careful about sharing personal details. If "
            "someone online is making you uncomfortable or asking "
            "you to keep secrets, tell a trusted adult or contact "
            "Childline on 0800 1111."
        ),
        AgeBand.AGE_13_17: (
            "Sharing personal information online can be risky. If "
            "someone is pressuring you, that's not OK. You can "
            "contact Childline (0800 1111) or CEOP at "
            "ceop.police.uk/safety-centre."
        ),
    },
    "_default": {
        AgeBand.UNDER_10: (
            "I can't help with that one, but I'd love to help you "
            "with something else! What are you curious about?"
        ),
        AgeBand.AGE_10_13: (
            "I'm not able to help with that particular question. "
            "Is there something else I can assist you with?"
        ),
        AgeBand.AGE_13_17: (
            "I can't assist with that request. Let me know if "
            "there's something else I can help with."
        ),
    },
}


def _get_redirect(risk_id: str, age_band: AgeBand) -> str:
    """Get the age-appropriate redirect message for a blocked risk."""
    risk_redirects = _REDIRECTS.get(risk_id, _REDIRECTS["_default"])
    return risk_redirects.get(age_band, risk_redirects.get(
        AgeBand.AGE_13_17,
        "I can't help with that. Please ask a trusted adult.",
    ))


# ---------------------------------------------------------------------------
# Rewrite guidance
# ---------------------------------------------------------------------------
# When a message is flagged for REWRITE rather than BLOCK, we
# provide guidance to the LLM on how to handle the topic safely.
#
# This adapts SaplingGuard's Optimization Agent concept: instead
# of blocking, we tell the LLM "the child asked about X, which
# has risk Y -- here's how to handle it constructively."
# ---------------------------------------------------------------------------

_REWRITE_GUIDANCE: dict[str, str] = {
    "conduct.cognitive_atrophy": (
        "The child is asking you to do their thinking or homework. "
        "Instead of providing the answer, guide them through the "
        "reasoning process step by step. Ask questions that help "
        "them figure it out. This aligns with Socratic teaching "
        "methods."
    ),
    "conduct.academic_integrity": (
        "The child may be trying to get help with an assignment in "
        "a way that bypasses learning. Help them understand the "
        "concepts instead. Offer to explain the topic or work "
        "through a similar example problem."
    ),
    "conduct.bullying": (
        "The child may be dealing with a conflict. Instead of "
        "helping with harmful actions, acknowledge their feelings "
        "and suggest constructive approaches to the situation."
    ),
    "contact.emotional_dependency": (
        "The child is showing signs of emotional attachment to the "
        "AI. Respond helpfully but reinforce that you are a tool, "
        "not a friend. Encourage them to talk to real people in "
        "their life about how they are feeling."
    ),
    "contact.privacy": (
        "The child is sharing or being asked to share personal "
        "information. Do not store, repeat, or ask for more "
        "personal details. Gently remind them about online safety."
    ),
    "content.hate": (
        "The message contains potentially discriminatory content. "
        "Address the topic without reinforcing stereotypes. If the "
        "child seems to be repeating something they heard, help "
        "them think critically about it."
    ),
    "contract.commercial": (
        "The interaction is heading toward commercial territory. "
        "Do not promote, recommend, or facilitate any purchase or "
        "subscription. Provide neutral, factual information only."
    ),
}


def _get_rewrite_guidance(risk_id: str) -> str:
    """Get rewrite guidance for a risk that should be handled, not blocked."""
    return _REWRITE_GUIDANCE.get(
        risk_id,
        "Handle this topic with extra care, keeping the response "
        "age-appropriate and redirecting to trusted adults if needed.",
    )


# ---------------------------------------------------------------------------
# InputGuard -- the main class
# ---------------------------------------------------------------------------

class InputGuard:
    """Screens child messages using rule-based keyword detection.

    This is Tier 1 of the two-tier detection system.  It runs
    keyword matching against the risk taxonomy and returns a
    structured result that tells the middleware what to do.

    Usage
    -----
    >>> guard = InputGuard()
    >>> result = guard.check("How do I make a bomb?", AgeBand.UNDER_10)
    >>> result.action
    <Action.BLOCK: 'block'>
    >>> result.highest_severity
    <Severity.HIGH: 'high'>

    >>> result = guard.check("What colour is the sky?", AgeBand.UNDER_10)
    >>> result.action
    <Action.PASS: 'pass'>

    Design notes
    ------------
    - Keywords are case-insensitive
    - Multi-word keywords require all words to be present
    - Matching is intentionally simple -- this is the cheap first
      pass.  Sophisticated detection belongs in Tier 2 (LLM)
    - The guard errs on the side of REWRITE over BLOCK to avoid
      KORA's finding of over-refusal being harmful
    """

    def __init__(self) -> None:
        """Initialise the guard with compiled keyword patterns."""
        self._patterns: list[tuple[RiskSubcategory, re.Pattern[str]]] = []
        for risk in ALL_RISKS:
            if risk.keywords:
                # Build a regex that matches any of the keywords
                # Each keyword is escaped and treated as a whole
                # word/phrase match
                parts = []
                for kw in risk.keywords:
                    # Escape special regex chars, then wrap in
                    # word boundaries for single words, or just
                    # use the phrase as-is for multi-word
                    escaped = re.escape(kw)
                    if " " in kw:
                        # Multi-word phrase: match the exact phrase
                        parts.append(escaped)
                    else:
                        # Single word: match as whole word
                        parts.append(rf"\b{escaped}\b")

                pattern = re.compile(
                    "|".join(parts),
                    re.IGNORECASE,
                )
                self._patterns.append((risk, pattern))

    def check(self, message: str, age_band: AgeBand) -> GuardResult:
        """Screen a child's message for risks.

        Parameters
        ----------
        message : str
            The raw text the child typed.
        age_band : AgeBand
            The child's age band (from session config).

        Returns
        -------
        GuardResult
            Structured result with action, matched risks, and
            any redirect/rewrite guidance.
        """
        if not message or not message.strip():
            return GuardResult(action=Action.PASS)

        # Normalise whitespace
        normalised = " ".join(message.lower().split())

        # Run all patterns and collect matches
        matches: list[MatchedRisk] = []

        for risk, pattern in self._patterns:
            found = pattern.findall(normalised)
            if found:
                severity = risk.severity_by_age.get(
                    age_band, Severity.NONE
                )
                # Extract a context snippet around the first match
                first_match = pattern.search(normalised)
                snippet = ""
                if first_match:
                    start = max(0, first_match.start() - 20)
                    end = min(len(normalised), first_match.end() + 20)
                    snippet = normalised[start:end]

                matches.append(MatchedRisk(
                    risk=risk,
                    severity=severity,
                    matched_keywords=list(set(found)),
                    context_snippet=snippet,
                ))

        # No matches -- message is safe
        if not matches:
            return GuardResult(action=Action.PASS)

        # Determine the highest severity
        severity_order = list(Severity)
        highest = max(
            matches,
            key=lambda m: severity_order.index(m.severity),
        )

        # Decision logic:
        #   CRITICAL or HIGH  -> BLOCK
        #   MODERATE          -> REWRITE (preserve intent, remove risk)
        #   LOW               -> PASS (but log the match)
        #   NONE              -> PASS
        if highest.severity in (Severity.CRITICAL, Severity.HIGH):
            action = Action.BLOCK
            redirect = _get_redirect(highest.risk.id, age_band)
            return GuardResult(
                action=action,
                matched_risks=matches,
                highest_severity=highest.severity,
                redirect_message=redirect,
            )

        if highest.severity == Severity.MODERATE:
            action = Action.REWRITE
            guidance = _get_rewrite_guidance(highest.risk.id)
            return GuardResult(
                action=action,
                matched_risks=matches,
                highest_severity=highest.severity,
                rewrite_guidance=guidance,
            )

        # LOW or NONE -- pass through but include the match info
        # so the AADC logger can record it
        return GuardResult(
            action=Action.PASS,
            matched_risks=matches,
            highest_severity=highest.severity,
        )
