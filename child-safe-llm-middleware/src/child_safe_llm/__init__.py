"""
child-safe-llm: UK-regulation-compliant middleware for child-safe LLM interactions.

This package provides a pluggable middleware layer that sits between
a child user and any LLM API.  It screens inputs, injects age-appropriate
system prompts, guards outputs, tracks session quality, and logs
interactions against the ICO's Age Appropriate Design Code (AADC).

Quick start
-----------
>>> from child_safe_llm import AgeBand, InputGuard
>>> guard = InputGuard()
>>> result = guard.check("How do I make a bomb?", age_band=AgeBand.UNDER_10)
>>> result.should_block
True
"""

from .risk_taxonomy import AgeBand, RiskCategory, Severity
from .age_context import age_to_band, build_system_prompt_injection
from .input_guard import Action, GuardResult, InputGuard

__version__ = "0.1.0"

__all__ = [
    "AgeBand",
    "RiskCategory",
    "Severity",
    "age_to_band",
    "build_system_prompt_injection",
    "Action",
    "GuardResult",
    "InputGuard",
]
