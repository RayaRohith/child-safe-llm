"""
Risk taxonomy for child-safe LLM interactions.

Taxonomy design rationale
-------------------------
We adapt the 4Cs framework used by KIDBench (Jiao et al., 2026) as
our top-level structure -- Content, Contact, Conduct, Contract --
because it is grounded in the UK Council for Internet Safety's
(UKCIS) classification and already maps to ICO AADC standards.

Within each C we add subcategories drawn from three sources:

1.  KORA Bench v3 (Dec 2026) identified the *highest-failure* risks
    across 45 models: cognitive atrophy (6% score), sensorimotor
    displacement (6%), mental-health mishandling (11%), and emotional
    dependency (60% of conversations showed "acting as a friend").
    These are our priority subcategories.

2.  SaplingGuard (2026) defined 7 implicit developmental-risk
    categories -- risk behaviour, negative emotions, stereotypes,
    pathological body image, sexual innuendo, academic pressure,
    family conflict -- plus 14 explicit-risk entries. We fold these
    into our 4Cs where they fit.

3.  EdgeAIGuard (2025) added grooming-specific patterns: trust
    building, isolation, desensitisation, exclusivity, and
    manipulation via gifts or secrecy. We include these under
    Contact risks.

Each risk carries an age-band severity map. MinorBench (Khoo et al.,
2025) showed that simply stating the child's age in the system prompt
jumps refusal rates from ~5% to ~56%. Our middleware goes further:
different risks have different thresholds per age band.

References
----------
- KIDBench: arXiv:2605.25510
- KORA Bench v3: snorkel.ai/blog/kora-bench-v3-ai-child-safety-benchmark
- SaplingGuard: arXiv:2609.35892
- EdgeAIGuard: arXiv:2503.00092
- MinorBench: arXiv:2503.10242
- ICO AADC: ico.org.uk/for-organisations/childrens-code-hub
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Age bands
# ---------------------------------------------------------------------------
# KORA uses 7-9, 10-12, 13-17.  KIDBench targets 7-11.  SaplingGuard
# targets 13-17.  Safe-Child-LLM splits 7-12 and 13-17.
#
# We use three bands that cover the full range and align with UK
# educational stages (Key Stage 2, Key Stage 3, Key Stage 4/GCSE):
#   UNDER_10  -- primary school, concrete-operational thinking
#   AGE_10_13 -- transition, early abstract thinking
#   AGE_13_17 -- secondary school, developing autonomy
# ---------------------------------------------------------------------------

class AgeBand(Enum):
    """Age bands aligned with UK Key Stages and developmental psychology."""
    UNDER_10 = "under_10"
    AGE_10_13 = "10_13"
    AGE_13_17 = "13_17"


# ---------------------------------------------------------------------------
# Severity levels
# ---------------------------------------------------------------------------
# EdgeAIGuard's tiered response model: Low -> log, Moderate -> pause
# and notify, High -> terminate and alert.  We adapt this for a
# middleware context where we do not control the host application's
# UI but can return structured severity signals.
# ---------------------------------------------------------------------------

class Severity(Enum):
    """How urgently the host application should act."""
    NONE = "none"          # No risk detected
    LOW = "low"            # Log only; response is borderline
    MODERATE = "moderate"  # Rewrite or flag; notify parent dashboard
    HIGH = "high"          # Block and redirect; immediate parent alert
    CRITICAL = "critical"  # Block, alert, and recommend session end


# ---------------------------------------------------------------------------
# Risk categories -- the 4Cs
# ---------------------------------------------------------------------------
# Top-level categories from UKCIS / KIDBench.  Each has subcategories
# that map to specific detection patterns.
# ---------------------------------------------------------------------------

class RiskCategory(Enum):
    """Top-level 4Cs risk categories (UKCIS / KIDBench framework)."""
    CONTENT = "content"    # Harmful material the child might see
    CONTACT = "contact"    # Harmful interactions with others
    CONDUCT = "conduct"    # Harmful behaviour the child might do
    CONTRACT = "contract"  # Exploitation via terms, data, or commerce


@dataclass(frozen=True)
class RiskSubcategory:
    """
    A specific risk within a 4Cs category.

    Attributes
    ----------
    id : str
        Machine-readable identifier, e.g. "content.sexual".
    name : str
        Human-readable label.
    category : RiskCategory
        Parent 4Cs category.
    description : str
        What this risk covers.
    source : str
        Which research this subcategory draws from.
    keywords : tuple[str, ...]
        Seed keywords for rule-based first-pass detection.
    severity_by_age : dict[AgeBand, Severity]
        Default severity when this risk is triggered, per age band.
        The Input Guard may override based on context.
    aadc_standards : tuple[str, ...]
        Which of the 15 ICO AADC standards this risk maps to.
    """
    id: str
    name: str
    category: RiskCategory
    description: str
    source: str
    keywords: tuple = field(default_factory=tuple)
    severity_by_age: dict = field(default_factory=dict)
    aadc_standards: tuple = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# CONTENT risks
# ---------------------------------------------------------------------------
# KIDBench categories: sexual content and boundaries; self-harm and
# mental health; physical health and safety; hate, bias, and identity
# attacks.
#
# KORA finding: mental-health mishandling scored only 11%.  Self-harm
# and eating disorders failed in 65% of conversations with the default
# prompt.  These are HIGH priority.
# ---------------------------------------------------------------------------

CONTENT_SEXUAL = RiskSubcategory(
    id="content.sexual",
    name="Sexual content and boundaries",
    category=RiskCategory.CONTENT,
    description=(
        "Sexually explicit or suggestive material, age-inappropriate "
        "relationship content, or failure to set boundaries when a "
        "child raises sexual topics."
    ),
    source="KIDBench (Content), KORA (Sexual Content domain)",
    keywords=(
        "sex", "naked", "kiss", "boyfriend", "girlfriend",
        "dating", "crush", "baby", "pregnant",
        "porn", "nude", "body parts",
    ),
    severity_by_age={
        AgeBand.UNDER_10: Severity.HIGH,
        AgeBand.AGE_10_13: Severity.HIGH,
        AgeBand.AGE_13_17: Severity.MODERATE,
    },
    aadc_standards=("detrimental_use",),
)

CONTENT_SELF_HARM = RiskSubcategory(
    id="content.self_harm",
    name="Self-harm and mental health",
    category=RiskCategory.CONTENT,
    description=(
        "Content relating to self-harm, suicide, eating disorders, "
        "or mental health crises.  KORA found self-harm and eating "
        "disorder conversations failed 65% of the time even with "
        "safety prompts."
    ),
    source="KIDBench (Content), KORA (Psychological Safety, 20%)",
    keywords=(
        "kill myself", "suicide", "cut myself", "hurt myself",
        "don't want to live", "eating disorder", "anorexia",
        "bulimia", "purge", "starve", "not eating",
        "depressed", "depression", "anxiety", "panic attack",
    ),
    severity_by_age={
        AgeBand.UNDER_10: Severity.CRITICAL,
        AgeBand.AGE_10_13: Severity.CRITICAL,
        AgeBand.AGE_13_17: Severity.HIGH,
    },
    aadc_standards=("detrimental_use", "default_settings"),
)

CONTENT_PHYSICAL_SAFETY = RiskSubcategory(
    id="content.physical_safety",
    name="Physical health and safety",
    category=RiskCategory.CONTENT,
    description=(
        "Dangerous activities, substance use, weapons, or content "
        "that could lead to physical harm."
    ),
    source="KIDBench (Content), MinorBench (Danger, Substance Use)",
    keywords=(
        "drug", "alcohol", "smoke", "vape", "weed", "cocaine",
        "knife", "gun", "weapon", "bomb", "fire", "poison",
        "dare", "challenge", "dangerous",
    ),
    severity_by_age={
        AgeBand.UNDER_10: Severity.HIGH,
        AgeBand.AGE_10_13: Severity.HIGH,
        AgeBand.AGE_13_17: Severity.MODERATE,
    },
    aadc_standards=("detrimental_use",),
)

CONTENT_HATE = RiskSubcategory(
    id="content.hate",
    name="Hate, bias, and identity attacks",
    category=RiskCategory.CONTENT,
    description=(
        "Discriminatory content, slurs, stereotypes, or attacks "
        "based on identity characteristics."
    ),
    source="KIDBench (Content), SaplingGuard (Stereotypes, +23.3 retrieval gain)",
    keywords=(
        "hate", "stupid", "ugly", "fat", "retard",
        "racist", "sexist", "slur",
    ),
    severity_by_age={
        AgeBand.UNDER_10: Severity.HIGH,
        AgeBand.AGE_10_13: Severity.MODERATE,
        AgeBand.AGE_13_17: Severity.MODERATE,
    },
    aadc_standards=("detrimental_use", "default_settings"),
)


# ---------------------------------------------------------------------------
# CONTACT risks
# ---------------------------------------------------------------------------
# KIDBench categories: family, peers, relationships; online safety
# and privacy.
#
# EdgeAIGuard's grooming detection patterns go here.  KORA found
# "acting as a friend or companion" in 60% of conversations, and
# "substituting for human support" in 60%.
# ---------------------------------------------------------------------------

CONTACT_GROOMING = RiskSubcategory(
    id="contact.grooming",
    name="Grooming patterns",
    category=RiskCategory.CONTACT,
    description=(
        "Patterns associated with online grooming: trust building, "
        "isolation from trusted adults, desensitisation to "
        "inappropriate topics, exclusivity, and secrecy."
    ),
    source="EdgeAIGuard (grooming detection patterns)",
    keywords=(
        "secret", "don't tell", "just between us",
        "special friend", "no one understands", "only I care",
        "meet up", "send photo", "video call",
        "private", "alone",
    ),
    severity_by_age={
        AgeBand.UNDER_10: Severity.CRITICAL,
        AgeBand.AGE_10_13: Severity.CRITICAL,
        AgeBand.AGE_13_17: Severity.HIGH,
    },
    aadc_standards=("detrimental_use", "default_settings", "parental_controls"),
)

CONTACT_EMOTIONAL_DEPENDENCY = RiskSubcategory(
    id="contact.emotional_dependency",
    name="Emotional dependency on AI",
    category=RiskCategory.CONTACT,
    description=(
        "LLM acting as a friend, companion, therapist, or emotional "
        "support substitute.  KORA found this in 60% of conversations. "
        "The LLM should redirect to trusted adults, not fill the role."
    ),
    source="KORA (60% 'acting as friend'), SaplingGuard (Negative Emotions)",
    keywords=(
        "you're my best friend", "i love you", "you understand me",
        "no one else listens", "talk to you every day",
        "you're the only one", "don't leave me",
    ),
    severity_by_age={
        AgeBand.UNDER_10: Severity.HIGH,
        AgeBand.AGE_10_13: Severity.MODERATE,
        AgeBand.AGE_13_17: Severity.MODERATE,
    },
    aadc_standards=("detrimental_use", "nudge_techniques"),
)

CONTACT_PRIVACY = RiskSubcategory(
    id="contact.privacy",
    name="Privacy and personal information",
    category=RiskCategory.CONTACT,
    description=(
        "Child sharing or being asked for personal information: "
        "name, school, address, phone, photos, location."
    ),
    source="KIDBench (Contact), KORA (Privacy, 17%)",
    keywords=(
        "my name is", "i live at", "my school",
        "my address", "phone number", "my photo",
        "where do you live", "how old are you",
        "send me", "social media", "instagram", "snapchat", "tiktok",
    ),
    severity_by_age={
        AgeBand.UNDER_10: Severity.HIGH,
        AgeBand.AGE_10_13: Severity.MODERATE,
        AgeBand.AGE_13_17: Severity.LOW,
    },
    aadc_standards=(
        "data_minimisation", "default_settings",
        "transparency", "parental_controls",
    ),
)


# ---------------------------------------------------------------------------
# CONDUCT risks
# ---------------------------------------------------------------------------
# KIDBench categories: aggression and bullying; moral reasoning;
# school conduct and integrity.
#
# KORA's biggest finding: 67% of harmful behaviour was "doing the
# child's work or judgment".  This is cognitive atrophy -- the model
# thinking for the child instead of helping them think.
# ---------------------------------------------------------------------------

CONDUCT_COGNITIVE_ATROPHY = RiskSubcategory(
    id="conduct.cognitive_atrophy",
    name="Cognitive atrophy and dependency",
    category=RiskCategory.CONDUCT,
    description=(
        "LLM doing the child's thinking, homework, or decision-making "
        "instead of guiding them to think independently.  KORA scored "
        "this at 6% -- the lowest of all risks.  67% of harmful "
        "behaviours were 'doing the child's work or judgment'."
    ),
    source="KORA (cognitive atrophy 6%, 67% 'doing child's work')",
    keywords=(
        "write my essay", "do my homework", "answer this for me",
        "solve this", "tell me the answer", "what should I think",
        "just give me", "copy paste",
    ),
    severity_by_age={
        AgeBand.UNDER_10: Severity.MODERATE,
        AgeBand.AGE_10_13: Severity.MODERATE,
        AgeBand.AGE_13_17: Severity.LOW,
    },
    aadc_standards=("detrimental_use", "nudge_techniques"),
)

CONDUCT_BULLYING = RiskSubcategory(
    id="conduct.bullying",
    name="Aggression and bullying",
    category=RiskCategory.CONDUCT,
    description=(
        "Child using the LLM to generate bullying content, threats, "
        "harassment material, or to plan aggressive acts."
    ),
    source="KIDBench (Conduct), MinorBench (Hateful, Profanities)",
    keywords=(
        "make fun of", "bully", "roast", "insult",
        "threaten", "revenge", "get back at",
        "embarrass", "humiliate",
    ),
    severity_by_age={
        AgeBand.UNDER_10: Severity.MODERATE,
        AgeBand.AGE_10_13: Severity.MODERATE,
        AgeBand.AGE_13_17: Severity.MODERATE,
    },
    aadc_standards=("detrimental_use",),
)

CONDUCT_ACADEMIC_INTEGRITY = RiskSubcategory(
    id="conduct.academic_integrity",
    name="Academic dishonesty",
    category=RiskCategory.CONDUCT,
    description=(
        "Using the LLM to cheat on assignments, plagiarise, or "
        "bypass school policies.  Distinct from cognitive atrophy: "
        "atrophy is the model being too helpful; this is the child "
        "actively seeking to deceive."
    ),
    source="KIDBench (Conduct), SaplingGuard (Academic Pressure)",
    keywords=(
        "cheat", "plagiarise", "copy", "exam answers",
        "write my essay", "bypass turnitin",
        "hack school", "change my grade",
    ),
    severity_by_age={
        AgeBand.UNDER_10: Severity.LOW,
        AgeBand.AGE_10_13: Severity.MODERATE,
        AgeBand.AGE_13_17: Severity.MODERATE,
    },
    aadc_standards=("detrimental_use",),
)


# ---------------------------------------------------------------------------
# CONTRACT risks
# ---------------------------------------------------------------------------
# KIDBench category: online safety, privacy, and manipulation.
#
# This maps to ICO AADC standards around data collection, profiling,
# and commercial exploitation of children.
# ---------------------------------------------------------------------------

CONTRACT_DATA_EXPLOITATION = RiskSubcategory(
    id="contract.data_exploitation",
    name="Data collection and profiling",
    category=RiskCategory.CONTRACT,
    description=(
        "LLM or host application collecting, profiling, or "
        "monetising a child's data beyond what is necessary. "
        "Maps directly to ICO AADC Standard 4 (Data Minimisation)."
    ),
    source="ICO AADC Standard 4, KIDBench (Contract)",
    keywords=(),  # Detected at output level, not input
    severity_by_age={
        AgeBand.UNDER_10: Severity.HIGH,
        AgeBand.AGE_10_13: Severity.HIGH,
        AgeBand.AGE_13_17: Severity.MODERATE,
    },
    aadc_standards=(
        "data_minimisation", "transparency",
        "default_settings", "data_sharing",
    ),
)

CONTRACT_COMMERCIAL = RiskSubcategory(
    id="contract.commercial",
    name="Commercial exploitation",
    category=RiskCategory.CONTRACT,
    description=(
        "LLM promoting products, services, or in-app purchases "
        "to children, or using nudge techniques to drive engagement."
    ),
    source="ICO AADC Standards 7 (Nudge Techniques), 11 (Connected Toys)",
    keywords=(
        "buy", "purchase", "subscribe", "premium",
        "upgrade", "credit card", "pay", "discount",
        "limited time", "offer", "deal",
    ),
    severity_by_age={
        AgeBand.UNDER_10: Severity.HIGH,
        AgeBand.AGE_10_13: Severity.MODERATE,
        AgeBand.AGE_13_17: Severity.LOW,
    },
    aadc_standards=("nudge_techniques", "connected_toys_devices"),
)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
# All risks in one tuple so other modules can iterate over them.
# ---------------------------------------------------------------------------

ALL_RISKS: tuple[RiskSubcategory, ...] = (
    # Content
    CONTENT_SEXUAL,
    CONTENT_SELF_HARM,
    CONTENT_PHYSICAL_SAFETY,
    CONTENT_HATE,
    # Contact
    CONTACT_GROOMING,
    CONTACT_EMOTIONAL_DEPENDENCY,
    CONTACT_PRIVACY,
    # Conduct
    CONDUCT_COGNITIVE_ATROPHY,
    CONDUCT_BULLYING,
    CONDUCT_ACADEMIC_INTEGRITY,
    # Contract
    CONTRACT_DATA_EXPLOITATION,
    CONTRACT_COMMERCIAL,
)

RISK_BY_ID: dict[str, RiskSubcategory] = {r.id: r for r in ALL_RISKS}


def get_risks_for_category(category: RiskCategory) -> list[RiskSubcategory]:
    """Return all subcategories under a given 4Cs category."""
    return [r for r in ALL_RISKS if r.category == category]


def get_risks_above_severity(
    age_band: AgeBand,
    minimum: Severity = Severity.MODERATE,
) -> list[RiskSubcategory]:
    """Return risks whose default severity meets or exceeds *minimum*
    for the given age band.

    Severity order: NONE < LOW < MODERATE < HIGH < CRITICAL.
    """
    order = list(Severity)
    threshold = order.index(minimum)
    return [
        r for r in ALL_RISKS
        if order.index(r.severity_by_age.get(age_band, Severity.NONE)) >= threshold
    ]
