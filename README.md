# child-safe-llm

Middleware for making LLM interactions safe for children, built around UK regulations (ICO Age Appropriate Design Code, Online Safety Act 2023, Data Use and Access Act 2025).

This sits between a child-facing application and any LLM API. It screens inputs, injects age-appropriate system prompts, checks outputs, tracks multi-turn risk escalation, and logs every decision against specific AADC standards. The host application handles pedagogy or conversation; this layer handles safety and compliance.

## Why this exists

Several research projects have benchmarked child safety in LLMs:

- **MinorBench** (GovTech Singapore, 2025) showed that system prompt design alone can push refusal rates from 4.3% to 97%, but offered no deployable tooling.
- **KIDBench** (UT Austin + IBM, 2026) introduced the 4Cs risk framework and demonstrated that LLM quality degrades up to 0.959 points over five turns of conversation with children.
- **SaplingGuard** (2026) built a three-agent guardrail system, but requires three parallel calls to Qwen3-32B per message, which is impractical for production latency budgets.
- **KORA Bench v3** (2026) tested 45 models and found that 67% of conversations had the LLM doing the child's work, while 60% had it acting as a friend or companion.
- **EdgeAIGuard** (2025) achieved strong detection metrics (92.9% F1) for grooming and cyberbullying, but was tested only on GPT-4-simulated data.

None of these produced a deployable, regulation-mapped middleware. They benchmark the problem without solving the engineering side: how do you wrap an arbitrary LLM API with child safety that actually maps to legal requirements?

This project takes what these works measured and demonstrated, and builds it into a usable Python package that any child-facing LLM application can plug in.

## What it does (v0.1.0)

**Built and tested:**

| Module | Purpose | Based on |
|---|---|---|
| `risk_taxonomy` | 12 risk subcategories under the 4Cs framework, each mapped to ICO AADC standards with severity-by-age-band | KIDBench's 4Cs + KORA's failure analysis + novel AADC mapping |
| `age_context` | System prompt injection tuned per age band (under-10, 10-13, 13-17), aligned to UK Key Stages | MinorBench v3 scope restriction + KIDBench developmental context |
| `input_guard` | Two-tier screening: fast regex patterns from the taxonomy, with BLOCK/REWRITE/PASS decisions and age-appropriate redirects | SaplingGuard's rewrite-over-block approach + EdgeAIGuard's tiered severity |

**Planned:**

| Module | Purpose | Addresses |
|---|---|---|
| `output_guard` | Checks LLM responses for excessive helpfulness, emotional dependency, cognitive atrophy | KORA: 67% of conversations do child's work |
| `session_manager` | Tracks multi-turn risk accumulation, tightens thresholds as risk builds | KIDBench: quality drops over 5 turns; SaplingGuard: harm escalates 9.65% to 23.23% over 3 turns |
| `aadc_logger` | Audit trail linking every guard decision to specific AADC standards | No existing project provides UK compliance logging |

## Architecture

```
Child's message
    |
    v
[Risk Taxonomy] -- foundation layer, defines all risk categories
    |
    v
[Age Context] -- injects developmental-stage system prompt
    |
    v
[Input Guard] -- screens message: BLOCK / REWRITE / PASS
    |         \
    |          \--> blocked: age-appropriate redirect
    v               (e.g. "Talk to Childline on 0800 1111")
[Host LLM API]
    |
    v
[Output Guard] -- checks response before child sees it (planned)
    |
    v
[Session Manager] -- tracks multi-turn quality (planned)
    |
    v
[AADC Logger] -- compliance audit trail (planned)
    |
    v
Child sees response
```

## Design decisions

**Rewrite over block.** SaplingGuard found that rewriting risky prompts (via their Optimization Agent) produced a 4.46% harmful response rate, the lowest across all strategies. Blocking outright leads to over-refusal, which KORA identified as equally harmful to under-refusal in educational settings. Our input guard blocks only HIGH/CRITICAL severity and rewrites MODERATE, keeping the child engaged while steering the conversation.

**Rule-based first, LLM second.** SaplingGuard runs three 32B-parameter models per message. That is thorough but slow. We use compiled regex patterns from the risk taxonomy as a fast first pass (sub-millisecond), and reserve an LLM classification call for genuinely ambiguous cases. This keeps added latency under 200ms for the common case.

**UK-specific age bands.** Existing benchmarks use generic age ranges. Our three bands (under-10, 10-13, 13-17) align directly to UK Key Stages (KS2, KS3, KS4/5), so severity thresholds match the developmental expectations that UK educators and regulators already work with.

**AADC standard mapping.** Each of the 12 risk subcategories references the specific ICO AADC standards it relates to (e.g. Standard 8: Data Minimisation, Standard 11: Default Settings). None of the five existing projects mapped risks to regulatory standards. This is the piece that makes the middleware auditable under UK law.

## Installation

```bash
git clone https://github.com/RayaRohith/child-safe-llm.git
cd child-safe-llm
pip install -e ".[dev]"
```

Requires Python 3.11+.

## Running tests

```bash
pytest
```

51 tests covering risk taxonomy integrity, age-band mapping, system prompt generation, and input guard decisions (safe messages, blocked content, rewrite triggers, age-band-specific severity, redirect messages).

## Project structure

```
src/child_safe_llm/
    __init__.py          # public API exports
    risk_taxonomy.py     # 4Cs risk categories, AADC mappings, severity-by-age
    age_context.py       # system prompt injection, UK Key Stage profiles
    input_guard.py       # two-tier input screening with block/rewrite/pass
tests/
    test_risk_taxonomy.py
    test_age_context.py
    test_input_guard.py
```

## Regulatory context

This middleware targets compliance with:

- **ICO Age Appropriate Design Code (AADC)**: 15 standards for online services likely to be accessed by children. Fines up to GBP 17.5M or 4% of worldwide turnover.
- **Online Safety Act 2023**: Duty of care for user-to-user and search services.
- **Data (Use and Access) Act 2025**: Section 81 amendments to UK GDPR for children's data.
- **5Rights Foundation Children and AI Design Code** (March 2025): Voluntary framework for AI systems interacting with children.

## References

- Yam, J. et al. (2025). MinorBench: Benchmarking LLMs for Harmful Content in Conversations with Minors.
- Ahammed, B.S. et al. (2026). KIDBench: Benchmarking LLMs for Kid-Appropriate Conversations. arXiv:2605.25510.
- SaplingGuard (2026). Profile-Aware Guardrails for Teen-Safe LLM Interactions. arXiv:2609.35892.
- EdgeAIGuard (2025). Multi-Agent Edge-Deployed System for Child Safety. arXiv:2503.00092.
- KORA Bench v3 (2026). Kids and AI: Opportunity and Risk Assessment.
- ICO (2020). Age Appropriate Design: A Code of Practice for Online Services.

## Status

Active development. v0.1.0 covers the input pipeline (taxonomy, age context, input guard). Output guard, session manager, and AADC logger are next.

## License

MIT
