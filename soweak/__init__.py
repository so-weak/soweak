"""soweak — security kit for LLM apps, AI agents and MCP servers.

A library logger named ``"soweak"`` is created at import time and given a
:class:`~logging.NullHandler`. Configure it like any other Python logger to
collect framework-level diagnostics (pattern compilation, store fallbacks,
adapter import failures); silence with ``logging.getLogger("soweak").setLevel(logging.CRITICAL)``.

See ``docs/`` for the guides and ``THREAT_MODEL.md`` for what soweak does and
does not defend against.

Quick start::

    from soweak import (
        Pipeline,
        PolicyBuilder,
        BlockEnforcer,
        RedactEnforcer,
        SecurityError,
        Severity,
    )
    from soweak.detectors import (
        prompt_injection_detector,
        input_dlp_detector,
    )

    policy = (
        PolicyBuilder()
        .on_input("user-prompt")
            .detect(prompt_injection_detector())
            .enforce(BlockEnforcer(min_severity=Severity.HIGH))
        .on_input("dlp")
            .detect(input_dlp_detector())
            .enforce(RedactEnforcer())
        .build()
    )

    pipeline = Pipeline(policy)
    decision = pipeline.check_input(user_text)
    if decision.blocked:
        raise SecurityError(decision)
    safe_text = decision.payload.text  # with the redactions applied
"""

import logging as _logging

from soweak.adapters.errors import SecurityError
from soweak.agent import (
    ApprovalRequired,
    ToolCall,
    ToolCallEvent,
    authorize,
    current_context,
    guarded_tool,
)
from soweak.budget import (
    Budget,
    BudgetEnforcer,
    BudgetExceededError,
    CostBudget,
    ModelPricing,
    RateLimitEnforcer,
    RateLimiter,
    TokenBudget,
)
from soweak.config import build_policy, load_policy
from soweak.core import (
    Action,
    AuditEvent,
    AuditLog,
    Boundary,
    Context,
    Decision,
    Detector,
    Enforcer,
    InMemoryAuditLog,
    JsonLinesAuditLog,
    OwaspCategory,
    Payload,
    Pipeline,
    Policy,
    PolicyBuilder,
    Rule,
    Severity,
    Signal,
    StreamingPipeline,
)
from soweak.egress import MarkdownLinkDetector, link_guard_enforcer
from soweak.embeddings import (
    EmbeddingGroundingDetector,
    cosine_similarity,
)
from soweak.enforcers import (
    BlockEnforcer,
    LogOnlyEnforcer,
    RedactEnforcer,
    ThresholdEnforcer,
    TransformEnforcer,
)
from soweak.flow import (
    FLOW_SESSION_KEY,
    FlowCall,
    FlowDetector,
    FlowSession,
    FlowViolation,
    ToolFlow,
    flow_tool,
)
from soweak.grounding import (
    CitationRequiredDetector,
    GroundingDetector,
)
from soweak.limits import (
    KillSwitch,
    KillSwitchEnforcer,
    StepLimit,
    ToolRule,
    ToolRuleDetector,
    pipeline_tool,
)
from soweak.mcp import McpGuard, ToolChanges, pin_tools, scan_tools, verify_tools
from soweak.memory import MemoryEntry, MemoryGuard, MemoryRefused
from soweak.messages import MessageRefused, MessageSigner, MessageVerifier, SignedMessage
from soweak.ml import MLClassifierDetector
from soweak.output import (
    URLAllowlist,
    html_sanitizer_enforcer,
    is_safe_sql,
    sanitize_html,
)
from soweak.rag import (
    IndirectInjectionDetector,
    ProvenanceDetector,
    RetrievalAnomalyDetector,
    TenantIsolationDetector,
)
from soweak.storage import (
    CounterStore,
    InMemoryCounterStore,
    InMemoryWindowStore,
    SqliteCounterStore,
    SqliteWindowStore,
    WindowStore,
)
from soweak.streaming import RepetitionDetector

# Library logger: callers configure handlers as they see fit. Default
# is silent (NullHandler) per library best practice.
_logging.getLogger(__name__).addHandler(_logging.NullHandler())

__version__ = "3.13.0"

__all__ = [
    # version
    "__version__",
    # core types
    "Action",
    "AuditEvent",
    "AuditLog",
    "Boundary",
    "Context",
    "Decision",
    "Detector",
    "Enforcer",
    "InMemoryAuditLog",
    "JsonLinesAuditLog",
    "OwaspCategory",
    "Payload",
    "Pipeline",
    "Policy",
    "PolicyBuilder",
    "Rule",
    "SecurityError",
    "Severity",
    "Signal",
    "StreamingPipeline",
    # built-in enforcers
    "BlockEnforcer",
    "LogOnlyEnforcer",
    "RedactEnforcer",
    "ThresholdEnforcer",
    "TransformEnforcer",
    # output sanitisation (LLM05)
    "MarkdownLinkDetector",
    "URLAllowlist",
    "html_sanitizer_enforcer",
    "is_safe_sql",
    "link_guard_enforcer",
    "sanitize_html",
    # tool authorization (LLM06)
    "ApprovalRequired",
    "ToolCall",
    "ToolCallEvent",
    "authorize",
    "current_context",
    "guarded_tool",
    # Data flow between tools
    "FLOW_SESSION_KEY",
    "FlowCall",
    "FlowDetector",
    "FlowSession",
    "FlowViolation",
    "ToolFlow",
    "flow_tool",
    # Limits for agents, and a stop
    "KillSwitch",
    "KillSwitchEnforcer",
    "StepLimit",
    "ToolRule",
    "ToolRuleDetector",
    "pipeline_tool",
    # MCP
    "McpGuard",
    "ToolChanges",
    "pin_tools",
    "scan_tools",
    "verify_tools",
    # Memory of an agent, and messages between agents
    "MemoryEntry",
    "MemoryGuard",
    "MemoryRefused",
    "MessageRefused",
    "MessageSigner",
    "MessageVerifier",
    "SignedMessage",
    # budgets & rate limits (LLM10)
    "Budget",
    "BudgetEnforcer",
    "BudgetExceededError",
    "CostBudget",
    "ModelPricing",
    "RateLimitEnforcer",
    "RateLimiter",
    "TokenBudget",
    # storage backends
    "CounterStore",
    "InMemoryCounterStore",
    "InMemoryWindowStore",
    "SqliteCounterStore",
    "SqliteWindowStore",
    "WindowStore",
    # streaming (LLM10)
    "RepetitionDetector",
    # ML classifier (LLM01 ML augmentation, LLM05 toxicity, LLM-as-judge)
    "MLClassifierDetector",
    # embedding-based grounding (LLM09 semantic)
    "EmbeddingGroundingDetector",
    "cosine_similarity",
    # declarative policy loader
    "build_policy",
    "load_policy",
    # RAG (LLM08)
    "IndirectInjectionDetector",
    "ProvenanceDetector",
    "RetrievalAnomalyDetector",
    "TenantIsolationDetector",
    # grounding (LLM09)
    "CitationRequiredDetector",
    "GroundingDetector",
]
