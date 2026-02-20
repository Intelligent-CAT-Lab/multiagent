# agent/__init__.py
"""
Agent package containing all specialized agents for the PLAgent system.
"""

from .repo_utility_agent import RepoUtilityAgent
from .localizer_agent import LocalizerAgent
from .reproducer_agent import ReproducerAgent, RegressionTestsManager
from .patch_editor_agent import PatchEditorAgent
from .context_sharing import AgentContext, AgentCommunicationLogger, SharedContextManager, FileCoordinator
from .logging_utils import (
    DetailedLogger,
    CostTracker,
    ResultSaver,
    GlobalStats,
    InstanceStats,
    CostLimitExceededError,
    InstanceCostLimitExceededError,
    TotalCostLimitExceededError,
    get_global_stats,
    reset_global_stats,
    count_tokens,
    count_message_tokens,
    GLOBAL_STATS,
    GLOBAL_STATS_LOCK,
)
from .context_window import (
    SlidingWindowManager,
    PromptCacheManager,
    WindowConfig,
    create_window_manager,
)

__all__ = [
    # Agents
    "RepoUtilityAgent",
    "LocalizerAgent",
    "ReproducerAgent",
    "PatchEditorAgent",
    # Context sharing
    "AgentContext",
    "AgentCommunicationLogger",
    "SharedContextManager",
    "FileCoordinator",
    # Logging and Cost Tracking
    "DetailedLogger",
    "CostTracker",
    "ResultSaver",
    "GlobalStats",
    "InstanceStats",
    "CostLimitExceededError",
    "InstanceCostLimitExceededError",
    "TotalCostLimitExceededError",
    "get_global_stats",
    "reset_global_stats",
    "count_tokens",
    "count_message_tokens",
    "GLOBAL_STATS",
    "GLOBAL_STATS_LOCK",
    # Sliding Window and Prompt Caching
    "SlidingWindowManager",
    "PromptCacheManager",
    "WindowConfig",
    "create_window_manager",
    # Utilities
    "RegressionTestsManager",
]
