"""Shared, frozen contracts. This package must not import any other ``multi_agent_delegate`` module."""

from .config import (
    AgySpec,
    AppConfig,
    CopilotSpec,
    LimitsSpec,
    ProviderSpec,
    SchedulerSpec,
    StorageSpec,
    ValidationProfileSpec,
    WorkspaceSpec,
)
from .config_loader import ConfigError, load_config, load_config_with_source
from .errors import DEFAULT_RETRYABLE, DelegateError, ErrorCode, ErrorInfo
from .models import *  # noqa: F403
from .models import SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS
from .protocols import (
    ContextBuilder,
    DelegateService,
    OutputParser,
    Provider,
    ResourceEstimator,
    Scheduler,
    ServiceFactory,
    SlotLeaser,
    Store,
    StreamingProvider,
    Validator,
    WorkerCallback,
)
from .runtime import CancellationToken, Clock, Deadline, SystemClock

__all__ = [
    "DEFAULT_RETRYABLE",
    "SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_VERSIONS",
    "AgySpec",
    "AppConfig",
    "CancellationToken",
    "Clock",
    "ConfigError",
    "ContextBuilder",
    "CopilotSpec",
    "Deadline",
    "DelegateError",
    "DelegateService",
    "ErrorCode",
    "ErrorInfo",
    "LimitsSpec",
    "OutputParser",
    "Provider",
    "ProviderSpec",
    "ResourceEstimator",
    "Scheduler",
    "SchedulerSpec",
    "ServiceFactory",
    "SlotLeaser",
    "StorageSpec",
    "Store",
    "StreamingProvider",
    "SystemClock",
    "ValidationProfileSpec",
    "Validator",
    "WorkerCallback",
    "WorkspaceSpec",
    "load_config",
    "load_config_with_source",
]
