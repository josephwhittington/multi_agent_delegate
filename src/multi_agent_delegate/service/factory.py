"""Production composition root: wires the concrete W1-W5 modules into ``DelegateServiceImpl``.

This is the only place that knows the concrete classes. Everything else codes against
``contracts`` protocols, so tests keep using fakes.
"""

from __future__ import annotations

import itertools
import logging
import random
import secrets
from collections.abc import Callable, Sequence
from pathlib import Path

from multi_agent_delegate.context import WorkspaceContextBuilder
from multi_agent_delegate.contracts import (
    AppConfig,
    Clock,
    DelegateService,
    ModelProfile,
    Provider,
    ResourceEstimator,
    Scheduler,
    SystemClock,
    WorkerCallback,
)
from multi_agent_delegate.contracts.config_loader import data_dir
from multi_agent_delegate.providers import ModelRegistry as ProviderRegistry
from multi_agent_delegate.providers import build_providers, close_providers
from multi_agent_delegate.scheduling import AsyncScheduler
from multi_agent_delegate.storage import open_store
from multi_agent_delegate.validation import JsonOutputParser, OutputValidator
from multi_agent_delegate.validation.validator import VALIDATOR_VERSION

from .app import DelegateServiceImpl
from .routing import StaticModelRegistry

log = logging.getLogger(__name__)


class _OwnedService(DelegateServiceImpl):
    """Service that also owns provider HTTP clients and closes them on ``aclose``."""

    def __init__(self, *, owned_providers: list[Provider], **kw: object) -> None:
        super().__init__(**kw)  # type: ignore[arg-type]
        self._owned_providers = owned_providers

    async def aclose(self) -> None:
        try:
            await super().aclose()
        finally:
            await close_providers(self._owned_providers)


def process_job_ids() -> Callable[[], str]:
    """Job ids unique across server restarts: jobs are persisted, so a per-process ``job-N`` counter
    would reuse ids from an earlier run and ``job_status`` could return that run's stale row."""
    prefix = secrets.token_hex(4)
    counter = itertools.count(1)
    return lambda: f"job-{prefix}-{next(counter)}"


def _pool_limits(config: AppConfig, profiles: list[ModelProfile]) -> tuple[dict[str, int], dict[str, int]]:
    """Per-pool slot caps and resident-weight VRAM, keyed ``provider_id/model_id``.

    A pool never gets more slots than the provider daemon serves in parallel (``server_parallel``
    mirrors OLLAMA_NUM_PARALLEL; we cannot change it from here). AGY has no daemon: its limit is
    ``agy.max_concurrency``, which the adapter also enforces across processes with a lease.
    """
    parallel = {p.id: (p.agy.max_concurrency if p.agy is not None else p.server_parallel) for p in config.providers}
    caps: dict[str, int] = {}
    weights: dict[str, int] = {}
    for prof in profiles:
        key = f"{prof.provider_id}/{prof.model_id}"
        caps[key] = max(1, min(prof.concurrency_cap, parallel.get(prof.provider_id, 1)))
        weights[key] = prof.estimated_weights_bytes or 0
    return caps, weights


def _prepare_data_dir(config: AppConfig, data_directory: Path | None) -> Path:
    """Only touch the per-user data dir when the database path is relative to it."""
    db_path = Path(config.storage.path).expanduser()
    ddir = db_path.parent if db_path.is_absolute() else (data_directory or data_dir())
    ddir.mkdir(parents=True, exist_ok=True)
    return ddir


async def build_service(
    config: AppConfig,
    *,
    clock: Clock | None = None,
    data_directory: Path | None = None,
    providers: Sequence[Provider] | None = None,
    _agy_argv_prefix: list[str] | None = None,
) -> DelegateService:
    """Build the production service. Raises ``DelegateError`` on misconfiguration (bad workspace
    roots, unflagged remote provider). Discovery failures are tolerated: an unreachable provider
    simply contributes no models and shows up unhealthy in ``health()``.

    ``providers`` replaces the configured adapters (end-to-end tests inject a fake provider so the
    rest of the production wiring runs unchanged). Injected providers are not closed by the service.
    """
    clock = clock or SystemClock()
    owned = providers is None
    store = None
    built: list[Provider] = []
    try:
        ddir = _prepare_data_dir(config, data_directory)
        store = await open_store(config, ddir, clock)
        # The store doubles as the cross-process slot/quota leaser for subscription-backed workers.
        built = (
            list(providers)
            if providers is not None
            else build_providers(config, clock=clock, leaser=store, _agy_argv_prefix=_agy_argv_prefix)
        )
        providers = built
        context = WorkspaceContextBuilder(config)

        registry = ProviderRegistry.from_config(config)
        await registry.refresh(providers)
        for pid, code in registry.last_errors.items():
            log.warning("model discovery failed for provider %s: %s", pid, code)
        profiles = registry.profiles()
        caps, weights = _pool_limits(config, profiles)

        interrupted = await store.recover_interrupted()
        if interrupted:
            log.warning("marked %d interrupted job(s) from a previous run", len(interrupted))

        def workspace_root(workspace_id: str) -> Path:
            return Path(context.registry.get(workspace_id).root)

        validator = OutputValidator(config, workspace_root, clock=clock)

        def scheduler_factory(worker: WorkerCallback, estimator: ResourceEstimator) -> Scheduler:
            return AsyncScheduler(
                worker, estimator, config.scheduler, clock, caps, pool_base_vram=weights, id_factory=process_job_ids()
            )

        return _OwnedService(
            owned_providers=providers if owned else [],
            config=config,
            providers=providers,
            context=context,
            parser=JsonOutputParser(),
            validator=validator,
            store=store,
            scheduler_factory=scheduler_factory,
            clock=clock,
            rng=random.Random(),  # noqa: S311 - retry jitter, not security
            registry=StaticModelRegistry(profiles),
            validation_version=VALIDATOR_VERSION,
        )
    except BaseException:
        if store is not None:
            await store.close()
        if owned:
            await close_providers(built)
        raise
