"""Remote-inference authorization (spec §5, §7, T10).

Sending work to a remote endpoint needs all four of: ``AppConfig.allow_remote``,
``TaskRequest.allow_remote``, a ``ProviderSpec`` with ``remote=True`` and a workspace the owner
approved for remote use (``WorkspaceSpec.allow_remote``). There is no automatic
cloud fallback. Local providers need no remote authorization.
"""

from __future__ import annotations

from multi_agent_delegate.contracts import AppConfig, DelegateError, ErrorCode, Provider, TaskRequest


def authorize_remote(provider: Provider, request: TaskRequest, config: AppConfig) -> None:
    """Return if ``provider`` may serve ``request``; raise ACCESS_DENIED otherwise.

    A provider counts as remote if either it reports ``remote`` or its configured spec does. A
    remote provider without a matching ``ProviderSpec`` is always denied.
    """
    spec = next((p for p in config.providers if p.id == provider.provider_id), None)
    is_remote = provider.remote or (spec is not None and spec.remote)
    if not is_remote:
        return
    missing = []
    if spec is None or not spec.remote:
        missing.append("provider config remote=true")
    if not config.allow_remote:
        missing.append("config allow_remote")
    if not request.allow_remote:
        missing.append("request allow_remote")
    ws = config.workspace(request.workspace_id)
    if ws is None or not ws.allow_remote:
        missing.append("workspace allow_remote")
    if missing:
        raise DelegateError(
            ErrorCode.ACCESS_DENIED,
            f"remote provider {provider.provider_id!r} not authorized; missing: {', '.join(missing)}",
        )


def is_remote_authorized(provider: Provider, request: TaskRequest, config: AppConfig) -> bool:
    try:
        authorize_remote(provider, request, config)
    except DelegateError:
        return False
    return True
