# Providers (W1)

`multi_agent_delegate.providers` turns configured `ProviderSpec`s into `contracts.Provider` adapters, keeps a
data-driven model registry, and enforces the remote-inference policy. It imports only
`multi_agent_delegate.contracts`, the standard library and `httpx`.

## Public API

| Symbol | Purpose |
|---|---|
| `build_providers(config, client=None, clock=None) -> list[Provider]` | One adapter per enabled spec, in config order. Raises `ACCESS_DENIED` for a non-loopback `base_url` without `remote=true`. |
| `close_providers(providers)` | Closes the clients the providers own (a client passed to `build_providers` stays the caller's). |
| `OllamaProvider(spec, client=None, clock=None)` | Ollama daemon adapter. Extra: `running_models() -> list[LoadedModel]` (from `/api/ps`), `aclose()`. |
| `OpenAICompatProvider(spec, client=None, clock=None, profiles=())` | LM Studio / llama.cpp `llama-server` / approved OpenAI-compatible endpoint. `profiles` = the configured `ModelProfile`s for this provider. |
| `ModelRegistry(configured=(), provisional=None)` / `ModelRegistry.from_config(config)` | Merges configured profiles, provisional defaults and discovered models. `refresh(providers)`, `merge(discovered)`, `available()`, `profiles()`, `get()`, `resolve()`, `source()`, `is_provisional()`, `last_errors`. |
| `authorize_remote(provider, request, config)` / `is_remote_authorized(...)` | T10 gate; raises `ACCESS_DENIED`. |
| `LoadedModel` | `/api/ps` entry: `size_bytes`, `size_vram_bytes`, `gpu_fraction`, `placement` (`gpu`/`cpu`/`split`/`unknown`). |
| `is_loopback_url(url)` | Loopback check used for the `remote` rule. |

Adapters are not `StreamingProvider`s in v1: `generate` uses non-streaming requests. Cancellation still
aborts the in-flight HTTP request (see below).

## Ollama adapter

| Endpoint | Use |
|---|---|
| `GET /api/version` | `health()` (5 s cap). |
| `GET /api/ps` | `health().loaded_models`, `running_models()` (VRAM placement). |
| `GET /api/tags` | `list_models()`: digest, quantization, disk size, and on newer daemons capabilities + context length. |
| `POST /api/show` | `capabilities()`, and discovery fallback for daemons whose `/api/tags` lacks `capabilities`. |
| `POST /api/chat` | `generate()`, `stream: false`, `options.num_ctx` = `context_tokens`, `options.num_predict` = `max_output_tokens`, `temperature`, `seed`, `stop`; `format` = the JSON schema when `InferenceRequest.json_schema` is set. |

- Models are never pulled. A missing model is `MODEL_UNAVAILABLE`.
- Capabilities come only from metadata: `structured_output` ⇐ `completion` capability (Ollama enforces
  `format` with a grammar), `tools` ⇐ `tools`, `vision` ⇐ `vision`, `max_context_tokens` ⇐
  `<arch>.context_length`. With no metadata the result is the conservative `ModelCapabilities()` default.
  If `/api/show` fails during discovery, that model gets defaults for that listing and is retried on the next.
- Usage: `prompt_eval_count` → `input_tokens`, `eval_count` → `output_tokens`, `prompt_eval_duration` /
  `eval_duration` (ns) → `prefill_ms` / `generation_ms`. Missing values stay `None`. `token_count_source`
  is `provider` when either count is reported, else `unavailable`. Ollama omits `prompt_eval_count` when the
  prompt came from its cache, so `input_tokens` can be `None` with source `provider`.
- `model_digest` is filled from discovery (`/api/tags`). Until `list_models()` has run it is `None`, not guessed.
- `estimated_weights_bytes` in discovered profiles is the **disk size** of the weights. That is not runtime
  memory: KV cache and scratch come on top. `/api/ps` `size` is the measured runtime footprint.

## OpenAI-compatible adapter

- `GET /v1/models` for discovery and health; `POST /v1/chat/completions` with `max_tokens`, `temperature`,
  `seed`, `stop`, `stream: false`.
- `response_format: {"type": "json_schema", ...}` is sent **only** when the configured `ModelProfile` for that
  model has `capabilities.structured_output = true`. A responding endpoint does not prove it supports every feature.
- Unconfigured models get `ModelCapabilities()` defaults (no structured output, 4096 context).
- `usage.prompt_tokens` / `completion_tokens` / `prompt_tokens_details.cached_tokens` are normalised into `Usage`.
  If `usage` is missing, the values are `None` with source `unavailable`. The llama.cpp `timings.prompt_ms` /
  `predicted_ms` extension fills `prefill_ms` / `generation_ms` when present.
- `Authorization: Bearer …` comes from the environment variable named by `ProviderSpec.api_key_env`. It is read
  per request and never logged or shown in `repr`. If the variable is unset, no header is sent.
- The OpenAI wire API has no per-request context size. Configure the server (e.g. `llama-server -c 4096`) to match
  `context_tokens`. The adapter's pre-flight guard still rejects requests that cannot fit.

## Error mapping

Every failure is a `DelegateError`. `safe_message` is built from the provider id, model id, HTTP status and
fixed phrases only. Response bodies are used for classification and are never copied, since they can echo the prompt.

| Condition | Code | Retryable |
|---|---|---|
| Connection refused / transport error | `PROVIDER_ERROR` | yes |
| HTTP 404 or "model … not found" | `MODEL_UNAVAILABLE` | no |
| HTTP 429 / 503 or "server busy"/"overloaded" | `OVERLOADED` | yes |
| httpx timeout, HTTP 408/504 | `TIMEOUT` | yes |
| Malformed/partial JSON, missing content, `done: false` | `BAD_OUTPUT` | yes |
| "context length/size/window" message, 413, or pre-flight guard | `CONTEXT_OVERFLOW` | no |
| 401/403 and other 4xx | `PROVIDER_ERROR` | no |
| 5xx (other) | `PROVIDER_ERROR` | yes |
| Cancellation token fired | `CANCELLED` | no |

**Pre-flight context guard.** `max_output_tokens >= context_tokens` is rejected. So is a prompt whose
lower-bound size (`chars / 8`) plus the output budget exceeds `context_tokens`. This runs before anything is
sent. Ollama silently truncates over-long prompts, so this guard is the only reliable signal there.
Precise budgeting belongs to the context layer.

**Timeouts.** `ProviderSpec.request_timeout_s` is passed to httpx per phase (connect is capped at 10 s).
Health probes are capped at 5 s.

## Cancellation

`generate` races the HTTP request against `CancellationToken.wait()`. When the token fires, the request task is
cancelled, which closes the connection (Ollama stops generating when the client disconnects). The task is awaited,
so no task leaks, and the method raises `CANCELLED`. Cancelling the calling task also tears the request down.
In that case `asyncio.CancelledError` propagates unchanged, preserving asyncio semantics. A token that is already
cancelled raises before any request is sent.

## Remote policy (T10)

- An adapter refuses a non-loopback `base_url` at construction unless `ProviderSpec.remote = true`. Loopback means
  `localhost`, `*.localhost`, `127.0.0.0/8` or `::1`. `0.0.0.0` is not loopback. `provider.remote` reflects the spec.
- `authorize_remote(provider, request, config)`: a provider is remote if it reports `remote` or its spec does.
  Remote use requires `AppConfig.allow_remote` **and** `TaskRequest.allow_remote` **and** `ProviderSpec.remote`.
  Otherwise the call raises `ACCESS_DENIED`. Local providers pass. There is no automatic cloud fallback.

## Model registry

Precedence for each discovered `(provider_id, model_id)`:

1. **Configured** (`AppConfig.models`): wins entirely. Digest, quantization and weights estimate are filled from
   discovery when the configuration leaves them unset.
2. **Provisional** (`providers/default_profiles.json`, exact `model_id` match only): supplies the concurrency cap
   (the *lower* bound of the spec range), routing rank and disk-weights estimate. Capabilities still come from
   metadata, and context is still capped at 4096.
3. **Unknown**: concurrency 1, context capped at 4096, rank 1000. Structured output, tools and vision only when
   metadata reports them.

`default_profiles.json` holds the spec §5 table and is explicitly **provisional**: unvalidated estimates. Its
sizes are disk sizes, not runtime memory, and it carries no capabilities. `task_focus` is informational and does
not restrict `allowed_tasks`. Benchmark on the target GPU before raising caps (spec §10 performance).

## Tests

- `tests/unit/providers/test_adapter_contract.py`: one suite parametrised over both adapters. Covers discovery,
  capabilities, health, the happy path with usage mapping, null usage, HTTP status mapping, model-not-found,
  context overflow (server-side and pre-flight), timeouts, connection refusal, malformed bodies, token
  cancellation mid-request (asserts the HTTP request was aborted and no tasks leaked), outer task cancellation,
  and loopback/remote refusal.
- `test_ollama.py`, `test_openai_compat.py`: wire-format specifics. `test_registry.py`, `test_policy.py`
  (all 8 T10 flag combinations), `test_factory_and_http.py`.
- `tests/integration/providers/test_live_ollama.py` (`-m live`): T15. Makes one real `qwen3:4b` call and records
  `/api/ps` `size` vs `size_vram` (GPU/CPU/split placement). It does not assume 100% GPU.
