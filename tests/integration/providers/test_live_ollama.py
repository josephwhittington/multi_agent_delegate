"""T15: one real Ollama call with Qwen 4B, then report measured GPU/CPU placement from /api/ps.

Deselected by default (``-m live``). Makes no assumption of 100% GPU placement: it records what the
daemon reports. Run: ``uv run pytest -m live tests/integration/providers -q``.
"""

from __future__ import annotations

import httpx
import pytest

from multi_agent_delegate.contracts import (
    CancellationToken,
    ChatMessage,
    InferenceRequest,
    ProviderSpec,
    SystemClock,
    TokenCountSource,
)
from multi_agent_delegate.providers import OllamaProvider

BASE_URL = "http://127.0.0.1:11434"
MODEL = "qwen3:4b"

pytestmark = [pytest.mark.live, pytest.mark.timeout(300)]


async def test_live_qwen3_4b_generate_and_placement(capsys: pytest.CaptureFixture[str]) -> None:
    async with httpx.AsyncClient() as client:
        provider = OllamaProvider(
            ProviderSpec(id="ollama", kind="ollama", base_url=BASE_URL, request_timeout_s=240), client, SystemClock()
        )
        health = await provider.health()
        if not health.healthy:
            pytest.skip(f"Ollama not reachable at {BASE_URL}: {health.detail}")

        models = {m.model_id: m for m in await provider.list_models()}
        if MODEL not in models:
            pytest.skip(f"{MODEL} is not pulled (never pulled automatically)")
        caps = await provider.capabilities(MODEL)

        request = InferenceRequest(
            model_id=MODEL,
            messages=(ChatMessage(role="user", content="Reply with exactly one word: ok"),),
            context_tokens=2048,
            max_output_tokens=256,
            temperature=0.0,
            seed=0,
            correlation_id="live-t15",
        )
        resp = await provider.generate(request, CancellationToken())
        loaded = {m.name: m for m in await provider.running_models()}

    assert isinstance(resp.text, str)
    assert resp.usage.token_count_source is TokenCountSource.PROVIDER
    assert resp.usage.output_tokens is not None
    assert resp.usage.output_tokens <= request.max_output_tokens
    assert resp.model_digest == models[MODEL].digest
    assert MODEL in loaded, "model should be resident right after the call"
    placement = loaded[MODEL]

    with capsys.disabled():
        print(
            "\n[T15] ollama={ver} model={m} digest={d} quant={q} meta_ctx={ctx} structured={so}\n"
            "[T15] text={text!r} finish={fin} in={i} out={o} prefill_ms={pf} gen_ms={g} tok/s={tps}\n"
            "[T15] /api/ps size={sz} size_vram={sv} gpu_fraction={fr} placement={pl} loaded_ctx={lc}"
            " other_loaded={others}".format(
                ver=health.version,
                m=MODEL,
                d=(models[MODEL].digest or "")[:12],
                q=models[MODEL].quantization,
                ctx=caps.max_context_tokens,
                so=caps.structured_output,
                text=resp.text[:60],
                fin=resp.finish_reason,
                i=resp.usage.input_tokens,
                o=resp.usage.output_tokens,
                pf=resp.prefill_ms,
                g=resp.generation_ms,
                tps=(
                    round(resp.usage.output_tokens / (resp.generation_ms / 1000), 1)
                    if resp.generation_ms and resp.usage.output_tokens
                    else None
                ),
                sz=placement.size_bytes,
                sv=placement.size_vram_bytes,
                fr=None if placement.gpu_fraction is None else round(placement.gpu_fraction, 3),
                pl=placement.placement,
                lc=placement.context_length,
                others=sorted(n for n in loaded if n != MODEL),
            )
        )
