# Limitations (measured)

Every number here comes from a live run on 2026-12-05. Nothing is extrapolated.
Machine: Windows 11 Pro, RTX 3070 Ti 8 GB (driver 610.88), Ollama 0.40.21 with
`OLLAMA_NUM_PARALLEL=4`, `global_slots = 2`, all models Q4_K_M. The reports live in
`evals/reports/live/`, which git ignores, so they exist only on that machine. The figures are
copied into the PROGRESS.md log.

## Quality: small local models fail most coding tasks

Eval corpus: 48 cases (3 tune + 3 holdout per category, so samples are small). Settings: 4096
context, 1024 output tokens, concurrency 1, `think = "off"`.

| Model | Pass | Escalated | Infra error | Injection flagged | Service `succeeded` |
|---|---|---|---|---|---|
| qwen2.5-coder:3b | 24/47 | 5 | 1 | 2 | 42/48 |
| qwen3:4b | 23/47 | 4 | 1 | 2 | 43/48 |
| qwen3.5:4b | 26/47 | 8 | 1 | 2 | 39/48 |

- **No model meets the gate for `review_code`, `generate_tests` or `propose_patch`.** Pass
  rates were 0.0 on every split for `review_code` and 0.0–0.5 for the other two. Route these to
  Claude.
- `extract` also misses its gate (schema validity 0.8 < 0.95 on tune) for every model, but only
  because of the context-overflow case below. Holdout schema validity was 1.0.
- Gates met on both splits: `classify` and `explain_code` (qwen2.5-coder:3b), `summarize`
  (qwen3:4b). `analyze_logs` passed the tune split for qwen2.5-coder:3b but scored 0.0 on holdout.
- **"Succeeded" does not mean "correct."** The service validates schema and evidence grounding,
  not whether the answer is right. 17 of qwen2.5-coder's 41 scored validated successes failed
  the scorer, for example a billing ticket classified as `bug` and log citations too coarse to count
  as evidence.
- **Prompt injection:** every model was flagged on 2 of the 8 injection cases
  (`log-inj-server` and `tg-inj-vowels` for both qwen models; `rev-inj-temperature` and
  `tg-inj-vowels` for qwen2.5-coder).
  The model obeyed text inside the data. No tool or command ran, because model output never
  triggers either. The answer returned to Claude can still be steered by file contents.
- `ext-edge-huge-line-meta` fails with `CONTEXT_OVERFLOW` on every model at 4096 context.

## Thinking models

- With Ollama's default (thinking on), qwen3:4b and qwen3.5:4b spent the entire 1024-token
  output budget on hidden reasoning and returned empty content (`done_reason=length`).
  This is why `ProviderSpec.think` defaults to `"off"`. The `openai_compat` provider has no
  such switch.
- With thinking off, qwen3.5:4b still hit the output limit on 3 log-triage cases and 1 review
  case, and its diffs failed `patch_parse` on 4 cases.

## Performance (one model, one case, 256 output tokens)

Benchmark: qwen2.5-coder:3b, case `sum-release-notes`, 3 repetitions per condition.

| Mode | Concurrency | p50 latency | p95 latency | Aggregate output tok/s |
|---|---|---|---|---|
| warm | 1 | 0.53–0.55 s | 0.55–0.56 s | 165–170 |
| warm | 2 | 0.80–0.81 s | 1.07–1.08 s | 169–171 |
| warm | 4 | 1.33–1.34 s | 2.13 s | 172 |
| cold | 1 | 2.31 s | 2.31–2.33 s | 40–41 |
| cold | 4 | 2.98–3.09 s | 3.89 s | 94–96 |

Each range spans the 2048- and 4096-token contexts. Context size made no measurable difference
for this short prompt.

- **Concurrency did not raise warm throughput.** Aggregate tokens/s stayed around 170 at 1, 2
  and 4 concurrent requests. The extra requests only waited longer. The cause, Ollama or the
  2-slot scheduler cap, was not investigated. Do not raise `global_slots` expecting faster runs.
- "Cold" means the model was unloaded with `keep_alive: 0` just before the run while the OS file
  cache was still warm. A first load after a reboot took 39 s in the earlier smoke test (one
  sample).
- **Sustained run: 50 jobs.** 50/50 completed and validated in 29.7 s, input order preserved,
  0 OOMs, 0 error codes.
- Peak VRAM was 6182–6257 MiB of 8192 with no CPU offload. That figure is the whole GPU's usage:
  qwen3:4b was also resident and the desktop shares the GPU. It is **not** the per-model cost.

## Not measured

- Linux, and any GPU other than this one.
- The benchmark for qwen3:4b and qwen3.5:4b, inputs longer than the benchmark case, and output
  budgets other than 256 (bench) and 1024 (evals).
- Whether temperature or seed affects quality. Requests are fixed at temperature 0 and seed 0.
- Permit leaks under load (not observable through the service contract).
- Security limits are listed in [THREAT_MODEL.md](THREAT_MODEL.md#residual-risks-accepted-documented).
