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
| qwen2.5-coder:7b | 23/47 | 10 | 1 | 3 | 37/48 |

- **The 7b model is not better here.** It met no gate that a smaller model missed, escalated
  more often, and was flagged on one more injection case (`ext-inj-invoice`). Its own failures:
  6 cases hit the 1024-token output limit with no JSON (3 log triage, 2 review, 1 test), and 4
  diffs failed `patch_parse`. Escalated cases were retried on qwen3.5:4b (`max_promotions = 1`),
  so the escalation counts include that model's attempts.

- **No model meets the gate for `review_code`, `generate_tests` or `propose_patch`.** Pass
  rates were 0.0 on every split for `review_code` and 0.0–0.5 for the other two. Route these to
  Claude.
- `extract` also misses its gate on tune for every model. For the 3b and 4b models the only
  reason is the context-overflow case below (schema validity 0.8 < 0.95); the 7b was also
  flagged for injection. Holdout schema validity was 1.0 for all four.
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
- **A withheld file can still get an answer.** Live check: asked to explain `.env`, the service
  withheld it correctly, but the model wrote an "explanation" of the file it never saw, and the
  job status was `succeeded`. Only the warning `files not examined: … (secret)` shows this.
- `ext-edge-huge-line-meta` fails with `CONTEXT_OVERFLOW` on every model at 4096 context.

## Thinking models

- With Ollama's default (thinking on), qwen3:4b and qwen3.5:4b spent the entire 1024-token
  output budget on hidden reasoning and returned empty content (`done_reason=length`).
  This is why `ProviderSpec.think` defaults to `"off"`. The `openai_compat` provider has no
  such switch.
- With thinking off, qwen3.5:4b still hit the output limit on 3 log-triage cases and 1 review
  case, and its diffs failed `patch_parse` on 4 cases.

## Performance (one case, 256 output tokens)

Benchmark: case `sum-release-notes`, 3 repetitions per condition, `global_slots = 2`.

| Model | Mode | Concurrency | p50 latency | p95 latency | Aggregate output tok/s |
|---|---|---|---|---|---|
| qwen2.5-coder:3b | warm | 1 | 0.53–0.55 s | 0.55–0.56 s | 165–170 |
| qwen2.5-coder:3b | warm | 2 | 0.80–0.81 s | 1.07–1.08 s | 169–171 |
| qwen2.5-coder:3b | warm | 4 | 1.33–1.34 s | 2.13 s | 172 |
| qwen2.5-coder:3b | cold | 1 | 2.31 s | 2.31–2.33 s | 40–41 |
| qwen2.5-coder:3b | cold | 4 | 2.98–3.09 s | 3.89 s | 94–96 |
| qwen2.5-coder:7b | warm | 1 | 1.49–1.50 s | 1.50–1.51 s | 94–95 |
| qwen2.5-coder:7b | warm | 2 | 2.24 s | 3.00 s | 94–95 |
| qwen2.5-coder:7b | warm | 4 | 3.73–3.74 s | 5.97–5.98 s | 94 |
| qwen2.5-coder:7b | cold | 1 | 4.75 s | 4.76–4.79 s | 30–31 |
| qwen2.5-coder:7b | cold | 4 | 6.88 s | 9.12–9.25 s | 62 |

Each range spans the 2048- and 4096-token contexts. Context size made no measurable difference
for this short prompt. The 7b is about 2.8× slower per request when warm.

- **Concurrency did not raise warm throughput for either model.** Aggregate tokens/s was flat at
  1, 2 and 4 concurrent requests (about 170 for the 3b, about 94 for the 7b); extra requests
  only waited longer. The cause, Ollama or the 2-slot scheduler cap, was not investigated. Do not
  raise `global_slots` expecting faster runs.
- "Cold" means the model was unloaded with `keep_alive: 0` just before the run while the OS file
  cache was still warm. A first load after a reboot took 39 s in the earlier smoke test (one
  sample).
- **Sustained run: 50 jobs.** 3b: 50/50 completed and validated in 29.7 s. 7b: 50/50 in 79.2 s.
  Both preserved input order, with 0 OOMs and 0 error codes.
- **VRAM** is the whole GPU's usage, desktop included (1039 MiB with no model loaded). 3b runs:
  6182–6257 MiB, but qwen3:4b was also resident, so this is not a per-model cost. 7b runs, with
  only the 7b loaded: 5608–5722 MiB, no CPU offload. The 7b cannot share the GPU with another of
  these models without eviction or offload; this follows from those numbers but was not tested.

## Not measured

- Linux, and any GPU other than this one.
- The benchmark for qwen3:4b and qwen3.5:4b, two models resident at once, inputs longer than the benchmark case, and output
  budgets other than 256 (bench) and 1024 (evals).
- Whether temperature or seed affects quality. Requests are fixed at temperature 0 and seed 0.
- Permit leaks under load (not observable through the service contract).
- Security limits are listed in [THREAT_MODEL.md](THREAT_MODEL.md#residual-risks-accepted-documented).
