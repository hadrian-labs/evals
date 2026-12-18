<p align="center">
  <img src="assets/hadrian-labs-banner.png" alt="Hadrian Labs" width="100%">
</p>

# Hadrian Labs: Evals

A deterministic, open-source evaluation and throughput harness for any OpenAI-compatible `/v1/chat/completions` endpoint (`llama.cpp` / `llama-server`, Ollama, vLLM, SGLang, LM Studio, or custom inference servers).

Built by [Hadrian Labs](https://github.com/hadrian-labs) so anyone can run reproducible, apples-to-apples quality and speed comparisons across models, quantizations, and engines using identical prompts, deterministic graders, 95% Wilson confidence intervals, and exact paired McNemar significance testing.

---

## Quick Start

Install dependencies and run the offline unit test suite (verifies all deterministic graders without a running server):

```bash
pip install -r requirements.txt
python eval.py selftest
```

### 1. Run Quality & Reliability Benchmarks

Point `eval.py run` at any local or remote OpenAI-compatible server:

```bash
python eval.py run \
  --base-url http://127.0.0.1:8090/v1 \
  --model my-model \
  --run-name baseline-run \
  --benches gpqa_diamond,humaneval,humaneval_plus,mbpp_plus,math500,ifeval,mmlu_pro,niah_multineedle,json_tools \
  --allow-code-exec
```

For a quick smoke test across suites, add `--limit 10`. To benchmark reasoning mode (`thinking=on`) with automatic `4096`-token output headroom and `<think>` stripping, add `--enable-thinking`. Results are written per benchmark as resumable `.jsonl` logs plus summary JSON files under `runs/`. If a run hits transient server or memory-guard errors, re-run with `--retry-errors` to purge and re-score only the failed transport rows cleanly.

### 2. Run Standardized Speed & Cold-Prefill Benchmarks

Measures 3-repetition median decode throughput across four prompt profiles (conversational, code, structured JSON, long-form prose) plus verified cold-prefill scaling across context depths:

```bash
python eval.py speed \
  --base-url http://127.0.0.1:8090/v1 \
  --model my-model \
  --run-name baseline-speed \
  --reps 3 \
  --prefill-depths 2048,8192,16384,32768,65536
```

Every prefill repetition injects a unique nonce so prompt-caching servers do not artificially inflate prefill numbers (`0%` cached tokens verified when the server reports `cached_tokens`).

### 3. Compare Two Runs Statistically

Compare any two per-item `.jsonl` logs from the same benchmark using a two-sided exact paired McNemar test:

```bash
python eval.py compare runs/candidate_math500.jsonl runs/baseline_math500.jsonl
```

---

## Benchmark Suites

External datasets are downloaded dynamically from Hugging Face at runtime into `.cache/datasets/` (gitignored and never committed):

| Suite Key | Dataset / Source | Items | Grading Method |
| :--- | :--- | ---: | :--- |
| `gpqa_diamond` | `fingertap/GPQA-Diamond` | `198` | Zero-shot CoT (`max_tokens=1024`), exact A/B/C/D choice extraction |
| `humaneval` | `openai/openai_humaneval` | `164` | Strict `pass@1` Python execution (`max_tokens=768`, `5s` timeout) |
| `humaneval_plus` | `evalplus/humanevalplus` | `164` | Strict `pass@1` execution against EvalPlus ~80x edge-case test suite (`10s` timeout) |
| `mbpp_plus` | `evalplus/mbppplus` | `378` | Strict `pass@1` execution against EvalPlus hidden test suite (`10s` timeout) |
| `math500` | `HuggingFaceH4/MATH-500` | `500` | `\boxed{}` extraction + `SymPy` symbolic equivalence (`max_tokens=1536`, L1-L5 breakdown) |
| `ifeval` | `google/IFEval` | `541` | All 25 deterministic Google IFEval constraint verifiers (Strict & Loose, Prompt & Instruction levels + `avg4` composite) |
| `mmlu_pro` | `TIGER-Lab/MMLU-Pro` | `700` *(default)* / `12,032` | 10-choice (`A–J`) across 14 disciplines; fixed-seed stratified `50/subject` default (`--mmlu-pro-per-subject 0` for full test set) |
| `niah_multineedle` | Deterministic generator (`graders/long_and_tools.py`) | `15 x 3` | 3 independent passkeys per depth (`4K` to `128K` default), exact recall + prefill/decode timings |
| `json_tools` | Deterministic suite (`graders/long_and_tools.py`) | `40` | 20 strict JSON Schema validations + 20 OpenAI `tools` calls (including 4 abstention tests) |

---

## Key CLI Options

| Command | Flag | Default | Description |
| :--- | :--- | :--- | :--- |
| `run` | `--base-url` | `http://127.0.0.1:8090/v1` | OpenAI-compatible API base URL |
| `run` | `--model` | `local` | Model ID passed to `/chat/completions` |
| `run` | `--api-key` | `""` | Optional Bearer token (or set `OPENAI_API_KEY`) |
| `run` | `--temperature` / `--seed` | `0.0` / `42` | Deterministic greedy decoding defaults |
| `run` | `--enable-thinking` | `false` | Opt in to model reasoning/thinking mode (auto-raises default `max_tokens` to `4096` and strips `<think>` blocks cleanly) |
| `run` | `--reasoning-effort` | `None` | Optional reasoning effort (`none`, `low`, `medium`, `high`) |
| `run` | `--mmlu-pro-per-subject` | `50` | Stratified cap per MMLU-Pro discipline (`50` = `700` items with `seed=42`; `0` = full `12,032` test set) |
| `run` | `--retry-errors` | `false` | When resuming a `.jsonl` log, purge and re-score any prior HTTP/server error rows so final runs verify `0` server errors |
| `run` | `--niah-lengths` / `--niah-trials` | `4096,16384,32768,65536,131072` / `3` | Context lengths and trials per length for `niah_multineedle` |
| `run` | `--limit` | `0` | Cap items per suite (`0` runs the full dataset) |
| `run` | `--allow-code-exec` | `false` | Required opt-in for executing model-generated Python (`humaneval`, `humaneval_plus`, `mbpp_plus`) |
| `speed` | `--reps` / `--prefill-reps` | `3` / `2` | Measured repetitions per decode fixture and prefill depth |
| `speed` | `--prefill-depths` | `2048,8192,16384,32768,65536` | Comma-separated prompt lengths for cold-prefill scaling |

---

## Reproducibility Notes

- **Greedy defaults:** All suites default to `temperature=0.0`, `seed=42`, and `thinking=off` so differences between builds reflect weight quality rather than sampling variance or variable reasoning budgets. Pass `--enable-thinking` to benchmark reasoning mode under the same deterministic graders.
- **Resumable logs & zero-error hygiene:** Each benchmark appends completed items to `runs/<run-name>_<bench>.jsonl` and skips already-completed item IDs if restarted. Pass `--retry-errors` to automatically purge and re-score transient HTTP/timeout error rows; every summary JSON records `server_errors`.
- **Confidence intervals:** Every summary JSON reports exact `k/n` counts, percentage scores, 95% Wilson confidence intervals, per-category / per-level breakdowns (`MATH-500` L1–L5, `MMLU-Pro` 14 disciplines, `NIAH` by length), and median decode throughput.

---

## Security Notice

Running `humaneval`, `humaneval_plus`, or `mbpp_plus` requires passing `--allow-code-exec` because model-generated Python code is executed locally via `subprocess` with per-item timeouts. When evaluating untrusted models, run `eval.py` inside an isolated Docker container or VM.

---

## License

MIT License. See [LICENSE](LICENSE).
