# Hadrian Labs: Evals

Transparent, deterministic evaluation and throughput harness plus the public benchmark ledger for [Hadrian Labs](https://huggingface.co/HadrianLabs) model releases and the [Aether](https://github.com/hadrian-labs/aether) Blackwell inference engine.

Every published score is run through `eval.py` against a standard OpenAI-compatible `/v1/chat/completions` endpoint (`aether serve`, `llama-server`, Ollama, vLLM, SGLang, LM Studio) with identical prompts, `temperature=0`, `seed=42`, `thinking=off` (`reasoning_effort=none`), and zero prompt caching.

---

## Published Results Ledger

<p align="center">
  <img src="assets/benchmark-quality.png" alt="Hadrian-Qwen4-35B-A3B-Blackwell-V2 Quality, Coding, Instruction Following and Recall Benchmarks" width="100%">
</p>

### 1. Core Reasoning, Math, Coding & BF16 Fidelity (`Qwen4-35B-A3B`)

| Model | Format | Size | WikiText-2 PPL | BF16 OOD KLD | GPQA Diamond (`n=198`) | HumanEval (`n=164`) | MATH-500 (`n=500`) | Combined (`n=862`) | Record |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| [**Hadrian-Blackwell-V2**](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Hadrian-Blackwell-V2-Aether) | `.aether` | `31.97 GiB` | **`7.4833 +/- 0.1114`** | **`0.0429`** (`-6.9%`) | `68.69%` (`136/198`) | **`92.07%`** (`151/164`) | **`84.20%`** (`421/500`, *p=0.040\**) | **`82.13%`** (`708/862`) | [JSON](results/qwen4-35b-a3b-hadrian-blackwell-v2-aether.json) |
| [**Hadrian-Compact-IQ4**](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Hadrian-Compact-IQ4-GGUF) | `.gguf` | `29.91 GiB` | `7.5149 +/- 0.1125` | `0.0439` (`-4.8%`) | **`69.70%`** (`138/198`) | `91.46%` (`150/164`) | `80.80%` (`404/500`) | `80.28%` (`692/862`) | [JSON](results/qwen4-35b-a3b-hadrian-compact-iq4.json) |
| *Standard 4-bit NVFP4 Baseline* | *NVFP4* | *`32.02 GiB`* | *`7.4991 +/- 0.1118`* | *`0.0461`* | *`67.17%` (`133/198`)* | *`90.85%` (`149/164`)* | *`81.20%` (`406/500`)* | *`79.81%` (`688/862`)* | - |

*\*Statistically significant vs. standard NVFP4 baseline at `p < 0.05` (two-sided exact paired McNemar test). All JSON records include 95% Wilson confidence intervals, MATH-500 L1-L5 splits, and SHA-256 checksums.*

### 2. Extended Capability, Instruction Following & Long-Context Suite (`Hadrian-Blackwell-V2` on Aether `v1.0.0`)

Verified across **1,138 consecutive requests** on `2x RTX 5060 Ti 16 GB` (`--gpu-mode peer`, `INT8` KV, `dflash2` drafter, `temperature=0`, `seed=42`, `thinking=off`):

| Benchmark | Dataset / Scope | Score | 95% Wilson CI | Median Decode |
| :--- | :--- | ---: | :---: | ---: |
| **HumanEval+** (`n=164`) | `evalplus/humanevalplus` (~80x hidden edge-case tests) | **`85.98%`** (`141/164`) | `[79.8%, 90.5%]` | **`363.8 tok/s`** |
| **MBPP+** (`n=378`) | `evalplus/mbppplus` (EvalPlus hidden tests) | **`76.19%`** (`288/378`) | `[71.7%, 80.2%]` | **`277.6 tok/s`** |
| **IFEval: Prompt Strict / Loose** (`n=541`) | `google/IFEval` (all 25 verifiable instruction types) | **`78.19%`** / **`82.62%`** | `[74.5%, 81.5%]` / `[79.2%, 85.6%]` | `129.6 tok/s` |
| **IFEval: Instruction Strict / Loose** (`n=834`) | `google/IFEval` (per-constraint pass rate) | **`84.65%`** / **`87.77%`** | - | - |
| **NIAH Multi-Needle (`4K` to `128K`)** | `15` trials x `3` passkeys = `45` needles (`INT8` + elastic KV) | **`100.00%`** (`45/45` needles, `15/15` trials) | `[79.6%, 100.0%]` | **`237.6 tok/s`** |
| **JSON Schema & OpenAI Tool-Calling** (`n=40`) | `20` strict JSON schemas + `20` OpenAI `tools` calls (incl. 4 abstentions) | **`92.50%`** (`37/40`: `95.0%` JSON / `90.0%` Tools) | `[80.1%, 97.4%]` | **`226.8 tok/s`** |

<p align="center">
  <img src="assets/benchmark-niah-heatmap.png" alt="Multi-Needle Recall Heatmap to 134K Tokens and MATH-500 Breakdown by Difficulty" width="100%">
</p>

#### Multi-Needle Long-Context Recall & Speed by Context Depth (`INT8` KV, 3 Passkeys per Trial)

| Target Context | Actual Tokens (med) | Needles Recalled | Prefill (med) | Post-Prefill Decode (med) |
| :--- | ---: | ---: | ---: | ---: |
| **4K** | `4,024` | **`9/9` (`100%`)** | `5,914 tok/s` | `237.6 tok/s` |
| **16K** | `16,281` | **`9/9` (`100%`)** | `7,204 tok/s` | `249.9 tok/s` |
| **32K** | `32,633` | **`9/9` (`100%`)** | `7,342 tok/s` | `253.0 tok/s` |
| **64K** | `65,335` | **`9/9` (`100%`)** | `7,233 tok/s` | `253.5 tok/s` |
| **128K** | `134,220` | **`9/9` (`100%`)** | **`7,355 tok/s`** | **`216.1 tok/s`** |

---

## Standardized Throughput (`eval.py speed`, Aether `v1.0.0` vs. `llama.cpp` on RTX 5060 Ti 16 GB)

<p align="center">
  <img src="assets/benchmark-throughput.png" alt="Aether v1.0.0 Decode Throughput and Cold Prefill Context Scaling on Consumer 16 GB Blackwell GPUs" width="100%">
</p>

All `eval.py speed` prefill runs use per-rep unique nonces (`c=0` cached tokens verified) and `temperature=0`, `seed=42`, `thinking=off`:

### Decode Throughput (256 tokens, 3-rep median)

| Setup | Conv | Code | Structured JSON | Prose | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`llama.cpp`** + `Compact-IQ4.gguf` (`1x 16 GB`, tuned) | - | `89.5 tok/s` | - | `88.7 tok/s` | Universal GGUF (`--cpu-moe`, `450.8 tok/s` prefill) |
| **Aether `v1.0.0`** + `Blackwell-V2.aether` (`1x 16 GB`) | **`145.3 tok/s`** | **`196.5 tok/s`** | **`264.4 tok/s`** | **`119.0 tok/s`** | `PCIe Gen 5 x8`, VRAM + pinned RAM, `--ple-io ram` |
| **Aether `v1.0.0`** + `Blackwell-V2.aether` (`2x 16 GB peer`) | **`189.9 tok/s`** | **`201.2 tok/s`** | **`212.4 tok/s`** | `102.4 tok/s` | `100%` GPU residency (`0%` RAM), `68-83%` draft acc |

### Cold Prefill Context Scaling (`c=0` cached tokens, 2-rep median)

| Depth | `1x 16 GB RTX 5060 Ti` (Prefill / TTFT) | `2x 16 GB RTX 5060 Ti Peer` (Prefill / TTFT) |
| :--- | ---: | ---: |
| **2K** (`~2,000` tok) | **`5,336 tok/s`** (`0.38s`) | `4,263 tok/s` (`0.47s`) |
| **8K** (`~8,350` tok) | **`8,147 tok/s`** (`1.02s`) | `6,743 tok/s` (`1.24s`) |
| **16K** (`~16,810` tok) | **`8,190 tok/s`** (`2.05s`) | `7,224 tok/s` (`2.33s`) |
| **32K** (`~33,690` tok) | **`7,231 tok/s`** (`4.67s`) | `7,178 tok/s` (`4.69s`) |
| **64K** (`~67,460` tok) | `7,312 tok/s` (`9.23s`) | **`7,808 tok/s`** (`8.64s`) |

---

## Quick Start

Install dependencies and run the offline grader self-test:

```bash
pip install -r requirements.txt
python eval.py selftest
```

Start your local OpenAI-compatible server (e.g., `aether serve` or `llama-server` on port `8090`), then run quality benchmarks:

```bash
python eval.py run \
  --base-url http://127.0.0.1:8090/v1 \
  --model local \
  --run-name my-model \
  --benches gpqa_diamond,humaneval,humaneval_plus,mbpp_plus,math500,ifeval,niah_multineedle,json_tools \
  --allow-code-exec
```

Run standardized cold-prefill & decode speed benchmarks:

```bash
python eval.py speed \
  --base-url http://127.0.0.1:8090/v1 \
  --model local \
  --run-name my-model-speed \
  --reps 3 \
  --prefill-depths 2048,8192,16384,32768,65536
```

Compare two per-item JSONL logs with exact two-sided paired McNemar statistics:

```bash
python eval.py compare runs/model_a_math500.jsonl runs/model_b_math500.jsonl
```

---

## Benchmarks & Datasets

External datasets are downloaded dynamically from Hugging Face at runtime into `.cache/datasets/` (never committed to this repository):

| Benchmark | Source Dataset | Grading |
| :--- | :--- | :--- |
| **GPQA Diamond** (`198`) | `fingertap/GPQA-Diamond` | Zero-shot CoT (`max_tokens=1024`), exact A/B/C/D choice extraction |
| **HumanEval** (`164`) | `openai/openai_humaneval` | Strict `pass@1` execution (`max_tokens=768`, `5s` timeout) |
| **HumanEval+** (`164`) | `evalplus/humanevalplus` | Strict `pass@1` execution against EvalPlus ~80x edge-case test suite (`10s` timeout) |
| **MBPP+** (`378`) | `evalplus/mbppplus` | Strict `pass@1` execution against EvalPlus hidden test suite (`10s` timeout) |
| **MATH-500** (`500`) | `HuggingFaceH4/MATH-500` | `\boxed{}` extraction + `SymPy` symbolic equivalence (`max_tokens=1536`) |
| **IFEval** (`541`) | `google/IFEval` | Official 25 deterministic constraint verifiers (Strict & Loose, Prompt & Instruction levels) |
| **NIAH Multi-Needle** (`15x3`) | Deterministic generator (`graders/long_and_tools.py`) | 3 independent passkeys per depth (`4K` to `128K`), exact recall + prefill/decode timings |
| **JSON & Tool-Calling** (`40`) | Deterministic suite (`graders/long_and_tools.py`) | 20 strict JSON Schema validations + 20 OpenAI `tools` calls (including 4 abstention tests) |

---

## Security Notice

Running `humaneval`, `humaneval_plus`, or `mbpp_plus` requires `--allow-code-exec` because it executes model-generated Python code locally via `subprocess`. If you are evaluating untrusted models, run `eval.py` inside an isolated Docker container or VM.

---

## License

MIT License. See [LICENSE](LICENSE).
