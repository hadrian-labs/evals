# Hadrian Labs — Evals

Lightweight, transparent evaluation harness and public benchmark ledger for [Hadrian Labs](https://huggingface.co/HadrianLabs) model releases.

Every published score is run through `eval.py` against a standard OpenAI-compatible `/v1/chat/completions` endpoint (`llama-server`, Ollama, vLLM, LM Studio, etc.) with identical prompts, `temperature=0`, `seed=42`, and `thinking=off`.

---

## Published Results Ledger

| Model | Format | Size | WikiText-2 PPL | GPQA Diamond (`n=198`) | HumanEval (`n=164`) | MATH-500 (`n=500`) | Combined (`n=862`) | Record |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| [**Qwen4-35B-A3B-Hadrian-Compact-IQ4**](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Hadrian-Compact-IQ4-GGUF) | GGUF | `29.91 GiB` | `7.5149 ± 0.1125` | **`69.70%`** (`138/198`) | **`91.46%`** (`150/164`) | `80.80%` (`404/500`) | **`80.28%`** (`692/862`) | [JSON](results/qwen4-35b-a3b-hadrian-compact-iq4.json) |
| *Standard 4-bit NVFP4 Baseline* | *NVFP4* | *`32.02 GiB`* | *`7.4991 ± 0.1118`* | *`67.17%` (`133/198`)* | *`90.85%` (`149/164`)* | *`81.20%` (`406/500`)* | *`79.81%` (`688/862`)* | — |

*All evaluations report 95% Wilson confidence intervals and two-sided exact paired McNemar p-values on identical items. See individual JSON files in `results/` for full difficulty breakdowns and SHA-256 verification.*

---

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Start your local OpenAI-compatible server (e.g., `llama-server` on port `8090`), then run:

```bash
python eval.py run \
  --base-url http://127.0.0.1:8090/v1 \
  --model local \
  --run-name my-model \
  --benches gpqa_diamond,humaneval,math500 \
  --allow-code-exec
```

Compare two runs with exact paired McNemar statistics:

```bash
python eval.py compare runs/model_a_math500.jsonl runs/model_b_math500.jsonl
```

---

## Benchmarks & Datasets

Datasets are downloaded dynamically from Hugging Face at runtime into `.cache/datasets/` (never committed to this repository):

| Benchmark | Source Dataset | Grading |
| :--- | :--- | :--- |
| **GPQA Diamond** (`198`) | `fingertap/GPQA-Diamond` | Zero-shot CoT (`max_tokens=1024`), exact A/B/C/D choice extraction |
| **HumanEval** (`164`) | `openai/openai_humaneval` | Strict `pass@1` execution (`max_tokens=768`, `5s` timeout) |
| **MATH-500** (`500`) | `HuggingFaceH4/MATH-500` | `\boxed{}` extraction + `SymPy` symbolic equivalence (`max_tokens=1536`) |

---

## Security Notice

Running `humaneval` requires `--allow-code-exec` because it executes model-generated Python code locally via `subprocess`. If you are evaluating untrusted models, run `eval.py` inside an isolated Docker container or VM.

---

## License

MIT License. See [LICENSE](LICENSE).
