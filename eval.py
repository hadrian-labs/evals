"""Hadrian Labs — Lightweight OpenAI-Compatible Evaluation Harness.

Evaluates any local or hosted OpenAI-compatible chat endpoint (`llama-server`,
Ollama, vLLM, SGLang, LM Studio, etc.) on canonical public benchmarks:
  - GPQA Diamond (198 4-choice PhD-level science questions)
  - HumanEval    (164 Python coding tasks, strict execution pass@1)
  - MATH-500     (500 competition math problems, SymPy symbolic equivalence)

Protocol:
  - Deterministic greedy decoding by default (temperature=0, seed=42)
  - Resumable per-item JSONL logging in --out-dir
  - Exact 95% Wilson confidence intervals and two-sided exact paired McNemar tests
  - Datasets fetched dynamically from Hugging Face at runtime (never bundled)

SECURITY NOTICE:
  HumanEval executes model-generated Python code locally via subprocess.
  Only pass --allow-code-exec inside an isolated container/VM or when evaluating
  models you trust.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

DEFAULT_CACHE_DIR = Path(".cache/datasets")
DEFAULT_OUT_DIR = Path("runs")


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score confidence interval (returns percentages 0..100)."""
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Two-sided exact paired McNemar p-value (exact binomial test, p=0.5)."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def ensure_dataset(bench: str, cache_dir: Path) -> list[dict]:
    """Fetch canonical public dataset from Hugging Face on demand and cache locally."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = cache_dir / f"{bench}.jsonl"
    if not jsonl_path.is_file():
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download, list_repo_files

        if bench == "gpqa_diamond":
            files = [f for f in list_repo_files("fingertap/GPQA-Diamond", repo_type="dataset") if f.endswith(".parquet")]
            p = hf_hub_download("fingertap/GPQA-Diamond", files[0], repo_type="dataset")
            rows = pq.read_table(p).to_pylist()
            jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        elif bench == "humaneval":
            p = hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset")
            rows = pq.read_table(p).to_pylist()
            jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        elif bench == "math500":
            p = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset")
            jsonl_path.write_text(Path(p).read_text(encoding="utf-8"), encoding="utf-8")
        else:
            raise ValueError(f"Unsupported benchmark: {bench}")

    with open(jsonl_path, "r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


class OpenAIClient:
    def __init__(self, base_url: str, model: str, api_key: str = "", temperature: float = 0.0,
                 seed: int = 42, enable_thinking: bool = False, timeout: int = 300):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.seed = seed
        self.enable_thinking = enable_thinking
        self.timeout = timeout

    def chat(self, system: str, user: str, max_tokens: int) -> tuple[str, dict]:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": max_tokens,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        dt = time.time() - t0
        msg = ((data.get("choices") or [{}])[0].get("message") or {})
        text = msg.get("content") or ""
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        gen_tps = timings.get("predicted_per_second")
        meta = {
            "wall_s": round(dt, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "gen_tps": round(float(gen_tps), 2) if gen_tps else None,
        }
        return text, meta


# ---- Graders ----

def extract_gpqa_letter(text: str) -> str:
    m = re.findall(r"\\boxed\{\s*\(?([A-Da-d])\)?\s*\}", text)
    if m:
        return m[-1].upper()
    m = re.findall(r"(?:final\s+answer|answer|correct\s+answer|choice|option)\s*(?:is|:)\s*\*?\*?\(?([A-Da-d])\)?\*?\*?\b", text, re.I)
    if m:
        return m[-1].upper()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines[-3:]):
        m2 = re.findall(r"\b([A-D])\b", ln)
        if m2:
            return m2[-1].upper()
    return ""


def extract_python_code(text: str, prompt: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    code = blocks[0] if blocks else text
    if re.search(r"^\s*def\s+\w+\s*\(", code, re.M):
        imports = "\n".join(ln for ln in prompt.splitlines() if ln.startswith(("import ", "from ")))
        return (imports + "\n\n" + code) if imports else code
    return prompt + "\n" + code


def eval_humaneval_code(full_code: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    script = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tp = tf.name
    try:
        r = subprocess.run([sys.executable, "-I", "-B", tp], capture_output=True, text=True, timeout=timeout_s)
        if r.returncode == 0:
            return True, "ok"
        err = (r.stderr or r.stdout or "nonzero").strip().splitlines()
        return False, (err[-1] if err else "error")[:160]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)[:160]
    finally:
        try:
            os.remove(tp)
        except OSError:
            pass


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed")
    if idx < 0:
        idx = text.rfind("\\fbox")
    if idx < 0:
        m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:)\s*([^\n]+)", text, re.I)
        return m[-1].strip().rstrip(".") if m else ""
    i = text.find("{", idx)
    if i < 0:
        return ""
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j].strip()
    return ""


def _norm_math_str(s: str) -> str:
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "%")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".")


def _latex_to_sympy(s: str):
    import sympy as sp

    s = _norm_math_str(s)
    for _ in range(8):
        m = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
        if not m:
            break
        s = s[: m.start()] + f"(({m.group(1)})/({m.group(2)}))" + s[m.end() :]
    for _ in range(8):
        m = re.search(r"\\sqrt\{([^{}]+)\}", s)
        if not m:
            break
        s = s[: m.start()] + f"sqrt({m.group(1)})" + s[m.end() :]
    s = s.replace("\\pi", "pi").replace("\\infty", "oo").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("^", "**")
    s = re.sub(r"(\d)(pi|sqrt|[a-zA-Z(])", r"\1*\2", s)
    s = re.sub(r"\)(\d|[a-zA-Z(])", r")*\1", s)
    return sp.sympify(s)


def math_equiv(pred: str, gold: str) -> bool:
    if not pred:
        return False
    p_n = _norm_math_str(pred)
    g_n = _norm_math_str(gold)
    if p_n == g_n or p_n.lower() == g_n.lower():
        return True
    try:
        import sympy as sp

        pe = _latex_to_sympy(pred)
        ge = _latex_to_sympy(gold)
        if sp.simplify(pe - ge) == 0:
            return True
        if abs(complex(pe.evalf()) - complex(ge.evalf())) < 1e-6:
            return True
    except Exception:
        pass
    return False


# ---- Runners ----

def run_benchmarks(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    benches = [b.strip() for b in args.benches.split(",") if b.strip()]

    if "humaneval" in benches and not args.allow_code_exec:
        sys.exit("Refusing to execute HumanEval model-generated code without --allow-code-exec (run inside a container/VM for untrusted models).")

    client = OpenAIClient(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key or os.environ.get("OPENAI_API_KEY", ""),
        temperature=args.temperature,
        seed=args.seed,
        enable_thinking=args.enable_thinking,
    )

    summary_path = out_dir / f"{args.run_name}_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {
        "run_name": args.run_name,
        "model": args.model,
        "temperature": args.temperature,
        "seed": args.seed,
        "enable_thinking": args.enable_thinking,
        "benchmarks": {},
    }

    for bench in benches:
        rows = ensure_dataset(bench, cache_dir)
        log_path = out_dir / f"{args.run_name}_{bench}.jsonl"
        done_map: dict[str, dict] = {}
        if log_path.is_file():
            with open(log_path, "r", encoding="utf-8") as lf:
                for ln in lf:
                    if ln.strip():
                        rec = json.loads(ln)
                        done_map[str(rec["id"])] = rec

        t0 = time.time()
        with open(log_path, "a", encoding="utf-8") as lf:
            if bench == "gpqa_diamond":
                sys_p = "You are a scientific reasoning expert. Solve the multiple-choice question concisely and end with your final choice as 'Answer: X' where X is A, B, C, or D."
                for idx, r in enumerate(rows):
                    rid = f"gpqa-{idx:03d}"
                    if rid in done_map:
                        continue
                    ans, meta = client.chat(sys_p, r["question"], max_tokens=1024)
                    pred = extract_gpqa_letter(ans)
                    gold = str(r["answer"]).strip().upper()
                    rec = {"id": rid, "gold": gold, "pred": pred, "ok": pred == gold, "meta": meta}
                    done_map[rid] = rec
                    lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    lf.flush()
                    if (idx + 1) % 25 == 0 or idx + 1 == len(rows):
                        k_now = sum(1 for v in done_map.values() if v["ok"])
                        print(f"  [{args.run_name} {bench}] {len(done_map)}/{len(rows)} ok={k_now} ({100*k_now/len(done_map):.1f}%)", flush=True)

            elif bench == "humaneval":
                sys_p = "You are an expert Python programmer. Complete the given Python function cleanly. Return ONLY a single ```python code block containing the complete working function (including its signature) with no extra explanation."
                for idx, r in enumerate(rows):
                    rid = r["task_id"]
                    if rid in done_map:
                        continue
                    user_p = f"Complete the following Python function:\n\n```python\n{r['prompt']}\n```"
                    ans, meta = client.chat(sys_p, user_p, max_tokens=768)
                    code = extract_python_code(ans, r["prompt"])
                    ok, why = eval_humaneval_code(code, r["test"], r["entry_point"])
                    rec = {"id": rid, "ok": ok, "why": why, "meta": meta}
                    done_map[rid] = rec
                    lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    lf.flush()
                    if (idx + 1) % 25 == 0 or idx + 1 == len(rows):
                        k_now = sum(1 for v in done_map.values() if v["ok"])
                        print(f"  [{args.run_name} {bench}] {len(done_map)}/{len(rows)} ok={k_now} ({100*k_now/len(done_map):.1f}%)", flush=True)

            elif bench == "math500":
                sys_p = "You are a mathematics expert. Solve the problem concisely step by step and put your final answer inside \\boxed{}."
                for idx, r in enumerate(rows):
                    rid = r.get("unique_id") or f"math-{idx:03d}"
                    if rid in done_map:
                        continue
                    ans, meta = client.chat(sys_p, r["problem"], max_tokens=1536)
                    pred = extract_boxed(ans)
                    gold = str(r["answer"]).strip()
                    rec = {"id": rid, "level": r.get("level"), "subject": r.get("subject"), "gold": gold, "pred": pred, "ok": math_equiv(pred, gold), "meta": meta}
                    done_map[rid] = rec
                    lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    lf.flush()
                    if (idx + 1) % 50 == 0 or idx + 1 == len(rows):
                        k_now = sum(1 for v in done_map.values() if v["ok"])
                        print(f"  [{args.run_name} {bench}] {len(done_map)}/{len(rows)} ok={k_now} ({100*k_now/len(done_map):.1f}%)", flush=True)

        n = len(rows)
        k = sum(1 for v in done_map.values() if v["ok"])
        lo, hi = wilson(k, n)
        tps = sorted(v["meta"]["gen_tps"] for v in done_map.values() if v.get("meta", {}).get("gen_tps"))
        med_tps = tps[len(tps) // 2] if tps else None
        summary["benchmarks"][bench] = {
            "k": k, "n": n, "pct": round(100.0 * k / max(n, 1), 2),
            "wilson_95_ci": [lo, hi],
            "median_gen_tps": med_tps,
            "wall_s": round(time.time() - t0, 1),
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"==> DONE [{args.run_name} {bench}]: {k}/{n} = {100*k/n:.2f}% (95% CI [{lo}%, {hi}%], med {med_tps} tok/s)", flush=True)


def compare_runs(path_a: str, path_b: str) -> None:
    def load(p: str) -> dict[str, bool]:
        out = {}
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    out[str(r["id"])] = bool(r["ok"])
        return out

    a, b = load(path_a), load(path_b)
    ids = sorted(set(a) & set(b))
    a_only = sum(1 for i in ids if a[i] and not b[i])
    b_only = sum(1 for i in ids if not a[i] and b[i])
    both_ok = sum(1 for i in ids if a[i] and b[i])
    p_val = mcnemar_exact(a_only, b_only)
    ka, kb, n = sum(a[i] for i in ids), sum(b[i] for i in ids), len(ids)
    print(json.dumps({
        "n": n,
        "a": {"k": ka, "pct": round(100.0 * ka / max(n, 1), 2)},
        "b": {"k": kb, "pct": round(100.0 * kb / max(n, 1), 2)},
        "delta_pp_a_minus_b": round(100.0 * (ka - kb) / max(n, 1), 2),
        "a_only": a_only,
        "b_only": b_only,
        "both_ok": both_ok,
        "mcnemar_exact_p": round(p_val, 5),
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Hadrian Labs OpenAI-compatible evaluation harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Run benchmarks against an OpenAI-compatible endpoint")
    r.add_argument("--base-url", default="http://127.0.0.1:8090/v1", help="OpenAI-compatible base URL")
    r.add_argument("--model", default="local", help="Model ID sent to /chat/completions")
    r.add_argument("--run-name", required=True, help="Short label for output files")
    r.add_argument("--api-key", default="", help="Optional Bearer token (or set OPENAI_API_KEY)")
    r.add_argument("--benches", default="gpqa_diamond,humaneval,math500", help="Comma-separated benchmarks")
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--enable-thinking", action="store_true", help="Enable model reasoning/thinking mode")
    r.add_argument("--allow-code-exec", action="store_true", help="Required to execute HumanEval generated Python locally")
    r.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    r.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))

    c = sub.add_parser("compare", help="Compute exact paired McNemar statistics between two JSONL logs")
    c.add_argument("run_a", help="Candidate JSONL log")
    c.add_argument("run_b", help="Baseline JSONL log")

    args = ap.parse_args()
    if args.cmd == "run":
        run_benchmarks(args)
    elif args.cmd == "compare":
        compare_runs(args.run_a, args.run_b)


if __name__ == "__main__":
    main()
