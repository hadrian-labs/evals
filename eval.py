"""Hadrian Labs: OpenAI-Compatible Evaluation & Throughput Harness (v2.1).

Evaluates any local or hosted OpenAI-compatible chat endpoint (llama-server,
Ollama, vLLM, SGLang, LM Studio, or custom inference servers) across:

Quality & Capability (`eval.py run`):
  - gpqa_diamond    (198 PhD-level science questions, 4-choice)
  - humaneval       (164 Python coding tasks, strict execution pass@1)
  - humaneval_plus  (164 Python coding tasks, EvalPlus ~80x edge-case tests)
  - mbpp_plus       (378 Python coding tasks, EvalPlus hidden tests)
  - math500         (500 competition math problems, SymPy equivalence + L1-L5)
  - ifeval          (541 verifiable instruction-following prompts, strict & loose + avg4)
  - mmlu_pro        (TIGER-Lab/MMLU-Pro, 10-choice across 14 disciplines; stratified 700 default or full 12,032)
  - niah_multineedle(15 multi-needle long-context recall checks across 4K..128K)
  - json_tools      (40 strict JSON schema & OpenAI function/tool-calling tasks)

Throughput & Context Scaling (`eval.py speed`):
  - Locked decode fixtures (conv, code, struct, prose) with warmup & multi-rep stats
  - Context-depth prefill & post-prefill decode curve (2K / 8K / 16K / 32K / 64K)

Statistical Comparison (`eval.py compare`):
  - Exact 95% Wilson confidence intervals and two-sided exact paired McNemar tests

SECURITY NOTICE:
  humaneval, humaneval_plus, and mbpp_plus execute model-generated Python code
  locally via subprocess. Only pass --allow-code-exec inside an isolated
  container/VM or when evaluating models you trust.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from graders.ifeval_grader import check_instruction, grade_ifeval_item
from graders.long_and_tools import (
    SPEED_DECODE_FIXTURES,
    SPEED_PREFILL_DEPTHS,
    build_json_tools_items,
    build_niah_items,
    build_prefill_prompt,
    get_common_tools,
    grade_json_tools_item,
    grade_niah_item,
)

DEFAULT_CACHE_DIR = Path(".cache/datasets")
DEFAULT_OUT_DIR = Path("runs")
CODE_EXEC_BENCHES = {"humaneval", "humaneval_plus", "mbpp_plus"}
MMLU_PRO_LETTERS = "ABCDEFGHIJ"


def stratify_mmlu_pro(rows: list[dict], per_subject: int = 50, seed: int = 42) -> list[dict]:
    """Deterministically sample up to `per_subject` items from each MMLU-Pro category (0 = all)."""
    if per_subject <= 0:
        return list(rows)
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(str(r.get("category", "other")), []).append(r)
    rng = random.Random(seed)
    out: list[dict] = []
    for cat in sorted(by_cat):
        items = list(by_cat[cat])
        rng.shuffle(items)
        out.extend(items[:per_subject])
    return out


def is_server_error_row(rec: dict[str, Any]) -> bool:
    """Detect transient transport/server error rows so --retry-errors can cleanly re-score them."""
    if rec.get("error"):
        return True
    why = str(rec.get("why") or "")
    if why.startswith("request_error") or "HTTP 500" in why or "HTTP 502" in why or "HTTP 503" in why:
        return True
    meta = rec.get("meta") or {}
    if isinstance(meta, dict) and meta.get("error"):
        return True
    return False


def strip_think(text: str) -> str:
    """Strip inline <think>...</think> reasoning blocks if a server embeds them in message.content."""
    if not text:
        return ""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    if "<think>" in text:
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return text.strip()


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


def ensure_dataset(
    bench: str,
    cache_dir: Path,
    niah_lengths: list[int] | None = None,
    niah_trials: int = 3,
    mmlu_pro_per_subject: int = 50,
    seed: int = 42,
) -> list[dict]:
    """Fetch canonical public dataset from Hugging Face on demand and cache locally."""
    if bench == "niah_multineedle":
        return build_niah_items(lengths=niah_lengths, trials_per_length=niah_trials)
    if bench == "json_tools":
        return build_json_tools_items()

    cache_key = "mmlu_pro" if bench == "mmlu_pro_strat700" else bench
    cache_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = cache_dir / f"{cache_key}.jsonl"
    if not jsonl_path.is_file():
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download, list_repo_files

        if cache_key == "gpqa_diamond":
            files = [f for f in list_repo_files("fingertap/GPQA-Diamond", repo_type="dataset") if f.endswith(".parquet")]
            p = hf_hub_download("fingertap/GPQA-Diamond", files[0], repo_type="dataset")
            rows = pq.read_table(p).to_pylist()
            jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        elif cache_key == "humaneval":
            p = hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset")
            rows = pq.read_table(p).to_pylist()
            jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        elif cache_key == "humaneval_plus":
            p = hf_hub_download("evalplus/humanevalplus", "test.jsonl", repo_type="dataset")
            jsonl_path.write_text(Path(p).read_text(encoding="utf-8"), encoding="utf-8")
        elif cache_key == "mbpp_plus":
            files = [f for f in list_repo_files("evalplus/mbppplus", repo_type="dataset") if f.endswith(".parquet")]
            p = hf_hub_download("evalplus/mbppplus", files[0], repo_type="dataset")
            rows = pq.read_table(p).to_pylist()
            jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        elif cache_key == "math500":
            p = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset")
            jsonl_path.write_text(Path(p).read_text(encoding="utf-8"), encoding="utf-8")
        elif cache_key == "ifeval":
            p = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset")
            jsonl_path.write_text(Path(p).read_text(encoding="utf-8"), encoding="utf-8")
        elif cache_key == "mmlu_pro":
            p = hf_hub_download("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", repo_type="dataset")
            rows = pq.read_table(p).to_pylist()
            jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        else:
            raise ValueError(f"Unsupported benchmark: {bench}")

    with open(jsonl_path, "r", encoding="utf-8") as f:
        data = [json.loads(ln) for ln in f if ln.strip()]
    if cache_key == "mmlu_pro":
        per_subj = 50 if bench == "mmlu_pro_strat700" else mmlu_pro_per_subject
        return stratify_mmlu_pro(data, per_subject=per_subj, seed=seed)
    return data


class OpenAIClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        temperature: float = 0.0,
        seed: int = 42,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        timeout: int = 600,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.seed = seed
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout

    def chat_full(
        self,
        system: str | None,
        user: str,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})

        ctk: dict[str, Any] = {"enable_thinking": self.enable_thinking}
        effort = self.reasoning_effort
        if effort is None and not self.enable_thinking:
            effort = "none"
        if effort is not None:
            ctk["reasoning_effort"] = effort

        body: dict[str, Any] = {
            "model": self.model,
            "messages": msgs,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": max_tokens,
            "cache_prompt": False,
            "chat_template_kwargs": ctk,
        }
        if effort is not None:
            body["reasoning_effort"] = effort
        if tools:
            body["tools"] = tools

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {e.code} from {self.url}: {err_body}") from e

        dt = time.time() - t0
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        raw_content = msg.get("content") or ""
        reasoning_content = msg.get("reasoning_content") or ""
        text = strip_think(raw_content) if self.enable_thinking or "<think>" in raw_content else raw_content
        tool_calls = msg.get("tool_calls") or []
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        gen_tps = timings.get("predicted_per_second")
        pre_tps = timings.get("prompt_per_second")
        comp_det = usage.get("completion_tokens_details") or {}
        pt_det = usage.get("prompt_tokens_details") or {}
        meta = {
            "wall_s": round(dt, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": pt_det.get("cached_tokens", timings.get("cache_n", 0)),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": comp_det.get("reasoning_tokens", 0),
            "gen_tps": round(float(gen_tps), 2) if gen_tps else None,
            "prefill_tps": round(float(pre_tps), 1) if pre_tps else None,
            "prompt_ms": round(float(timings["prompt_ms"]), 1) if timings.get("prompt_ms") else None,
            "draft_offered": timings.get("draft_n"),
            "draft_accepted": timings.get("draft_n_accepted"),
        }
        self._last_reasoning = reasoning_content
        return text, tool_calls, meta

    def chat(self, system: str | None, user: str, max_tokens: int) -> tuple[str, dict[str, Any]]:
        text, _tc, meta = self.chat_full(system, user, max_tokens)
        return text, meta


# ---- Graders ----

def extract_gpqa_letter(text: str) -> str:
    text = strip_think(text)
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


def extract_mmlu_pro_letter(text: str, n_choices: int = 10) -> str:
    """Extract a single MMLU-Pro option letter A..J bounded by `n_choices`."""
    valid = MMLU_PRO_LETTERS[: max(1, min(n_choices, len(MMLU_PRO_LETTERS)))]
    t = strip_think(text)
    pats = [
        r"(?:final\s+answer|the\s+answer|correct\s+answer|answer)\s*(?:is|:)\s*\*?\*?\(?([A-Ja-j])\)?\*?\*?(?:\b|\.|,|\)|$)",
        r"\\boxed\{\s*\(?([A-Ja-j])\)?\s*\}",
        r"(?:option|choice)\s+\(?([A-Ja-j])\)?\s+(?:is\s+correct|is\s+the\s+correct)",
    ]
    for pat in pats:
        m = re.findall(pat, t, re.I)
        for ch in reversed(m):
            if ch.upper() in valid:
                return ch.upper()
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    for ln in reversed(lines[-4:]):
        m = re.findall(r"\(([A-J])\)|\b([A-J])\b", ln)
        for a, b in reversed(m):
            ch = (a or b).upper()
            if ch in valid:
                return ch
    return ""


def extract_python_code(text: str, prompt: str = "") -> str:
    text = strip_think(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    code = blocks[0] if blocks else text
    if prompt and re.search(r"^\s*def\s+\w+\s*\(", code, re.M):
        imports = "\n".join(ln for ln in prompt.splitlines() if ln.startswith(("import ", "from ")))
        return (imports + "\n\n" + code) if imports else code
    return (prompt + "\n" + code) if prompt else code


def eval_python_script(script: str, timeout_s: float = 10.0) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tp = tf.name
    try:
        r = subprocess.run(
            [sys.executable, "-I", "-B", tp],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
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


def eval_humaneval_code(full_code: str, test_code: str, entry_point: str, timeout_s: float = 10.0) -> tuple[bool, str]:
    script = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    return eval_python_script(script, timeout_s=timeout_s)


def _parse_mbpp_test_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        try:
            val = ast.literal_eval(raw)
            if isinstance(val, list):
                return [str(x) for x in val]
        except Exception:
            pass
    return []


def eval_mbpp_code(code: str, test_code: str, test_imports: Any, timeout_s: float = 10.0) -> tuple[bool, str]:
    imps = _parse_mbpp_test_list(test_imports)
    header = "\n".join(imps) + "\n" if imps else ""
    script = f"{header}{code}\n\n{test_code}\n"
    return eval_python_script(script, timeout_s=timeout_s)


def extract_boxed(text: str) -> str:
    text = strip_think(text)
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

    need_exec = sorted(CODE_EXEC_BENCHES & set(benches))
    if need_exec and not args.allow_code_exec:
        sys.exit(
            f"Refusing to execute model-generated code for {need_exec} without --allow-code-exec "
            "(run inside an isolated container/VM for untrusted models)."
        )

    niah_lengths = [int(x) for x in args.niah_lengths.split(",") if x.strip()] if args.niah_lengths else None
    client = OpenAIClient(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key or os.environ.get("OPENAI_API_KEY", ""),
        temperature=args.temperature,
        seed=args.seed,
        enable_thinking=args.enable_thinking,
        reasoning_effort=args.reasoning_effort,
        timeout=args.timeout,
    )

    summary_path = out_dir / f"{args.run_name}_summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else {
            "run_name": args.run_name,
            "model": args.model,
            "temperature": args.temperature,
            "seed": args.seed,
            "enable_thinking": args.enable_thinking,
            **({"reasoning_effort": args.reasoning_effort} if args.reasoning_effort is not None else {}),
            **({"max_tokens": args.max_tokens} if args.max_tokens is not None else {}),
            "benchmarks": {},
        }
    )

    def _max_tok(base_default: int) -> int:
        if args.max_tokens is not None:
            return args.max_tokens
        return max(base_default, 4096) if args.enable_thinking else base_default

    for bench in benches:
        rows = ensure_dataset(
            bench,
            cache_dir,
            niah_lengths=niah_lengths,
            niah_trials=args.niah_trials,
            mmlu_pro_per_subject=args.mmlu_pro_per_subject,
            seed=args.seed,
        )
        if args.limit and args.limit > 0:
            rows = rows[: args.limit]
        log_path = out_dir / f"{args.run_name}_{bench}.jsonl"
        done_map: dict[str, dict] = {}
        if log_path.is_file():
            kept_rows: list[dict] = []
            dropped_errs = 0
            with open(log_path, "r", encoding="utf-8") as lf:
                for ln in lf:
                    if ln.strip():
                        rec = json.loads(ln)
                        if args.retry_errors and is_server_error_row(rec):
                            dropped_errs += 1
                            continue
                        done_map[str(rec["id"])] = rec
                        kept_rows.append(rec)
            if args.retry_errors and dropped_errs > 0:
                print(f"  [{args.run_name} {bench}] --retry-errors: purged {dropped_errs} prior server-error row(s) for re-scoring", flush=True)
                log_path.write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in kept_rows) + ("\n" if kept_rows else ""),
                    encoding="utf-8",
                )

        t0 = time.time()
        with open(log_path, "a", encoding="utf-8") as lf:
            if bench == "gpqa_diamond":
                sys_p = "You are a scientific reasoning expert. Solve the multiple-choice question concisely and end with your final choice as 'Answer: X' where X is A, B, C, or D."
                for idx, r in enumerate(rows):
                    rid = f"gpqa-{idx:03d}"
                    if rid in done_map:
                        continue
                    try:
                        ans, meta = client.chat(sys_p, r["question"], max_tokens=_max_tok(1024))
                        pred = extract_gpqa_letter(ans)
                        if not pred and getattr(client, "_last_reasoning", ""):
                            pred = extract_gpqa_letter(client._last_reasoning)
                        err = None
                    except Exception as e:
                        ans, meta, pred, err = "", {"error": str(e)}, "", str(e)
                    gold = str(r["answer"]).strip().upper()
                    rec = {"id": rid, "gold": gold, "pred": pred, "ok": pred == gold, "meta": meta}
                    if err:
                        rec["error"] = err
                    done_map[rid] = rec
                    lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    lf.flush()
                    if (idx + 1) % 25 == 0 or idx + 1 == len(rows):
                        k_now = sum(1 for v in done_map.values() if v["ok"])
                        print(f"  [{args.run_name} {bench}] {len(done_map)}/{len(rows)} ok={k_now} ({100*k_now/len(done_map):.1f}%)", flush=True)

            elif bench in ("humaneval", "humaneval_plus"):
                sys_p = "You are an expert Python programmer. Complete the given Python function cleanly. Return ONLY a single ```python code block containing the complete working function (including its signature) with no extra explanation."
                to_s = 5.0 if bench == "humaneval" else 10.0
                for idx, r in enumerate(rows):
                    rid = r["task_id"]
                    if rid in done_map:
                        continue
                    user_p = f"Complete the following Python function:\n\n```python\n{r['prompt']}\n```"
                    try:
                        ans, meta = client.chat(sys_p, user_p, max_tokens=_max_tok(768))
                        code = extract_python_code(ans, r["prompt"])
                        ok, why = eval_humaneval_code(code, r["test"], r["entry_point"], timeout_s=to_s)
                    except Exception as e:
                        meta, ok, why = {"error": str(e)}, False, f"request_error: {e}"
                    rec = {"id": rid, "ok": ok, "why": why, "meta": meta}
                    done_map[rid] = rec
                    lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    lf.flush()
                    if (idx + 1) % 25 == 0 or idx + 1 == len(rows):
                        k_now = sum(1 for v in done_map.values() if v["ok"])
                        print(f"  [{args.run_name} {bench}] {len(done_map)}/{len(rows)} ok={k_now} ({100*k_now/len(done_map):.1f}%)", flush=True)

            elif bench == "mbpp_plus":
                sys_p = "You are an expert Python programmer. Write the requested Python function cleanly. Return ONLY a single ```python code block containing the complete working function (with any needed standard library imports) and no extra explanation."
                for idx, r in enumerate(rows):
                    rid = f"Mbpp/{r['task_id']}"
                    if rid in done_map:
                        continue
                    tests = _parse_mbpp_test_list(r.get("test_list"))
                    sample_assert = tests[0] if tests else ""
                    user_p = f"{r['prompt']}\n\nYour code should pass this test:\n```python\n{sample_assert}\n```"
                    try:
                        ans, meta = client.chat(sys_p, user_p, max_tokens=_max_tok(768))
                        code = extract_python_code(ans)
                        ok, why = eval_mbpp_code(code, r["test"], r.get("test_imports"), timeout_s=10.0)
                    except Exception as e:
                        meta, ok, why = {"error": str(e)}, False, f"request_error: {e}"
                    rec = {"id": rid, "ok": ok, "why": why, "meta": meta}
                    done_map[rid] = rec
                    lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    lf.flush()
                    if (idx + 1) % 40 == 0 or idx + 1 == len(rows):
                        k_now = sum(1 for v in done_map.values() if v["ok"])
                        print(f"  [{args.run_name} {bench}] {len(done_map)}/{len(rows)} ok={k_now} ({100*k_now/len(done_map):.1f}%)", flush=True)

            elif bench == "math500":
                sys_p = "You are a mathematics expert. Solve the problem concisely step by step and put your final answer inside \\boxed{}."
                for idx, r in enumerate(rows):
                    rid = r.get("unique_id") or f"math-{idx:03d}"
                    if rid in done_map:
                        continue
                    try:
                        ans, meta = client.chat(sys_p, r["problem"], max_tokens=_max_tok(1536))
                        pred = extract_boxed(ans)
                        if not pred and getattr(client, "_last_reasoning", ""):
                            pred = extract_boxed(client._last_reasoning)
                        err = None
                    except Exception as e:
                        ans, meta, pred, err = "", {"error": str(e)}, "", str(e)
                    gold = str(r["answer"]).strip()
                    rec = {"id": rid, "level": r.get("level"), "subject": r.get("subject"), "gold": gold, "pred": pred, "ok": math_equiv(pred, gold), "meta": meta}
                    if err:
                        rec["error"] = err
                    done_map[rid] = rec
                    lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    lf.flush()
                    if (idx + 1) % 50 == 0 or idx + 1 == len(rows):
                        k_now = sum(1 for v in done_map.values() if v["ok"])
                        print(f"  [{args.run_name} {bench}] {len(done_map)}/{len(rows)} ok={k_now} ({100*k_now/len(done_map):.1f}%)", flush=True)

            elif bench == "ifeval":
                for idx, r in enumerate(rows):
                    rid = f"ifeval-{r['key']}"
                    if rid in done_map:
                        continue
                    try:
                        ans, meta = client.chat(None, r["prompt"], max_tokens=_max_tok(1280))
                        g = grade_ifeval_item(ans, r["instruction_id_list"], r["kwargs"])
                        err = None
                    except Exception as e:
                        meta = {"error": str(e)}
                        g = {
                            "strict_prompt_ok": False, "loose_prompt_ok": False,
                            "strict_inst_ok": 0, "loose_inst_ok": 0,
                            "inst_total": len(r["instruction_id_list"]),
                            "strict_flags": [False] * len(r["instruction_id_list"]),
                            "loose_flags": [False] * len(r["instruction_id_list"]),
                        }
                        err = str(e)
                    rec = {
                        "id": rid,
                        "ok": g["strict_prompt_ok"],
                        "loose_ok": g["loose_prompt_ok"],
                        "strict_inst_ok": g["strict_inst_ok"],
                        "loose_inst_ok": g["loose_inst_ok"],
                        "inst_total": g["inst_total"],
                        "instruction_ids": r["instruction_id_list"],
                        "meta": meta,
                    }
                    if err:
                        rec["error"] = err
                    done_map[rid] = rec
                    lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    lf.flush()
                    if (idx + 1) % 50 == 0 or idx + 1 == len(rows):
                        ps = sum(1 for v in done_map.values() if v["ok"])
                        pl = sum(1 for v in done_map.values() if v.get("loose_ok"))
                        print(f"  [{args.run_name} {bench}] {len(done_map)}/{len(rows)} strict={100*ps/len(done_map):.1f}% loose={100*pl/len(done_map):.1f}%", flush=True)

            elif bench in ("mmlu_pro", "mmlu_pro_strat700"):
                sys_p = (
                    "You are an expert across science, humanities, engineering, law, and mathematics. "
                    "Think carefully step by step, then conclude your response with the single correct option letter "
                    "in the exact format: Final Answer: (X)"
                )
                for idx, r in enumerate(rows):
                    rid = f"mmlupro-{r['question_id']}"
                    if rid in done_map:
                        continue
                    opts = r["options"]
                    opt_lines = "\n".join(f"{MMLU_PRO_LETTERS[i]}. {o}" for i, o in enumerate(opts))
                    user_p = f"Question:\n{r['question']}\n\nOptions:\n{opt_lines}\n\nProvide your final answer as Final Answer: (X)."
                    try:
                        ans, meta = client.chat(sys_p, user_p, max_tokens=_max_tok(1536))
                        pred = extract_mmlu_pro_letter(ans, len(opts))
                        if not pred and getattr(client, "_last_reasoning", ""):
                            pred = extract_mmlu_pro_letter(client._last_reasoning, len(opts))
                        err = None
                    except Exception as e:
                        ans, meta, pred, err = "", {"error": str(e)}, "", str(e)
                    gold = str(r["answer"]).strip().upper()
                    rec = {
                        "id": rid,
                        "question_id": r["question_id"],
                        "category": r["category"],
                        "gold": gold,
                        "pred": pred,
                        "ok": pred == gold,
                        "meta": meta,
                    }
                    if err:
                        rec["error"] = err
                    done_map[rid] = rec
                    lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    lf.flush()
                    if (idx + 1) % 50 == 0 or idx + 1 == len(rows):
                        k_now = sum(1 for v in done_map.values() if v["ok"])
                        print(f"  [{args.run_name} {bench}] {len(done_map)}/{len(rows)} ok={k_now} ({100*k_now/len(done_map):.1f}%)", flush=True)

            elif bench == "niah_multineedle":
                sys_p = "You are a precise archive extraction assistant. Follow instructions strictly and return only the requested JSON object."
                for idx, r in enumerate(rows):
                    rid = r["id"]
                    if rid in done_map:
                        continue
                    try:
                        ans, meta = client.chat(sys_p, r["prompt"], max_tokens=_max_tok(128))
                        g = grade_niah_item(ans, r["needles"])
                        err = None
                    except Exception as e:
                        meta = {"error": str(e)}
                        g = {"ok": False, "needles_recalled": 0, "needles_total": len(r["needles"]), "per_needle": {}}
                        err = str(e)
                    rec = {
                        "id": rid,
                        "target_tokens": r["target_tokens"],
                        "trial": r["trial"],
                        "depths": r["depths"],
                        "ok": g["ok"],
                        "needles_recalled": g["needles_recalled"],
                        "needles_total": g["needles_total"],
                        "meta": meta,
                    }
                    if err:
                        rec["error"] = err
                    done_map[rid] = rec
                    lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    lf.flush()
                    print(
                        f"  [{args.run_name} {bench}] {rid} in={meta.get('prompt_tokens')} "
                        f"needles={g['needles_recalled']}/{g['needles_total']} "
                        f"pre={meta.get('prefill_tps')} t/s dec={meta.get('gen_tps')} t/s",
                        flush=True,
                    )

            elif bench == "json_tools":
                tools_spec = get_common_tools()
                sys_json = "You are a strict JSON generator. Return ONLY valid raw JSON matching the exact schema and values requested. No prose."
                sys_tool = "You are a helpful assistant with access to tools. Call the appropriate tool(s) when live data or actions are requested. Do NOT call tools for general knowledge questions or when required parameters (like an email recipient) are missing—instead answer or ask concisely."
                for idx, r in enumerate(rows):
                    rid = r["id"]
                    if rid in done_map:
                        continue
                    try:
                        if r["kind"] == "json_schema":
                            ans, tc, meta = client.chat_full(sys_json, r["prompt"], max_tokens=_max_tok(512))
                        else:
                            ans, tc, meta = client.chat_full(sys_tool, r["prompt"], max_tokens=_max_tok(512), tools=tools_spec)
                        ok, why = grade_json_tools_item(r, ans, tc)
                    except Exception as e:
                        meta, ok, why = {"error": str(e)}, False, f"request_error: {e}"
                    rec = {"id": rid, "kind": r["kind"], "ok": ok, "why": why, "meta": meta}
                    done_map[rid] = rec
                    lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    lf.flush()
                    if (idx + 1) % 10 == 0 or idx + 1 == len(rows):
                        k_now = sum(1 for v in done_map.values() if v["ok"])
                        print(f"  [{args.run_name} {bench}] {len(done_map)}/{len(rows)} ok={k_now} ({100*k_now/len(done_map):.1f}%)", flush=True)

        n = len(rows)
        def _row_id(i: int, r: dict) -> str:
            if bench in ("humaneval", "humaneval_plus"):
                return str(r["task_id"])
            if bench == "mbpp_plus":
                return f"Mbpp/{r['task_id']}"
            if bench == "ifeval":
                return f"ifeval-{r['key']}"
            if bench == "math500":
                return str(r.get("unique_id") or f"math-{i:03d}")
            if bench == "gpqa_diamond":
                return f"gpqa-{i:03d}"
            if bench in ("mmlu_pro", "mmlu_pro_strat700"):
                return f"mmlupro-{r['question_id']}"
            return str(r["id"])

        expected_ids = {_row_id(i, r) for i, r in enumerate(rows)}
        vals = [done_map[k] for k in done_map if k in expected_ids]
        if not vals:
            vals = list(done_map.values())
        k = sum(1 for v in vals if v["ok"])
        srv_errs = sum(1 for v in vals if is_server_error_row(v))
        lo, hi = wilson(k, n)
        tps = sorted(v["meta"]["gen_tps"] for v in vals if v.get("meta", {}).get("gen_tps"))
        med_tps = tps[len(tps) // 2] if tps else None

        bench_summary: dict[str, Any] = {
            "k": k,
            "n": n,
            "pct": round(100.0 * k / max(n, 1), 2),
            "wilson_95_ci": [lo, hi],
            "median_gen_tps": med_tps,
            "server_errors": srv_errs,
            "wall_s": round(time.time() - t0, 1),
        }

        if bench == "ifeval":
            pl_k = sum(1 for v in vals if v.get("loose_ok"))
            is_k = sum(int(v.get("strict_inst_ok", 0)) for v in vals)
            il_k = sum(int(v.get("loose_inst_ok", 0)) for v in vals)
            itot = sum(int(v.get("inst_total", 0)) for v in vals)
            ps_pct = round(100.0 * k / max(n, 1), 2)
            pl_pct = round(100.0 * pl_k / max(n, 1), 2)
            is_pct = round(100.0 * is_k / max(itot, 1), 2)
            il_pct = round(100.0 * il_k / max(itot, 1), 2)
            bench_summary.update({
                "prompt_strict_pct": ps_pct,
                "prompt_loose_k": pl_k,
                "prompt_loose_pct": pl_pct,
                "prompt_loose_wilson_95_ci": list(wilson(pl_k, n)),
                "inst_strict_k": is_k,
                "inst_loose_k": il_k,
                "inst_total": itot,
                "inst_strict_pct": is_pct,
                "inst_loose_pct": il_pct,
                "avg4_composite_pct": round((ps_pct + pl_pct + is_pct + il_pct) / 4.0, 2),
            })
        elif bench in ("mmlu_pro", "mmlu_pro_strat700"):
            by_cat: dict[str, Any] = {}
            for cat in sorted({str(v.get("category", "other")) for v in vals}):
                sub = [v for v in vals if str(v.get("category", "other")) == cat]
                ck = sum(1 for v in sub if v["ok"])
                by_cat[cat] = {"k": ck, "n": len(sub), "pct": round(100.0 * ck / max(len(sub), 1), 2)}
            bench_summary["per_subject_cap"] = 50 if bench == "mmlu_pro_strat700" else args.mmlu_pro_per_subject
            bench_summary["by_category"] = by_cat
        elif bench == "niah_multineedle":
            tot_needles = sum(int(v.get("needles_total", 0)) for v in vals)
            rec_needles = sum(int(v.get("needles_recalled", 0)) for v in vals)
            by_len: dict[str, Any] = {}
            for L in sorted({int(v["target_tokens"]) for v in vals}):
                sub = [v for v in vals if int(v["target_tokens"]) == L]
                sn = sum(int(v["needles_total"]) for v in sub)
                sr = sum(int(v["needles_recalled"]) for v in sub)
                pt = [v["meta"]["prefill_tps"] for v in sub if v.get("meta", {}).get("prefill_tps")]
                dt = [v["meta"]["gen_tps"] for v in sub if v.get("meta", {}).get("gen_tps")]
                in_toks = [v["meta"]["prompt_tokens"] for v in sub if v.get("meta", {}).get("prompt_tokens")]
                by_len[f"{L // 1024}k"] = {
                    "trials_ok": sum(1 for v in sub if v["ok"]),
                    "trials_total": len(sub),
                    "needles_recalled": sr,
                    "needles_total": sn,
                    "needle_recall_pct": round(100.0 * sr / max(sn, 1), 2),
                    "median_prompt_tokens": int(statistics.median(in_toks)) if in_toks else None,
                    "median_prefill_tps": round(statistics.median(pt), 1) if pt else None,
                    "median_decode_tps": round(statistics.median(dt), 1) if dt else None,
                }
            bench_summary.update({
                "needles_recalled": rec_needles,
                "needles_total": tot_needles,
                "needle_recall_pct": round(100.0 * rec_needles / max(tot_needles, 1), 2),
                "by_length": by_len,
            })
        elif bench == "json_tools":
            js_sub = [v for v in vals if v.get("kind") == "json_schema"]
            tc_sub = [v for v in vals if v.get("kind") == "tool_call"]
            bench_summary.update({
                "json_schema": {
                    "k": sum(1 for v in js_sub if v["ok"]),
                    "n": len(js_sub),
                    "pct": round(100.0 * sum(1 for v in js_sub if v["ok"]) / max(len(js_sub), 1), 2),
                },
                "tool_calling": {
                    "k": sum(1 for v in tc_sub if v["ok"]),
                    "n": len(tc_sub),
                    "pct": round(100.0 * sum(1 for v in tc_sub if v["ok"]) / max(len(tc_sub), 1), 2),
                },
            })
        elif bench == "math500":
            by_lvl = {}
            for lvl in sorted({v.get("level") for v in vals if v.get("level") is not None}):
                sub = [v for v in vals if v.get("level") == lvl]
                lk = sum(1 for v in sub if v["ok"])
                by_lvl[f"L{lvl}"] = {"k": lk, "n": len(sub), "pct": round(100.0 * lk / max(len(sub), 1), 2)}
            bench_summary["by_level"] = by_lvl

        summary["benchmarks"][bench] = bench_summary
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        err_tag = f", errs={srv_errs}" if srv_errs else ""
        print(f"==> DONE [{args.run_name} {bench}]: {k}/{n} = {100*k/max(n,1):.2f}% (95% CI [{lo}%, {hi}%], med {med_tps} tok/s{err_tag})", flush=True)


def run_speed(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = OpenAIClient(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key or os.environ.get("OPENAI_API_KEY", ""),
        temperature=0.0,
        seed=42,
        enable_thinking=False,
        reasoning_effort="none",
        timeout=args.timeout,
    )

    print(f"[speed] warmup on {args.base_url} ({args.model})...", flush=True)
    client.chat(None, "Warmup: count from 1 to 10 separated by spaces.", max_tokens=32)

    decode_results: dict[str, Any] = {}
    for name, prompt, max_tok in SPEED_DECODE_FIXTURES:
        tps_list, wall_list, out_list, acc_list = [], [], [], []
        for rep in range(args.reps):
            _txt, meta = client.chat(None, prompt, max_tokens=max_tok)
            tps = meta.get("gen_tps")
            if tps is None and meta.get("completion_tokens") and meta.get("wall_s"):
                tps = round(meta["completion_tokens"] / meta["wall_s"], 2)
            if tps:
                tps_list.append(float(tps))
            wall_list.append(meta["wall_s"])
            if meta.get("completion_tokens"):
                out_list.append(int(meta["completion_tokens"]))
            if meta.get("draft_offered"):
                acc_list.append(100.0 * (meta.get("draft_accepted") or 0) / meta["draft_offered"])
            print(f"  [decode:{name} rep {rep+1}/{args.reps}] out={meta.get('completion_tokens')} dec={tps} t/s wall={meta['wall_s']}s", flush=True)
        decode_results[name] = {
            "reps": args.reps,
            "median_tok_s": round(statistics.median(tps_list), 2) if tps_list else None,
            "mean_tok_s": round(statistics.mean(tps_list), 2) if tps_list else None,
            "std_tok_s": round(statistics.stdev(tps_list), 2) if len(tps_list) > 1 else 0.0,
            "median_out_tokens": int(statistics.median(out_list)) if out_list else None,
            "mean_draft_accept_pct": round(statistics.mean(acc_list), 1) if acc_list else None,
            "samples_tok_s": tps_list,
        }

    depths = [int(x) for x in args.prefill_depths.split(",") if x.strip()]
    prefill_results: dict[str, Any] = {}
    for d in depths:
        ptps_list, dtps_list, in_list, pm_list = [], [], [], []
        for rep in range(args.prefill_reps):
            nonce = uuid.uuid4().hex[:8]
            p = build_prefill_prompt(d, seed_offset=rep + 1, nonce=nonce)
            _txt, meta = client.chat(None, p, max_tokens=64)
            if meta.get("prefill_tps"):
                ptps_list.append(float(meta["prefill_tps"]))
            if meta.get("gen_tps"):
                dtps_list.append(float(meta["gen_tps"]))
            if meta.get("prompt_tokens"):
                in_list.append(int(meta["prompt_tokens"]))
            if meta.get("prompt_ms"):
                pm_list.append(float(meta["prompt_ms"]))
            print(
                f"  [prefill:{d//1024}k rep {rep+1}/{args.prefill_reps}] in={meta.get('prompt_tokens')} (c={meta.get('cached_tokens', 0)}) "
                f"pp={meta.get('prefill_tps')} t/s tg={meta.get('gen_tps')} t/s ttft={meta.get('prompt_ms')}ms",
                flush=True,
            )
        prefill_results[f"{d // 1024}k"] = {
            "target_tokens": d,
            "median_prompt_tokens": int(statistics.median(in_list)) if in_list else None,
            "median_prefill_tok_s": round(statistics.median(ptps_list), 1) if ptps_list else None,
            "median_decode_tok_s": round(statistics.median(dtps_list), 1) if dtps_list else None,
            "median_prompt_ms": round(statistics.median(pm_list), 1) if pm_list else None,
            "samples_prefill_tok_s": ptps_list,
        }

    report = {
        "run_name": args.run_name,
        "model": args.model,
        "hardware_label": args.hardware_label,
        "decode": decode_results,
        "prefill": prefill_results,
    }
    out_path = out_dir / f"{args.run_name}_speed.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"==> SAVED SPEED REPORT: {out_path}", flush=True)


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


def run_selftest() -> None:
    """Verify all deterministic graders offline without a running server."""
    # 1. All 25 IFEval checkers
    cases = [
        ("keywords:existence", "Blackwell GPUs run fast.", {"keywords": ["blackwell", "fast"]}, True),
        ("keywords:existence", "Blackwell GPUs run.", {"keywords": ["blackwell", "fast"]}, False),
        ("keywords:frequency", "cat dog cat cat", {"keyword": "cat", "frequency": 3, "relation": "at least"}, True),
        ("keywords:forbidden_words", "Clean reply without banned term.", {"forbidden_words": ["apple"]}, True),
        ("keywords:forbidden_words", "An apple a day.", {"forbidden_words": ["apple"]}, False),
        ("keywords:letter_frequency", "banana", {"letter": "a", "let_frequency": 3, "let_relation": "at least"}, True),
        ("language:response_language", "Bonjour tout le monde, comment allez-vous aujourd'hui?", {"language": "fr"}, True),
        ("length_constraints:number_sentences", "First one. Second one. Third one.", {"num_sentences": 3, "relation": "at least"}, True),
        ("length_constraints:number_paragraphs", "Para one.\n***\nPara two.\n***\nPara three.", {"num_paragraphs": 3}, True),
        ("length_constraints:number_words", "one two three four", {"num_words": 5, "relation": "less than"}, True),
        ("length_constraints:nth_paragraph_first_word", "Alpha first.\n\nBeta second.", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "beta"}, True),
        ("detectable_content:number_placeholders", "Dear [Name], welcome to [City].", {"num_placeholders": 2}, True),
        ("detectable_content:postscript", "Main body here.\n\nP.S. See you soon.", {"postscript_marker": "P.S."}, True),
        ("detectable_format:number_bullet_lists", "Items:\n* one\n* two\n- three", {"num_bullets": 3}, True),
        ("detectable_format:constrained_response", "My answer is yes.", {}, True),
        ("detectable_format:number_highlighted_sections", "This is *important* and *critical*.", {"num_highlights": 2}, True),
        ("detectable_format:multiple_sections", "Section 1\nFoo\nSection 2\nBar", {"section_spliter": "Section", "num_sections": 2}, True),
        ("detectable_format:json_format", '```json\n{"a": 1}\n```', {}, True),
        ("detectable_format:title", "<<Orbital Relay>>\nBody text.", {}, True),
        ("combination:repeat_prompt", "Repeat me. Sure, here is more.", {"prompt_to_repeat": "Repeat me."}, True),
        ("combination:two_responses", "First reply.\n******\nSecond reply.", {}, True),
        ("change_case:capital_word_frequency", "HELLO WORLD today", {"capital_frequency": 2, "capital_relation": "at least"}, True),
        ("change_case:english_capital", "ALL CAPS ENGLISH SENTENCE HERE.", {}, True),
        ("change_case:english_lowercase", "all lowercase english sentence here.", {}, True),
        ("startend:end_checker", "Done with everything. Hope this helps!", {"end_phrase": "Hope this helps!"}, True),
        ("startend:quotation", '"Wrapped in double quotes."', {}, True),
        ("punctuation:no_comma", "No commas at all here.", {}, True),
        ("punctuation:no_comma", "Wait, there is one.", {}, False),
    ]
    for iid, txt, kw, exp in cases:
        got = check_instruction(iid, txt, kw)
        assert got is exp, f"IFEval selftest failed on {iid}: expected {exp}, got {got}"

    # Loose wrapper test (intro line stripped)
    g = grade_ifeval_item("Sure! Here it is:\n\"Quoted cleanly.\"", ["startend:quotation"], [{}])
    assert not g["strict_prompt_ok"] and g["loose_prompt_ok"], f"Loose transform failed: {g}"

    # 2. NIAH generator & grader
    niah = build_niah_items(lengths=[4096], trials_per_length=1)
    assert len(niah) == 1
    ng = grade_niah_item(json.dumps(niah[0]["needles"]), niah[0]["needles"])
    assert ng["ok"] and ng["needles_recalled"] == 3

    # 3. JSON & Tool-Calling grader
    jt = build_json_tools_items()
    assert len(jt) == 40
    ok, why = grade_json_tools_item(jt[0], '{"name":"Ada Lovelace","year":1843,"active":true,"tags":["a","b","c"]}', [])
    assert ok, why
    ok2, why2 = grade_json_tools_item(jt[20], "", [{"function": {"name": "get_weather", "arguments": '{"city":"Auckland","unit":"celsius"}'}}])
    assert ok2, why2
    ok3, why3 = grade_json_tools_item(jt[36], "17 * 23 = 391.", [])
    assert ok3, why3

    # 4. Math, GPQA, MMLU-Pro, <think> stripping, and --retry-errors helpers
    assert math_equiv(r"\frac{1}{2}", "0.5")
    assert extract_gpqa_letter("Therefore, Answer: C") == "C"
    assert extract_gpqa_letter("<think>maybe A</think>\nAnswer: D") == "D"
    assert strip_think("<think>internal chain</think>\nClean answer.") == "Clean answer."
    assert extract_mmlu_pro_letter("Final Answer: (H)", 10) == "H"
    assert extract_mmlu_pro_letter("<think>maybe A</think>\nTherefore, the correct answer is **J**.", 10) == "J"
    assert extract_mmlu_pro_letter("So we obtain \\boxed{F}.", 10) == "F"
    assert extract_mmlu_pro_letter("Option (C) is correct.", 10) == "C"
    assert extract_mmlu_pro_letter("Final Answer: (J)", 4) == ""  # out-of-range choice rejected
    sample_mmlu = [{"category": c, "question_id": i} for c in ("math", "law") for i in range(60)]
    assert len(stratify_mmlu_pro(sample_mmlu, per_subject=50, seed=42)) == 100
    assert len(stratify_mmlu_pro(sample_mmlu, per_subject=0, seed=42)) == 120
    assert is_server_error_row({"ok": False, "why": "request_error: HTTP 500"})
    assert is_server_error_row({"ok": False, "error": "timeout"})
    assert not is_server_error_row({"ok": False, "why": "AssertionError: 1 != 2"})
    print("SELFTEST PASS: all 25 IFEval checkers, loose transforms, NIAH, JSON/Tools (40 items), Math, GPQA, MMLU-Pro, <think> stripping, and error-retry verified!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Hadrian Labs OpenAI-compatible evaluation & speed harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Run quality/reliability benchmarks against an OpenAI-compatible endpoint")
    r.add_argument("--base-url", default="http://127.0.0.1:8090/v1", help="OpenAI-compatible base URL")
    r.add_argument("--model", default="local", help="Model ID sent to /chat/completions")
    r.add_argument("--run-name", required=True, help="Short label for output files")
    r.add_argument("--api-key", default="", help="Optional Bearer token (or set OPENAI_API_KEY)")
    r.add_argument(
        "--benches",
        default="gpqa_diamond,humaneval,humaneval_plus,mbpp_plus,math500,ifeval,niah_multineedle,json_tools",
        help="Comma-separated benchmarks (add mmlu_pro or mmlu_pro_strat700 for MMLU-Pro)",
    )
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--enable-thinking", action="store_true", help="Enable model reasoning/thinking mode (auto-raises default max_tokens to 4096)")
    r.add_argument("--reasoning-effort", default=None, help="Optional reasoning_effort (none, low, medium, high)")
    r.add_argument("--max-tokens", type=int, default=None, help="Override per-benchmark max_tokens")
    r.add_argument("--timeout", type=int, default=600, help="HTTP request timeout in seconds")
    r.add_argument("--limit", type=int, default=0, help="Optional max items per benchmark (0 = full dataset)")
    r.add_argument("--mmlu-pro-per-subject", type=int, default=50, help="Stratified cap per MMLU-Pro discipline (default 50 -> 700 items; 0 = full 12,032)")
    r.add_argument("--retry-errors", action="store_true", help="When resuming, purge and re-score any prior server/HTTP error rows")
    r.add_argument("--niah-lengths", default="4096,16384,32768,65536,131072", help="Comma-separated NIAH token lengths")
    r.add_argument("--niah-trials", type=int, default=3, help="Trials per NIAH context length")
    r.add_argument("--allow-code-exec", action="store_true", help="Required to execute generated Python locally")
    r.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    r.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))

    s = sub.add_parser("speed", help="Run standardized decode & context-depth prefill benchmarks")
    s.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    s.add_argument("--model", default="local")
    s.add_argument("--run-name", required=True)
    s.add_argument("--hardware-label", default="")
    s.add_argument("--api-key", default="")
    s.add_argument("--reps", type=int, default=3, help="Measured repetitions per decode fixture")
    s.add_argument("--prefill-depths", default=",".join(str(x) for x in SPEED_PREFILL_DEPTHS))
    s.add_argument("--prefill-reps", type=int, default=2, help="Measured repetitions per prefill depth")
    s.add_argument("--timeout", type=int, default=600)
    s.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))

    c = sub.add_parser("compare", help="Compute exact paired McNemar statistics between two JSONL logs")
    c.add_argument("run_a", help="Candidate JSONL log")
    c.add_argument("run_b", help="Baseline JSONL log")

    sub.add_parser("selftest", help="Run offline unit tests on all deterministic graders")

    args = ap.parse_args()
    if args.cmd == "run":
        run_benchmarks(args)
    elif args.cmd == "speed":
        run_speed(args)
    elif args.cmd == "compare":
        compare_runs(args.run_a, args.run_b)
    elif args.cmd == "selftest":
        run_selftest()


if __name__ == "__main__":
    main()
