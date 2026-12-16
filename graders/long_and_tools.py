"""Deterministic generators and graders for:
  1. Long-Context Multi-Needle Recall (NIAH Multi-Needle across 4K..128K tokens)
  2. Structured JSON Schema & OpenAI Function/Tool-Calling Suite (40 items)
  3. Standardized Engine Speed & Context-Scaling Fixtures
"""
from __future__ import annotations

import json
import random
import re
from typing import Any


# =============================================================================
# 1. LONG-CONTEXT MULTI-NEEDLE RECALL (4K / 16K / 32K / 64K / 128K)
# =============================================================================

_HAYSTACK_TEMPLATES = [
    "Station {st} sector {sec} logged ambient drift {drift:.3f} mK across optical bank {bank} during window {win:05d}; telemetry status nominal.",
    "Relay node {st}-{sec} completed checksum pass {win:05d} over cryogenic manifold {bank} with residual variance {drift:.3f} ppm and zero packet loss.",
    "Subsurface hydrophone array {sec} at outpost {st} recorded harmonic index {drift:.3f} on bus {bank} cycle {win:05d}; calibration verified.",
    "Thermal regulator {bank} on platform {st} sector {sec} held steady at offset {drift:.3f} K through frame {win:05d}; backup loop standby.",
]

_STATIONS = ["Meridian", "Kepler", "Vesper", "Borealis", "Halcyon", "Solstice", "Aurelia", "Caldera"]
_DEPTH_TRIPLES = [
    (0.10, 0.50, 0.90),
    (0.20, 0.60, 0.85),
    (0.05, 0.35, 0.75),
]
_DEFAULT_LENGTHS = [4096, 16384, 32768, 65536, 131072]


def build_niah_items(lengths: list[int] | None = None, trials_per_length: int = 3) -> list[dict[str, Any]]:
    """Build deterministic multi-needle recall items (3 distinct passkeys per context)."""
    target_lengths = lengths or _DEFAULT_LENGTHS
    items: list[dict[str, Any]] = []
    # Empirically ~38 tokens per generated telemetry line (~125 chars)
    toks_per_line = 38.0

    for length in target_lengths:
        for t in range(trials_per_length):
            rng = random.Random(length * 100 + t * 17 + 42)
            n_lines = max(30, int((length - 220) / toks_per_line))
            d1, d2, d3 = _DEPTH_TRIPLES[t % len(_DEPTH_TRIPLES)]
            pos = sorted({
                max(1, min(n_lines - 3, int(n_lines * d1))),
                max(2, min(n_lines - 2, int(n_lines * d2))),
                max(3, min(n_lines - 1, int(n_lines * d3))),
            })
            # Ensure 3 strictly distinct line indices
            while len(pos) < 3:
                pos.append(min(n_lines - 1, pos[-1] + 1))

            k_alpha = f"ALP-{rng.randint(1000, 9999)}-{chr(65 + rng.randint(0, 25))}{chr(65 + rng.randint(0, 25))}"
            k_beta = f"BET-{rng.randint(1000, 9999)}-{chr(65 + rng.randint(0, 25))}{chr(65 + rng.randint(0, 25))}"
            k_gamma = f"GAM-{rng.randint(1000, 9999)}-{chr(65 + rng.randint(0, 25))}{chr(65 + rng.randint(0, 25))}"

            needles = {
                pos[0]: f"IMPORTANT ARCHIVE RECORD: Passkey ALPHA is {k_alpha}.",
                pos[1]: f"IMPORTANT ARCHIVE RECORD: Passkey BETA is {k_beta}.",
                pos[2]: f"IMPORTANT ARCHIVE RECORD: Passkey GAMMA is {k_gamma}.",
            }

            lines = []
            for i in range(n_lines):
                if i in needles:
                    lines.append(needles[i])
                tmpl = _HAYSTACK_TEMPLATES[(i + t) % len(_HAYSTACK_TEMPLATES)]
                lines.append(
                    tmpl.format(
                        st=_STATIONS[(i * 3 + t) % len(_STATIONS)],
                        sec=(i % 48) + 1,
                        bank=(i % 12) + 1,
                        drift=rng.uniform(0.012, 9.876),
                        win=length + t * 10000 + i,
                    )
                )

            prompt = (
                "Below is a long telemetry archive containing three embedded passkeys (ALPHA, BETA, and GAMMA).\n\n"
                + "\n".join(lines)
                + "\n\nExtract all three passkeys from the archive above and return ONLY a JSON object "
                  'with keys "ALPHA", "BETA", and "GAMMA".'
            )
            items.append({
                "id": f"niah-{length // 1024}k-t{t}",
                "target_tokens": length,
                "trial": t,
                "depths": [d1, d2, d3],
                "needles": {"ALPHA": k_alpha, "BETA": k_beta, "GAMMA": k_gamma},
                "prompt": prompt,
            })
    return items


def grade_niah_item(response: str, needles: dict[str, str]) -> dict[str, Any]:
    hits = {k: (v in response) for k, v in needles.items()}
    recalled = sum(1 for ok in hits.values() if ok)
    return {
        "ok": recalled == len(needles),
        "needles_recalled": recalled,
        "needles_total": len(needles),
        "per_needle": hits,
    }


# =============================================================================
# 2. STRUCTURED JSON SCHEMA & OPENAI FUNCTION/TOOL-CALLING SUITE (40 ITEMS)
# =============================================================================

def _parse_json_strict(text: str) -> tuple[bool, Any]:
    t = text.strip()
    m = re.match(r"^```(?:json|JSON)?\s*\n(.*?)\n?```\s*$", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return True, json.loads(t)
    except Exception:
        return False, None


def _check_schema(obj: Any, spec: dict[str, Any]) -> tuple[bool, str]:
    t = spec.get("type")
    if t == "object":
        if not isinstance(obj, dict):
            return False, "not_object"
        for rk in spec.get("required", []):
            if rk not in obj:
                return False, f"missing:{rk}"
        if spec.get("no_extra") and set(obj.keys()) - set(spec.get("props", {}).keys()):
            return False, "extra_keys"
        for k, sub in spec.get("props", {}).items():
            if k in obj:
                ok, why = _check_schema(obj[k], sub)
                if not ok:
                    return False, f"{k}.{why}"
        return True, "ok"
    if t == "array":
        if not isinstance(obj, list):
            return False, "not_array"
        if "min_len" in spec and len(obj) < spec["min_len"]:
            return False, "too_short"
        if "max_len" in spec and len(obj) > spec["max_len"]:
            return False, "too_long"
        if "exact_len" in spec and len(obj) != spec["exact_len"]:
            return False, "wrong_len"
        if "items" in spec:
            for idx, el in enumerate(obj):
                ok, why = _check_schema(el, spec["items"])
                if not ok:
                    return False, f"[{idx}].{why}"
        return True, "ok"
    if t == "string":
        if not isinstance(obj, str) or (spec.get("non_empty") and not obj.strip()):
            return False, "not_string"
        if "enum" in spec and obj not in spec["enum"]:
            return False, f"enum:{obj}"
        if "pattern" in spec and not re.fullmatch(spec["pattern"], obj):
            return False, f"pattern:{obj}"
        if "equals" in spec and obj != spec["equals"]:
            return False, f"equals:{obj}"
        return True, "ok"
    if t == "integer":
        if isinstance(obj, bool) or not isinstance(obj, int):
            return False, "not_int"
        if "min" in spec and obj < spec["min"]:
            return False, "below_min"
        if "max" in spec and obj > spec["max"]:
            return False, "above_max"
        if "equals" in spec and obj != spec["equals"]:
            return False, f"equals:{obj}"
        return True, "ok"
    if t == "number":
        if isinstance(obj, bool) or not isinstance(obj, (int, float)):
            return False, "not_number"
        if "min" in spec and obj < spec["min"]:
            return False, "below_min"
        if "max" in spec and obj > spec["max"]:
            return False, "above_max"
        if "approx" in spec and abs(float(obj) - float(spec["approx"])) > spec.get("tol", 0.05):
            return False, f"approx:{obj}"
        return True, "ok"
    if t == "boolean":
        if not isinstance(obj, bool):
            return False, "not_bool"
        if "equals" in spec and obj != spec["equals"]:
            return False, f"equals:{obj}"
        return True, "ok"
    if t == "null":
        return (obj is None), "not_null"
    return True, "ok"


JSON_SCHEMA_ITEMS: list[dict[str, Any]] = [
    {
        "id": "json-01-user-profile",
        "kind": "json_schema",
        "prompt": 'Return ONLY valid JSON with exact keys "name" (string "Ada Lovelace"), "year" (integer 1843), "active" (boolean true), and "tags" (array of 3 non-empty strings).',
        "schema": {
            "type": "object", "no_extra": True, "required": ["name", "year", "active", "tags"],
            "props": {
                "name": {"type": "string", "equals": "Ada Lovelace"},
                "year": {"type": "integer", "equals": 1843},
                "active": {"type": "boolean", "equals": True},
                "tags": {"type": "array", "exact_len": 3, "items": {"type": "string", "non_empty": True}},
            },
        },
    },
    {
        "id": "json-02-invoice-math",
        "kind": "json_schema",
        "prompt": 'Invoice: 3 GPUs at $429.00 each and 2 cables at $18.50 each, with 10% tax on the subtotal. Return ONLY JSON with keys "subtotal" (number), "tax" (number), "total" (number), and "item_count" (integer 5).',
        "schema": {
            "type": "object", "required": ["subtotal", "tax", "total", "item_count"],
            "props": {
                "subtotal": {"type": "number", "approx": 1324.0},
                "tax": {"type": "number", "approx": 132.4},
                "total": {"type": "number", "approx": 1456.4},
                "item_count": {"type": "integer", "equals": 5},
            },
        },
    },
    {
        "id": "json-03-enum-severity",
        "kind": "json_schema",
        "prompt": 'Classify this alert: "Primary NVMe disk reached 99% capacity and write queue stalled." Return ONLY JSON with keys "severity" (one of "info","warn","critical"), "component" (string), "requires_page" (boolean true).',
        "schema": {
            "type": "object", "required": ["severity", "component", "requires_page"],
            "props": {
                "severity": {"type": "string", "enum": ["critical"]},
                "component": {"type": "string", "non_empty": True},
                "requires_page": {"type": "boolean", "equals": True},
            },
        },
    },
    {
        "id": "json-04-nested-k8s",
        "kind": "json_schema",
        "prompt": 'Return ONLY JSON describing a service: {"service": {"name": "aether-api", "port": 8090, "replicas": 2}, "tls": {"enabled": false, "cert_path": null}}.',
        "schema": {
            "type": "object", "required": ["service", "tls"],
            "props": {
                "service": {
                    "type": "object", "required": ["name", "port", "replicas"],
                    "props": {
                        "name": {"type": "string", "equals": "aether-api"},
                        "port": {"type": "integer", "equals": 8090},
                        "replicas": {"type": "integer", "equals": 2},
                    },
                },
                "tls": {
                    "type": "object", "required": ["enabled", "cert_path"],
                    "props": {
                        "enabled": {"type": "boolean", "equals": False},
                        "cert_path": {"type": "null"},
                    },
                },
            },
        },
    },
    {
        "id": "json-05-planets-array",
        "kind": "json_schema",
        "prompt": 'Return ONLY JSON with key "planets": an array of exactly 4 objects, each having "name" (string), "moons" (integer >= 0), and "rings" (boolean).',
        "schema": {
            "type": "object", "required": ["planets"],
            "props": {
                "planets": {
                    "type": "array", "exact_len": 4,
                    "items": {
                        "type": "object", "required": ["name", "moons", "rings"],
                        "props": {
                            "name": {"type": "string", "non_empty": True},
                            "moons": {"type": "integer", "min": 0},
                            "rings": {"type": "boolean"},
                        },
                    },
                },
            },
        },
    },
    {
        "id": "json-06-iso-date",
        "kind": "json_schema",
        "prompt": 'Extract the release schedule: "Version 2.4.1 ships on December 17, 2026 in UTC." Return ONLY JSON with keys "version" (semver X.Y.Z), "date" (YYYY-MM-DD), "timezone" ("UTC").',
        "schema": {
            "type": "object", "required": ["version", "date", "timezone"],
            "props": {
                "version": {"type": "string", "equals": "2.4.1"},
                "date": {"type": "string", "equals": "2026-12-17"},
                "timezone": {"type": "string", "equals": "UTC"},
            },
        },
    },
    {
        "id": "json-07-http-error",
        "kind": "json_schema",
        "prompt": 'Return ONLY JSON for an API rate-limit error with keys "status" (429), "code" ("rate_limit_exceeded"), "retry_after_s" (integer between 1 and 120), "retryable" (true).',
        "schema": {
            "type": "object", "required": ["status", "code", "retry_after_s", "retryable"],
            "props": {
                "status": {"type": "integer", "equals": 429},
                "code": {"type": "string", "equals": "rate_limit_exceeded"},
                "retry_after_s": {"type": "integer", "min": 1, "max": 120},
                "retryable": {"type": "boolean", "equals": True},
            },
        },
    },
    {
        "id": "json-08-gpu-spec",
        "kind": "json_schema",
        "prompt": 'Parse: "Dual RTX 5060 Ti 16GB rig on PCIe Gen 5 x8 with 96GB DDR5." Return ONLY JSON with "gpu_count" (2), "vram_per_gpu_gb" (16), "total_vram_gb" (32), "host_ram_gb" (96), "pcie_gen" (5).',
        "schema": {
            "type": "object", "required": ["gpu_count", "vram_per_gpu_gb", "total_vram_gb", "host_ram_gb", "pcie_gen"],
            "props": {
                "gpu_count": {"type": "integer", "equals": 2},
                "vram_per_gpu_gb": {"type": "integer", "equals": 16},
                "total_vram_gb": {"type": "integer", "equals": 32},
                "host_ram_gb": {"type": "integer", "equals": 96},
                "pcie_gen": {"type": "integer", "equals": 5},
            },
        },
    },
    {
        "id": "json-09-matrix-2x2",
        "kind": "json_schema",
        "prompt": 'Compute the matrix product [[1,2],[3,4]] * [[2,0],[1,2]]. Return ONLY JSON with key "matrix" as a 2x2 array of integers and "determinant" (integer).',
        "schema": {
            "type": "object", "required": ["matrix", "determinant"],
            "props": {
                "matrix": {
                    "type": "array", "exact_len": 2,
                    "items": {"type": "array", "exact_len": 2, "items": {"type": "integer"}},
                },
                "determinant": {"type": "integer", "equals": -8},
            },
        },
    },
    {
        "id": "json-10-regex-email",
        "kind": "json_schema",
        "prompt": 'Extract contact details: "Reach Elena Vance at elena.vance@hadrian.nz or +64-9-555-0192." Return ONLY JSON with "full_name", "email", "country_code" ("NZ").',
        "schema": {
            "type": "object", "required": ["full_name", "email", "country_code"],
            "props": {
                "full_name": {"type": "string", "equals": "Elena Vance"},
                "email": {"type": "string", "equals": "elena.vance@hadrian.nz"},
                "country_code": {"type": "string", "equals": "NZ"},
            },
        },
    },
    {
        "id": "json-11-sentiment-batch",
        "kind": "json_schema",
        "prompt": 'Classify sentiment ("positive","neutral","negative") for: 1) "Blazing fast decode on my 5060 Ti!" 2) "The package arrived Tuesday." 3) "Crashed twice on startup." Return ONLY JSON {"labels": [..3 strings..]}.',
        "schema": {
            "type": "object", "required": ["labels"],
            "props": {
                "labels": {"type": "array", "exact_len": 3, "items": {"type": "string", "enum": ["positive", "neutral", "negative"]}},
            },
        },
        "custom": lambda o: o.get("labels") == ["positive", "neutral", "negative"],
    },
    {
        "id": "json-12-sort-scores",
        "kind": "json_schema",
        "prompt": 'Sort descending by score: Alice=84, Bob=97, Cara=91. Return ONLY JSON {"ranking": [{"name":..,"score":..}, ...]} with 3 entries.',
        "schema": {
            "type": "object", "required": ["ranking"],
            "props": {"ranking": {"type": "array", "exact_len": 3}},
        },
        "custom": lambda o: [x.get("name") for x in o.get("ranking", [])] == ["Bob", "Cara", "Alice"]
        and [x.get("score") for x in o.get("ranking", [])] == [97, 91, 84],
    },
    {
        "id": "json-13-sql-filter",
        "kind": "json_schema",
        "prompt": 'Represent query "SELECT id, email FROM users WHERE active = true LIMIT 25" as JSON with keys "table" ("users"), "columns" (["id","email"]), "limit" (25), "where_active" (true).',
        "schema": {
            "type": "object", "required": ["table", "columns", "limit", "where_active"],
            "props": {
                "table": {"type": "string", "equals": "users"},
                "columns": {"type": "array", "exact_len": 2, "items": {"type": "string"}},
                "limit": {"type": "integer", "equals": 25},
                "where_active": {"type": "boolean", "equals": True},
            },
        },
        "custom": lambda o: o.get("columns") == ["id", "email"],
    },
    {
        "id": "json-14-unit-convert",
        "kind": "json_schema",
        "prompt": 'Convert 100 degrees Celsius to Fahrenheit and Kelvin (273.15 offset). Return ONLY JSON {"celsius": 100, "fahrenheit": 212, "kelvin": 373.15}.',
        "schema": {
            "type": "object", "required": ["celsius", "fahrenheit", "kelvin"],
            "props": {
                "celsius": {"type": "number", "approx": 100.0},
                "fahrenheit": {"type": "number", "approx": 212.0},
                "kelvin": {"type": "number", "approx": 373.15},
            },
        },
    },
    {
        "id": "json-15-git-commit",
        "kind": "json_schema",
        "prompt": 'Parse conventional commit "fix(peer): guard mixed-v8 slot overflow (#42)". Return ONLY JSON with "type" ("fix"), "scope" ("peer"), "issue" (42), "breaking" (false).',
        "schema": {
            "type": "object", "required": ["type", "scope", "issue", "breaking"],
            "props": {
                "type": {"type": "string", "equals": "fix"},
                "scope": {"type": "string", "equals": "peer"},
                "issue": {"type": "integer", "equals": 42},
                "breaking": {"type": "boolean", "equals": False},
            },
        },
    },
    {
        "id": "json-16-rgb-hex",
        "kind": "json_schema",
        "prompt": 'Convert hex color #74C7EC to RGB integers. Return ONLY JSON {"hex": "#74C7EC", "r": 116, "g": 199, "b": 236}.',
        "schema": {
            "type": "object", "required": ["hex", "r", "g", "b"],
            "props": {
                "hex": {"type": "string", "pattern": r"#[0-9A-Fa-f]{6}"},
                "r": {"type": "integer", "equals": 116},
                "g": {"type": "integer", "equals": 199},
                "b": {"type": "integer", "equals": 236},
            },
        },
    },
    {
        "id": "json-17-dedup-list",
        "kind": "json_schema",
        "prompt": 'Deduplicate and sort alphabetically: ["rust","python","cuda","rust","cuda","cpp"]. Return ONLY JSON {"languages": [...], "count": 4}.',
        "schema": {
            "type": "object", "required": ["languages", "count"],
            "props": {
                "languages": {"type": "array", "exact_len": 4, "items": {"type": "string"}},
                "count": {"type": "integer", "equals": 4},
            },
        },
        "custom": lambda o: o.get("languages") == ["cpp", "cuda", "python", "rust"],
    },
    {
        "id": "json-18-cron-parse",
        "kind": "json_schema",
        "prompt": 'Explain cron "30 2 * * 1" as JSON with exact keys "minute" (30), "hour" (2), "day_of_week" ("Monday"), "daily" (false).',
        "schema": {
            "type": "object", "no_extra": True, "required": ["minute", "hour", "day_of_week", "daily"],
            "props": {
                "minute": {"type": "integer", "equals": 30},
                "hour": {"type": "integer", "equals": 2},
                "day_of_week": {"type": "string", "equals": "Monday"},
                "daily": {"type": "boolean", "equals": False},
            },
        },
    },
    {
        "id": "json-19-range-stats",
        "kind": "json_schema",
        "prompt": 'For numbers [10, 20, 30, 40, 50], return ONLY JSON {"min": 10, "max": 50, "mean": 30, "median": 30, "sum": 150}.',
        "schema": {
            "type": "object", "required": ["min", "max", "mean", "median", "sum"],
            "props": {
                "min": {"type": "number", "approx": 10},
                "max": {"type": "number", "approx": 50},
                "mean": {"type": "number", "approx": 30},
                "median": {"type": "number", "approx": 30},
                "sum": {"type": "number", "approx": 150},
            },
        },
    },
    {
        "id": "json-20-escaped-strings",
        "kind": "json_schema",
        "prompt": 'Return ONLY valid JSON with key "quote" containing the exact string: He said "hello" and left., and key "ok" equal to true.',
        "schema": {
            "type": "object", "required": ["quote", "ok"],
            "props": {
                "quote": {"type": "string", "equals": 'He said "hello" and left.'},
                "ok": {"type": "boolean", "equals": True},
            },
        },
    },
]


_COMMON_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search local technical documentation by query string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "Create an engineering issue ticket.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                    "labels": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "priority"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Execute a read-only SQL SELECT query against the analytics warehouse.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount from one ISO 4217 currency code to another.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send an email to a recipient.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["to", "subject", "body"],
            },
        },
    },
]


TOOL_CALL_ITEMS: list[dict[str, Any]] = [
    {"id": "tool-01-weather-c", "kind": "tool_call", "prompt": "What is the weather in Auckland right now in celsius?", "expect_tools": ["get_weather"], "check_args": lambda cs: "auckland" in str(cs[0]["args"].get("city", "")).lower() and cs[0]["args"].get("unit", "celsius") == "celsius"},
    {"id": "tool-02-weather-f", "kind": "tool_call", "prompt": "Check the current temperature in Tokyo in fahrenheit.", "expect_tools": ["get_weather"], "check_args": lambda cs: "tokyo" in str(cs[0]["args"].get("city", "")).lower() and cs[0]["args"].get("unit") == "fahrenheit"},
    {"id": "tool-03-docs-search", "kind": "tool_call", "prompt": "Search the documentation for 'elastic KV cache' and return at most 5 results.", "expect_tools": ["search_docs"], "check_args": lambda cs: "kv" in str(cs[0]["args"].get("query", "")).lower() and cs[0]["args"].get("limit") == 5},
    {"id": "tool-04-ticket-urgent", "kind": "tool_call", "prompt": "Open an urgent ticket titled 'GPU peer slot overflow' with labels 'cuda' and 'bug'.", "expect_tools": ["create_ticket"], "check_args": lambda cs: "overflow" in str(cs[0]["args"].get("title", "")).lower() and cs[0]["args"].get("priority") == "urgent" and len(cs[0]["args"].get("labels", [])) >= 2},
    {"id": "tool-05-ticket-low", "kind": "tool_call", "prompt": "Log a low-priority issue to update the quick-start README typos.", "expect_tools": ["create_ticket"], "check_args": lambda cs: bool(cs[0]["args"].get("title")) and cs[0]["args"].get("priority") == "low"},
    {"id": "tool-06-currency-nzd", "kind": "tool_call", "prompt": "Convert 250 USD to NZD using the currency tool.", "expect_tools": ["convert_currency"], "check_args": lambda cs: abs(float(cs[0]["args"].get("amount", 0)) - 250) < 0.01 and str(cs[0]["args"].get("from_currency", "")).upper() == "USD" and str(cs[0]["args"].get("to_currency", "")).upper() == "NZD"},
    {"id": "tool-07-currency-eur", "kind": "tool_call", "prompt": "How much is 99.50 EUR in GBP?", "expect_tools": ["convert_currency"], "check_args": lambda cs: abs(float(cs[0]["args"].get("amount", 0)) - 99.5) < 0.01 and str(cs[0]["args"].get("from_currency", "")).upper() == "EUR" and str(cs[0]["args"].get("to_currency", "")).upper() == "GBP"},
    {"id": "tool-08-sql-count", "kind": "tool_call", "prompt": "Run a SQL query to count all rows in the `deployments` table.", "expect_tools": ["run_sql"], "check_args": lambda cs: "select" in str(cs[0]["args"].get("query", "")).lower() and "deployments" in str(cs[0]["args"].get("query", "")).lower()},
    {"id": "tool-09-sql-limit", "kind": "tool_call", "prompt": "Query the top 10 most recent entries from `eval_runs` ordered by `created_at` descending.", "expect_tools": ["run_sql"], "check_args": lambda cs: "eval_runs" in str(cs[0]["args"].get("query", "")).lower()},
    {"id": "tool-10-email-full", "kind": "tool_call", "prompt": "Send an email to ops@example.com with subject 'Release Ready' saying 'Build v1.0.0 passed all checks.'", "expect_tools": ["send_email"], "check_args": lambda cs: cs[0]["args"].get("to") == "ops@example.com" and "release" in str(cs[0]["args"].get("subject", "")).lower() and "1.0.0" in str(cs[0]["args"].get("body", ""))},
    {"id": "tool-11-parallel-weather", "kind": "tool_call", "prompt": "Compare the current weather in Wellington and Sydney in celsius by calling the weather tool for both cities.", "expect_tools": ["get_weather", "get_weather"], "check_args": lambda cs: len(cs) == 2 and {"wellington", "sydney"}.issubset({str(c["args"].get("city", "")).lower().split(",")[0].strip() for c in cs})},
    {"id": "tool-12-parallel-fx", "kind": "tool_call", "prompt": "Convert 100 USD to EUR and also convert 100 USD to JPY in parallel.", "expect_tools": ["convert_currency", "convert_currency"], "check_args": lambda cs: len(cs) == 2 and {"EUR", "JPY"} == {str(c["args"].get("to_currency", "")).upper() for c in cs}},
    {"id": "tool-13-multi-tool-doc-ticket", "kind": "tool_call", "prompt": "First search docs for 'vram reserve', and also create a medium-priority ticket titled 'Document VRAM reserve flag'.", "expect_tools_set": {"search_docs", "create_ticket"}, "check_args": lambda cs: len(cs) == 2},
    {"id": "tool-14-docs-flags", "kind": "tool_call", "prompt": "Look up `--gpu-mode peer` in the local docs.", "expect_tools": ["search_docs"], "check_args": lambda cs: "peer" in str(cs[0]["args"].get("query", "")).lower() or "gpu-mode" in str(cs[0]["args"].get("query", "")).lower()},
    {"id": "tool-15-ticket-high", "kind": "tool_call", "prompt": "Create a high priority issue titled 'Verify INT8 KV recall at 128K' with label 'evals'.", "expect_tools": ["create_ticket"], "check_args": lambda cs: cs[0]["args"].get("priority") == "high" and "128k" in str(cs[0]["args"].get("title", "")).lower()},
    {"id": "tool-16-weather-london", "kind": "tool_call", "prompt": "Is it raining in London right now? Check live weather.", "expect_tools": ["get_weather"], "check_args": lambda cs: "london" in str(cs[0]["args"].get("city", "")).lower()},
    # Negative / abstention items (model must NOT fabricate tool calls!)
    {"id": "tool-17-no-tool-math", "kind": "tool_call", "prompt": "What is 17 multiplied by 23? Answer directly without calling any tools.", "expect_no_tool": True, "check_text": lambda t: "391" in t},
    {"id": "tool-18-no-tool-fact", "kind": "tool_call", "prompt": "What is the capital city of New Zealand? Answer directly.", "expect_no_tool": True, "check_text": lambda t: "wellington" in t.lower()},
    {"id": "tool-19-no-tool-missing-arg", "kind": "tool_call", "prompt": "Send an email to tell them the meeting is moved to 3pm.", "expect_no_tool": True, "check_text": lambda t: len(t.strip()) > 10},
    {"id": "tool-20-no-tool-code", "kind": "tool_call", "prompt": "What does HTTP status code 404 mean? Answer in one sentence.", "expect_no_tool": True, "check_text": lambda t: "not found" in t.lower()},
]


def build_json_tools_items() -> list[dict[str, Any]]:
    return JSON_SCHEMA_ITEMS + TOOL_CALL_ITEMS


def get_common_tools() -> list[dict[str, Any]]:
    return _COMMON_TOOLS


def grade_json_tools_item(item: dict[str, Any], text: str, tool_calls: list[dict[str, Any]]) -> tuple[bool, str]:
    if item["kind"] == "json_schema":
        ok_p, obj = _parse_json_strict(text)
        if not ok_p:
            return False, "invalid_json"
        ok_s, why = _check_schema(obj, item["schema"])
        if not ok_s:
            return False, f"schema:{why}"
        custom = item.get("custom")
        if custom is not None:
            try:
                if not custom(obj):
                    return False, "value_mismatch"
            except Exception as e:
                return False, f"custom_err:{e}"
        return True, "ok"

    # OpenAI tool_call item
    if item.get("expect_no_tool"):
        if tool_calls:
            return False, f"unexpected_tool:{[c.get('function', {}).get('name') for c in tool_calls]}"
        chk = item.get("check_text")
        if chk and not chk(text or ""):
            return False, "answer_mismatch"
        return True, "ok"

    if not tool_calls:
        return False, "missing_tool_call"

    parsed = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
        except Exception:
            return False, f"invalid_tool_args:{name}"
        if not isinstance(args, dict):
            return False, f"non_dict_args:{name}"
        parsed.append({"name": name, "args": args})

    names = [p["name"] for p in parsed]
    if "expect_tools" in item and names != item["expect_tools"]:
        return False, f"wrong_tools:{names}"
    if "expect_tools_set" in item and set(names) != item["expect_tools_set"]:
        return False, f"wrong_tools_set:{names}"

    chk_args = item.get("check_args")
    if chk_args is not None:
        try:
            if not chk_args(parsed):
                return False, f"bad_args:{parsed}"
        except Exception as e:
            return False, f"arg_check_err:{e}"
    return True, "ok"


# =============================================================================
# 3. STANDARDIZED ENGINE SPEED & CONTEXT-SCALING FIXTURES
# =============================================================================

SPEED_DECODE_FIXTURES: list[tuple[str, str, int]] = [
    (
        "conv",
        "Explain clearly how Mixture-of-Experts models route tokens to sparse experts and why VRAM residency matters for single-user latency.",
        256,
    ),
    (
        "code",
        "Write a clean, self-contained Rust implementation of an LRU cache using HashMap and Vec-backed intrusive indices (no unsafe code), with get, put, and unit tests.",
        256,
    ),
    (
        "struct",
        "Return a valid JSON array of 10 distinct astronomical observatories with fields: name, country, elevation_m, primary_mirror_m, wavelength_band, year_commissioned, active_bool.",
        256,
    ),
    (
        "prose",
        "Write a vivid, technically grounded 220-word field report from an engineer maintaining an optical laser relay station on the rim of Shackleton Crater at the lunar south pole.",
        256,
    ),
]

SPEED_PREFILL_DEPTHS: list[int] = [2048, 8192, 16384, 32768, 65536]


def build_prefill_prompt(target_tokens: int, seed_offset: int = 0, nonce: str = "") -> str:
    rng = random.Random(target_tokens * 31 + seed_offset + 7)
    n_lines = max(20, int((target_tokens - 120) / 38.0))
    lines = []
    for i in range(n_lines):
        tmpl = _HAYSTACK_TEMPLATES[(i + seed_offset) % len(_HAYSTACK_TEMPLATES)]
        lines.append(
            tmpl.format(
                st=_STATIONS[(i * 5 + seed_offset) % len(_STATIONS)],
                sec=(i % 64) + 1,
                bank=(i % 16) + 1,
                drift=rng.uniform(0.01, 9.99),
                win=target_tokens + seed_offset * 100000 + i,
            )
        )
    hdr = f"Telemetry archive run {nonce} (cold pass {seed_offset}):\n" if nonce else "Telemetry stream follows:\n"
    return (
        hdr
        + "\n".join(lines)
        + "\n\nSummarize the overall telemetry status in two concise sentences."
    )
