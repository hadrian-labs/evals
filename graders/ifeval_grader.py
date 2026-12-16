"""Deterministic verifier for Google's IFEval (25 verifiable instruction types).

Implements both Strict and Loose prompt-level and instruction-level scoring
matching the official IFEval specification (`google/IFEval`, 541 prompts).
"""
from __future__ import annotations

import json
import re
from typing import Any

try:
    from langdetect import DetectorFactory, detect as _ld_detect

    DetectorFactory.seed = 0
    _HAS_LANGDETECT = True
except Exception:
    _HAS_LANGDETECT = False


_ABBREV = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|Inc|Ltd|Co|Fig|No|e\.g|i\.e|U\.S|U\.K)\.$",
    re.I,
)


def count_sentences(text: str) -> int:
    """Count sentences cleanly (handling decimals and common abbreviations)."""
    t = text.strip()
    if not t:
        return 0
    # Protect decimals and common abbreviations
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", t)
    protected = re.sub(r"\b(e\.g|i\.e|U\.S|U\.K|Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc)\.", r"\1<DOT>", protected, flags=re.I)
    parts = [p.strip() for p in re.split(r"(?:[.!?]+(?:\s+|$)|\n{2,})", protected) if p.strip()]
    return max(len(parts), 1) if t else 0


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _detect_lang_fallback(text: str) -> str:
    """Unicode-script fallback when langdetect is unavailable."""
    scripts = {
        "ar": r"[\u0600-\u06FF]",
        "bn": r"[\u0980-\u09FF]",
        "gu": r"[\u0A80-\u0AFF]",
        "hi": r"[\u0900-\u097F]",
        "kn": r"[\u0C80-\u0CFF]",
        "ko": r"[\uAC00-\uD7AF]",
        "pa": r"[\u0A00-\u0A7F]",
        "ru": r"[\u0400-\u04FF]",
        "ta": r"[\u0B80-\u0BFF]",
        "te": r"[\u0C00-\u0C7F]",
        "th": r"[\u0E00-\u0E7F]",
    }
    best_lang, best_cnt = "en", 0
    for code, pat in scripts.items():
        cnt = len(re.findall(pat, text))
        if cnt > best_cnt:
            best_lang, best_cnt = code, cnt
    return best_lang if best_cnt >= 5 else "en"


def detect_language(text: str) -> str:
    if not text or not text.strip():
        return ""
    if _HAS_LANGDETECT:
        try:
            return str(_ld_detect(text))
        except Exception:
            return _detect_lang_fallback(text)
    return _detect_lang_fallback(text)


def _compare(actual: int, relation: str, threshold: int) -> bool:
    rel = (relation or "").strip().lower()
    if rel == "less than":
        return actual < threshold
    if rel in ("at least", "more than or equal to"):
        return actual >= threshold
    if rel == "more than":
        return actual > threshold
    return actual >= threshold


def check_instruction(inst_id: str, value: str, kwargs: dict[str, Any] | None) -> bool:
    """Verify a single IFEval instruction against response text `value`."""
    kw = {k: v for k, v in (kwargs or {}).items() if v is not None}

    if inst_id == "keywords:existence":
        keywords = kw.get("keywords") or []
        return all(re.search(re.escape(str(w)), value, re.I) for w in keywords)

    if inst_id == "keywords:frequency":
        word = str(kw.get("keyword", ""))
        freq = int(kw.get("frequency", 1))
        rel = str(kw.get("relation", "at least"))
        actual = len(re.findall(re.escape(word), value, re.I)) if word else 0
        return _compare(actual, rel, freq)

    if inst_id == "keywords:forbidden_words":
        forbidden = kw.get("forbidden_words") or []
        return not any(re.search(r"\b" + re.escape(str(w)) + r"\b", value, re.I) for w in forbidden)

    if inst_id == "keywords:letter_frequency":
        letter = str(kw.get("letter", "")).lower()
        freq = int(kw.get("let_frequency", 1))
        rel = str(kw.get("let_relation", "at least"))
        actual = value.lower().count(letter) if letter else 0
        return _compare(actual, rel, freq)

    if inst_id == "language:response_language":
        target = str(kw.get("language", "")).strip().lower()
        detected = detect_language(value).lower()
        if not target:
            return True
        if detected == target:
            return True
        # Handle langdetect sub-tags like zh-cn
        return detected.split("-")[0] == target.split("-")[0]

    if inst_id == "length_constraints:number_sentences":
        num_s = int(kw.get("num_sentences", 1))
        rel = str(kw.get("relation", "at least"))
        return _compare(count_sentences(value), rel, num_s)

    if inst_id == "length_constraints:number_paragraphs":
        num_p = int(kw.get("num_paragraphs", 1))
        paras = re.split(r"\s?\*\*\*\s?", value)
        non_empty = 0
        for idx, p in enumerate(paras):
            if not p.strip():
                if idx == 0 or idx == len(paras) - 1:
                    continue
                return False
            non_empty += 1
        return non_empty == num_p

    if inst_id == "length_constraints:number_words":
        num_w = int(kw.get("num_words", 1))
        rel = str(kw.get("relation", "at least"))
        return _compare(count_words(value), rel, num_w)

    if inst_id == "length_constraints:nth_paragraph_first_word":
        num_p = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        first_w = str(kw.get("first_word", "")).strip().lower()
        paras = [p.strip() for p in re.split(r"\n\n", value) if p.strip()]
        if len(paras) != num_p or nth < 1 or nth > len(paras):
            return False
        target_para = paras[nth - 1]
        words = target_para.split()
        if not words:
            return False
        w0 = words[0].strip().lstrip("'\"").rstrip(".,!?;:'\"").lower()
        return w0 == first_w

    if inst_id == "detectable_content:number_placeholders":
        num_ph = int(kw.get("num_placeholders", 1))
        return len(re.findall(r"\[.*?\]", value)) >= num_ph

    if inst_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S."))
        if marker == "P.P.S":
            pat = r"\s*p\.\s?p\.\s?s.*$"
        elif marker == "P.S.":
            pat = r"\s*p\.\s?s\..*$"
        else:
            pat = r"\s*" + re.escape(marker.lower()) + r".*$"
        return bool(re.findall(pat, value.lower(), flags=re.M))

    if inst_id == "detectable_format:number_bullet_lists":
        num_b = int(kw.get("num_bullets", 1))
        b_star = re.findall(r"^\s*\*[^\*].*$", value, flags=re.M)
        b_dash = re.findall(r"^\s*-[^-].*$", value, flags=re.M)
        return (len(b_star) + len(b_dash)) == num_b

    if inst_id == "detectable_format:constrained_response":
        v = value.strip()
        return any(opt in v for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe."))

    if inst_id == "detectable_format:number_highlighted_sections":
        num_h = int(kw.get("num_highlights", 1))
        found = 0
        for h in re.findall(r"\*[^\n\*]*\*", value):
            if h.strip("*").strip():
                found += 1
        for h in re.findall(r"\*\*[^\n\*]*\*\*", value):
            if h.strip("*").strip():
                found += 1
        return found >= num_h

    if inst_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter", "Section"))
        num_sec = int(kw.get("num_sections", 1))
        pat = r"\s?" + re.escape(splitter) + r"\s?\d+\s?"
        return len(re.findall(pat, value)) >= num_sec

    if inst_id == "detectable_format:json_format":
        t = value.strip()
        t = re.sub(r"^```(?:json|JSON)?\s*\n?", "", t)
        t = re.sub(r"\n?```\s*$", "", t).strip()
        try:
            json.loads(t)
            return True
        except Exception:
            return False

    if inst_id == "detectable_format:title":
        titles = re.findall(r"<<[^\n]+>>", value)
        return any(t.lstrip("<").rstrip(">").strip() for t in titles)

    if inst_id == "combination:repeat_prompt":
        p = str(kw.get("prompt_to_repeat", "")).strip().lower()
        return bool(p) and value.strip().lower().startswith(p)

    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in value.split("******")]
        valid = [p for p in parts if p]
        return len(parts) == 2 and len(valid) == 2 and valid[0] != valid[1]

    if inst_id == "change_case:capital_word_frequency":
        freq = int(kw.get("capital_frequency", 1))
        rel = str(kw.get("capital_relation", "at least"))
        words = re.findall(r"\b[A-Za-z]+\b", value)
        caps = sum(1 for w in words if w.isupper())
        return _compare(caps, rel, freq)

    if inst_id == "change_case:english_capital":
        if not value.strip() or not value.isupper():
            return False
        lang = detect_language(value).lower()
        return lang == "en" or all(ord(c) < 128 for c in value)

    if inst_id == "change_case:english_lowercase":
        if not value.strip() or not value.islower():
            return False
        lang = detect_language(value).lower()
        return lang == "en" or all(ord(c) < 128 for c in value)

    if inst_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip().strip('"').lower()
        v = value.strip().strip('"').lower()
        return bool(phrase) and v.endswith(phrase)

    if inst_id == "startend:quotation":
        v = value.strip()
        return len(v) > 1 and v[0] == '"' and v[-1] == '"'

    if inst_id == "punctuation:no_comma":
        return "," not in value

    raise ValueError(f"Unknown IFEval instruction_id: {inst_id}")


def loose_candidates(value: str) -> list[str]:
    """Generate the 8 standard Google IFEval loose-evaluation text variants."""
    lines = value.split("\n")
    no_first = "\n".join(lines[1:]).strip() if len(lines) > 1 else value
    no_last = "\n".join(lines[:-1]).strip() if len(lines) > 1 else value
    no_both = "\n".join(lines[1:-1]).strip() if len(lines) > 2 else ""
    base = [value, no_first, no_last, no_both]
    cands = list(base)
    for b in base:
        cands.append(b.replace("*", ""))
    return cands


def grade_ifeval_item(response: str, instruction_ids: list[str], kwargs_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Grade one IFEval prompt under both strict and loose official metrics."""
    strict_flags: list[bool] = []
    loose_flags: list[bool] = []
    cands = loose_candidates(response)

    for iid, kw in zip(instruction_ids, kwargs_list):
        s_ok = bool(response.strip()) and check_instruction(iid, response, kw)
        l_ok = s_ok or any(bool(c.strip()) and check_instruction(iid, c, kw) for c in cands)
        strict_flags.append(s_ok)
        loose_flags.append(l_ok)

    return {
        "strict_prompt_ok": bool(strict_flags) and all(strict_flags),
        "loose_prompt_ok": bool(loose_flags) and all(loose_flags),
        "strict_inst_ok": sum(1 for x in strict_flags if x),
        "loose_inst_ok": sum(1 for x in loose_flags if x),
        "inst_total": len(strict_flags),
        "strict_flags": strict_flags,
        "loose_flags": loose_flags,
    }
