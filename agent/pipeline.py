"""Budgeted Program-of-Thought + independent Reasoner + conditional Verifier."""
from __future__ import annotations

import re
import time

from . import prompts
from .formatting import extract_spec, normalize_answer
from .ollama_client import ModelError
from .sandbox import extract_code, parse_program_answers, run_program

CODE_SCHEMA = {
    "type": "object",
    "properties": {"code": {"type": "string"}, "approach": {"type": "string"}},
    "required": ["code", "approach"], "additionalProperties": False,
}
REASON_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "checks": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "ambiguous": {"type": "boolean"},
        "alternatives": {"type": "array", "items": {"type": "string"}, "maxItems": 20},
    },
    "required": ["answer", "checks", "ambiguous", "alternatives"],
    "additionalProperties": False,
}
VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "status": {"type": "string", "enum": ["verified", "corrected", "ambiguous"]},
        "checks": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
        "alternatives": {"type": "array", "items": {"type": "string"}, "maxItems": 20},
    },
    "required": ["answer", "status", "checks", "alternatives"],
    "additionalProperties": False,
}


def _as_string_list(value, limit=20):
    if not isinstance(value, list):
        return []
    return [str(x)[:500] for x in value[:limit] if isinstance(x, (str, int, float))]


def _natural_key(value: str):
    parts = re.split(r"(\d+)", value.casefold())
    return tuple((0, int(x)) if x.isdigit() else (1, x) for x in parts if x != "")


class ReasoningAgent:
    def __init__(self, client, *, time_budget=300.0, max_calls=4, code_timeout=8.0,
                 request_timeout=180.0):
        self.client = client
        self.time_budget = max(10.0, float(time_budget))
        self.max_calls = max(2, int(max_calls))
        self.code_timeout = max(0.2, float(code_timeout))
        self.request_timeout = max(1.0, float(request_timeout))
        self.last_trace = {}

    def solve(self, problem: str) -> str:
        problem = str(problem or "").strip()
        if not problem:
            return ""
        spec = extract_spec(problem)
        deadline = time.monotonic() + self.time_budget
        calls = 0
        trace = {"stages": [], "ambiguous": False}
        code = ""
        code_answers = []
        code_error = ""
        reason_answer = ""
        reason_ambiguous = False
        reason_alternatives = []
        verifier_answer = ""

        def call(stage, system, user, schema, *, tokens, think=False, temperature=0.0):
            nonlocal calls
            remaining = deadline - time.monotonic()
            if calls >= self.max_calls or remaining <= 1.0:
                raise ModelError("per-problem time/call budget exhausted")
            calls += 1
            started = time.monotonic()
            result = self.client.chat_json(
                system=system, user=user, schema=schema,
                timeout=min(self.request_timeout, max(1.0, remaining - 0.25)),
                temperature=temperature, num_predict=tokens, think=think, seed=17 + calls,
            )
            meta = result.pop("_meta", {})
            trace["stages"].append({"stage": stage, "seconds": round(time.monotonic() - started, 3),
                                   "meta": meta})
            return result

        # Stage 1: the model writes a program; the agent executes it and trusts observations, not claims.
        try:
            generated = call("program_solver", prompts.CODE_SYSTEM,
                             prompts.code_user(problem, spec.describe()), CODE_SCHEMA,
                             tokens=1900, think=False, temperature=0.0)
            code = generated.get("code", "") if isinstance(generated.get("code"), str) else ""
            if not code.strip():
                code_error = "The model returned no program"
            else:
                ok, stdout, stderr = run_program(code, timeout=min(self.code_timeout, max(0.2, deadline-time.monotonic())))
                if ok:
                    code_answers = parse_program_answers(stdout, spec)
                    if not code_answers:
                        code_error = "Program ran but did not print a valid ANSWER line. " + stderr[:700]
                    else:
                        trace["program"] = {"valid_answers": code_answers, "stdout": stdout[-1500:]}
                else:
                    code_error = (stderr or stdout or "Generated program failed")[:1500]
        except Exception as exc:
            code_error = f"{type(exc).__name__}: {exc}"[:1500]
            trace["stages"].append({"stage": "program_solver", "error": code_error})

        # One bounded repair is useful only when enough budget remains for two more independent calls.
        if code_error and calls < self.max_calls - 2 and deadline - time.monotonic() > 45 and code:
            try:
                fixed = call("program_repair", prompts.CODE_SYSTEM,
                             prompts.repair_user(problem, spec.describe(), code, code_error),
                             CODE_SCHEMA, tokens=1600, think=False, temperature=0.0)
                repaired_code = fixed.get("code", "") if isinstance(fixed.get("code"), str) else ""
                if repaired_code.strip():
                    ok, stdout, stderr = run_program(
                        repaired_code, timeout=min(self.code_timeout, max(0.2, deadline-time.monotonic())))
                    if ok:
                        repaired_answers = parse_program_answers(stdout, spec)
                        if repaired_answers:
                            code, code_answers, code_error = repaired_code, repaired_answers, ""
                            trace["program_repair"] = {"valid_answers": code_answers}
                        else:
                            code_error = "Repaired program produced no valid answer"
                    else:
                        code_error = (stderr or stdout or "Repaired program failed")[:1500]
            except Exception as exc:
                code_error = f"Repair failed: {type(exc).__name__}: {exc}"[:1500]

        # Stage 2: an independent language-reasoning path, never shown the generated code.
        try:
            reasoned = call("independent_reasoner", prompts.REASONER_SYSTEM,
                            prompts.reasoner_user(problem, spec.describe()), REASON_SCHEMA,
                            tokens=2200, think=True, temperature=0.1)
            reason_answer = normalize_answer(reasoned.get("answer", ""), spec) or ""
            reason_alternatives = [x for x in _as_string_list(reasoned.get("alternatives"))
                                   if normalize_answer(x, spec)]
            reason_alternatives = list(dict.fromkeys(normalize_answer(x, spec) for x in reason_alternatives))
            reason_ambiguous = bool(reasoned.get("ambiguous", False)) or len(reason_alternatives) > 1
            trace["reasoner"] = {"answer": reason_answer, "ambiguous": reason_ambiguous,
                                 "alternatives": reason_alternatives}
        except Exception as exc:
            trace["stages"].append({"stage": "independent_reasoner", "error": f"{type(exc).__name__}: {exc}"})

        # Fast exit: one computed value and independent agreement.
        if len(code_answers) == 1 and reason_answer == code_answers[0] and not reason_ambiguous:
            self.last_trace = {**trace, "calls": calls, "decision": "independent_consensus"}
            return code_answers[0]

        # Stage 3: critic only when the paths disagree, code found multiple answers, or a path failed.
        if calls < self.max_calls and deadline - time.monotonic() > 1.0:
            try:
                checked = call(
                    "verifier", prompts.VERIFIER_SYSTEM,
                    prompts.verifier_user(problem, spec.describe(), code_answers, code_error,
                                          reason_answer, reason_ambiguous, reason_alternatives, code),
                    VERIFY_SCHEMA, tokens=2200, think=True, temperature=0.0,
                )
                verifier_answer = normalize_answer(checked.get("answer", ""), spec) or ""
                verifier_status = checked.get("status")
                trace["verifier"] = {"answer": verifier_answer, "status": verifier_status,
                                     "alternatives": _as_string_list(checked.get("alternatives"))}
            except Exception as exc:
                trace["stages"].append({"stage": "verifier", "error": f"{type(exc).__name__}: {exc}"})

        # Deterministic fallback order. If the source itself is ambiguous, choose the smallest
        # valid candidate rather than inventing a missing constraint.
        if verifier_answer:
            answer = verifier_answer
        elif len(code_answers) == 1:
            answer = code_answers[0]
        elif code_answers:
            answer = sorted(set(code_answers), key=_natural_key)[0]
        elif reason_answer:
            answer = reason_answer
        elif reason_alternatives:
            answer = sorted(set(reason_alternatives), key=_natural_key)[0]
        else:
            answer = ""
        trace["calls"] = calls
        trace["decision"] = "verifier_or_fallback"
        trace["ambiguous"] = len(code_answers) > 1 or reason_ambiguous or trace.get("verifier", {}).get("status") == "ambiguous"
        self.last_trace = trace
        return answer
