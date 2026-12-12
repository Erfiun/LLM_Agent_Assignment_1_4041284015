"""AST-gated, time-limited runner for model-generated pure-computation programs.

This is defense in depth for generated homework code, not a general security sandbox.
"""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
import time

ALLOWED_IMPORTS = {
    "itertools", "math", "fractions", "collections", "heapq", "bisect",
    "functools", "decimal", "re", "statistics", "operator", "string", "copy",
}
FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr", "memoryview",
    "help", "dir", "quit", "exit",
}
ALLOWED_NODES = (
    ast.Module, ast.Expr, ast.Assign, ast.AnnAssign, ast.AugAssign, ast.If, ast.For,
    ast.While, ast.FunctionDef, ast.Return, ast.arguments, ast.arg, ast.Name, ast.Load,
    ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.ListComp,
    ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.Call, ast.Attribute,
    ast.Subscript, ast.Slice, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
    ast.JoinedStr, ast.FormattedValue, ast.Lambda, ast.Import, ast.ImportFrom, ast.alias, ast.keyword,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.MatMult,
    ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
    ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.Break, ast.Continue, ast.Pass,
)


def extract_code(raw: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*([\s\S]*?)```", raw or "", flags=re.I)
    if blocks:
        return max(blocks, key=len).strip()
    candidate = (raw or "").strip()
    if candidate and re.search(r"(?m)^\s*(?:import\s|from\s|def\s|for\s|while\s|if\s|print\s*\(|[A-Za-z_]\w*\s*=)", candidate):
        return candidate
    return ""


def validate_code(code: str) -> str | None:
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    # Track simple variables whose assignments are all literal-only. This catches the common
    # shortcut `answer = 413; print('ANSWER:', answer)` without rejecting loop/comprehension results.
    literal_assignments = {}
    def literal_only(expr):
        return not any(isinstance(x, ast.Name) for x in ast.walk(expr))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            value = getattr(node, "value", None)
            if value is not None:
                for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                    if isinstance(target, ast.Name):
                        literal_assignments.setdefault(target.id, []).append(literal_only(value))
    literal_names = {name for name, states in literal_assignments.items() if states and all(states)}

    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            return f"Disallowed syntax: {type(node).__name__}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return f"Disallowed import: {node.module}"
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                return f"Disallowed name: {node.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in {"system", "popen", "spawn", "remove", "unlink", "rmdir"}:
                return f"Disallowed attribute: {node.attr}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
            # Reject a final ANSWER line whose value is only a literal or a literal-only variable.
            if node.args:
                first = node.args[0]
                answer_prefix = (isinstance(first, ast.Constant) and isinstance(first.value, str)
                                 and first.value.strip().upper().startswith("ANSWER"))
                if isinstance(first, ast.JoinedStr):
                    answer_prefix = any(isinstance(x, ast.Constant) and isinstance(x.value, str)
                                        and "ANSWER" in x.value.upper() for x in first.values)
                if answer_prefix:
                    value_nodes = node.args[1:] if len(node.args) > 1 else [first]
                    names = {x.id for value in value_nodes for x in ast.walk(value) if isinstance(x, ast.Name)}
                    if not names or names.issubset(literal_names):
                        return "Hard-coded print output is not allowed"
    return None


def run_program(code: str, timeout: float = 8.0, max_output: int = 20000) -> tuple[bool, str, str]:
    violation = validate_code(code)
    if violation:
        return False, "", violation
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="llm_agent_") as directory:
        script = os.path.join(directory, "solver.py")
        with open(script, "w", encoding="utf-8") as handle:
            handle.write(code + "\n")
        env = {"PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": "0"}
        if os.name == "nt" and os.environ.get("SYSTEMROOT"):
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-S", script], cwd=directory,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=max(0.2, timeout), env=env, check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "", f"Program exceeded {timeout:.1f}s timeout"
        except OSError as exc:
            return False, "", f"Could not start sandbox process: {exc}"
    stdout = completed.stdout.decode("utf-8", errors="replace")[-max_output:]
    stderr = completed.stderr.decode("utf-8", errors="replace")[-max_output:]
    if len(completed.stdout) > max_output:
        return False, stdout, "Program output exceeded the safety limit"
    if completed.returncode != 0:
        return False, stdout, (stderr or f"Exit code {completed.returncode}")
    return True, stdout, stderr


def parse_program_answers(stdout: str, spec) -> list[str]:
    answers = []
    for line in stdout.splitlines():
        match = re.match(r"\s*ANSWER\s*[:=]\s*(.*?)\s*$", line, flags=re.I)
        if match:
            from .formatting import normalize_answer
            value = normalize_answer(match.group(1), spec)
            if value and value not in answers:
                answers.append(value)
    reported = re.search(r"(?im)^\s*NUM_ANSWERS\s*[:=]\s*(\d+)\s*$", stdout)
    if reported and int(reported.group(1)) != len(answers):
        return []
    if not answers:
        from .formatting import normalize_answer
        value = normalize_answer(stdout, spec)
        if value:
            answers.append(value)
    return answers
