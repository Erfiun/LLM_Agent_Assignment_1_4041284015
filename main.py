"""Required CLI: python main.py --input input.json --output output.json"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

from agent.ollama_client import ModelError, OllamaClient, validate_local_host
from agent.pipeline import ReasoningAgent

LOG = logging.getLogger("local_reasoning_agent")
DEFAULT_MODEL = "qwen3.8:27b"


def atomic_write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".output_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _record_result(item, agent):
    if not isinstance(item, dict):
        return {"id": None, "answer": ""}
    record_id = item.get("id")
    problem = item.get("problem")
    if not isinstance(problem, str) or not problem.strip():
        LOG.warning("Record %r has a missing or empty problem", record_id)
        return {"id": record_id, "answer": ""}
    try:
        answer = agent.solve(problem)
    except Exception:
        LOG.exception("Could not solve record %r", record_id)
        answer = ""
    return {"id": record_id, "answer": str(answer or "").strip()}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Local multi-stage reasoning agent using Ollama")
    parser.add_argument("--input", required=True, help="Input JSON path")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL))
    parser.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    parser.add_argument("--time-budget", type=float, default=float(os.environ.get("AGENT_TIME_BUDGET", "300")))
    parser.add_argument("--max-calls", type=int, default=int(os.environ.get("AGENT_MAX_CALLS", "4")))
    parser.add_argument("--code-timeout", type=float, default=float(os.environ.get("AGENT_CODE_TIMEOUT", "8")))
    parser.add_argument("--request-timeout", type=float, default=float(os.environ.get("AGENT_REQUEST_TIMEOUT", "180")))
    parser.add_argument("--num-ctx", type=int, default=int(os.environ.get("AGENT_NUM_CTX", "8192")))
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s", stream=sys.stderr)
    if args.time_budget <= 0 or args.max_calls < 2 or args.code_timeout <= 0 or args.request_timeout <= 0:
        LOG.error("Budgets and timeouts must be positive; max-calls must be at least 2")
        return 2
    try:
        host = validate_local_host(args.host)
        input_path = Path(args.input)
        payload = json.loads(input_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        LOG.error("Invalid input or local Ollama host: %s", exc)
        return 2
    single = isinstance(payload, dict)
    if single:
        items = [payload]
    elif isinstance(payload, list):
        items = payload
    else:
        LOG.error("Input JSON must be one object or a list of objects")
        return 2

    # Create a valid output before contacting Ollama. A failed preflight leaves empty answers.
    output = [{"id": x.get("id") if isinstance(x, dict) else None, "answer": ""} for x in items]
    output_path = Path(args.output)
    atomic_write(output_path, output[0] if single and output else output)

    client = OllamaClient(args.model, host=host, num_ctx=args.num_ctx)
    try:
        client.preflight(timeout=min(15.0, args.request_timeout))
    except ModelError as exc:
        LOG.error("Ollama preflight failed: %s", exc)
        return 2

    agent = ReasoningAgent(client, time_budget=args.time_budget, max_calls=args.max_calls,
                           code_timeout=args.code_timeout, request_timeout=args.request_timeout)
    for index, item in enumerate(items):
        output[index] = _record_result(item, agent)
        atomic_write(output_path, output[0] if single and output else output)
        LOG.info("Solved %s: %r", output[index].get("id"), output[index].get("answer"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
