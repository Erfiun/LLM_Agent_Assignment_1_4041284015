import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from agent.formatting import extract_spec, normalize_answer
from agent.ollama_client import ModelError, OllamaClient, validate_local_host
from agent.pipeline import ReasoningAgent
from agent.sandbox import extract_code, parse_program_answers, run_program, validate_code
from main import main


class FormatTests(unittest.TestCase):
    def test_integer_format(self):
        spec = extract_spec("Find the result. Return only the integer.")
        self.assertEqual(spec.kind, "integer")
        self.assertEqual(normalize_answer("FINAL ANSWER: ۰۱۲", spec), "12")

    def test_letter_format(self):
        spec = extract_spec("کدام گزینه؟ فقط حرف آن را برگردانید.")
        self.assertEqual(spec.kind, "letter")
        self.assertEqual(normalize_answer("Answer: c", spec), "C")

    def test_digit_code_format(self):
        spec = extract_spec("یک کد سه‌رقمی بسازید. فقط کد را برگردانید.")
        self.assertEqual((spec.kind, spec.width), ("digits", 3))
        self.assertEqual(normalize_answer("Code: 413", spec), "413")

    def test_template_format(self):
        spec = extract_spec("Return: <Nima=<integer>, Sara=<integer>, Reza=<integer>")
        self.assertEqual(spec.kind, "template")
        self.assertEqual(spec.labels, ["Nima", "Sara", "Reza"])
        self.assertEqual(normalize_answer("Nima=12, Sara=30, Reza=15", spec),
                         "Nima=12, Sara=30, Reza=15")

    def test_options_format(self):
        spec = extract_spec("دقیقاً یکی از گزینه‌های زیر را برگردانید:\nAli=Truth, Bita=Truth\nAli=Lie, Bita=Lie")
        self.assertEqual(spec.kind, "options")
        self.assertEqual(normalize_answer("Ali=Lie, Bita=Lie", spec), "Ali=Lie, Bita=Lie")


class SandboxTests(unittest.TestCase):
    def test_runs_computation(self):
        code = "values = [x * 3 for x in range(4)]\nanswer = sum(values)\nprint('ANSWER:', answer)\nprint('NUM_ANSWERS:', 1)"
        ok, out, err = run_program(code, timeout=2)
        self.assertTrue(ok, err)
        self.assertIn("ANSWER: 18", out)

    def test_enforces_program_timeout(self):
        ok, out, err = run_program("while True:\n    pass", timeout=0.3)
        self.assertFalse(ok)
        self.assertIn("timeout", err.lower())

    def test_rejects_network_import(self):
        self.assertIn("Disallowed import", validate_code("import urllib.request\nprint('ANSWER:', 1)"))

    def test_rejects_literal_answer(self):
        self.assertIn("Hard-coded", validate_code("print('ANSWER: 413')"))
        self.assertIn("Hard-coded", validate_code("answer = 413\nprint('ANSWER:', answer)"))

    def test_rejects_reflection(self):
        self.assertIsNotNone(validate_code("x = ().__class__\nprint('ANSWER:', x)"))

    def test_extracts_plain_code_from_json_field(self):
        self.assertEqual(extract_code("answer = 2 + 3\nprint('ANSWER:', answer)"),
                         "answer = 2 + 3\nprint('ANSWER:', answer)")

    def test_rejects_inconsistent_answer_count(self):
        spec = extract_spec("Return only the integer.")
        self.assertEqual(parse_program_answers("ANSWER: 2\nNUM_ANSWERS: 3", spec), [])


class HostTests(unittest.TestCase):
    def test_loopback_only(self):
        self.assertEqual(validate_local_host("http://127.0.0.1:11434"), "http://127.0.0.1:11434")
        with self.assertRaises(ValueError):
            validate_local_host("https://example.com")
        with self.assertRaises(ValueError):
            validate_local_host("http://192.168.1.5:11434")


class FakeOllamaHandler(BaseHTTPRequestHandler):
    calls = []
    mode = "consensus"

    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path == "/api/tags":
            body = {"models": [{"name": "qwen3.8:27b", "model": "qwen3.8:27b"}]}
            data = json.dumps(body).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        self.__class__.calls.append(payload)
        user = payload["messages"][-1]["content"]
        if "Write a Python program" in user or "complete Python program" in user or "ORIGINAL PROBLEM (authoritative" in user:
            obj = {"code": "answer = sum([3, 3, 3, 3])\nprint('ANSWER:', answer)\nprint('NUM_ANSWERS:', 1)", "approach": "multiply"}
        elif "Verify the problem independently" in user:
            obj = {"answer": "12", "status": "verified", "checks": ["checked"], "alternatives": []}
        else:
            obj = {"answer": "12", "checks": ["3*4=12"], "ambiguous": False, "alternatives": []}
        if self.__class__.mode == "multiple" and "Write a Python program" in user:
            obj = {"code": "for answer in [2, 3]:\n    print('ANSWER:', answer)\nprint('NUM_ANSWERS:', 2)", "approach": "enumeration"}
        if self.__class__.mode == "multiple" and "Verify the problem independently" in user:
            obj = {"answer": "2", "status": "ambiguous", "checks": ["both satisfy"], "alternatives": ["2", "3"]}
        if self.__class__.mode == "multiple" and not ("Write a Python program" in user or "Verify the problem independently" in user):
            obj = {"answer": "2", "checks": [], "ambiguous": True, "alternatives": ["2", "3"]}
        response = {"message": {"content": json.dumps(obj)}, "done": True, "done_reason": "stop", "eval_count": 20}
        data = json.dumps(response).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)


class PipelineIntegrationTests(unittest.TestCase):
    def setUp(self):
        FakeOllamaHandler.calls = []
        FakeOllamaHandler.mode = "consensus"
        self.server = HTTPServer(("127.0.0.1", 0), FakeOllamaHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host = f"http://127.0.0.1:{self.server.server_port}"
        self.client = OllamaClient("qwen3.8:27b")
        self.client.base_url = host

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(timeout=2)

    def test_two_path_consensus(self):
        self.client.preflight()
        agent = ReasoningAgent(self.client, time_budget=30, max_calls=4, code_timeout=2, request_timeout=5)
        answer = agent.solve("A box has 3 rows with 4 items in each row. Return only the integer.")
        self.assertEqual(answer, "12")
        self.assertEqual(agent.last_trace["decision"], "independent_consensus")
        self.assertEqual(agent.last_trace["calls"], 2)

    def test_multiple_candidates_are_verified(self):
        FakeOllamaHandler.mode = "multiple"
        self.client.preflight()
        agent = ReasoningAgent(self.client, time_budget=30, max_calls=4, code_timeout=2, request_timeout=5)
        answer = agent.solve("Choose one integer from the valid set. Return only the integer.")
        self.assertEqual(answer, "2")
        self.assertIn("verifier", agent.last_trace)

    def test_cli_writes_same_shape(self):
        self.client.preflight()
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "input.json"; target = Path(d) / "output.json"
            source.write_text(json.dumps({"id": "x", "problem": "A box has 3 rows with 4 items in each row. Return only the integer."}), encoding="utf-8")
            with patch("main.OllamaClient", return_value=self.client):
                self.assertEqual(main(["--input", str(source), "--output", str(target), "--time-budget", "30", "--request-timeout", "5", "--code-timeout", "2"]), 0)
            result = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(result, {"id": "x", "answer": "12"})

    def test_preflight_failure_keeps_valid_empty_output(self):
        class BrokenClient:
            def __init__(self, *args, **kwargs):
                pass
            def preflight(self, **kwargs):
                raise ModelError("model missing")
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "input.json"; target = Path(d) / "output.json"
            source.write_text(json.dumps({"id": "x", "problem": "test"}), encoding="utf-8")
            with patch("main.OllamaClient", BrokenClient):
                self.assertEqual(main(["--input", str(source), "--output", str(target)]), 2)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"id": "x", "answer": ""})


if __name__ == "__main__":
    unittest.main()
