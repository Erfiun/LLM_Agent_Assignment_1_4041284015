"""Local-only Ollama REST client. Uses Python's standard library only."""
from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request


class ModelError(RuntimeError):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ModelError("Ollama endpoint attempted an HTTP redirect")


def validate_local_host(value: str) -> str:
    parsed = urllib.parse.urlsplit(value)
    if (parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.port not in {None, 11434} or parsed.username or parsed.password
            or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
        raise ValueError("Only the local Ollama endpoint is allowed (http://127.0.0.1:11434)")
    return value.rstrip("/")


class OllamaClient:
    def __init__(self, model: str, host: str = "http://127.0.0.1:11434", num_ctx: int = 8192):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Model name must not be empty")
        self.model = model.strip()
        self.base_url = validate_local_host(host)
        self.num_ctx = int(num_ctx)
        self.calls = 0
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def _request(self, path: str, payload=None, timeout: float = 20.0):
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path, data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if data is None else "POST",
        )
        try:
            with self.opener.open(req, timeout=max(0.1, float(timeout))) as response:
                body = response.read(8 * 1024 * 1024 + 1)
            if len(body) > 8 * 1024 * 1024:
                raise ModelError("Ollama response exceeded the 8 MiB safety limit")
            result = json.loads(body.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read(2000).decode("utf-8", errors="replace")
            raise ModelError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ModelError(f"Local Ollama request failed: {exc}") from exc
        if not isinstance(result, dict) or result.get("error"):
            raise ModelError(f"Invalid Ollama response: {result!r}")
        return result

    def preflight(self, timeout: float = 10.0) -> dict:
        """Confirm that the exact evaluation model is already installed. Never auto-fallback."""
        data = self._request("/api/tags", timeout=timeout)
        names = {m.get("name") or m.get("model") for m in data.get("models", [])}
        accepted = {self.model, self.model + ":latest"} if ":" not in self.model else {self.model}
        if not names.intersection(accepted):
            installed = ", ".join(sorted(x for x in names if x)) or "(none)"
            raise ModelError(f"Required model '{self.model}' is not installed. Installed models: {installed}")
        return {"model": self.model, "installed": True}

    def chat_json(self, *, system: str, user: str, schema: dict, timeout: float,
                  temperature: float = 0.0, num_predict: int = 1800, think=False, seed: int = 17) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": schema,
            "think": think,
            "keep_alive": "10m",
            "options": {
                "temperature": temperature,
                "seed": seed,
                "num_ctx": self.num_ctx,
                "num_predict": num_predict,
            },
        }
        self.calls += 1
        started = time.monotonic()
        result = self._request("/api/chat", payload, timeout=timeout)
        message = result.get("message") or {}
        content = message.get("content") or ""
        if not isinstance(content, str) or not content.strip():
            raise ModelError("Ollama returned an empty message")
        if result.get("done_reason") == "length":
            raise ModelError("Ollama response was truncated (done_reason=length)")
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ModelError(f"Model did not return valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ModelError("Model JSON response must be an object")
        parsed["_meta"] = {
            "seconds": round(time.monotonic() - started, 3),
            "prompt_tokens": result.get("prompt_eval_count", 0),
            "generated_tokens": result.get("eval_count", 0),
            "done_reason": result.get("done_reason"),
        }
        return parsed
