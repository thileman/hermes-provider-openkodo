#!/usr/bin/env python3
"""Fixture smoke test for the OpenKodo Hermes provider plugin.

Runs against an isolated HERMES_HOME and a local HTTP server that emulates
OpenKodo's /v1/models and /v1/chat/completions endpoints.  It never edits the
real Hermes config/auth stores and never makes an authenticated live request.

Usage (from the Hermes repo, with its Python):
    HERMES_REPO=~/.hermes/hermes-agent \
      ~/.hermes/hermes-agent/venv/bin/python \
      ~/.hermes/plugins/openkodo/tests/smoke_test.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parents[1]
FIXTURE_MODELS = json.loads((PLUGIN_DIR / "tests" / "fixtures" / "models.json").read_text(encoding="utf-8"))
REPO = Path(os.environ.get("HERMES_REPO", str(Path.home() / ".hermes/hermes-agent")))
HERMES_BIN = os.environ.get("HERMES_BIN", shutil.which("hermes") or "hermes")
FIXTURE_KEY = "fixture-only-openkodo"


class FixtureHandler(BaseHTTPRequestHandler):
    server_version = "OpenKodoFixture/1.0"

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - stdlib signature
        pass

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib signature
        self.server.requests.append({"method": "GET", "path": self.path, "body": None,
                                     "authorization": self.headers.get("Authorization", "")})
        if self.path == "/v1/models":
            self._json(200, FIXTURE_MODELS)
        else:
            self._json(404, {"error": {"message": "not found", "type": "not_found"}})

    def do_POST(self) -> None:  # noqa: N802 - stdlib signature
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        body = json.loads(raw)
        self.server.requests.append({"method": "POST", "path": self.path, "body": body,
                                     "authorization": self.headers.get("Authorization", "")})
        if self.path == "/v1/chat/completions":
            self._json(200, {
                "id": "chatcmpl-fixture",
                "object": "chat.completion",
                "created": 0,
                "model": body.get("model"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "pong"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            })
        else:
            self._json(404, {"error": {"message": "not found", "type": "not_found"}})


def make_home(base_url: str | None = None) -> Path:
    home = Path(tempfile.mkdtemp(prefix="openkodo-home-"))
    (home / "plugins").mkdir()
    shutil.copytree(PLUGIN_DIR, home / "plugins" / "openkodo",
                    ignore=shutil.ignore_patterns("__pycache__", "tests"))
    lines = ["model:", "  provider: openkodo", "  default: deepseek-v4.1-flash-1214"]
    if base_url:
        lines.append(f"  base_url: {base_url}")
    (home / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env["HERMES_HOME"] = str(home)
    subprocess.run(
        [HERMES_BIN, "auth", "add", "openkodo", "--api-key", FIXTURE_KEY, "--label", "fixture"],
        check=True, env=env, capture_output=True, text=True,
    )
    return home


def run_check(home: Path, source: str) -> dict:
    env = os.environ.copy()
    env["HERMES_HOME"] = str(home)
    env["PYTHONPATH"] = str(REPO)
    done = subprocess.run(
        [sys.executable, "-c", source],
        check=True, env=env, cwd=str(REPO), capture_output=True, text=True,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


REGISTRATION_CHECK = r'''
import json
from providers import get_provider_profile, provider_source
from hermes_cli.auth import PROVIDER_REGISTRY
from hermes_cli.models import list_available_providers
from hermes_cli.runtime_provider import resolve_runtime_provider

p = get_provider_profile("openkodo")
row = PROVIDER_REGISTRY.get("openkodo")
rt = resolve_runtime_provider(requested="openkodo", target_model="deepseek-v4.1-flash-1214")
picker = [r for r in list_available_providers() if r["id"] == "openkodo"]
print(json.dumps({
    "profile": bool(p),
    "name": p.name if p else None,
    "base_url": p.base_url if p else None,
    "env_vars": list(p.env_vars) if p else None,
    "source": provider_source("openkodo"),
    "registry": {
        "id": row.id if row else None,
        "auth_type": row.auth_type if row else None,
        "inference_base_url": row.inference_base_url if row else None,
        "api_key_env_vars": list(row.api_key_env_vars) if row else None,
    },
    "picker": picker,
    "runtime": {k: rt.get(k) for k in ("provider", "api_mode", "base_url", "api_key", "source")},
}))
'''

ROUTE_CHECK = r'''
import json
from openai import OpenAI
from providers import get_provider_profile
from hermes_cli.runtime_provider import resolve_runtime_provider
from agent.transports.chat_completions import ChatCompletionsTransport

rt = resolve_runtime_provider(requested="openkodo", target_model="deepseek-v4.1-flash-1214")
p = get_provider_profile("openkodo")
models = p.fetch_models(api_key=rt["api_key"], base_url=rt["base_url"])
ctx = p.live_context_length("deepseek-v4.1-flash-1214", api_key=rt["api_key"], base_url=rt["base_url"])
claude_max = p.build_api_kwargs_extras(reasoning_config={"effort": "max"}, model="claude-sonnet-5-6")
ds_disabled = p.build_api_kwargs_extras(reasoning_config={"enabled": False}, model="deepseek-v4.1-flash-1214")
kwargs = ChatCompletionsTransport().build_kwargs(
    "deepseek-v4.1-flash-1214", [{"role": "user", "content": "ping"}],
    provider_profile=p, base_url=rt["base_url"], reasoning_config={"effort": "high"},
)
client = OpenAI(api_key=rt["api_key"], base_url=rt["base_url"], max_retries=0)
resp = client.chat.completions.create(**kwargs)
print(json.dumps({
    "runtime": {k: rt.get(k) for k in ("provider", "api_mode", "base_url", "api_key", "source")},
    "models": models,
    "context_length": ctx,
    "claude_max_effort": claude_max[1].get("reasoning_effort"),
    "deepseek_disabled": ds_disabled,
    "request_kwargs": {k: kwargs[k] for k in ("model", "reasoning_effort") if k in kwargs},
    "response_content": resp.choices[0].message.content,
}))
'''


def main() -> int:
    failures: list[str] = []
    homes: list[Path] = []
    server = HTTPServer(("127.0.0.1", 0), FixtureHandler)
    server.requests = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    local_base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        default_home = make_home()
        homes.append(default_home)
        reg = run_check(default_home, REGISTRATION_CHECK)
        print("Registered:", reg["name"])
        if not reg["profile"] or reg["base_url"] != "https://api.openkodo.ai/v1":
            failures.append("profile registration/base_url")
        if reg["runtime"]["base_url"] != "https://api.openkodo.ai/v1":
            failures.append("default runtime base_url")
        if reg["runtime"]["provider"] != "openkodo" or reg["runtime"]["api_mode"] != "chat_completions":
            failures.append("runtime provider/api_mode")
        if not reg["picker"]:
            failures.append("provider picker row missing")
        if reg["registry"]["auth_type"] != "api_key":
            failures.append("auth registry row")

        route_home = make_home(local_base)
        homes.append(route_home)
        route = run_check(route_home, ROUTE_CHECK)
        print("Models:", route["models"])
        print("Requests:", [(r["method"], r["path"]) for r in server.requests])
        if route["runtime"]["base_url"] != local_base:
            failures.append("local fixture base_url override")
        if route["models"] != ["deepseek-v4.1-flash-1214", "claude-sonnet-5-6"]:
            failures.append("fixture catalog filtering")
        if route["context_length"] != 1000000:
            failures.append("context length from catalog")
        if route["claude_max_effort"] != "high":
            failures.append("reasoning effort clamping")
        if route["deepseek_disabled"] != [{"thinking": {"type": "disabled"}}, {}]:
            failures.append("reasoning disabled mapping")
        if route["request_kwargs"].get("reasoning_effort") != "high":
            failures.append("reasoning_effort on wire")
        if route["response_content"] != "pong":
            failures.append("fixture chat response")
        paths = [(r["method"], r["path"]) for r in server.requests]
        if ("GET", "/v1/models") not in paths or ("POST", "/v1/chat/completions") not in paths:
            failures.append("fixture server route paths")
        chat_req = next((r for r in server.requests if r["method"] == "POST"), None)
        if not chat_req or chat_req["authorization"] != f"Bearer {FIXTURE_KEY}":
            failures.append("bearer auth on fixture request")
        if not chat_req or chat_req["body"].get("model") != "deepseek-v4.1-flash-1214":
            failures.append("model on fixture request")
        if not chat_req or chat_req["body"].get("reasoning_effort") != "high":
            failures.append("reasoning_effort on fixture request body")
    finally:
        server.shutdown()
        server.server_close()
        for home in homes:
            shutil.rmtree(home, ignore_errors=True)
    if failures:
        print("FAILURES:", failures)
        return 1
    print("ALL FIXTURE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
