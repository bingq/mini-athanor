"""Gateway-only proxy for the researcher's Claude Code (runs as the OPERATOR user).

The researcher must not hold Databricks credentials (docs/architecture.md section 2), but its
Claude Code talks to the Databricks AI Gateway. This proxy listens on 127.0.0.1 only, forwards
requests whose path starts with /ai-gateway/anthropic/ to the workspace, adds the operator's
short-lived token (from `databricks auth token`), and refuses every other path. It also logs
per-request token usage (input, output, cache read, cache write) for the cost table.

Usage (operator):
  setsid nohup python3 infra/gateway_proxy.py --profile <P> --host <workspace-host> \
      --port 8788 --log /srv/mini-athanor/proxy/usage.jsonl > proxy.log 2>&1 &
Researcher: ANTHROPIC_BASE_URL=http://127.0.0.1:8788/ai-gateway/anthropic
"""

from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ALLOWED_PREFIX = "/ai-gateway/anthropic/"
# Strict allowlist (a plain prefix check let "/ai-gateway/anthropic/../../api/2.0/..." through,
# because the workspace resolves "..": found in testing 2026-12-29).
ALLOWED_PATH = re.compile(
    r"^/ai-gateway/anthropic/v1/(messages|messages/count_tokens|models|"
    r"models/[A-Za-z0-9._\-\[\]]+)$"
)


def allowed(raw_path: str) -> bool:
    path, _, query = raw_path.partition("?")
    if any(bad in raw_path for bad in ("..", "%", "\\", "//")):
        return False
    return bool(ALLOWED_PATH.match(path)) and (
        not query or path.endswith("/models") or query.startswith("beta=")
    )


DROP_IN = {
    "authorization",
    "x-api-key",
    "cookie",
    "host",
    "content-length",
    "connection",
    "accept-encoding",
}
DROP_OUT = {"transfer-encoding", "connection", "content-length", "content-encoding"}


class Token:
    def __init__(self, profile: str):
        self.profile, self.value, self.exp, self.lock = profile, None, 0.0, threading.Lock()

    def get(self) -> str:
        with self.lock:
            if self.value is None or time.time() > self.exp - 600:
                r = subprocess.run(
                    ["databricks", "auth", "token", "-p", self.profile],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=True,
                )
                d = json.loads(r.stdout)
                self.value = d["access_token"]
                exp = d.get("expiry", "")[:19]
                self.exp = (
                    dt.datetime.strptime(exp, "%Y-%m-%dT%H:%M:%S")
                    .replace(tzinfo=dt.timezone.utc)
                    .timestamp()
                    if exp
                    else time.time() + 1800
                )
            return self.value


def parse_usage(body: bytes) -> dict:
    """Usage from an Anthropic Messages response. Streamed: input and cache counts are in
    message_start.message.usage, and output_tokens in message_delta.usage is cumulative.
    Non-streamed: the top-level usage object. Best effort; unknown shapes give zeros."""
    keys = (
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    )
    u, model = dict.fromkeys(keys, 0), None
    text = body.decode(errors="ignore")
    events = [ln[5:].strip() for ln in text.splitlines() if ln.startswith("data:")] or [text]
    for t in events:
        try:
            d = json.loads(t)
        except json.JSONDecodeError:
            continue
        if not isinstance(d, dict):
            continue
        msg = d.get("message") if d.get("type") == "message_start" else d
        model = model or (msg or {}).get("model")
        usage = (msg or {}).get("usage") or {}
        for k in keys:
            if isinstance(usage.get(k), int):
                u[k] = max(u[k], usage[k])
    return {**u, "model": model}


def make_handler(host: str, token: Token, log_path: str, tags: str):
    log_lock = threading.Lock()

    def log(rec: dict) -> None:
        with log_lock, open(log_path, "a") as f:
            f.write(
                json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **rec}) + "\n"
            )

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet
            pass

        def _refuse(self):
            log({"refused": True, "method": self.command, "path": self.path})
            body = b'{"error":"mini-athanor proxy: only /ai-gateway/anthropic/ is allowed"}'
            self.send_response(403)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _forward(self):
            if not allowed(self.path):
                return self._refuse()
            n = int(self.headers.get("Content-Length") or 0)
            req_body = self.rfile.read(n) if n else None
            hdrs = {k: v for k, v in self.headers.items() if k.lower() not in DROP_IN}
            hdrs.update(
                {
                    "Authorization": f"Bearer {token.get()}",
                    "x-databricks-use-coding-agent-mode": "true",
                    "Databricks-Ai-Gateway-Request-Tags": tags,
                    "Databricks-Custom-Coding-Agent": "claude-code",
                }
            )
            t0 = time.time()
            conn = http.client.HTTPSConnection(host, timeout=900)
            conn.request(self.command, self.path, body=req_body, headers=hdrs)
            resp = conn.getresponse()
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in DROP_OUT:
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            seen = bytearray()
            while True:
                chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                if not chunk:
                    break
                if len(seen) < 50_000_000:
                    seen += chunk
                self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            conn.close()
            rec = {
                "method": self.command,
                "path": self.path,
                "status": resp.status,
                "seconds": round(time.time() - t0, 2),
            }
            if self.path.rstrip("/").endswith("/messages"):
                rec.update(parse_usage(bytes(seen)))
            log(rec)

        do_POST = _forward
        do_GET = _forward

        def do_PUT(self):
            self._refuse()

        do_DELETE = do_PUT
        do_PATCH = do_PUT

    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--host", required=True, help="workspace host, no scheme")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--log", required=True)
    ap.add_argument("--tag-source", default="mini-athanor-researcher")
    a = ap.parse_args()
    tags = json.dumps({"source": a.tag_source, "org": "support"})
    token = Token(a.profile)
    token.get()  # fail fast if the operator is not logged in
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.host, token, a.log, tags))
    print(f"proxy on 127.0.0.1:{a.port} -> https://{a.host}{ALLOWED_PREFIX}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
