"""Tiny webhook receiver for demos: prints every alert it receives.

    python -m pdm.webhook_sink --port 9000
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            alert = json.loads(body)
            print(f"[webhook] {alert.get('status', '?').upper():8} {alert.get('text', body.decode())}", flush=True)
        except json.JSONDecodeError:
            print(f"[webhook] non-JSON payload: {body[:200]!r}", flush=True)
        self.send_response(204)
        self.end_headers()

    def log_message(self, *_args) -> None:   # silence default access log
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9000)
    args = ap.parse_args()
    print(f"webhook sink listening on :{args.port}", flush=True)
    HTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
