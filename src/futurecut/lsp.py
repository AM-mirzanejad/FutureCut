"""Minimal LSP server: diagnostics on open/save for any LSP editor.

Run: `futurecut lsp` (stdio). Implements initialize, textDocument/didOpen,
didSave, didChange (full sync) and publishDiagnostics. Standard library only.
"""
from __future__ import annotations

import json
import sys

from . import __version__
from .scanner import scan_source

SEVERITY = {"high": 1, "medium": 2, "low": 3}  # LSP DiagnosticSeverity


def diagnostics_for(uri: str, text: str) -> dict:
    path = uri.removeprefix("file://")
    items = []
    for f in scan_source(path, text):
        line = max(f.line - 1, 0)
        items.append({
            "range": {
                "start": {"line": line, "character": 0},
                "end": {"line": line, "character": 200},
            },
            "severity": SEVERITY[f.severity],
            "code": f.rule,
            "source": "FutureCut",
            "message": f"{f.title}. Fix: {f.fix}",
        })
    return {
        "jsonrpc": "2.0",
        "method": "textDocument/publishDiagnostics",
        "params": {"uri": uri, "diagnostics": items},
    }


def handle(request: dict) -> list[dict]:
    method = request.get("method", "")
    params = request.get("params", {})
    if method == "initialize":
        return [{
            "jsonrpc": "2.0", "id": request.get("id"),
            "result": {
                "capabilities": {"textDocumentSync": 1},
                "serverInfo": {"name": "futurecut", "version": __version__},
            },
        }]
    if method in ("textDocument/didOpen", "textDocument/didSave",
                  "textDocument/didChange"):
        doc = params.get("textDocument", {})
        text = doc.get("text")
        if text is None and params.get("contentChanges"):
            text = params["contentChanges"][-1].get("text", "")
        if text is None:
            return []
        return [diagnostics_for(doc.get("uri", ""), text)]
    if method == "shutdown":
        return [{"jsonrpc": "2.0", "id": request.get("id"), "result": None}]
    if "id" in request:
        return [{
            "jsonrpc": "2.0", "id": request.get("id"),
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }]
    return []


def _read_message(stream) -> dict | None:
    headers = {}
    while True:
        line = stream.readline()
        if not line:
            return None
        line = line.strip()
        if not line:
            break
        if b":" in line:
            key, value = line.split(b":", 1)
            headers[key.strip().lower()] = value.strip()
    length = int(headers.get(b"content-length", b"0"))
    if not length:
        return None
    return json.loads(stream.read(length))


def _write_message(stream, payload: dict) -> None:
    body = json.dumps(payload).encode()
    stream.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    stream.flush()


def serve() -> int:  # pragma: no cover - exercised via handle() in tests
    stream_in, stream_out = sys.stdin.buffer, sys.stdout.buffer
    while True:
        request = _read_message(stream_in)
        if request is None or request.get("method") == "exit":
            return 0
        for response in handle(request):
            _write_message(stream_out, response)
