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
    if not isinstance(request, dict):
        return []
    method = request.get("method", "")
    if not isinstance(method, str):
        method = ""
    params = request.get("params", {})
    if not isinstance(params, dict):
        params = {}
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
        if not isinstance(doc, dict):
            doc = {}
        text = doc.get("text")
        changes = params.get("contentChanges")
        if text is None and isinstance(changes, list) and changes:
            last = changes[-1]
            text = last.get("text", "") if isinstance(last, dict) else ""
        if not isinstance(text, str):
            return []
        uri = doc.get("uri", "")
        return [diagnostics_for(uri if isinstance(uri, str) else "", text)]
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
    try:
        length = int(headers.get(b"content-length", b"0"))
    except ValueError:
        return None
    if length <= 0 or length > 64 * 1024 * 1024:
        return None
    try:
        parsed = json.loads(stream.read(length))
    except (ValueError, UnicodeDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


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
