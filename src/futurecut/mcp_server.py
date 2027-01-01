"""Minimal MCP server (stdio, JSON-RPC) so any MCP-capable agent can call
FutureCut as a tool: scan_code, scan_path, explain_rule, list_rules.

Run: `futurecut mcp` and point your MCP client at that command.
Standard library only; implements initialize / tools/list / tools/call.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import __version__
from .rules import RULES
from .scanner import scan_path, scan_source

TOOLS = [
    {
        "name": "scan_code",
        "description": "Audit a Python code snippet for data leakage "
                       "(causality, split-order, group, threshold leaks).",
        "inputSchema": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
    },
    {
        "name": "scan_path",
        "description": "Audit a Python file, notebook or directory for data leakage.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "explain_rule",
        "description": "Explain a FutureCut rule id, e.g. FC001.",
        "inputSchema": {
            "type": "object",
            "properties": {"rule": {"type": "string"}},
            "required": ["rule"],
        },
    },
    {
        "name": "list_rules",
        "description": "List every FutureCut rule with severity and summary.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def call_tool(name: str, arguments: dict) -> str:
    if not isinstance(arguments, dict):
        arguments = {}
    if name == "scan_code":
        code = arguments.get("code", "")
        findings = scan_source("<snippet>", code if isinstance(code, str) else "")
        return json.dumps([f.to_dict() for f in findings], indent=2)
    if name == "scan_path":
        path = arguments.get("path", "")
        if not isinstance(path, str) or not path:
            return json.dumps({"error": "path must be a non-empty string"})
        findings = scan_path(Path(path))
        return json.dumps([f.to_dict() for f in findings], indent=2)
    if name == "explain_rule":
        rule = str(arguments.get("rule", "")).upper()
        meta = RULES.get(rule)
        return json.dumps({rule: meta}, indent=2) if meta else f"Unknown rule {rule}"
    if name == "list_rules":
        return json.dumps(RULES, indent=2)
    return f"Unknown tool {name}"


def handle(request: dict) -> dict | None:
    if not isinstance(request, dict):
        return None
    method = request.get("method", "")
    if not isinstance(method, str):
        method = ""
    request_id = request.get("id")
    if method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "futurecut", "version": __version__},
        }
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = request.get("params", {})
        if not isinstance(params, dict):
            params = {}
        text = call_tool(str(params.get("name", "")), params.get("arguments", {}))
        result = {"content": [{"type": "text", "text": text}]}
    elif method.startswith("notifications/"):
        return None
    else:
        return {
            "jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def serve() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            response = handle(json.loads(line))
        except Exception:
            continue
        if response is not None:
            print(json.dumps(response), flush=True)
    return 0
