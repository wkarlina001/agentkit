"""MCP server over stdio: the suite's agents, document search and notes as tools, notes and
digests as resources. Claude Code, Claude Desktop and Cursor connect with one config line.

Own implementation of the small part of the protocol a tools-and-resources server needs
(newline-delimited JSON-RPC, protocol 2025-06-18), matching the client in agentkit.mcp.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, TextIO

from .. import __version__
from ..config import ConfigError
from .core import Services, log_stderr

PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "agentkit", "version": __version__}


def _schema(props: dict[str, dict[str, Any]], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required or []}


TOOLS: list[dict[str, Any]] = [
    {
        "name": "ask_docs",
        "description": "Answer a question from the user's indexed documents and notes, with checked citations.",
        "inputSchema": _schema(
            {
                "question": {"type": "string"},
                "doc": {"type": "string", "description": "Restrict to documents whose title or filename contains this"},
                "k": {"type": "integer", "minimum": 1, "maximum": 12, "description": "Passages to use"},
            },
            ["question"],
        ),
        "annotations": {"title": "Ask the documents", "readOnlyHint": True},
    },
    {
        "name": "search_docs",
        "description": "Return the most relevant passages from the indexed documents and notes, numbered.",
        "inputSchema": _schema(
            {"query": {"type": "string"}, "k": {"type": "integer", "minimum": 1, "maximum": 12}, "doc": {"type": "string"}}, ["query"]
        ),
        "annotations": {"title": "Search the documents", "readOnlyHint": True},
    },
    {
        "name": "list_docs",
        "description": "List the indexed documents with page counts.",
        "inputSchema": _schema({}),
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "run_agent",
        "description": "Send one message to a named agentkit agent (see list_agents) and return its reply.",
        "inputSchema": _schema({"agent": {"type": "string"}, "input": {"type": "string"}}, ["agent", "input"]),
        "annotations": {"title": "Run an agent", "readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "list_agents",
        "description": "List the agents with their descriptions and tools.",
        "inputSchema": _schema({}),
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "paper_note",
        "description": "Read a paper (arXiv link or id, PDF/article URL, local file) and write a structured note that later searches find.",
        "inputSchema": _schema({"source": {"type": "string"}, "tags": {"type": "string", "description": "Comma-separated"}}, ["source"]),
        "annotations": {"title": "Write a paper note", "readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "list_notes",
        "description": "List saved notes and paper notes, newest first.",
        "inputSchema": _schema(
            {"since": {"type": "string", "description": "YYYY-MM-DD or YYYY-MM"}, "tag": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 200}}
        ),
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "research",
        "description": "Deep research: search the web and arXiv, read sources, return a cited brief (also saved under digests/research/).",
        "inputSchema": _schema({"question": {"type": "string"}, "max_sources": {"type": "integer", "minimum": 2, "maximum": 12}}, ["question"]),
        "annotations": {"title": "Research a question", "readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "remember",
        "description": "Store one durable fact about the user in memory/profile.md, which every agent reads.",
        "inputSchema": _schema({"fact": {"type": "string"}}, ["fact"]),
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
]


class McpServer:
    def __init__(self, services: Services):
        self.services = services
        self.initialized = False

    # ------------------------------------------------------------- dispatch

    def handle(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Return the response for a request, or None for a notification or a client response."""
        if "method" not in msg:
            return None  # a response to something we sent; we send nothing
        method = msg["method"]
        if "id" not in msg:
            if method == "notifications/initialized":
                self.initialized = True
            return None
        rid = msg["id"]
        params = msg.get("params") or {}
        try:
            if method == "initialize":
                result: Any = {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}, "resources": {}}, "serverInfo": SERVER_INFO}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                text, is_error = self.call_tool(str(params.get("name", "")), params.get("arguments") or {})
                result = {"content": [{"type": "text", "text": text}], "isError": is_error}
            elif method == "resources/list":
                result = {"resources": self.resources()}
            elif method == "resources/read":
                result = {"contents": [self.read_resource(str(params.get("uri", "")))]}
            elif method in ("prompts/list",):
                result = {"prompts": []}
            else:
                return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"method not found: {method}"}}
        except KeyError as e:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": f"invalid params: {e}"}}
        except Exception as e:  # noqa: BLE001 - one bad request must not kill the server
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"}}
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    # ---------------------------------------------------------------- tools

    def call_tool(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        s = self.services
        try:
            if name == "ask_docs":
                from ..rag.ask import render_answer

                ans = s.ask(str(args["question"]), doc=args.get("doc") or None, k=args.get("k"))
                return render_answer(ans), False
            if name == "search_docs":
                return s.search(str(args["query"]), k=int(args.get("k") or 6), doc=args.get("doc") or None), False
            if name == "list_docs":
                docs = s.documents()
                if not docs:
                    return "No documents indexed. Run: agentkit ingest <folder>", False
                return "\n".join(f"- {d['title']} ({Path(d['source']).name}, {d['n_pages']} pages)" for d in docs), False
            if name == "run_agent":
                res = s.run(str(args["agent"]), str(args["input"]), source="mcp")
                text = res.text or "(the agent returned no text)"
                if res.tool_calls:
                    text += "\n\n_tools used: " + ", ".join(dict.fromkeys(c.name for c in res.tool_calls)) + "_"
                return text, False
            if name == "list_agents":
                lines = []
                for n in s.agent_names():
                    a = s.agent(n)
                    lines.append(f"- {a.name}: {a.description or '(no description)'} · tools: {', '.join(a.tools) or 'none'}")
                return "\n".join(lines) or "no agents configured", False
            if name == "paper_note":
                tags = [t.strip() for t in str(args.get("tags") or "").split(",") if t.strip()]
                res = s.paper_note(str(args["source"]), tags)
                out = [f"saved {res.path.relative_to(s.root)}", f"title: {res.meta.title}", f"one line: {res.fields.get('one_line', '')}"]
                if res.indexed and res.indexed.status != "error":
                    out.append("indexed for search")
                out += [f"warning: {w}" for w in res.warnings]
                return "\n".join(out), False
            if name == "list_notes":
                infos = s.notes(since=args.get("since") or None, tag=args.get("tag") or None, limit=int(args.get("limit") or 30))
                if not infos:
                    return "No notes yet.", False
                return "\n".join(
                    f"- {n.date} · {n.kind} · {n.title}" + (f" [{', '.join(n.tags)}]" if n.tags else "") + (f"\n    {n.one_line}" if n.one_line else "")
                    for n in infos
                ), False
            if name == "research":
                res = s.research(str(args["question"]), max_sources=int(args.get("max_sources") or 6))
                return res.markdown(), False
            if name == "remember":
                return s.remember(str(args["fact"])), False
            return f"unknown tool: {name}", True
        except KeyError as e:
            return f"missing argument {e}", True
        except ConfigError as e:
            return str(e), True
        except Exception as e:  # noqa: BLE001
            log_stderr(traceback.format_exc())
            return f"{type(e).__name__}: {e}", True

    # ------------------------------------------------------------ resources

    def _resource_dirs(self) -> dict[str, Path]:
        return {"notes": self.services.root / "notes", "digests": self.services.root / "digests"}

    def resources(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for kind, folder in self._resource_dirs().items():
            if not folder.exists():
                continue
            for p in sorted(folder.rglob("*.md"), key=lambda q: q.name, reverse=True)[:200]:
                if p.name.startswith("."):
                    continue
                rel = p.relative_to(folder).as_posix()
                out.append({"uri": f"agentkit://{kind}/{rel}", "name": p.stem, "mimeType": "text/markdown"})
        return out

    def read_resource(self, uri: str) -> dict[str, Any]:
        prefix, _, rel = uri.partition("://")
        kind, _, path = rel.partition("/")
        folders = self._resource_dirs()
        if prefix != "agentkit" or kind not in folders or not path:
            raise KeyError(f"unknown resource {uri}")
        base = folders[kind].resolve()
        target = (base / path).resolve()
        if base not in target.parents or not target.is_file():
            raise KeyError(f"unknown resource {uri}")
        return {"uri": uri, "mimeType": "text/markdown", "text": target.read_text(encoding="utf-8", errors="replace")}


# ------------------------------------------------------------------ transport


def serve_stdio(server: McpServer, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
    """Read requests line by line, write responses. stdout is the wire, so prints go to stderr."""
    inp = stdin or sys.stdin
    wire = stdout or sys.stdout
    real_stdout, sys.stdout = sys.stdout, sys.stderr
    try:
        for line in inp:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                wire.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}) + "\n")
                wire.flush()
                continue
            if isinstance(msg, list):  # batch
                replies = [r for r in (server.handle(m) for m in msg if isinstance(m, dict)) if r]
                if replies:
                    wire.write(json.dumps(replies) + "\n")
                    wire.flush()
                continue
            if not isinstance(msg, dict):
                continue
            reply = server.handle(msg)
            if reply is not None:
                wire.write(json.dumps(reply, ensure_ascii=False) + "\n")
                wire.flush()
    finally:
        sys.stdout = real_stdout


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="agentkit serve mcp", description="agentkit as an MCP server over stdio")
    ap.add_argument("--root", type=Path, default=None, help="Project folder (default: AGENTKIT_HOME or the folder holding config/models.yaml)")
    ap.add_argument("--profile", "-p", default=None, help="Model profile for every agent")
    ap.add_argument("--yes", "-y", action="store_true", help="Approve gated tools (run_python, write_file, remember) without asking")
    ns = ap.parse_args(argv)
    services = Services.open(ns.root, profile=ns.profile, approve_all=ns.yes)
    info = services.describe()
    log_stderr(f"agentkit mcp server: root={info['root']} profile={info['default_profile']} model={info['model']} tools={len(TOOLS)}")
    serve_stdio(McpServer(services))


if __name__ == "__main__":
    main()
