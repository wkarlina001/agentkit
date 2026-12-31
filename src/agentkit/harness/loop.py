"""The agent loop.

Provider-agnostic: call the model, run the tools it asked for, append the
results, repeat until it answers or a budget trips. History is append-only,
which also keeps Anthropic's preserved-thinking check happy.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from ..config import AgentConfig
from ..llm.base import Message, Provider, ToolCall, ToolSpec, Usage
from ..llm.text_tool_parser import parse_tool_calls, render_tool_instructions
from .registry import ToolRegistry, ToolResult
from .runlog import RunLog

EventHandler = Callable[[str, dict], None]
Confirmer = Callable[[ToolCall], bool]


@dataclass
class RunResult:
    text: str
    messages: list[Message]
    steps: int
    usage: Usage
    stop_reason: str
    cost_usd: float = 0.0
    tool_calls: list[ToolCall] = field(default_factory=list)


def build_system_prompt(agent: AgentConfig, memory_profile: str, text_tools: list[ToolSpec] | None) -> str:
    parts = [agent.system]
    if memory_profile:
        parts.append("## About the user\n" + memory_profile)
    if text_tools:
        parts.append(render_tool_instructions(text_tools))
    return "\n\n".join(parts)


def run_agent(
    agent: AgentConfig,
    provider: Provider,
    registry: ToolRegistry,
    user_input: str,
    *,
    history: list[Message] | None = None,
    memory_profile: str = "",
    confirm: Confirmer | None = None,
    run_log: RunLog | None = None,
    on_event: EventHandler | None = None,
    max_wall_seconds: float = 600.0,
) -> RunResult:
    emit = on_event or (lambda kind, payload: None)
    log = run_log.write if run_log else (lambda kind, **payload: None)

    tools = registry.specs(registry.resolve(agent.tools)) if agent.tools else []
    native = provider.capabilities.native_tools
    system = build_system_prompt(agent, memory_profile, tools if (tools and not native) else None)

    messages: list[Message] = [*(history or []), Message(role="user", content=user_input)]
    total = Usage()
    all_calls: list[ToolCall] = []
    started = time.monotonic()
    stop_reason = "max_steps"
    steps = 0

    log("request", user_input=user_input, tools=[t.name for t in tools], native_tools=native)

    for step in range(1, agent.max_steps + 1):
        steps = step
        if time.monotonic() - started > max_wall_seconds:
            stop_reason = "timeout"
            break

        resp = provider.complete(system=system, messages=messages, tools=tools if (tools and native) else None)
        total.add(resp.usage)
        log(
            "response",
            step=step,
            model=resp.model,
            stop_reason=resp.stop_reason,
            text=resp.text,
            tool_calls=[{"id": c.id, "name": c.name, "args": c.args} for c in resp.tool_calls],
            usage=resp.usage.as_dict(),
        )

        if native:
            text, calls = resp.text, resp.tool_calls
            assistant = Message(role="assistant", content=text, tool_calls=calls, raw=resp.raw)
        else:
            text, calls = parse_tool_calls(resp.text) if tools else (resp.text, [])
            # Keep the raw text so the model sees exactly what it wrote last turn.
            assistant = Message(role="assistant", content=resp.text, raw=resp.raw)
        messages.append(assistant)
        emit("assistant", {"step": step, "text": text, "tool_calls": calls, "stop_reason": resp.stop_reason})

        if not calls:
            stop_reason = resp.stop_reason
            break

        all_calls.extend(calls)
        results = _execute(calls, registry, agent, confirm, emit, log)

        if native:
            for call, res in zip(calls, results):
                messages.append(
                    Message(role="tool", content=res.content, tool_call_id=call.id, name=call.name, is_error=res.is_error)
                )
        else:
            blocks = [
                f"[tool result: {call.name}]{' (error)' if res.is_error else ''}\n{res.content}"
                for call, res in zip(calls, results)
            ]
            messages.append(Message(role="user", content="\n\n".join(blocks)))
        stop_reason = "tool_use"

    final_text = next((m.content for m in reversed(messages) if m.role == "assistant"), "")
    if not native and tools:
        final_text, _ = parse_tool_calls(final_text)
    cost = provider.capabilities.estimate_cost(total)
    log("done", steps=steps, stop_reason=stop_reason, usage=total.as_dict(), cost_usd=round(cost, 6))
    return RunResult(
        text=final_text,
        messages=messages,
        steps=steps,
        usage=total,
        stop_reason=stop_reason,
        cost_usd=cost,
        tool_calls=all_calls,
    )


# ---------------------------------------------------------------- tool execution


def needs_confirmation(agent: AgentConfig, spec: ToolSpec | None) -> bool:
    """The tool's own flag, overridden per agent by `auto_approve` (never ask) and `confirm` (always ask)."""
    if spec is None:
        return False
    if spec.name in agent.auto_approve:
        return False
    return spec.requires_confirmation or spec.name in agent.confirm


def _execute(
    calls: list[ToolCall],
    registry: ToolRegistry,
    agent: AgentConfig,
    confirm: Confirmer | None,
    emit: EventHandler,
    log: Callable[..., None],
) -> list[ToolResult]:
    """Run tool calls. Read-only tools run concurrently; the rest run in order."""

    def run_one(call: ToolCall) -> ToolResult:
        registered = registry.get(call.name)
        spec = registered.spec if registered else None
        emit("tool_call", {"call": call})
        log("tool_call", id=call.id, name=call.name, args=call.args)
        if needs_confirmation(agent, spec):
            if confirm is None:
                res = ToolResult(
                    "Tool requires confirmation and no approver is available (unattended run). "
                    "Explain what you would do instead.",
                    is_error=True,
                )
            elif not confirm(call):
                res = ToolResult("User declined this tool call. Do not retry it; ask what to do instead.")
            else:
                res = registry.call(call.name, call.args)
        else:
            res = registry.call(call.name, call.args)
        emit("tool_result", {"call": call, "result": res})
        log("tool_result", id=call.id, name=call.name, is_error=res.is_error, content=res.content[:4000])
        return res

    results: list[ToolResult | None] = [None] * len(calls)
    parallel = [
        i
        for i, c in enumerate(calls)
        if (r := registry.get(c.name)) and r.spec.read_only and not needs_confirmation(agent, r.spec)
    ]
    if len(parallel) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(parallel))) as pool:
            for i, res in zip(parallel, pool.map(lambda i: run_one(calls[i]), parallel)):
                results[i] = res
    for i, call in enumerate(calls):
        if results[i] is None:
            results[i] = run_one(call)
    return [r for r in results if r is not None]
