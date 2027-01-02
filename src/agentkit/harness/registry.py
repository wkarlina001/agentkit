"""Tool registry: plain Python functions become JSON-schema tools.

Argument types and descriptions come from the signature; use
`Annotated[str, Field(description=...)]` for per-parameter descriptions.
The first paragraph of the docstring is the tool description.
"""

from __future__ import annotations

import fnmatch
import inspect
import json
import typing
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError, create_model

from ..llm.base import ToolSpec


@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    blocked: bool = False  # not executed: refused by a confirmation gate or the untrusted-content policy


@dataclass
class RegisteredTool:
    spec: ToolSpec
    fn: Callable[..., Any]
    args_model: type[BaseModel] | None  # None: arguments are passed through as given (MCP tools)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    # -- registration -------------------------------------------------------

    def register(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        read_only: bool = False,
        requires_confirmation: bool = False,
        untrusted: bool = False,
    ) -> RegisteredTool:
        tool_name = name or fn.__name__
        if tool_name in self._tools:
            raise ValueError(f"tool '{tool_name}' is already registered")
        args_model, schema = _schema_from_signature(fn, tool_name)
        spec = ToolSpec(
            name=tool_name,
            description=_description(fn),
            parameters=schema,
            read_only=read_only,
            requires_confirmation=requires_confirmation,
            untrusted=untrusted,
        )
        registered = RegisteredTool(spec=spec, fn=fn, args_model=args_model)
        self._tools[tool_name] = registered
        return registered

    def tool(
        self,
        name: str | None = None,
        *,
        read_only: bool = False,
        requires_confirmation: bool = False,
        untrusted: bool = False,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator form of `register`. Returns the original function unchanged."""

        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.register(fn, name=name, read_only=read_only, requires_confirmation=requires_confirmation, untrusted=untrusted)
            return fn

        return deco

    def register_raw(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        fn: Callable[..., Any],
        read_only: bool = False,
        requires_confirmation: bool = False,
        untrusted: bool = False,
    ) -> RegisteredTool:
        """Register a tool whose JSON schema is already known (an MCP tool, for example).

        `fn` is called with the model's arguments as keyword arguments, unvalidated.
        """
        if name in self._tools:
            raise ValueError(f"tool '{name}' is already registered")
        schema = dict(parameters or {})
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        spec = ToolSpec(
            name=name,
            description=description or name,
            parameters=schema,
            read_only=read_only,
            requires_confirmation=requires_confirmation,
            untrusted=untrusted,
        )
        registered = RegisteredTool(spec=spec, fn=fn, args_model=None)
        self._tools[name] = registered
        return registered

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    # -- lookup -------------------------------------------------------------

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def resolve(self, patterns: Iterable[str]) -> list[str]:
        """Expand tool names and globs ('github_*') into registered names, in order, without duplicates.

        A literal name that is not registered raises KeyError. A glob that matches nothing is
        skipped, so an agent still runs when an optional MCP server is down.
        """
        out: list[str] = []
        for pat in patterns:
            if any(ch in pat for ch in "*?["):
                matches = sorted(n for n in self._tools if fnmatch.fnmatchcase(n, pat))
            elif pat in self._tools:
                matches = [pat]
            else:
                raise KeyError(f"unknown tool '{pat}'. Registered: {', '.join(self.names()) or 'none'}")
            out.extend(m for m in matches if m not in out)
        return out

    def specs(self, names: Iterable[str] | None = None) -> list[ToolSpec]:
        """Specs for the given tool names (all tools when None). Unknown names raise."""
        if names is None:
            return [t.spec for t in self._tools.values()]
        out: list[ToolSpec] = []
        for n in names:
            t = self._tools.get(n)
            if t is None:
                raise KeyError(f"unknown tool '{n}'. Registered: {', '.join(self.names()) or 'none'}")
            out.append(t.spec)
        return out

    # -- execution ----------------------------------------------------------

    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        t = self._tools.get(name)
        if t is None:
            return ToolResult(f"Unknown tool '{name}'. Available: {', '.join(self.names())}", is_error=True)
        if not isinstance(args, dict):
            return ToolResult(f"Invalid arguments for {name}: expected an object, got {type(args).__name__}", is_error=True)
        if t.args_model is None:
            kwargs = dict(args)
        else:
            try:
                kwargs = t.args_model(**args).model_dump()
            except ValidationError as e:
                return ToolResult(f"Invalid arguments for {name}: {e}", is_error=True)
            except TypeError as e:
                return ToolResult(f"Invalid arguments for {name}: {e}", is_error=True)
        try:
            result = t.fn(**kwargs)
        except Exception as e:  # noqa: BLE001 - the model must see tool failures
            return ToolResult(f"{type(e).__name__}: {e}", is_error=True)
        return ToolResult(_to_text(result))


# ---------------------------------------------------------------- helpers


def _description(fn: Callable[..., Any]) -> str:
    doc = inspect.getdoc(fn) or ""
    first_para = doc.split("\n\n", 1)[0].strip()
    return first_para or fn.__name__


def _schema_from_signature(fn: Callable[..., Any], tool_name: str) -> tuple[type[BaseModel], dict[str, Any]]:
    sig = inspect.signature(fn)
    hints = typing.get_type_hints(fn, include_extras=True)
    fields: dict[str, Any] = {}
    for param in sig.parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        annotation = hints.get(param.name, str)
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[param.name] = (annotation, default)
    model: type[BaseModel] = create_model(f"{tool_name}_args", **fields)  # type: ignore[call-overload]
    schema = model.model_json_schema()
    schema.pop("title", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    schema["additionalProperties"] = False
    return model, schema


def _to_text(result: Any) -> str:
    if result is None:
        return "ok"
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, ensure_ascii=False, default=str, indent=None)
    except (TypeError, ValueError):
        return str(result)


# A process-wide registry that tool modules register into on import.
default_registry = ToolRegistry()
tool = default_registry.tool
