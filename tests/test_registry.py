from typing import Annotated

from pydantic import Field

from agentkit.harness.registry import ToolRegistry


def make_registry() -> ToolRegistry:
    reg = ToolRegistry()

    @reg.tool(read_only=True)
    def add(
        a: Annotated[int, Field(description="first")],
        b: Annotated[int, Field(description="second")] = 1,
    ) -> int:
        """Add two integers.

        Longer explanation that must not appear in the description.
        """
        return a + b

    @reg.tool()
    def boom() -> str:
        """Always fails."""
        raise RuntimeError("kaboom")

    return reg


def test_schema_generation():
    reg = make_registry()
    spec = reg.specs(["add"])[0]
    assert spec.name == "add"
    assert spec.description == "Add two integers."
    assert spec.read_only is True
    params = spec.parameters
    assert params["type"] == "object"
    assert params["additionalProperties"] is False
    assert params["required"] == ["a"]
    assert params["properties"]["a"] == {"type": "integer", "description": "first"}
    assert params["properties"]["b"]["default"] == 1


def test_call_validates_and_coerces():
    reg = make_registry()
    assert reg.call("add", {"a": 2, "b": 3}).content == "5"
    assert reg.call("add", {"a": "4"}).content == "5"  # default b=1, "4" coerced
    res = reg.call("add", {"a": "x"})
    assert res.is_error and "Invalid arguments" in res.content


def test_unknown_tool_and_exceptions_are_errors():
    reg = make_registry()
    res = reg.call("nope", {})
    assert res.is_error and "Unknown tool" in res.content
    res = reg.call("boom", {})
    assert res.is_error and "RuntimeError: kaboom" in res.content


def test_unknown_spec_name_raises():
    reg = make_registry()
    try:
        reg.specs(["missing"])
    except KeyError as e:
        assert "missing" in str(e)
    else:
        raise AssertionError("expected KeyError")
