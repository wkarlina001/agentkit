from types import SimpleNamespace

from agentkit.config import ModelProfile
from agentkit.llm.base import Capabilities, Message, Response, Usage
from agentkit.llm.openai_compat import OpenAICompatProvider
from agentkit.watch.research import ResearchResult, ResearchSource, plan_queries, write_brief


class FakeProvider:
    name = "fake"
    model = "fake-1"

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.capabilities = Capabilities(native_tools=True, context_window=16384)

    def complete(self, *, system: str, messages: list[Message], tools=None, max_tokens=None, effort=None, json_schema=None):
        self.calls.append({"system": system, "user": messages[-1].content, "effort": effort})
        return Response(text=self.replies.pop(0), tool_calls=[], usage=Usage(input_tokens=50, output_tokens=10), stop_reason="end_turn")


def test_plan_queries_parses_and_falls_back():
    p = FakeProvider(['["llm air traffic control", "ATC speech recognition LLM", "llm air traffic control"]', "nonsense"])
    q, _ = plan_queries("How are LLMs used in ATC?", p)
    assert q == ["llm air traffic control", "ATC speech recognition LLM"]
    q2, _ = plan_queries("How are LLMs used in ATC?", p)
    assert q2 == ["How are LLMs used in ATC?"]


def test_write_brief_checks_citations_and_renders():
    sources = [
        ResearchSource(n=1, title="Paper A", url="https://a", kind="arxiv", excerpt="A says X.", published="2026-12-01"),
        ResearchSource(n=2, title="Post B", url="https://b", kind="web", excerpt="B says Y."),
    ]
    p = FakeProvider(["## Summary\nX holds [1][7]. Y too [2].\n## Findings\n- X [1]\n## Confidence and gaps\nThin."])
    text, cited, dropped, usage = write_brief("Q?", sources, p, profile_text="aviation DS")
    assert cited == [1, 2] and dropped == [7] and "[7]" not in text
    assert "aviation DS" in p.calls[0]["system"] and "[2] Post B (web)" in p.calls[0]["user"]
    res = ResearchResult(question="Q?", text=text, sources=sources, cited=cited, dropped=dropped, queries=["q1"], usage=usage, seconds=1.0, notes=["n"])
    md = res.markdown()
    assert md.startswith("# Research brief: Q?") and "- [1] [Paper A](https://a) — arxiv, 2026-12-01" in md and "_Notes: n_" in md


def _fake_openai_client(record: dict):
    def create(**kwargs):
        record.update(kwargs)
        msg = SimpleNamespace(content="pong", tool_calls=None, model_dump=lambda **_: {"role": "assistant", "content": "pong"})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1),
            model="qwen3:4b",
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_openai_compat_sends_reasoning_effort_only_when_set():
    record: dict = {}
    prof = ModelProfile(name="p", provider="openai_compat", model="qwen3:4b", base_url="http://localhost:11434/v1")
    provider = OpenAICompatProvider(prof, client=_fake_openai_client(record))
    provider.complete(system="s", messages=[Message(role="user", content="hi")])
    assert "reasoning_effort" not in record

    provider.complete(system="s", messages=[Message(role="user", content="hi")], effort="none")
    assert record["reasoning_effort"] == "none"

    prof2 = ModelProfile(name="p2", provider="openai_compat", model="qwen3:4b", base_url="http://x", effort="low")
    provider2 = OpenAICompatProvider(prof2, client=_fake_openai_client(record))
    resp = provider2.complete(system="s", messages=[Message(role="user", content="hi")])
    assert record["reasoning_effort"] == "low" and resp.text == "pong" and resp.usage.input_tokens == 3

    schema = {"title": "t", "type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
    provider2.complete(system="s", messages=[Message(role="user", content="hi")], json_schema=schema)
    assert record["response_format"] == {"type": "json_schema", "json_schema": {"name": "t", "schema": schema}}
