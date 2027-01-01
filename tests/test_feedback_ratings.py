import yaml

from agentkit.evals.agents import load_suite
from agentkit.feedback import feedback_cases, rate_run
from agentkit.harness.context import open_episodes
from agentkit.harness.loop import RunResult
from agentkit.llm.base import ToolCall, Usage


def make_root(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "models.yaml").write_text("default_profile: p\nprofiles: {p: {provider: openai_compat, model: m, base_url: http://x}}\nrag: {data_dir: data}\n")
    return tmp_path


def result(text="There are six agent files.", tools=("list_dir",)):
    return RunResult(text=text, messages=[], steps=2, usage=Usage(), stop_reason="end_turn",
                     tool_calls=[ToolCall(id="1", name=t, args={"path": "config/agents"}) for t in tools])


def test_rate_run_marks_episode_and_writes_feedback_cases(tmp_path):
    root = make_root(tmp_path)
    msg = rate_run(root, "task-runner", "List the agent files in config/agents", result(), "good", note="exactly right", run_path="runs/d/x.jsonl", profile="p")
    assert msg.startswith("rated good") and "preferred in recall" in msg
    store = open_episodes(root, embed=False)
    ep = store.by_run("runs/d/x.jsonl")
    assert ep and ep.rating == 1 and ep.note == "exactly right" and ep.tool_names() == ["list_dir"]
    store.close()

    fb = root / "evals" / "task-runner" / "feedback.yaml"
    entries = yaml.safe_load(fb.read_text())
    assert len(entries) == 1 and entries[0]["rating"] == "good" and entries[0]["tools"] == ["list_dir"] and entries[0]["network"] is False
    # re-rating the same run replaces the entry; a bad rating is kept but is not a case
    rate_run(root, "task-runner", "List the agent files in config/agents", result(), "bad", note="missed one", run_path="runs/d/x.jsonl")
    entries = yaml.safe_load(fb.read_text())
    assert len(entries) == 1 and entries[0]["rating"] == "bad" and entries[0]["note"] == "missed one"
    assert feedback_cases(root, "task-runner") == []
    store = open_episodes(root, embed=False)
    assert store.by_run("runs/d/x.jsonl").rating == -1 and store.recall("task-runner", "List the agent files in config/agents") == []
    store.close()

    # a good rating on a GitHub turn is a network case
    rate_run(root, "task-runner", "Summarise issue 12 in octo/repo", result(text="Issue 12 is about...", tools=("github_issue_read",)), "good", run_path="runs/d/y.jsonl")
    cases = feedback_cases(root, "task-runner")
    assert len(cases) == 1 and cases[0]["network"] is True and cases[0]["expect_tools"] == ["github_issue_read"] and cases[0]["auto_approve"] is True

    # load_suite merges good feedback turns into the suite
    (root / "evals" / "task-runner" / "cases.yaml").write_text("agent: task-runner\ncases:\n  - name: hand\n    input: hi there\n")
    suite = load_suite(root / "evals" / "task-runner" / "cases.yaml", "task-runner")
    assert [c.origin for c in suite.cases] == ["cases", "feedback"] and suite.cases[1].expect_tools == ["github_issue_read"] and suite.cases[1].network
