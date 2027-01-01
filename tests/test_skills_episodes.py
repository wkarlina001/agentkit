import json
from pathlib import Path

from agentkit.config import AgentConfig
from agentkit.harness.context import finish_run, prepare_run, run_failed, run_with_escalation
from agentkit.harness.episodes import Episode, EpisodeStore, episode_from_log, episode_from_result, render_episodes, worth_recording
from agentkit.harness.loop import RunResult
from agentkit.llm.base import ToolCall, Usage
from agentkit.skills import load_skills, parse_skill, render_skills_index, skills_for

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------- skills


def test_parse_skill_frontmatter_and_matching(tmp_path):
    p = tmp_path / "x.md"
    p.write_text("---\nname: adsb\ndescription: ADS-B cleaning.\nagents: [dataset-*]\ntags: aviation\n---\n# ADS-B\n\nStep 1.\n")
    s = parse_skill(p)
    assert s.name == "adsb" and s.description == "ADS-B cleaning." and s.agents == ["dataset-*"] and s.tags == ["aviation"]
    assert s.body.startswith("# ADS-B") and "Step 1." in s.body
    assert s.applies_to(AgentConfig(name="dataset-firstlook", system="x"))
    assert not s.applies_to(AgentConfig(name="assistant", system="x"))
    assert s.applies_to(AgentConfig(name="assistant", system="x", skills=["ad*"]))  # attached from the agent side
    bare = tmp_path / "bare.md"
    bare.write_text("# Title\n\nFirst line is the description.\n")
    b = parse_skill(bare)
    assert b.name == "bare" and b.description == "First line is the description." and b.agents == ["*"]
    index = render_skills_index([s, b])
    assert index.startswith("## Skills") and "- adsb: ADS-B cleaning." in index and "load_skill(name)" in index
    assert render_skills_index([]) == ""


def test_repo_skills_load_and_target_real_agents():
    skills = load_skills(REPO)
    names = {s.name for s in skills}
    assert {"dataset-firstlook", "adsb-flight-data", "github-issue-summary", "paper-questions"} <= names
    assert "README" not in names and "readme" not in names
    firstlook = skills_for(AgentConfig(name="dataset-firstlook", system="x"), skills)
    assert {s.name for s in firstlook} == {"dataset-firstlook", "adsb-flight-data"}
    assert skills_for(AgentConfig(name="assistant", system="x"), skills) == []


def test_load_skill_tool_returns_body(monkeypatch):
    monkeypatch.setenv("AGENTKIT_HOME", str(REPO))
    import agentkit.tools  # noqa: F401
    from agentkit.harness.registry import default_registry

    res = default_registry.call("load_skill", {"name": "adsb-flight-data"})
    assert not res.is_error and res.content.startswith("# Skill: adsb-flight-data") and "haversine" in res.content
    res = default_registry.call("load_skill", {"name": "nope"})
    assert "Unknown skill" in res.content and "adsb-flight-data" in res.content


# -------------------------------------------------------------------- episodes


def make_result(text="Done. The file has 612 rows.", tools=("profile_dataset",), stop="end_turn", steps=2):
    calls = [ToolCall(id=f"c{i}", name=t, args={"path": "/data/flights.csv", "x": "y" * 200}) for i, t in enumerate(tools)]
    return RunResult(text=text, messages=[], steps=steps, usage=Usage(), stop_reason=stop, tool_calls=calls)


def test_episode_store_recall_rating_and_rendering(tmp_path):
    store = EpisodeStore(tmp_path / "episodes.sqlite")
    assert store.count() == 0
    a = episode_from_result("dataset-firstlook", "local-agent", "Profile evals/data/flights.csv and name the leakage suspects", make_result(), "runs/a.jsonl")
    b = episode_from_result("dataset-firstlook", "local-agent", "Profile the passengers parquet file and list constant columns", make_result(text="Two constant columns."), "runs/b.jsonl")
    c = episode_from_result("task-runner", "local-agent", "Profile evals/data/flights.csv please", make_result(), "runs/c.jsonl")
    assert a and b and c and a.tools[0]["args"]["x"].endswith("…") and len(a.tools[0]["args"]["x"]) == 80
    for ep in (a, b, c):
        store.add(ep)
    assert store.count() == 3 and store.count("task-runner") == 1

    hits = store.recall("dataset-firstlook", "Please profile data/other_flights.csv for leakage")
    assert [h.run_path for h in hits] == ["runs/a.jsonl"]  # same agent, shared words; the task-runner one is excluded
    assert store.recall("dataset-firstlook", "what is the weather") == []
    assert store.recall("dataset-firstlook", "") == []

    # a bad rating removes an episode from recall; a good one floats it up
    assert store.rate(a.id[:6], -1, "wrong separator") is not None
    assert store.recall("dataset-firstlook", "Profile flights.csv leakage suspects") == []
    store.rate(a.id, 1)
    store.rate(b.id, 1, "nice")
    hits = store.recall("dataset-firstlook", "Profile the flights file: leakage and constant columns", k=2)
    assert len(hits) == 2 and all(h.rating == 1 for h in hits)
    text = render_episodes(hits)
    assert text.startswith("## Similar requests you handled before") and "profile_dataset(path='/data/flights.csv'" in text and "[user rated good]" in text
    assert store.by_run("runs/b.jsonl").note == "nice" and store.rate("zzz", 1) is None
    assert store.clear("task-runner") == 1 and store.count() == 2 and store.clear() == 2
    store.close()


def test_duplicate_requests_keep_one_unrated_episode(tmp_path):
    store = EpisodeStore(tmp_path / "e.sqlite")
    for i in range(3):
        store.add(episode_from_result("a", "p", "Profile the flights dataset please", make_result(text=f"Result number {i} is here."), f"runs/{i}.jsonl"))
    assert store.count() == 1 and store.recent(5)[0].run_path == "runs/2.jsonl"
    rated = episode_from_result("a", "p", "Profile the flights dataset please", make_result(text="The rated one, very good."), "runs/r.jsonl")
    rated.rating = 1
    store.add(rated)
    store.add(episode_from_result("a", "p", "Profile the flights dataset please", make_result(text="Another unrated result."), "runs/3.jsonl"))
    assert store.count() == 2  # the rated copy survives alongside one unrated copy
    hits = store.recall("a", "Profile the flights dataset")
    assert len(hits) == 1 and hits[0].rating == 1  # one per distinct request, the good one
    store.close()


def test_worth_recording_rules():
    from agentkit.harness.episodes import looks_like_reasoning

    assert looks_like_reasoning("Okay, let's see. The user wants to know the target.")
    assert looks_like_reasoning("The user is asking about leakage. First, I need to")
    assert not looks_like_reasoning("- **Likely target**: `is_delayed`")
    assert not worth_recording("Profile the flights dataset", "Okay, let me go through the user's query again. They want...", "end_turn")
    assert worth_recording("Profile the flights dataset", "Here are the results of the profile.", "end_turn")
    assert not worth_recording("hi", "Hello! How can I help you today?", "end_turn")
    assert not worth_recording("/good", "x" * 50, "end_turn")
    assert not worth_recording("Profile the flights dataset", "x" * 50, "max_steps")
    assert episode_from_result("a", "p", "Profile the flights dataset", make_result(text="ok")) is None


def test_episode_from_log_reads_chat_and_eval_logs(tmp_path):
    root = tmp_path
    day = root / "runs" / "2027-01-01"
    day.mkdir(parents=True)

    def write(name, records):
        p = day / name
        p.write_text("\n".join(json.dumps(r) for r in records) + "\n")
        return p

    chat = write("task-runner-1.jsonl", [
        {"kind": "start", "agent": "task-runner", "profile": "local-agent", "ts": "2027-01-01T10:00:00+00:00"},
        {"kind": "request", "user_input": "List the YAML files in config/agents"},
        {"kind": "response", "step": 1, "text": "", "tool_calls": [{"id": "1", "name": "list_dir", "args": {"path": "config/agents"}}]},
        {"kind": "tool_call", "id": "1", "name": "list_dir", "args": {"path": "config/agents"}},
        {"kind": "tool_result", "id": "1", "name": "list_dir", "is_error": False, "content": "a.yaml"},
        {"kind": "response", "step": 2, "text": "There are six YAML files: assistant, ...", "tool_calls": []},
        {"kind": "done", "steps": 2, "stop_reason": "end_turn"},
    ])
    ep = episode_from_log(chat, root)
    assert ep and ep.agent == "task-runner" and ep.tools == [{"name": "list_dir", "args": {"path": "config/agents"}}] and ep.steps == 2
    assert ep.run_path == "runs/2027-01-01/task-runner-1.jsonl" and ep.ts.startswith("2027-01-01") and ep.answer.startswith("There are six")

    failed_eval = write("eval-assistant-2.jsonl", [
        {"kind": "start", "agent": "eval-assistant", "profile": "local-small"},
        {"kind": "case", "name": "ping-tool", "input": "Call ping with hello and report what it returned"},
        {"kind": "request", "user_input": "Call ping with hello and report what it returned"},
        {"kind": "response", "step": 1, "text": "I cannot do that right now, sorry about it.", "tool_calls": []},
        {"kind": "done", "steps": 1, "stop_reason": "end_turn"},
        {"kind": "checks", "passed": False, "checks": {"tools": False}},
    ])
    assert episode_from_log(failed_eval, root) is None
    passed_eval = write("eval-assistant-3.jsonl", [
        {"kind": "start", "agent": "eval-assistant", "profile": "local-small"},
        {"kind": "request", "user_input": "Call ping with hello and report what it returned"},
        {"kind": "tool_call", "id": "1", "name": "ping", "args": {"message": "hello"}},
        {"kind": "tool_result", "id": "1", "name": "ping", "is_error": False, "content": "ping ok"},
        {"kind": "response", "step": 2, "text": "ping returned: ping ok: hello @ now", "tool_calls": []},
        {"kind": "done", "steps": 2, "stop_reason": "end_turn"},
        {"kind": "checks", "passed": True, "checks": {"tools": True}},
    ])
    ep2 = episode_from_log(passed_eval, root)
    assert ep2 and ep2.agent == "assistant" and ep2.tool_names() == ["ping"]
    pipeline = write("field-watcher-4.jsonl", [{"kind": "start", "agent": "field-watcher", "profile": "x"}, {"kind": "request", "days": 3}, {"kind": "done", "path": None}])
    assert episode_from_log(pipeline, root) is None


# ------------------------------------------------------------ prepare / finish


def test_prepare_and_finish_run_wire_skills_and_episodes(tmp_path):
    root = tmp_path
    (root / "config").mkdir()
    (root / "config" / "models.yaml").write_text("default_profile: p\nprofiles: {p: {provider: openai_compat, model: m, base_url: http://x}}\nrag: {data_dir: data}\n")
    (root / "skills").mkdir()
    (root / "skills" / "howto.md").write_text("---\nname: howto\ndescription: How to do it.\nagents: [runner]\n---\nDo this.\n")
    agent = AgentConfig(name="runner", system="x", tools=["ping"])
    prep = prepare_run(root, agent, "Do the thing with the file")
    assert prep.skills == ["howto"] and prep.agent.tools == ["ping", "load_skill"] and "- howto: How to do it." in prep.extra_system
    assert prep.episodes == [] and prep.summary() == "skills=howto"

    ep = finish_run(root, agent, "Do the thing with the file", make_result(text="Did the thing with the file."), profile="p", run_path="runs/x.jsonl")
    assert ep is not None and (root / "data" / "episodes.sqlite").exists()
    prep2 = prepare_run(root, agent, "Do the thing with another file")
    assert [e.run_path for e in prep2.episodes] == ["runs/x.jsonl"] and "## Similar requests" in prep2.extra_system and prep2.summary() == "skills=howto recalled=1"
    # recall off (evals) and a failed eval case are not recorded
    assert prepare_run(root, agent, "Do the thing with another file", recall=False).episodes == []
    assert finish_run(root, agent, "Do the thing with a third file", make_result(text="Did it again, third file."), profile="p", ok=False) is None
    good = finish_run(root, agent, "Do the thing with a third file", make_result(text="Did it again, third file."), profile="p", ok=True)
    assert good is not None and good.rating == 1
    no_mem = AgentConfig(name="runner", system="x", tools=["ping"], episodes=False)
    assert finish_run(root, no_mem, "Do the thing again please", make_result(text="Done the thing again."), profile="p") is None
    assert prepare_run(root, no_mem, "Do the thing with the file").episodes == []


# ------------------------------------------------------------------ escalation


def test_run_failed_and_escalation():
    ok = RunResult(text="fine", messages=[], steps=1, usage=Usage(), stop_reason="end_turn")
    assert run_failed(ok) == ""
    assert run_failed(RunResult(text="", messages=[], steps=1, usage=Usage(), stop_reason="end_turn")) == "empty answer"
    assert run_failed(RunResult(text="x", messages=[], steps=8, usage=Usage(), stop_reason="max_steps")) == "stopped on max_steps"
    bad = RunResult(text="x", messages=[], steps=2, usage=Usage(), stop_reason="end_turn", verified=False, verify_problems=["no tool ran"])
    assert run_failed(bad).startswith("verification failed: no tool ran")

    agent = AgentConfig(name="a", system="x", escalate_to="big")
    seen = []

    def run(provider, cfg):
        seen.append(provider)
        return bad if provider == "small" else RunResult(text="better", messages=[], steps=3, usage=Usage(input_tokens=5), stop_reason="end_turn")

    events = []
    result, used = run_with_escalation(run, agent, "small", escalate_provider=lambda name: f"provider:{name}", on_escalate=lambda n, w: events.append((n, w)))
    assert result.text == "better" and used == "big" and seen == ["small", "provider:big"] and events[0][0] == "big"
    # no escalate_to: the first result stands
    result, used = run_with_escalation(run, AgentConfig(name="a", system="x"), "small", escalate_provider=lambda name: name)
    assert result is bad and used == ""
    # stronger provider unavailable: keep the first answer
    def boom(name):
        raise RuntimeError("no such profile")
    result, used = run_with_escalation(run, agent, "small", escalate_provider=boom)
    assert result is bad and used == ""
