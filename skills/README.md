# Skills

A skill is a procedure for a kind of task the agents see often, written once so a small model
does not have to work it out each time. Each file is Markdown with a YAML front matter block:

```markdown
---
name: adsb-flight-data
description: Cleaning and deriving fields from ADS-B trajectory data.
agents: [dataset-firstlook, task-runner]    # agent names or globs; ["*"] offers it to every agent
tags: [aviation, pandas]
---
# Title

Steps...
```

How it reaches the model: the agent's system prompt lists the name and description of every
skill that applies to it, and the `load_skill` tool returns the body on request. Agents are not
forced to load a skill; the prompt tells them to do so before a task the skill covers. You can
also attach skills from the agent side with `skills: [name-or-glob]` in `config/agents/*.yaml`.

Writing tips: keep a skill under about 60 lines, lead with the order of tool calls, name the
pitfalls that cost a wasted step (units, separators, time zones), and end with the shape of
the answer. `agentkit skills` lists them; `agentkit skills show <name>` prints one.
