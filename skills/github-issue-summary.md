---
name: github-issue-summary
description: Reading and summarising a GitHub issue or pull request with the read-only GitHub tools.
agents: [task-runner]
tags: [github]
---
# Summarise a GitHub issue or pull request

1. Identify owner, repo and number from the request or URL. If the user gave only a topic,
   use `github_search_issues` with a query such as `repo:owner/name is:issue <words>` and
   pick the best match, saying which one you chose.
2. Issue: `github_issue_read` with method `get` for the body, then method `get_comments`
   when the comments are likely to matter (more than two comments, or the question is about
   the resolution). Pull request: `github_pull_request_read` with method `get`, then
   `get_files` when the question concerns what changed.
3. Extract: title, author, state, dates, labels; the problem in one sentence; the proposed
   or accepted fix; open questions; linked issues or PRs.
4. Answer in this shape: one-line status, then "Problem", "Resolution so far", "Open", each
   one to three bullets, then the URL. Quote exact error messages or version numbers from the
   text rather than paraphrasing them.

Do not speculate about unlisted comments or code you did not fetch. If a tool returns an
error (rate limit, not found), say so and ask whether to try another method.
