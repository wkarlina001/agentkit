---
name: paper-questions
description: Answering questions about an indexed paper with page-cited evidence.
agents: [doc-qa, paper-notes]
tags: [papers, rag]
---
# Answering a question about a paper

1. If the question names a paper or a topic, `query_docs` with the question itself; look at
   which documents and pages the passages come from. If the user did not name a document
   and the hits spread over several, say which documents you found and ask, or answer per
   document.
2. For "what method", "how did they evaluate", "what data", the passage is rarely enough:
   `read_pages` for the page of the best hit and the next one. Methods sit after the
   introduction; results and tables near the end; limitations in the discussion.
3. Separate what the paper claims from what it shows: a number in the abstract is a claim,
   the same number in a results table with its baseline is evidence. Prefer the table.
4. Cite every statement with `[doc p.N]` markers from passages you actually retrieved or
   read. When the paper does not answer the question, say so instead of filling the gap from
   general knowledge, and say what it does say that comes closest.

Answer shape: the direct answer in one or two sentences, then the evidence as bullets with
page citations, then "Not in the paper" when something asked for is missing.
