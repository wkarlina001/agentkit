from types import SimpleNamespace

import pytest

from agentkit.config import ConfigError
from agentkit.evals.matrix import Cell, MatrixReport, compare_matrices, load_matrix, matrix_notification, previous_matrix, save_matrix
from agentkit.watch import research, sources
from agentkit.watch.config import DEFAULT_DEMOTE_DOMAINS, DEFAULT_PREFER_DOMAINS, parse_watch_config
from agentkit.watch.items import Item

TITLE = "SCOPE: Readback Monitoring in Air Traffic Control with Lightweight Language Models"

OPENALEX_HIT = {
    "results": [
        {
            "id": "https://openalex.org/W1", "doi": "https://doi.org/10.1000/scope", "title": TITLE, "publication_date": "2026-05-20",
            "primary_location": {"landing_page_url": "https://doi.org/10.1000/scope", "source": {"display_name": "Aerospace"}},
            "authorships": [{"author": {"display_name": "A. Author"}}],
            "abstract_inverted_index": {"Readback": [0], "errors": [1], "matter.": [2]},
            "type": "article",
        }
    ]
}
S2_HIT = {"data": [{"title": TITLE, "url": "https://www.semanticscholar.org/paper/abc", "abstract": "From S2.", "externalIds": {"ArXiv": "2605.29543"}, "year": 2026}]}


# ------------------------------------------------------------- abstract lookup


def test_title_matches_tolerates_subtitles_and_truncation():
    assert sources.title_matches(TITLE, "SCOPE: Readback Monitoring in Air Traffic Control with Lightweight Language Models.")
    assert sources.title_matches("SCOPE: Readback Monitoring in Air Traffic Control ...", TITLE)  # truncated search title
    assert sources.title_matches(TITLE, "Readback Monitoring in Air Traffic Control with Lightweight Language Models")  # no series prefix
    assert not sources.title_matches(TITLE, "Natural Language Processing in Aviation Safety: A Review")
    assert not sources.title_matches("", TITLE)


def test_lookup_abstract_prefers_openalex_then_semantic_scholar(monkeypatch):
    calls = []

    def fake_get_json(client, url, params, headers=None):
        calls.append(url)
        if "openalex" in url:
            assert params["filter"].startswith("title.search:SCOPE  Readback")  # punctuation removed
            return OPENALEX_HIT
        return S2_HIT

    monkeypatch.setattr(sources, "_get_json", fake_get_json)
    it = sources.lookup_abstract(TITLE, client=SimpleNamespace())
    assert it is not None and it.source == "openalex" and it.summary == "Readback errors matter." and it.doi == "10.1000/scope"
    assert calls == [sources.OPENALEX_API]

    monkeypatch.setattr(sources, "_get_json", lambda c, url, params, headers=None: {"results": []} if "openalex" in url else S2_HIT)
    it = sources.lookup_abstract(TITLE, client=SimpleNamespace())
    assert it is not None and it.source == "semantic_scholar" and it.summary == "From S2." and it.arxiv_id == "2605.29543"

    # wrong paper, or an API error: nothing
    other = {"results": [dict(OPENALEX_HIT["results"][0], title="Something else entirely about genomics")]}
    monkeypatch.setattr(sources, "_get_json", lambda c, url, params, headers=None: other if "openalex" in url else {"data": []})
    assert sources.lookup_abstract(TITLE, client=SimpleNamespace()) is None

    def boom(c, url, params, headers=None):
        raise sources.SourceError("rate limited (HTTP 429)")

    monkeypatch.setattr(sources, "_get_json", boom)
    assert sources.lookup_abstract(TITLE, client=SimpleNamespace()) is None
    assert sources.lookup_abstract("short", client=SimpleNamespace()) is None


def blocked_page(url):
    return SimpleNamespace(ok=lambda: False, text="", title="", error="HTTP 403", from_cache=False)


def good_page(url):
    return SimpleNamespace(ok=lambda: True, text=f"body of {url} " * 30, title=f"Title {url[-1]}", error=None, from_cache=False)


def test_gather_uses_abstract_when_page_is_blocked(monkeypatch):
    monkeypatch.setattr(research, "search_web", lambda q, n=5: [Item(title=TITLE, url="https://www.researchgate.net/publication/1_SCOPE", source="web", summary="snippet")])
    monkeypatch.setattr(research, "fetch_page", lambda url, client=None, cache=None, max_chars=0: blocked_page(url))
    rec = Item(title=TITLE, url="https://doi.org/10.1000/scope", source="openalex", summary="Readback errors matter.", published="2026-05-20")
    monkeypatch.setattr(research, "lookup_abstract", lambda title, client=None: rec)
    srcs, notes = research.gather(["q"], use_arxiv=False)
    assert len(srcs) == 1 and srcs[0].kind == "abstract" and srcs[0].url == "https://doi.org/10.1000/scope" and srcs[0].published == "2026-05-20"
    assert srcs[0].excerpt == "Abstract (from OpenAlex; the page itself could not be read): Readback errors matter."
    assert notes == ["could not read https://www.researchgate.net/publication/1_SCOPE (HTTP 403); used the abstract from OpenAlex"]

    monkeypatch.setattr(research, "lookup_abstract", lambda title, client=None: None)
    srcs, notes = research.gather(["q"], use_arxiv=False)
    assert srcs[0].kind == "web" and srcs[0].excerpt == "snippet" and notes[0].endswith("used the search snippet")

    def boom(title, client=None):
        raise RuntimeError("network down")

    monkeypatch.setattr(research, "lookup_abstract", boom)
    srcs, notes = research.gather(["q"], use_arxiv=False)
    assert srcs[0].excerpt == "snippet"


# ----------------------------------------------------------- domain preference


def test_domain_rank_and_ordering(monkeypatch):
    rank = lambda u: research.domain_rank(u, DEFAULT_PREFER_DOMAINS, DEFAULT_DEMOTE_DOMAINS)  # noqa: E731
    assert rank("https://arxiv.org/abs/1") == 0 and rank("https://link.springer.com/article/x") == 0 and rank("https://www.faa.gov/x") == 0
    assert rank("https://example.org/post") == 1
    assert rank("https://www.researchgate.net/publication/1") == 2 and rank("https://grokipedia.com/page/x") == 2
    assert rank("https://notarxiv.org/abs/1") == 1  # suffix match needs a dot boundary

    web = [
        Item(title="Mirror copy of a paper", url="https://www.researchgate.net/publication/9", source="web"),
        Item(title="A blog post about it", url="https://example.org/post", source="web"),
        Item(title="The publisher page", url="https://www.sciencedirect.com/science/article/pii/S1", source="web"),
    ]
    monkeypatch.setattr(research, "search_web", lambda q, n=5: list(web))
    monkeypatch.setattr(research, "fetch_page", lambda url, client=None, cache=None, max_chars=0: good_page(url))
    srcs, _ = research.gather(["q"], use_arxiv=False, max_sources=2)
    assert [s.url for s in srcs] == ["https://www.sciencedirect.com/science/article/pii/S1", "https://example.org/post"]
    # custom lists: the blog is preferred, publishers demoted
    srcs, _ = research.gather(["q"], use_arxiv=False, max_sources=2, prefer_domains=["example.org"], demote_domains=["sciencedirect.com"])
    assert [s.url for s in srcs] == ["https://example.org/post", "https://www.researchgate.net/publication/9"]


def test_watch_config_research_block():
    base = {"topics": [{"id": "t", "name": "T"}], "sources": []}
    cfg = parse_watch_config(base)
    assert cfg.prefer_domains == DEFAULT_PREFER_DOMAINS and cfg.demote_domains == DEFAULT_DEMOTE_DOMAINS
    cfg = parse_watch_config({**base, "research": {"prefer_domains": ["Eurocontrol.int ", "faa.gov"], "demote_domains": []}})
    assert cfg.prefer_domains == ["eurocontrol.int", "faa.gov"] and cfg.demote_domains == []
    with pytest.raises(ConfigError):
        parse_watch_config({**base, "research": ["not", "a", "mapping"]})


# ------------------------------------------------------------ weekly matrix diff


def _report(created, **rates):
    cells = [Cell(suite=s, profile="local-agent", model="qwen3:8b", n=4, pass_rate=r if not isinstance(r, str) else None, error=r if isinstance(r, str) else "") for s, r in rates.items()]
    return MatrixReport(created=created, suites=list(rates), profiles=["local-agent"], cells=cells, seconds=900.0)


def test_compare_matrices_and_notification():
    prev = _report("2026-12-25", assistant=1.0, triage=0.92, doc_qa=1.0, task_runner="ConfigError: x")
    cur = _report("2027-01-01", assistant=1.0, triage=0.75, doc_qa="HTTPError: 503", task_runner=1.0, aviation_ops=1.0)
    changes = compare_matrices(prev, cur)
    assert changes == [
        "triage × local-agent: 92% → 75%",
        "doc_qa × local-agent: error: HTTPError: 503",
        "task_runner × local-agent: error cleared, now 100%",
        "aviation_ops × local-agent: new, 100%",
    ]
    assert compare_matrices(prev, prev) == []
    title, body = matrix_notification(cur, changes)
    assert title == "agentkit evals: 2 of 5 below 100%"
    assert body.startswith("Changed: triage × local-agent: 92% → 75%; doc_qa × local-agent: error: HTTPError: 503; task_runner × local-agent: error cleared, now 100%. ")
    assert body.endswith("assistant 100%; triage 75%; doc_qa error; task_runner 100%; aviation_ops 100%")
    title, body = matrix_notification(_report("x", assistant=1.0), [])
    assert title == "agentkit evals: all suites pass" and body == "assistant 100%"


def test_matrix_roundtrip_and_previous(tmp_path):
    first = _report("2026-12-25", assistant=1.0)
    md1, js1 = save_matrix(tmp_path, first)
    assert previous_matrix(tmp_path) == js1 and previous_matrix(tmp_path, before=js1) is None
    loaded = load_matrix(js1)
    assert loaded.created == "2026-12-25" and loaded.cells[0].suite == "assistant" and loaded.cells[0].pass_rate == 1.0 and loaded.seconds == 900.0
    js2 = js1.with_name("20991231-000000-matrix.json")
    js2.write_text(js1.read_text())
    assert previous_matrix(tmp_path, before=js2) == js1
