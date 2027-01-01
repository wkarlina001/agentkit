from datetime import UTC, datetime

import pytest

from agentkit.config import ConfigError
from agentkit.watch.config import SourceSpec, parse_watch_config
from agentkit.watch.sources import (
    arxiv_query,
    inverted_index_to_text,
    parse_arxiv,
    parse_github,
    parse_hn,
    parse_openalex,
    parse_rss,
    parse_semantic_scholar,
    strip_html,
)

ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2611.40418v1</id>
    <title>Towards Proactive Air Traffic Safety
  with Speech LLMs</title>
    <summary>We study readback detection.</summary>
    <published>2026-11-30T04:34:30Z</published>
    <updated>2026-11-30T04:34:30Z</updated>
    <author><name>A. Author</name></author>
    <arxiv:doi>10.1109/COMPSAC69091.2026.00315</arxiv:doi>
    <link href="https://arxiv.org/abs/2611.40418v1" rel="alternate" type="text/html"/>
    <category term="cs.AI" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2001.00001v3</id>
    <title>An old paper</title>
    <summary>Old.</summary>
    <published>2020-01-01T00:00:00Z</published>
    <updated>2020-01-02T00:00:00Z</updated>
    <author><name>B. Author</name></author>
  </entry>
</feed>"""

RSS = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>EUROCONTROL</title>
<item><title>New &amp; improved <b>tool</b></title><link>https://www.eurocontrol.int/news/x</link>
<description>&lt;p&gt;Hello &lt;a href="x"&gt;world&lt;/a&gt;&lt;/p&gt;</description>
<pubDate>Mon, 29 Dec 2026 10:00:00 GMT</pubDate></item>
<item><title>Undated item</title><link>https://www.eurocontrol.int/news/y</link><description>no date</description></item>
<item><title>Old item</title><link>https://www.eurocontrol.int/news/z</link><pubDate>Mon, 01 Jan 2018 10:00:00 GMT</pubDate></item>
</channel></rss>"""

SINCE = datetime(2026, 12, 24, tzinfo=UTC)


def test_parse_arxiv_filters_by_date_and_extracts_ids():
    items = parse_arxiv(ARXIV_ATOM, topic="aviation-ai", source_name="arXiv test", since=SINCE.replace(year=2026, month=11, day=1))
    assert len(items) == 1
    it = items[0]
    assert it.title == "Towards Proactive Air Traffic Safety with Speech LLMs"
    assert it.arxiv_id == "2611.40418" and it.url == "https://arxiv.org/abs/2611.40418"
    assert it.doi == "10.1109/compsac69091.2026.00315"
    assert it.published == "2026-11-30" and it.authors == ["A. Author"]
    assert it.extra["categories"] == ["cs.AI"] and it.topic == "aviation-ai"
    assert it.key() == "doi:10.1109/compsac69091.2026.00315"


def test_arxiv_query_adds_categories():
    spec = SourceSpec(kind="arxiv", query="ti:agent", categories=["cs.AI", "cs.MA"])
    assert arxiv_query(spec) == "(cat:cs.AI OR cat:cs.MA) AND (ti:agent)"
    assert arxiv_query(SourceSpec(kind="arxiv", query='abs:"air traffic"')) == 'abs:"air traffic"'


def test_parse_rss_strips_html_and_keeps_undated_items():
    items = parse_rss(RSS, topic="aviation-ai", since=SINCE)
    titles = [i.title for i in items]
    assert titles == ["New & improved tool", "Undated item"]
    assert items[0].summary == "Hello world"
    assert items[0].published == "2026-12-29" and items[0].source_name == "EUROCONTROL"
    assert items[1].published == ""


def test_parse_openalex_rebuilds_abstract():
    inv = {"Air": [0], "traffic": [1], "control": [2], "with": [3], "agents": [4]}
    assert inverted_index_to_text(inv) == "Air traffic control with agents"
    data = {
        "results": [
            {
                "id": "https://openalex.org/W1",
                "doi": "https://doi.org/10.1000/xyz",
                "title": "Agents for ATC",
                "publication_date": "2026-12-28",
                "primary_location": {"landing_page_url": "https://journal.example/1", "source": {"display_name": "J. ATM"}},
                "authorships": [{"author": {"display_name": "C. Author"}}],
                "abstract_inverted_index": inv,
                "type": "article",
            },
            {"id": "https://openalex.org/W2", "title": "Old", "publication_date": "2010-01-01"},
        ]
    }
    items = parse_openalex(data, since=SINCE)
    assert len(items) == 1
    it = items[0]
    assert it.url == "https://journal.example/1" and it.doi == "10.1000/xyz"
    assert it.summary == "Air traffic control with agents" and it.extra["venue"] == "J. ATM"


def test_parse_semantic_scholar():
    data = {"data": [{"title": "P", "url": "https://s2/p", "publicationDate": "2026-12-27", "abstract": "A",
                      "externalIds": {"DOI": "10.1/AB", "ArXiv": "2612.00001"}, "authors": [{"name": "D"}], "venue": "V"}]}
    items = parse_semantic_scholar(data, since=SINCE)
    assert items[0].doi == "10.1/ab" and items[0].arxiv_id == "2612.00001" and items[0].published == "2026-12-27"


def test_parse_hn_and_github():
    hn = {"hits": [{"objectID": "1", "title": "Show HN: Agent harness", "url": None, "points": 42, "num_comments": 7,
                    "created_at": "2026-12-29T16:55:25Z", "author": "pg"}]}
    items = parse_hn(hn, topic="agentic-ai")
    assert items[0].url == "https://news.ycombinator.com/item?id=1"
    assert items[0].summary.startswith("42 points, 7 comments") and items[0].published == "2026-12-29"

    gh = {"items": [{"full_name": "org/atc-llm", "html_url": "https://github.com/org/atc-llm", "description": "ATC with LLMs",
                     "stargazers_count": 12, "language": "Python", "created_at": "2026-12-20T00:00:00Z",
                     "pushed_at": "2026-12-30T00:00:00Z", "owner": {"login": "org"}, "topics": ["atc"]}]}
    items = parse_github(gh)
    assert items[0].title == "org/atc-llm" and "12 stars, Python" in items[0].summary
    assert items[0].extra["stars"] == 12 and items[0].published == "2026-12-20"


def test_strip_html():
    assert strip_html("<p>Hello&nbsp;<b>world</b></p>\n\n  again") == "Hello world again"


def test_watch_config_validation():
    good = {
        "topics": [{"id": "a", "name": "A"}],
        "sources": [
            {"kind": "rss", "topic": "a", "url": "https://x/rss"},
            {"kind": "hn", "topic": "a", "query": "agents", "min_points": 5},
            {"kind": "arxiv", "query": "ti:agent", "enabled": False},
        ],
        "min_score": 7,
    }
    cfg = parse_watch_config(good)
    assert cfg.min_score == 7 and len(cfg.enabled_sources()) == 2
    assert cfg.sources[1].extra == {"min_points": 5}
    with pytest.raises(ConfigError):
        parse_watch_config({"topics": [], "sources": [{"kind": "bogus", "query": "x"}]})
    with pytest.raises(ConfigError):
        parse_watch_config({"topics": [], "sources": [{"kind": "rss"}]})
    with pytest.raises(ConfigError):
        parse_watch_config({"topics": [{"id": "a", "name": "A"}], "sources": [{"kind": "hn", "query": "x", "topic": "zzz"}]})


def test_parse_watch_config_subtopics():
    from agentkit.config import ConfigError

    raw = {"topics": [{"id": "av", "name": "Aviation"}, {"id": "comms", "name": "Comms", "parent": "av"}], "sources": [{"kind": "hn", "query": "x", "topic": "av"}]}
    cfg = parse_watch_config(raw)
    assert [t.id for t in cfg.top_topics()] == ["av"] and [t.id for t in cfg.subtopics("av")] == ["comms"]
    assert cfg.topic("comms").parent == "av" and cfg.topic("nope") is None and cfg.topic_ids() == ["av", "comms"]
    with pytest.raises(ConfigError):
        parse_watch_config({"topics": [{"id": "a", "name": "A", "parent": "zzz"}], "sources": []})
    with pytest.raises(ConfigError):
        parse_watch_config({"topics": [{"id": "a", "name": "A"}, {"id": "b", "name": "B", "parent": "a"}, {"id": "c", "name": "C", "parent": "b"}], "sources": []})
    with pytest.raises(ConfigError):
        parse_watch_config({"topics": [{"id": "a", "name": "A"}, {"id": "a", "name": "A2"}], "sources": []})


def test_repo_sources_yaml_has_subtopics_for_both_topics():
    from pathlib import Path

    from agentkit.watch.config import load_watch_config

    cfg = load_watch_config(Path(__file__).resolve().parents[1])
    assert [t.id for t in cfg.top_topics()] == ["agentic-ai", "aviation-ai"]
    assert len(cfg.subtopics("agentic-ai")) >= 4 and len(cfg.subtopics("aviation-ai")) >= 6
    assert all(s.topic in ("agentic-ai", "aviation-ai") for s in cfg.sources)
