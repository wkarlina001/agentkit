from agentkit.watch.items import Item, arxiv_id_from, dedupe, normalize_doi, normalize_url


def test_keys_prefer_doi_then_arxiv_then_url_then_title():
    a = Item(title="T", url="https://arxiv.org/abs/2611.40418v1", source="arxiv", doi="https://doi.org/10.1109/X.2026.001")
    assert a.key() == "doi:10.1109/x.2026.001"
    b = Item(title="T", url="https://arxiv.org/pdf/2611.40418v2", source="rss")
    assert b.key() == "arxiv:2611.40418"
    c = Item(title="Post", url="https://www.Example.com/post/?utm_source=x&id=3#frag", source="rss")
    assert c.key() == "url:example.com/post?id=3"
    d = Item(title="Only a title here", url="", source="hn")
    assert d.key().startswith("title:")
    e = Item(title="Via doi link", url="https://doi.org/10.1000/ABC.1", source="openalex")
    assert e.key() == "doi:10.1000/abc.1"


def test_normalizers():
    assert normalize_doi("doi:10.1000/ABC.") == "10.1000/abc"
    assert normalize_doi(None) is None
    assert arxiv_id_from("http://arxiv.org/abs/2308.06411v1") == "2308.06411"
    assert arxiv_id_from("https://arxiv.org/pdf/hep-th/9901001v2") == "hep-th/9901001"
    assert normalize_url("HTTP://Example.org/a/b/?ref=rss&x=1") == "example.org/a/b?x=1"


def test_dedupe_merges_same_paper_from_two_sources():
    arxiv = Item(title="Speech LLMs for Air Traffic Safety", url="https://arxiv.org/abs/2611.40418v1", source="arxiv", summary="abstract")
    s2 = Item(title="Speech LLMs for Air Traffic Safety", url="https://www.semanticscholar.org/paper/abc", source="semantic_scholar", arxiv_id="2611.40418")
    hn = Item(title="Something else entirely", url="https://example.com/x", source="hn")
    unique, dropped = dedupe([arxiv, s2, hn])
    assert dropped == 1
    assert [u.title for u in unique] == ["Speech LLMs for Air Traffic Safety", "Something else entirely"]
    assert unique[0].extra["also"] == ["Semantic Scholar"]


def test_dedupe_by_title_when_keys_differ():
    a = Item(title="A Modern Approach to Real-Time Air Traffic Management", url="https://a.example/1", source="rss", published="")
    b = Item(title="A modern approach to real-time air traffic management!", url="https://b.example/2", source="openalex", published="2026-12-01", summary="s")
    unique, dropped = dedupe([a, b])
    assert dropped == 1 and len(unique) == 1
    # fields missing on the first copy are filled from the duplicate
    assert unique[0].published == "2026-12-01" and unique[0].summary == "s"


def test_short_titles_are_not_merged_by_title():
    a = Item(title="Weekly notes", url="https://a.example/1", source="rss")
    b = Item(title="Weekly notes", url="https://b.example/2", source="rss")
    unique, dropped = dedupe([a, b])
    assert dropped == 0 and len(unique) == 2
