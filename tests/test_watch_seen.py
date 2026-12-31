from agentkit.watch.items import Item
from agentkit.watch.seen import SeenStore


def items():
    return [
        Item(title="One", url="https://a.example/1", source="rss"),
        Item(title="Two", url="https://a.example/2", source="hn"),
        Item(title="Three", url="https://arxiv.org/abs/2612.00001v1", source="arxiv"),
    ]


def test_second_run_reports_no_repeats(tmp_path):
    store = SeenStore(tmp_path / "db" / "agentkit.sqlite")
    new, seen = store.filter_new(items())
    assert len(new) == 3 and seen == 0

    store.mark(new, digest="2026-12-31.md", scores={new[0].key(): 8, new[1].key(): None})
    assert store.count() == 3

    again = items()
    again[2].url = "https://arxiv.org/pdf/2612.00001v2"  # same paper, different URL
    new2, seen2 = store.filter_new(again + [Item(title="Four", url="https://a.example/4", source="rss")])
    assert [i.title for i in new2] == ["Four"] and seen2 == 3

    recent = store.recent(5)
    assert len(recent) == 3 and recent[0]["digest"] == "2026-12-31.md"
    assert store.digests() == [("2026-12-31.md", 3)]
    assert store.clear() == 3 and store.count() == 0
    store.close()


def test_page_cache(tmp_path):
    store = SeenStore(tmp_path / "agentkit.sqlite")
    assert store.cache_get("https://x") is None
    store.cache_put("https://x", "Title", "body text")
    hit = store.cache_get("https://x")
    assert hit is not None and hit["title"] == "Title" and hit["text"] == "body text"
    assert store.cache_get("https://x", max_age_days=0) is None  # expired
    assert store.cache_count() == 1
    store.close()
