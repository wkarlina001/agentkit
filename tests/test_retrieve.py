from agentkit.rag.retrieve import Retriever, rrf_fuse


def rows(*ids: str) -> list[dict]:
    return [{"id": i, "text": f"text {i}"} for i in ids]


def test_rrf_fuse_prefers_items_in_both_lists():
    fused = rrf_fuse([rows("a", "b", "c"), rows("c", "d", "a")], k=60)
    order = [h.id for h in fused]
    assert order[:2] == ["a", "c"] or order[:2] == ["c", "a"]
    assert set(order) == {"a", "b", "c", "d"}
    a = next(h for h in fused if h.id == "a")
    assert a.vec_rank == 1 and a.fts_rank == 3
    d = next(h for h in fused if h.id == "d")
    assert d.vec_rank is None and d.fts_rank == 2


def test_rrf_fuse_handles_empty_lists():
    assert rrf_fuse([[], []]) == []
    assert [h.id for h in rrf_fuse([rows("x"), []])] == ["x"]


class FakeStore:
    def __init__(self):
        self.vec_called_with = None
        self.fts_called_with = None

    def vector_search(self, vector, k, doc_ids=None):
        self.vec_called_with = (vector, k, doc_ids)
        return rows("v1", "shared", "v3")

    def fts_search(self, query, k, doc_ids=None):
        self.fts_called_with = (query, k, doc_ids)
        return rows("shared", "f2")


class FakeEmbedder:
    model = "fake"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class FakeReranker:
    model = "fake"

    def scores(self, query, texts):
        # make "f2" win regardless of fusion order
        return [10.0 if "f2" in t else 1.0 for t in texts]


def test_retriever_fuses_and_reranks():
    store = FakeStore()
    r = Retriever(store, FakeEmbedder(), FakeReranker(), candidates=10)
    hits = r.search("query", k=2, doc_ids=["abcdefabcdefabcd"])
    assert store.vec_called_with[1:] == (10, ["abcdefabcdefabcd"])
    assert store.fts_called_with == ("query", 10, ["abcdefabcdefabcd"])
    assert hits[0].id == "f2" and hits[0].rerank_score == 10.0
    assert len(hits) == 2


def test_retriever_without_reranker_keeps_fusion_order():
    r = Retriever(FakeStore(), FakeEmbedder(), None)
    hits = r.search("q", k=3)
    assert hits[0].id == "shared"
    assert all(h.rerank_score is None for h in hits)
