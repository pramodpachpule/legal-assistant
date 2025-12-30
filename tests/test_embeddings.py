from src.llm.embeddings import batch_texts, EmbeddingService
import src.llm.embeddings as embeddings


def test_batch_texts_splits():
    items = ["a", "b", "c", "d", "e"]
    res = batch_texts(items, 2)
    assert res == [["a", "b"], ["c", "d"], ["e"]]


def test_embed_many_flatten_and_order(monkeypatch):
    # Stub embed_batch to return embedding = [len(text)] for each text
    def fake_embed_batch(texts, model, timeout):
        return [[float(len(t))] for t in texts]

    monkeypatch.setattr(embeddings, "embed_batch", fake_embed_batch)

    svc = EmbeddingService(batch_size=2, max_workers=2)
    out = svc.embed_many(["a", "bb", "ccc"])

    assert out == [[1.0], [2.0], [3.0]]
