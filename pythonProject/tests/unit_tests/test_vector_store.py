"""ChromaDB vector store: seed, search, add/delete (offline hashing embedding)."""

import pytest

from shared import vector_store


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(vector_store, "CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(vector_store, "EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setattr(vector_store, "_client", None)
    monkeypatch.setattr(vector_store, "_provider_cache", None)
    yield vector_store
    monkeypatch.setattr(vector_store, "_client", None)
    monkeypatch.setattr(vector_store, "_provider_cache", None)


def test_seed_and_search(store):
    assert store.is_available()
    seeded = store.ensure_seeded()
    assert seeded == len(store.SEED_DOCUMENTS)
    assert store.ensure_seeded() == 0  # idempotent

    hits = store.search("重疾险等待期是多久", top_k=3)
    assert hits
    assert hits[0]["id"] == "seed-terms-waiting"
    assert hits[0]["score"] > hits[-1]["score"]


def test_add_and_delete(store):
    store.ensure_seeded()
    before = store.get_collection().count()
    store.add_documents(
        [
            {
                "id": "tmp-annuity",
                "text": "年金险适合养老规划，按年领取养老金",
                "metadata": {"source": "test", "collection": "faq"},
            }
        ]
    )
    assert store.get_collection().count() == before + 1
    assert store.search("养老年金怎么领", top_k=1)[0]["id"] == "tmp-annuity"
    store.delete_documents(["tmp-annuity"])
    assert store.get_collection().count() == before
