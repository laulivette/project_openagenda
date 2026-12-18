"""Tests unitaires du chunking et de l'index vectoriel FAISS.

1. Tests sur données fictives avec de faux embeddings (aucune clé API requise).
2. Tests sur le vrai index vectorstore/ : les événements indexés sont-ils
   bien de la région choisie et de moins d'un an ? (ignorés si l'index n'existe pas)
"""
import json
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from src import build_index, config
from src.chunking import chunk_events
from src.preprocess import clean_events, load_clean_events, load_meta, normalize_text, records_to_dataframe
from tests.test_data import CUTOFF, NOW, make_record

FAKE = DeterministicFakeEmbedding(size=32)
LONG_TEXT = " ".join(f"Phrase numéro {i} de la description très détaillée." for i in range(60))


def make_df(records):
    """DataFrame nettoyé à partir d'enregistrements fictifs."""
    return clean_events(records_to_dataframe(records), "Île-de-France", cutoff=CUTOFF, now=NOW)


# --- 1. Chunking ----------------------------------------------------------------
def test_short_event_gives_one_chunk():
    docs = chunk_events(make_df([make_record()]))
    assert len(docs) == 1
    assert docs[0].metadata["n_chunks"] == 1


def test_long_description_is_split_and_header_repeated():
    docs = chunk_events(make_df([make_record(description_fr=LONG_TEXT)]), chunk_size=400, chunk_overlap=50)
    assert len(docs) > 1
    for doc in docs:
        assert "Titre : Concert de jazz" in doc.page_content
        assert "Dates :" in doc.page_content


def test_chunk_metadata_is_complete():
    meta = chunk_events(make_df([make_record()]))[0].metadata
    for key in ("uid", "title", "start_date", "end_date", "city", "region", "url", "chunk_index"):
        assert key in meta
    assert meta["city"] == "Paris"


# --- Index FAISS (faux embeddings) ----------------------------------------------
def test_all_chunks_are_indexed():
    docs = chunk_events(make_df([make_record(uid=str(i), title_fr=f"Événement {i}",
                                             description_fr=LONG_TEXT) for i in range(5)]),
                        chunk_size=400, chunk_overlap=50)
    store = build_index.build_vectorstore(docs, FAKE, batch_size=4)
    assert store.index.ntotal == len(docs)


def test_save_load_and_search_roundtrip(tmp_path):
    docs = chunk_events(make_df([make_record(uid=str(i), title_fr=f"Événement {i}",
                                             description_fr=f"Description unique {i}") for i in range(3)]))
    store = build_index.build_vectorstore(docs, FAKE)
    build_index.save_vectorstore(store, tmp_path, {"provider": "test"})
    monkey = build_index.FAISS.load_local(str(tmp_path), FAKE, normalize_L2=True,
                                          allow_dangerous_deserialization=True)
    best, _ = monkey.similarity_search_with_score(docs[1].page_content, k=1)[0]
    assert best.metadata["uid"] == docs[1].metadata["uid"]
    assert json.loads((tmp_path / build_index.INFO_FILE).read_text(encoding="utf-8")) == {"provider": "test"}


def test_empty_documents_raise():
    with pytest.raises(ValueError):
        build_index.build_vectorstore([], FAKE)


# --- 2. Vrai index ----------------------------------------------------------------
INDEX_DIR = config.VECTORSTORE_DIR
needs_index = pytest.mark.skipif(
    not ((INDEX_DIR / "index.faiss").exists() and config.CLEAN_PATH.exists() and config.CLEAN_META_PATH.exists()),
    reason="Lancez d'abord : python -m src.preprocess puis python -m src.build_index")


@pytest.fixture(scope="module")
def indexed_docs():
    """Tous les chunks stockés dans le vrai index (lus sans appeler l'API d'embedding)."""
    info = json.loads((INDEX_DIR / build_index.INFO_FILE).read_text(encoding="utf-8"))
    store = build_index.FAISS.load_local(str(INDEX_DIR), DeterministicFakeEmbedding(size=info["vector_dimension"]),
                                         normalize_L2=True, allow_dangerous_deserialization=True)
    return store, info, list(store.docstore._dict.values())  # type: ignore[attr-defined]


@needs_index
def test_index_is_complete(indexed_docs):
    store, info, docs = indexed_docs
    assert store.index.ntotal == len(docs) == info["n_chunks"] > 0


@needs_index
def test_indexed_events_are_in_selected_region(indexed_docs):
    _, _, docs = indexed_docs
    assert {normalize_text(d.metadata["region"]) for d in docs} == {normalize_text(config.REGION)}


@needs_index
def test_indexed_events_are_less_than_one_year_old(indexed_docs):
    """Aucun événement indexé n'a commencé plus d'un an avant la date d'extraction des données."""
    _, _, docs = indexed_docs
    cutoff = load_meta()["cutoff"]
    assert min(datetime.fromisoformat(d.metadata["start_date"]) for d in docs) >= cutoff


@needs_index
def test_indexed_events_are_not_too_far_in_the_future(indexed_docs):
    _, _, docs = indexed_docs
    meta = load_meta()
    upper = meta["extracted_at"] + timedelta(days=meta["max_future_days"])
    assert max(datetime.fromisoformat(d.metadata["start_date"]) for d in docs) <= upper


@needs_index
def test_index_comes_from_current_dataset(indexed_docs):
    """Chaque événement indexé existe dans le fichier de données actuel (index non périmé)."""
    _, _, docs = indexed_docs
    known = set(load_clean_events()["uid"].astype(str))
    assert {d.metadata["uid"] for d in docs} <= known
