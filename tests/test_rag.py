"""Tests de la chaîne RAG, avec de faux modèles (aucune clé API requise)."""
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda

from src import build_index
from src.chunking import chunk_events
from src.rag_chain import ask, build_chain, event_status, format_context, retrieve_events, today_fr
from tests.test_vectorstore import LONG_TEXT, make_df
from tests.test_data import make_record

FAKE = DeterministicFakeEmbedding(size=32)


def echo_prompt(prompt_value: Any) -> str:
    """Faux modèle de langage : renvoie le texte du prompt qu'il a reçu."""
    return prompt_value.to_string()


def make_store():
    """Index de 3 événements : un très long (plusieurs chunks) et deux courts."""
    df = make_df([
        make_record(uid="1", title_fr="Festival de jazz", description_fr=LONG_TEXT),
        make_record(uid="2", title_fr="Expo photo", description_fr="Photos de Paris"),
        make_record(uid="3", title_fr="Atelier poterie", description_fr="Initiation à la poterie"),
    ])
    docs = chunk_events(df, chunk_size=300, chunk_overlap=30)
    return build_index.build_vectorstore(docs, FAKE), docs


def test_today_fr_format():
    from datetime import datetime
    assert today_fr(datetime(2026, 11, 27)) == "vendredi 27/11/2026"


def test_format_context_numbers_and_links():
    docs = [Document(page_content="Titre : A", metadata={"url": "https://x.fr"}),
            Document(page_content="Titre : B", metadata={})]
    text = format_context(docs)
    assert "[1] Titre : A\nLien : https://x.fr" in text
    assert "[2] Titre : B" in text


def test_format_context_empty():
    assert format_context([]) == "Aucun événement trouvé."


def test_retrieve_returns_distinct_events():
    store, docs = make_store()
    assert len(docs) > 3  # l'événement long a bien plusieurs chunks
    uids = [d.metadata["uid"] for d in retrieve_events(store, docs[0].page_content, k=3)]
    assert len(uids) == len(set(uids)) == 3


def test_chain_gives_context_and_date_to_the_model_and_returns_sources():
    store, docs = make_store()
    echo_llm = RunnableLambda(echo_prompt)  # renvoie le prompt reçu
    chain = build_chain(store=store, llm=echo_llm, k=2)
    result = ask(chain, docs[0].page_content)
    assert "Festival de jazz" in result["answer"]          # le contexte est dans le prompt
    assert docs[0].page_content in result["answer"]        # la question aussi
    assert "Date du jour" in result["answer"]
    assert len(result["sources"]) == 2
    assert {"title", "start_date", "city", "url", "uid"} <= set(result["sources"][0])


# --- Statut des événements (passé / en cours / à venir) ----------------------------
from datetime import datetime, timezone  # noqa: E402

TODAY = datetime(2026, 12, 17, 12, tzinfo=timezone.utc)


def meta(start, end):
    """Métadonnées minimales d'un événement, dates au format ISO."""
    return {"start_date": start, "end_date": end}


def test_event_status_finished_ongoing_upcoming():
    finished = event_status(meta("2026-03-28T10:00:00+00:00", "2026-11-29T18:00:00+00:00"), TODAY)
    assert finished is not None and finished.startswith("TERMINÉ (fini depuis 17 jours")
    assert event_status(meta("2026-12-01T10:00:00+00:00", "2027-01-05T18:00:00+00:00"), TODAY) == "EN COURS (jusqu'au 05/01/2027)"
    assert event_status(meta("2026-12-27T10:00:00+00:00", "2026-12-27T20:00:00+00:00"), TODAY) == "À VENIR (dans 9 jours)"


def test_event_status_without_dates_is_none():
    assert event_status({}, TODAY) is None
    assert event_status(meta("pas une date", "x"), TODAY) is None


def test_format_context_adds_status_line():
    doc = Document(page_content="Titre : A", metadata=meta("2026-03-28T10:00:00+00:00", "2026-03-28T12:00:00+00:00"))
    assert "STATUT : TERMINÉ" in format_context([doc], TODAY)


def test_prompt_sent_to_model_contains_status_rules_and_status():
    store, docs = make_store()
    echo_llm = RunnableLambda(echo_prompt)
    result = ask(build_chain(store=store, llm=echo_llm, k=2), docs[0].page_content)
    assert "STATUT" in result["answer"] and "EN COURS ou À VENIR" in result["answer"]


def test_sources_are_flagged_when_cited_in_answer():
    store, docs = make_store()
    cite_llm = RunnableLambda(lambda prompt_value: "Je vous conseille le Festival de jazz.")
    sources = ask(build_chain(store=store, llm=cite_llm, k=3), docs[0].page_content)["sources"]
    assert any(s["cited"] and s["title"] == "Festival de jazz" for s in sources)
    assert not all(s["cited"] for s in sources)


def test_prompt_handles_past_periods_and_forbids_capitalised_status_words():
    store, docs = make_store()
    echo_llm = RunnableLambda(echo_prompt)
    prompt = ask(build_chain(store=store, llm=echo_llm, k=2), docs[0].page_content)["answer"]
    assert "même s'ils sont TERMINÉS" in prompt          # une période passée reste répondable
    assert "ne dis « aucun événement »" in prompt.lower() or "Ne dis « aucun événement »" in prompt
    assert "en majuscules" in prompt
