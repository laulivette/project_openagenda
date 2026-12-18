"""Recherche sémantique dans l'index : pour tester que l'index répond de façon pertinente.

Usage :  python -m src.search "concert de jazz à Paris"
"""
from __future__ import annotations

import argparse

from langchain_core.documents import Document

from src import config
from src.build_index import load_vectorstore


def search_events(query: str, k: int = config.TOP_K, store=None) -> list[tuple[Document, float]]:
    """Cherche les chunks les plus proches sémantiquement d'une question.

    Args:
        query: question ou mots-clés en langage naturel.
        k: nombre de chunks à renvoyer.
        store: vector store déjà chargé (sinon, chargé depuis le disque).

    Returns:
        Une liste de (chunk, distance) triée du plus proche au plus éloigné.
        Plus la distance est petite, plus le chunk est pertinent.
    """
    store = store or load_vectorstore()
    return store.similarity_search_with_score(query, k=k)


def main() -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Recherche dans l'index FAISS")
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=config.TOP_K)
    args = parser.parse_args()
    for doc, score in search_events(args.query, args.k):
        m = doc.metadata
        print(f"[{score:.3f}] {m['title']} | {m['start_date'][:10]} | {m['city']}")
        print(f"        {doc.page_content[:160]!r}...\n")


if __name__ == "__main__":
    main()
