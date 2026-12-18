"""Construction, sauvegarde et chargement de l'index vectoriel FAISS.

Usage :
    python -m src.build_index --limit 50      # test rapide (50 événements)
    python -m src.build_index                 # tous les événements de data/events_clean.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src import config, providers
from src.chunking import chunk_events
from src.preprocess import load_clean_events

logger = logging.getLogger(__name__)

INFO_FILE = "index_info.json"


def _with_retry(action, attempts: int = 5, base_delay: float = 5.0):
    """Exécute `action()` en réessayant si l'API est momentanément saturée.

    Les erreurs d'authentification ou de paiement (401, 402, 403) ne sont jamais
    réessayées : elles ne se résolvent pas en attendant.

    Args:
        action: fonction sans argument à exécuter.
        attempts: nombre maximum de tentatives.
        base_delay: attente avant la 2e tentative, doublée à chaque échec (secondes).

    Returns:
        Le résultat de `action()`.
    """
    for attempt in range(attempts):
        try:
            return action()
        except Exception as exc:  # noqa: BLE001
            fatal = any(code in str(exc) for code in ("401", "402", "403"))
            if fatal or attempt == attempts - 1:
                raise
            delay = base_delay * 2 ** attempt
            logger.warning("Échec (%s). Nouvelle tentative dans %.0f s...", exc, delay)
            time.sleep(delay)


def build_vectorstore(documents: list[Document], embeddings,
                      batch_size: int = config.EMBED_BATCH_SIZE,
                      pause: float = 0.0) -> FAISS:
    """Vectorise les chunks par lots et les indexe dans FAISS.

    Les vecteurs sont normalisés (norme 1) : le classement par distance L2 est
    alors identique à celui par similarité cosinus. L'index est de type « plat »
    (recherche exacte), le plus fiable et largement assez rapide à cette échelle.

    Args:
        documents: chunks produits par `chunking.chunk_events`.
        embeddings: modèle d'embedding (voir `providers.get_embeddings`).
        batch_size: nombre de chunks envoyés par appel au modèle.
        pause: pause en secondes entre deux lots (limites de débit de l'API).

    Returns:
        Le vector store FAISS, contenant vecteurs, textes et métadonnées.
    """
    store: FAISS | None = None
    n_batches = (len(documents) + batch_size - 1) // batch_size
    for b in range(n_batches):
        batch = documents[b * batch_size:(b + 1) * batch_size]
        if store is None:
            store = _with_retry(lambda: FAISS.from_documents(batch, embeddings, normalize_L2=True))
        else:
            current = store
            _with_retry(lambda: current.add_documents(batch))
        if (b + 1) % 10 == 0 or b + 1 == n_batches:
            logger.info("Lot %d / %d vectorisé", b + 1, n_batches)
        if pause and b + 1 < n_batches:
            time.sleep(pause)
    if store is None:
        raise ValueError("Aucun document à indexer.")
    return store


def save_vectorstore(store: FAISS, directory, info: dict) -> None:
    """Sauvegarde l'index sur disque, avec un fichier d'informations.

    Args:
        store: le vector store à sauvegarder.
        directory: dossier de destination (créé si besoin).
        info: informations de traçabilité (fournisseur, modèle, nombre d'événements...).
    """
    directory.mkdir(parents=True, exist_ok=True)
    store.save_local(str(directory))
    (directory / INFO_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                       encoding="utf-8")


def load_vectorstore(embeddings=None) -> FAISS:
    """Recharge l'index FAISS sauvegardé.

    Args:
        embeddings: modèle d'embedding à utiliser pour les recherches ; par défaut
            celui de `providers.get_embeddings()`. DOIT être le même modèle que celui
            de la construction de l'index.

    Returns:
        Le vector store FAISS, prêt pour `similarity_search`.

    Raises:
        FileNotFoundError: si l'index n'a pas encore été construit.
    """
    directory = config.VECTORSTORE_DIR
    if not (directory / "index.faiss").exists():
        raise FileNotFoundError(f"Aucun index dans {directory}. Lancez : python -m src.build_index")
    embeddings = embeddings or providers.get_embeddings()
    # allow_dangerous_deserialization : le fichier .pkl est produit par ce projet (source fiable)
    return FAISS.load_local(str(directory), embeddings, normalize_L2=True,
                            allow_dangerous_deserialization=True)


def run_build(limit: int | None = None) -> FAISS:
    """Pipeline complet : CSV nettoyé -> chunks -> vecteurs -> index FAISS sauvegardé.

    Args:
        limit: n'indexe que les `limit` premiers événements (test rapide).

    Returns:
        Le vector store construit.
    """
    df = load_clean_events()
    if limit:
        df = df.head(limit)
    documents = chunk_events(df)
    logger.info("%d événements -> %d chunks", len(df), len(documents))

    store = build_vectorstore(documents, providers.get_embeddings(),
                              pause=config.EMBED_PAUSE_SECONDS)
    if store.index.ntotal != len(documents):
        raise RuntimeError(f"Index incomplet : {store.index.ntotal} vecteurs pour {len(documents)} chunks.")

    info = {
        "embedding_model": config.MISTRAL_EMBEDDING_MODEL,
        "n_events": int(len(df)), "n_chunks": len(documents), "vector_dimension": store.index.d,
        "chunk_size": config.CHUNK_SIZE, "chunk_overlap": config.CHUNK_OVERLAP,
        "region": config.REGION, "built_at": datetime.now(timezone.utc).isoformat(),
    }
    save_vectorstore(store, config.VECTORSTORE_DIR, info)
    logger.info("Index sauvegardé dans %s", config.VECTORSTORE_DIR)
    return store


def main() -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Construit l'index vectoriel FAISS")
    parser.add_argument("--limit", type=int, default=None, help="nombre max d'événements (test)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    store = run_build(args.limit)
    print(f"\nIndex prêt : {store.index.ntotal} vecteurs de dimension {store.index.d}")


if __name__ == "__main__":
    main()
