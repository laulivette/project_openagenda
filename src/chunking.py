"""Découpage des événements en chunks (morceaux) prêts à être vectorisés."""
from __future__ import annotations

import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config
from src.preprocess import build_event_header


def _to_float(value) -> float | None:
    """Convertit une valeur en float, ou None si impossible (coordonnée absente)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def event_metadata(row: pd.Series) -> dict:
    """Extrait les métadonnées d'un événement, stockées à côté de chaque vecteur.

    Args:
        row: une ligne du DataFrame nettoyé.

    Returns:
        Un dictionnaire : uid, title, start_date et end_date (ISO 8601), city,
        postal_code, location_name, region, url, latitude, longitude.
    """
    return {
        "uid": str(row["uid"]), "title": row["title"],
        "start_date": row["start_date"].isoformat(), "end_date": row["end_date"].isoformat(),
        "city": row["city"], "postal_code": row["postal_code"],
        "location_name": row["location_name"], "region": row["region"], "url": row["url"],
        "latitude": _to_float(row["latitude"]), "longitude": _to_float(row["longitude"]),
    }


def chunk_events(df: pd.DataFrame, chunk_size: int = config.CHUNK_SIZE,
                 chunk_overlap: int = config.CHUNK_OVERLAP) -> list[Document]:
    """Découpe chaque événement en chunks, avec l'en-tête répété dans chacun.

    Seule la description est découpée (coupures de préférence aux paragraphes,
    puis aux phrases). Chaque chunk reçoit devant lui l'en-tête de l'événement
    (titre, dates, lieu), pour qu'il garde son contexte une fois isolé.

    Args:
        df: DataFrame nettoyé (sortie de `preprocess.load_clean_events`).
        chunk_size: taille maximale d'un morceau de description, en caractères.
        chunk_overlap: recouvrement entre deux morceaux consécutifs.

    Returns:
        Une liste de `Document` (page_content = en-tête + morceau ; metadata =
        métadonnées de l'événement + chunk_index et n_chunks).
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    documents: list[Document] = []
    for _, row in df.iterrows():
        header = build_event_header(row)
        pieces = splitter.split_text(row["description"]) or [row["description"]]
        for i, piece in enumerate(pieces):
            metadata = {**event_metadata(row), "chunk_index": i, "n_chunks": len(pieces)}
            documents.append(Document(page_content=f"{header}\nDescription : {piece}",
                                      metadata=metadata))
    return documents
