"""Création des modèles Mistral utilisés par le projet (embedding et rédaction).

Ce fichier est le seul endroit qui connaît le fournisseur de modèles : le reste du
code appelle `get_embeddings()` et `get_llm()`. Changer de modèle = modifier `config.py`.
"""
from __future__ import annotations

from src import config


def get_embeddings():
    """Crée le modèle qui transforme un texte en vecteur (nécessite MISTRAL_API_KEY).

    Returns:
        Un objet LangChain `Embeddings` (méthodes embed_query / embed_documents).
    """
    from langchain_mistralai import MistralAIEmbeddings
    return MistralAIEmbeddings(model=config.MISTRAL_EMBEDDING_MODEL)


def get_llm(temperature: float = 0.2):
    """Crée le modèle de langage qui rédigera les réponses (utilisé à l'étape 4).

    Args:
        temperature: créativité du modèle (basse = réponses plus factuelles).

    Returns:
        Un objet LangChain `ChatModel`.
    """
    from langchain_mistralai import ChatMistralAI
    return ChatMistralAI(model_name=config.MISTRAL_LLM_MODEL, temperature=temperature)
