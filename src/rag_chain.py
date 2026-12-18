"""Chaîne RAG : question -> recherche dans FAISS -> prompt -> Mistral -> réponse + sources.

Usage en Python :
    from src.rag_chain import build_chain, ask
    chain = build_chain()
    result = ask(chain, "Quels concerts de jazz à Paris en décembre ?")
    print(result["answer"], result["sources"])
"""
from __future__ import annotations

from datetime import datetime, timezone

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from src import config

SYSTEM_PROMPT = """Tu es l'assistant de Puls-Events, une plateforme d'événements culturels en Île-de-France.
Tu réponds en français, de façon claire et concise, en recommandant des événements.

Règles :
- Appuie-toi UNIQUEMENT sur les événements du CONTEXTE ci-dessous. N'invente jamais de titre, de date, de lieu ni de prix.
- Si le contexte ne contient pas de quoi répondre, dis-le franchement et propose de reformuler la question.
- Pour chaque événement recommandé, indique son titre, sa date, son lieu et, s'il existe, son lien.
- Date du jour : {today}.
- Chaque événement porte un STATUT (TERMINÉ, EN COURS ou À VENIR) calculé automatiquement par rapport à la date du jour : fais-lui confiance et ne refais pas de calcul de dates.
- Recommandation ouverte (« que faire », « conseille-moi », « y a-t-il... » sans date précise) : ne propose que des événements EN COURS ou À VENIR.
- Question sur une date ou une période précise (« en septembre 2026 », « le 12 mars »), ou sur un événement précis : réponds avec les événements du contexte qui correspondent, même s'ils sont TERMINÉS, en précisant alors qu'ils sont terminés.
- « Demain », « ce week-end », « le mois prochain » : retiens uniquement les événements EN COURS ou À VENIR dont les dates couvrent la période demandée.
- Ne dis « aucun événement » que si le contexte ne contient réellement aucun événement correspondant à la ville et à la période demandées.
- N'écris jamais les mots STATUT, EN COURS, À VENIR ou TERMINÉ en majuscules dans ta réponse : formule naturellement (« cet événement est déjà terminé », « il aura lieu le... »).

CONTEXTE :
{context}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])

WEEKDAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]


def today_fr(now: datetime | None = None) -> str:
    """Renvoie la date du jour en français, ex. « vendredi 27/11/2026 ».

    Args:
        now: date de référence (par défaut : maintenant). Sert aux tests.

    Returns:
        Le jour de la semaine suivi de la date au format JJ/MM/AAAA.
    """
    now = now or datetime.now()
    return f"{WEEKDAYS[now.weekday()]} {now:%d/%m/%Y}"


def retrieve_events(store, question: str, k: int = config.TOP_K) -> list[Document]:
    """Cherche les k événements les plus pertinents (un seul chunk par événement).

    Un événement long donne plusieurs chunks ; sans dédoublonnage, un seul événement
    pourrait occuper toutes les places. On récupère donc plus de candidats que
    nécessaire, puis on garde le meilleur chunk de chaque événement.

    Args:
        store: vector store FAISS (voir `build_index.load_vectorstore`).
        question: question de l'utilisateur.
        k: nombre d'événements distincts à renvoyer.

    Returns:
        Une liste d'au plus k chunks, d'événements différents, du plus pertinent au moins.
    """
    candidates = store.similarity_search_with_score(question, k=k * 4)
    seen: set[str] = set()
    best: list[Document] = []
    for doc, _score in candidates:
        uid = doc.metadata.get("uid")
        if uid in seen:
            continue
        seen.add(uid)
        best.append(doc)
        if len(best) == k:
            break
    return best


def event_status(metadata: dict, now: datetime | None = None) -> str | None:
    """Calcule le statut d'un événement par rapport à aujourd'hui.

    Le calcul est fait ici, en Python, et non par le modèle de langage : les modèles
    se trompent facilement sur l'arithmétique de dates (voir le rapport technique).

    Args:
        metadata: métadonnées d'un chunk (start_date et end_date au format ISO 8601).
        now: date de référence (UTC), par défaut maintenant. Sert aux tests.

    Returns:
        « TERMINÉ (fini depuis N jours) », « EN COURS (jusqu'au JJ/MM/AAAA) » ou
        « À VENIR (dans N jours) » ; None si les dates sont absentes ou illisibles.
    """
    try:
        start = datetime.fromisoformat(metadata["start_date"])
        end = datetime.fromisoformat(metadata["end_date"])
    except (KeyError, TypeError, ValueError):
        return None
    now = now or datetime.now(timezone.utc)
    if end < now:
        return f"TERMINÉ (fini depuis {(now - end).days} jours)"
    if start <= now:
        return f"EN COURS (jusqu'au {end:%d/%m/%Y})"
    return f"À VENIR (dans {(start - now).days} jours)"


def format_context(docs: list[Document], now: datetime | None = None) -> str:
    """Met en forme les chunks récupérés pour le prompt.

    Args:
        docs: chunks renvoyés par `retrieve_events`.
        now: date de référence pour le statut (par défaut maintenant).

    Returns:
        Un texte où chaque événement est numéroté, accompagné de son STATUT (si les
        dates sont connues) et de son lien s'il existe. Renvoie
        « Aucun événement trouvé. » si la liste est vide.
    """
    if not docs:
        return "Aucun événement trouvé."
    blocks = []
    for i, doc in enumerate(docs, start=1):
        status = event_status(doc.metadata, now)
        status_line = f"\nSTATUT : {status}" if status else ""
        url = doc.metadata.get("url")
        link = f"\nLien : {url}" if url else ""
        blocks.append(f"[{i}] {doc.page_content}{status_line}{link}")
    return "\n\n".join(blocks)


def build_chain(store=None, llm=None, k: int = config.TOP_K):
    """Assemble la chaîne LangChain complète.

    Étapes : récupération des chunks -> mise en forme du contexte -> prompt ->
    modèle de langage -> texte de la réponse.

    Args:
        store: vector store FAISS ; par défaut, celui chargé depuis le disque.
        llm: modèle de langage ; par défaut, Mistral via `providers.get_llm()`.
        k: nombre d'événements fournis au modèle comme contexte.

    Returns:
        Une chaîne LangChain qui prend {"question": ...} et renvoie un dictionnaire
        avec les clés question, docs, context, today et answer.
    """
    if store is None:
        from src.build_index import load_vectorstore
        store = load_vectorstore()
    if llm is None:
        from src.providers import get_llm
        llm = get_llm()

    return (
        RunnablePassthrough.assign(docs=RunnableLambda(lambda x: retrieve_events(store, x["question"], k)))
        .assign(context=RunnableLambda(lambda x: format_context(x["docs"])),
                today=RunnableLambda(lambda _: today_fr()))
        .assign(answer=PROMPT | llm | StrOutputParser())
    )


def ask(chain, question: str) -> dict:
    """Pose une question à la chaîne et renvoie la réponse avec ses sources.

    Args:
        chain: chaîne issue de `build_chain`.
        question: question de l'utilisateur, en français.

    Returns:
        Un dictionnaire : "answer" (texte de la réponse) et "sources" (liste de
        dictionnaires title, start_date, city, url, uid, cited, un par événement
        fourni au modèle). `cited` vaut True si le titre apparaît dans la réponse.
    """
    result = chain.invoke({"question": question})
    answer = result["answer"]
    sources = []
    for doc in result["docs"]:
        source = {key: doc.metadata.get(key) for key in ("title", "start_date", "city", "url", "uid")}
        source["cited"] = bool(source["title"]) and source["title"].casefold() in answer.casefold()
        sources.append(source)
    return {"answer": answer, "sources": sources}
