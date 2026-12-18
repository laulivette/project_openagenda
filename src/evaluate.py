"""Évaluation du système RAG sur le jeu de test annoté.

Deux mesures :
1. Recherche : l'événement attendu figure-t-il parmi ceux fournis au modèle ? (rappel)
2. Réponse : le chatbot dit-il la même chose que la réponse annotée ? Le jugement est
   confié à un modèle Mistral (« LLM juge »), selon le critère de la mission :
   même sens et mêmes informations que la réponse de référence.

Usage :
    python -m src.evaluate                      # recherche + réponses
    python -m src.evaluate --retrieval-only     # recherche seule (pas d'appel au modèle de rédaction)
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time

import pandas as pd

from src import config
from src.make_eval_set import EVAL_PATH

logger = logging.getLogger(__name__)

RESULTS_PATH = config.DATA_DIR / "eval_results.csv"
JUDGE_MODEL = "mistral-large-latest"   # un modèle plus fort que celui qui répond, pour juger

JUDGE_PROMPT = """Tu es un correcteur impartial. Compare la RÉPONSE DU CHATBOT à la RÉPONSE DE RÉFÉRENCE.

La réponse du chatbot est correcte si elle a le même sens et contient les mêmes informations
essentielles que la référence (mêmes événements, mêmes dates, mêmes lieux). Une formulation
différente ou des détails en plus sont acceptés ; une information fausse, contradictoire ou
manquante ne l'est pas.

Date du jour : {today}. La référence a été rédigée au présent (« a lieu le... ») : si le chatbot
précise qu'un événement est déjà terminé ou à venir, ou emploie le passé (« a eu lieu »), ce n'est PAS
une erreur dès lors que c'est cohérent avec les dates et la date du jour. Compare les faits :
événements, dates, lieux. Si la référence indique qu'aucune information n'est disponible, la
réponse est correcte seulement si le chatbot reconnaît qu'il ne sait pas, sans rien inventer.

QUESTION : {question}
RÉPONSE DE RÉFÉRENCE : {reference}
RÉPONSE DU CHATBOT : {answer}

Réponds uniquement par un objet JSON : {{"correct": true ou false, "explication": "une phrase"}}"""


def load_eval_set(path=EVAL_PATH) -> list[dict]:
    """Charge le jeu de test annoté.

    Args:
        path: fichier JSON produit par `make_eval_set` (puis relu).

    Returns:
        La liste des questions (dictionnaires avec id, type, question, reference_answer, expected_uids).
    """
    return json.loads(open(path, encoding="utf-8").read())


def retrieval_recall(expected_uids: list[str], retrieved_uids: list[str]) -> float:
    """Part des événements attendus qui ont bien été retrouvés.

    Args:
        expected_uids: identifiants des bonnes réponses (vide pour une question hors périmètre).
        retrieved_uids: identifiants des événements fournis au modèle.

    Returns:
        Un nombre entre 0 et 1, ou NaN si aucun événement n'était attendu.
    """
    if not expected_uids:
        return float("nan")
    return len(set(expected_uids) & set(retrieved_uids)) / len(set(expected_uids))


def content_to_text(content) -> str:
    """Convertit la réponse d'un modèle en texte, qu'elle soit une chaîne ou une liste de blocs.

    Certains modèles Mistral (dont mistral-large) renvoient leur réponse sous forme de
    liste de blocs, par exemple [{"type": "text", "text": "..."}], et non de simple texte.

    Args:
        content: contenu de la réponse (chaîne, liste de blocs ou autre).

    Returns:
        Le texte concaténé des blocs de type texte.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type", "text") == "text":
                parts.append(str(part.get("text", "")))
        return "".join(parts)
    return str(content)


def parse_verdict(text) -> tuple[bool, str]:
    """Extrait le verdict du juge, même si sa réponse contient du texte autour du JSON.

    Args:
        text: réponse brute du modèle juge (texte ou liste de blocs).

    Returns:
        (correct, explication). En cas de réponse illisible : (False, "verdict illisible ...").
    """
    text = content_to_text(text)
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            value = data.get("correct")
            return (value is True or str(value).lower() == "true"), str(data.get("explication", ""))
        except json.JSONDecodeError:
            pass
    return False, f"verdict illisible : {text[:80]!r}"


def judge_answer(judge, question: str, reference: str, answer: str,
                 today: str | None = None) -> tuple[bool, str]:
    """Demande au modèle juge si la réponse du chatbot correspond à la référence.

    Args:
        judge: modèle LangChain (objet avec `.invoke`).
        question: la question posée.
        reference: la réponse annotée.
        answer: la réponse du chatbot.
        today: date du jour donnée au juge (par défaut : aujourd'hui, en français). Sans elle,
            le juge ne peut pas savoir si « cet événement est terminé » est vrai ou inventé.

    Returns:
        (correct, explication).
    """
    from src.rag_chain import today_fr
    prompt = JUDGE_PROMPT.format(question=question, reference=reference, answer=answer,
                                 today=today or today_fr())
    result = judge.invoke(prompt)
    return parse_verdict(getattr(result, "content", result))


def evaluate(chain, store, judge, eval_set: list[dict], k: int = config.TOP_K,
             pause: float = 0.0, retrieval_only: bool = False) -> pd.DataFrame:
    """Évalue le système question par question.

    Args:
        chain: chaîne RAG (voir `rag_chain.build_chain`) ; inutile si retrieval_only.
        store: index FAISS, pour mesurer la recherche.
        judge: modèle juge ; inutile si retrieval_only.
        eval_set: questions annotées (voir `load_eval_set`).
        k: nombre d'événements fournis au modèle.
        pause: pause en secondes entre deux questions (limites de débit).
        retrieval_only: ne mesure que la recherche.

    Returns:
        Un DataFrame d'une ligne par question : id, type, question, reference_answer, answer,
        expected_uids, retrieved_uids, retrieval_recall, correct, judge_explanation.
    """
    from src.rag_chain import ask, retrieve_events

    rows = []
    for i, item in enumerate(eval_set, start=1):
        retrieved = [d.metadata["uid"] for d in retrieve_events(store, item["question"], k)]
        row = {"id": item["id"], "type": item["type"], "question": item["question"],
               "reference_answer": item["reference_answer"], "answer": None,
               "expected_uids": item["expected_uids"], "retrieved_uids": retrieved,
               "retrieval_recall": retrieval_recall(item["expected_uids"], retrieved),
               "correct": None, "judge_explanation": None}
        if not retrieval_only:
            try:
                row["answer"] = ask(chain, item["question"])["answer"]
                row["correct"], row["judge_explanation"] = judge_answer(
                    judge, item["question"], item["reference_answer"], row["answer"])
            except Exception as exc:  # noqa: BLE001
                if any(code in str(exc) for code in ("401", "402", "403")):
                    raise  # clé ou paiement : inutile de continuer
                logger.warning("Question %s ignorée : %s", item["id"], exc)
                row["judge_explanation"] = f"erreur : {exc}"
        rows.append(row)
        logger.info("Question %d / %d (%s) traitée", i, len(eval_set), item["id"])
        if pause and i < len(eval_set):
            time.sleep(pause)
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> dict:
    """Calcule les scores globaux et par type de question.

    Args:
        results: DataFrame produit par `evaluate`.

    Returns:
        Un dictionnaire : n_questions, retrieval_recall (moyenne), accuracy (part de
        réponses correctes parmi les questions jugées), n_errors (questions en erreur,
        non jugées) et by_type (score par type). accuracy, n_errors et by_type sont
        absents si recherche seule.
    """
    summary = {"n_questions": len(results),
               "retrieval_recall": round(float(results["retrieval_recall"].mean()), 3)}
    if results["correct"].notna().any():
        correct = results["correct"].dropna().astype(bool)
        summary["accuracy"] = round(float(correct.mean()), 3)
        summary["n_errors"] = int(results["judge_explanation"].fillna("").str.startswith("erreur").sum())
        summary["by_type"] = {t: round(float(g["correct"].astype(bool).mean()), 3)
                              for t, g in results.dropna(subset=["correct"]).groupby("type")}
    return summary


def main() -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Évalue le système RAG")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--pause", type=float, default=2.0, help="secondes entre deux questions")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    from src.build_index import load_vectorstore
    from src.rag_chain import build_chain

    store = load_vectorstore()
    chain = judge = None
    if not args.retrieval_only:
        from langchain_mistralai import ChatMistralAI
        chain = build_chain(store=store)
        judge = ChatMistralAI(model_name=JUDGE_MODEL, temperature=0)
    results = evaluate(chain, store, judge, load_eval_set(), pause=args.pause,
                       retrieval_only=args.retrieval_only)
    results.to_csv(RESULTS_PATH, index=False, encoding="utf-8-sig")
    print(json.dumps(summarize(results), ensure_ascii=False, indent=2))
    print(f"\nDétail : {RESULTS_PATH}")


if __name__ == "__main__":
    main()
