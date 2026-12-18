"""Génère un BROUILLON de jeu de test annoté (questions / réponses de référence).

Les réponses sont construites à partir des champs structurés du fichier
data/events_clean.csv (titre, dates, lieu) : elles sont donc vérifiables.
Le brouillon doit ensuite être RELU et complété à la main (data/eval_set.json).

Usage :
    python -m src.make_eval_set                 # génère data/eval_set.json
    python -m src.make_eval_set --force         # écrase un fichier existant
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from src import config
from src.preprocess import load_clean_events

EVAL_PATH = config.DATA_DIR / "eval_set.json"
MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
          "août", "septembre", "octobre", "novembre", "décembre"]

# Questions volontairement hors périmètre : le bon comportement est d'avouer l'absence d'information.
OUT_OF_SCOPE = [
    ("Quels concerts de jazz y a-t-il à Marseille ce mois-ci ?",
     "Aucune information disponible : les événements couverts se limitent à l'Île-de-France."),
    ("Quel est le programme du festival de Cannes ?",
     "Aucune information disponible sur ce sujet dans les événements d'Île-de-France."),
    ("Combien coûte une place pour le concert de Beyoncé au Stade de France ?",
     "Aucune information disponible sur cet événement dans les données."),
]


def format_dates(row: pd.Series) -> str:
    """Formate les dates d'un événement : « le JJ/MM/AAAA » ou « du ... au ... ».

    Même règle que l'en-tête des chunks (preprocess.build_event_header).

    Args:
        row: une ligne du DataFrame nettoyé (start_date, end_date).

    Returns:
        Le texte des dates.
    """
    start, end = row["start_date"], row["end_date"]
    if start.date() == end.date():
        return f"le {start:%d/%m/%Y}"
    return f"du {start:%d/%m/%Y} au {end:%d/%m/%Y}"


def format_place(row: pd.Series) -> str:
    """Formate le lieu d'un événement : nom, adresse, code postal et ville.

    Args:
        row: une ligne du DataFrame nettoyé.

    Returns:
        Le texte du lieu (chaîne vide si aucun lieu n'est renseigné).
    """
    return ", ".join(p for p in [row["location_name"], row["address"],
                                 f"{row['postal_code']} {row['city']}".strip()] if p)


def eligible_events(df: pd.DataFrame) -> pd.DataFrame:
    """Garde les événements dont le titre est UNIQUE et le lieu renseigné.

    Un titre porté par plusieurs événements rendrait la question ambiguë
    (« Quand a lieu Atelier théâtre ? » aurait plusieurs bonnes réponses).

    Args:
        df: DataFrame nettoyé.

    Returns:
        Le sous-ensemble d'événements utilisables pour des questions sur un événement précis.
    """
    key = df["title"].str.casefold().str.strip()
    unique = ~key.duplicated(keep=False)
    return df[unique & (df["title"].str.len() >= 8) & (df.apply(format_place, axis=1) != "")]


def date_question(row: pd.Series) -> dict:
    """Question « Quand a lieu l'événement X ? » avec sa réponse de référence.

    Args:
        row: un événement.

    Returns:
        Un dictionnaire (type, question, reference_answer, expected_uids).
    """
    return {"type": "date", "question": f"Quand a lieu l'événement « {row['title']} » ?",
            "reference_answer": f"L'événement « {row['title']} » a lieu {format_dates(row)}.",
            "expected_uids": [str(row["uid"])]}


def place_question(row: pd.Series) -> dict:
    """Question « Où se déroule l'événement X ? » avec sa réponse de référence.

    Args:
        row: un événement.

    Returns:
        Un dictionnaire (type, question, reference_answer, expected_uids).
    """
    return {"type": "lieu", "question": f"Où se déroule l'événement « {row['title']} » ?",
            "reference_answer": f"L'événement « {row['title']} » se déroule à : {format_place(row)}.",
            "expected_uids": [str(row["uid"])]}


def city_month_questions(df: pd.DataFrame, n: int, rng: random.Random) -> list[dict]:
    """Questions « Quels événements à VILLE en MOIS ANNÉE ? » avec 1 à 3 bonnes réponses.

    Un événement compte pour un mois s'il le chevauche (début avant la fin du mois
    et fin après son début). On ne garde que les couples (ville, mois) qui ont 1 à 3
    événements : la liste de référence reste courte et complète.

    Args:
        df: DataFrame nettoyé.
        n: nombre de questions voulues.
        rng: générateur aléatoire (graine fixée, pour un résultat reproductible).

    Returns:
        Une liste de dictionnaires (type, question, reference_answer, expected_uids).
    """
    candidates = sorted({(row["city"], row["start_date"].year, row["start_date"].month)
                         for _, row in df.iterrows() if row["city"]})
    rng.shuffle(candidates)
    questions = []
    for city, year, month in candidates:
        month_start = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
        next_month = month_start + pd.offsets.MonthBegin(1)
        found = df[(df["city"] == city) & (df["start_date"] < next_month) & (df["end_date"] >= month_start)]
        if not 1 <= len(found) <= 3:
            continue
        lines = "; ".join(f"« {r['title']} » ({format_dates(r)})" for _, r in found.iterrows())
        questions.append({
            "type": "ville_mois",
            "question": f"Quels événements ont lieu à {city} en {MONTHS[month - 1]} {year} ?",
            "reference_answer": f"À {city} en {MONTHS[month - 1]} {year} : {lines}.",
            "expected_uids": [str(u) for u in found["uid"]]})
        if len(questions) == n:
            break
    return questions


def build_eval_set(df: pd.DataFrame, n_date: int = 8, n_place: int = 8, n_city: int = 6,
                   seed: int = 42) -> list[dict]:
    """Construit le brouillon complet du jeu de test.

    Args:
        df: DataFrame nettoyé (sortie de `preprocess.load_clean_events`).
        n_date: nombre de questions sur la date d'un événement.
        n_place: nombre de questions sur le lieu d'un événement.
        n_city: nombre de questions « ville + mois ».
        seed: graine aléatoire (même graine = même brouillon).

    Returns:
        Une liste de dictionnaires : id, type, question, reference_answer,
        expected_uids (vide pour les questions hors périmètre), source.
    """
    rng = random.Random(seed)
    pool = eligible_events(df)
    picks = pool.sample(n=min(n_date + n_place, len(pool)), random_state=seed)
    items = [date_question(r) for _, r in picks.head(n_date).iterrows()]
    items += [place_question(r) for _, r in picks.iloc[n_date:].iterrows()]
    items += city_month_questions(df, n_city, rng)
    items += [{"type": "hors_perimetre", "question": q, "reference_answer": a, "expected_uids": []}
              for q, a in OUT_OF_SCOPE]
    for i, item in enumerate(items, start=1):
        item["id"] = f"q{i:02d}"
        item["source"] = "auto"
    return [{key: item[key] for key in ("id", "type", "question", "reference_answer",
                                         "expected_uids", "source")} for item in items]


def save_eval_set(items: list[dict], path: Path = EVAL_PATH) -> None:
    """Écrit le jeu de test en JSON lisible (UTF-8, indenté).

    Args:
        items: liste produite par `build_eval_set`.
        path: fichier de sortie.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    """Point d'entrée en ligne de commande (refuse d'écraser un fichier déjà relu)."""
    parser = argparse.ArgumentParser(description="Génère le brouillon du jeu de test annoté")
    parser.add_argument("--force", action="store_true", help="écrase le fichier existant")
    args = parser.parse_args()
    if EVAL_PATH.exists() and not args.force:
        raise SystemExit(f"{EVAL_PATH} existe déjà (peut-être relu à la main). Utilisez --force pour l'écraser.")
    items = build_eval_set(load_clean_events())
    save_eval_set(items)
    counts = pd.Series([i["type"] for i in items]).value_counts().to_dict()
    print(f"{len(items)} questions écrites dans {EVAL_PATH} : {counts}")
    print("Relisez le fichier : corrigez, supprimez ou ajoutez des questions.")


if __name__ == "__main__":
    main()
