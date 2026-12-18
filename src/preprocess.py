"""Pré-processing des événements OpenAgenda.

Pipeline : API Opendatasoft -> données brutes (JSON) -> DataFrame -> nettoyage
-> fichier CSV propre (data/events_clean.csv), prêt pour le chunking et la
vectorisation (étape 3).

Usage :
    python -m src.preprocess                 # tout le périmètre
    python -m src.preprocess --limit 2000    # échantillon (moins cher à vectoriser)
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from src import config

logger = logging.getLogger(__name__)

# Colonnes conservées dans le fichier final, dans cet ordre.
FINAL_COLUMNS = [
    "uid", "title", "description", "keywords", "start_date", "end_date",
    "location_name", "address", "postal_code", "city", "department",
    "region", "latitude", "longitude", "url", "text",
]


# ----------------------------------------------------------------------------
# 1. Récupération des données
# ----------------------------------------------------------------------------
def get_cutoff_date(days: int = config.DAYS_HISTORY, now: datetime | None = None) -> datetime:
    """Calcule la date limite en dessous de laquelle un événement est trop ancien.

    Args:
        days: nombre de jours d'historique à conserver.
        now: date de référence (UTC). Par défaut : maintenant. Sert aux tests.

    Returns:
        Un datetime UTC égal à `now - days`.
    """
    now = now or datetime.now(timezone.utc)
    return now - timedelta(days=days)


def build_where_clause(region: str, cutoff: datetime) -> str:
    """Construit le filtre ODSQL envoyé à l'API (filtrage côté serveur).

    La région est cherchée sous deux graphies ("Île-de-France" et "Ile-de-France"),
    car les deux existent dans les données source.

    Args:
        region: valeur du champ `location_region`.
        cutoff: date limite ; on garde les événements qui COMMENCENT à partir de cette date
            (y compris les événements à venir).

    Returns:
        Une chaîne du type :
        (location_region="Île-de-France" OR location_region="Ile-de-France") AND firstdate_begin >= date'2025-11-27'
    """
    unaccented = "".join(c for c in unicodedata.normalize("NFKD", region)
                         if not unicodedata.combining(c))
    variants = list(dict.fromkeys([region, unaccented]))
    regions = " OR ".join(f'location_region="{v}"' for v in variants)
    return f"({regions}) AND firstdate_begin >= date'{cutoff:%Y-%m-%d}'"


def fetch_raw_events(region: str = config.REGION, cutoff: datetime | None = None,
                     limit: int | None = None, timeout: int = 300) -> list[dict]:
    """Télécharge les événements filtrés depuis l'API Opendatasoft (endpoint d'export).

    L'endpoint `exports` n'a pas la limite de 100 résultats par appel de `records`.

    Args:
        region: région à filtrer.
        cutoff: date limite (par défaut : aujourd'hui - 365 jours).
        limit: nombre max d'événements (None = tous).
        timeout: délai maximum de la requête en secondes.

    Returns:
        La liste des événements bruts (un dictionnaire par événement).

    Raises:
        requests.HTTPError: si l'API répond par une erreur.
        ValueError: si la réponse n'est pas une liste JSON.
    """
    cutoff = cutoff or get_cutoff_date()
    url = (f"{config.OPENDATASOFT_DOMAIN}/api/explore/v2.1/catalog/datasets/"
           f"{config.DATASET_ID}/exports/json")
    params = {"where": build_where_clause(region, cutoff), "limit": limit if limit else -1}
    logger.info("Requête API : %s", params["where"])
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    records = response.json()
    if not isinstance(records, list):
        raise ValueError("Réponse inattendue de l'API (liste JSON attendue).")
    return records


# ----------------------------------------------------------------------------
# 2. Fonctions utilitaires de nettoyage
# ----------------------------------------------------------------------------
def normalize_text(value: str) -> str:
    """Normalise un texte pour comparaison : minuscules, sans accents, sans espaces autour.

    Args:
        value: texte quelconque (ex. "Île-de-France").

    Returns:
        Le texte normalisé (ex. "ile-de-france"). Chaîne vide si value n'est pas un texte.
    """
    if not isinstance(value, str):
        return ""
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold().strip()


def strip_html(text) -> str:
    """Retire les balises HTML, décode les entités (&amp; ...) et compacte les espaces.

    Args:
        text: texte possiblement HTML, ou valeur manquante (None / NaN).

    Returns:
        Du texte brut propre. Chaîne vide si l'entrée n'est pas un texte.
    """
    if not isinstance(text, str):
        return ""
    no_tags = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(no_tags)).strip()


def keywords_to_str(value) -> str:
    """Convertit les mots-clés (liste ou texte) en une chaîne "a, b, c".

    Args:
        value: liste de mots-clés, texte, ou valeur manquante.

    Returns:
        Les mots-clés séparés par des virgules, ou une chaîne vide.
    """
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v).strip() for v in value if str(v).strip())
    return value.strip() if isinstance(value, str) else ""


def split_coordinates(value) -> tuple[float | None, float | None]:
    """Extrait (latitude, longitude) du champ `location_coordinates`.

    Args:
        value: dictionnaire {"lat": ..., "lon": ...} ou valeur manquante.

    Returns:
        Un tuple (latitude, longitude), ou (None, None) si absent.
    """
    if isinstance(value, dict):
        return value.get("lat"), value.get("lon")
    return None, None


def build_event_header(row: pd.Series) -> str:
    """Construit l'en-tête d'un événement : titre, dates, lieu, mots-clés.

    Cet en-tête est répété devant chaque chunk à l'étape de vectorisation, pour
    qu'un morceau de description n'oublie jamais de quel événement il parle.

    Args:
        row: une ligne du DataFrame nettoyé (colonnes title, start_date, end_date,
            location_name, address, postal_code, city, keywords).

    Returns:
        Un texte multi-lignes (titre, dates, lieu, mots-clés).
    """
    start, end = row["start_date"], row["end_date"]
    if start.date() == end.date():
        dates = f"le {start:%d/%m/%Y}"
    else:
        dates = f"du {start:%d/%m/%Y} au {end:%d/%m/%Y}"
    place = ", ".join(p for p in [row["location_name"], row["address"],
                                  f"{row['postal_code']} {row['city']}".strip()] if p)
    lines = [f"Titre : {row['title']}", f"Dates : {dates}"]
    if place:
        lines.append(f"Lieu : {place}")
    if row["keywords"]:
        lines.append(f"Mots-clés : {row['keywords']}")
    return "\n".join(lines)


def build_event_text(row: pd.Series) -> str:
    """Assemble le texte complet d'un événement : en-tête + description.

    Args:
        row: une ligne du DataFrame nettoyé (voir `build_event_header`, plus `description`).

    Returns:
        L'en-tête suivi de « Description : ... ».
    """
    return f"{build_event_header(row)}\nDescription : {row['description']}"


# ----------------------------------------------------------------------------
# 3. Transformation et nettoyage
# ----------------------------------------------------------------------------
def records_to_dataframe(records: list[dict]) -> pd.DataFrame:
    """Transforme les événements bruts en DataFrame aux colonnes normalisées.

    Les colonnes absentes de l'API sont créées vides, pour que la suite du
    pipeline ne plante pas si le schéma varie légèrement.

    Args:
        records: liste de dictionnaires renvoyée par `fetch_raw_events`.

    Returns:
        Un DataFrame avec les colonnes : uid, title, short_description,
        long_description, keywords, start_date, end_date, location_name,
        address, postal_code, city, department, region, latitude, longitude, url.
    """
    raw = pd.DataFrame(records)
    mapping = {
        "uid": "uid", "title_fr": "title", "description_fr": "short_description",
        "longdescription_fr": "long_description", "keywords_fr": "keywords",
        "firstdate_begin": "start_date", "lastdate_end": "end_date",
        "location_name": "location_name", "location_address": "address",
        "location_postalcode": "postal_code", "location_city": "city",
        "location_department": "department", "location_region": "region",
        "canonicalurl": "url",
    }
    df = pd.DataFrame(index=raw.index)
    for source, target in mapping.items():
        df[target] = raw[source] if source in raw.columns else None
    coords = (raw["location_coordinates"] if "location_coordinates" in raw.columns
              else pd.Series([None] * len(raw), index=raw.index))
    df["latitude"] = coords.map(lambda v: split_coordinates(v)[0])
    df["longitude"] = coords.map(lambda v: split_coordinates(v)[1])
    return df


def clean_events(df: pd.DataFrame, region: str = config.REGION,
                 cutoff: datetime | None = None, now: datetime | None = None,
                 max_future_days: int = config.MAX_FUTURE_DAYS) -> pd.DataFrame:
    """Nettoie les événements et ne garde que ceux de la région et de la période voulues.

    Étapes : conversion des dates, retrait du HTML, suppression des événements
    sans titre / sans description / sans dates, filtre région (défensif, même si
    l'API a déjà filtré), filtre date, dédoublonnage, construction du texte final.

    Args:
        df: DataFrame issu de `records_to_dataframe`.
        region: région attendue (comparaison insensible aux accents et à la casse).
        cutoff: date limite basse ; on garde les événements qui commencent à partir
            de cette date (par défaut : `now` - 365 jours).
        now: date de référence (UTC), par défaut maintenant. Sert aux tests.
        max_future_days: les événements commençant plus loin dans le futur sont
            écartés (dates aberrantes dans les données source, ex. année 2032).

    Returns:
        Un DataFrame propre avec les colonnes de FINAL_COLUMNS, trié par date de début.
    """
    now = now or datetime.now(timezone.utc)
    cutoff = cutoff or get_cutoff_date(now=now)
    upper = now + timedelta(days=max_future_days)
    df = df.copy()
    n0 = len(df)

    # Dates en UTC ; les valeurs invalides deviennent NaT
    for col in ("start_date", "end_date"):
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")

    # Texte propre
    for col in ("title", "short_description", "long_description",
                "location_name", "address", "city", "department", "region"):
        df[col] = df[col].map(strip_html)
    df["keywords"] = df["keywords"].map(keywords_to_str)
    df["postal_code"] = df["postal_code"].map(lambda v: str(v).strip() if pd.notna(v) else "")
    df["url"] = df["url"].map(lambda v: v if isinstance(v, str) else "")

    # Description : la version longue si elle existe, sinon la courte
    df["description"] = df["long_description"].where(df["long_description"] != "", df["short_description"])

    # Données manquantes
    df = df[(df["title"] != "") & (df["description"] != "")]
    df = df.dropna(subset=["start_date", "end_date"])
    logger.info("Après suppression des données manquantes : %d / %d", len(df), n0)

    # Filtres région et période
    df = df[df["region"].map(normalize_text) == normalize_text(region)]
    df = df[(df["start_date"] >= cutoff) & (df["start_date"] <= upper)]
    logger.info("Après filtres région + date : %d", len(df))

    # Doublons : par uid, sinon par (titre, date de début, lieu)
    df = df.drop_duplicates(subset="uid", keep="last") if df["uid"].notna().all() else df
    df = df.drop_duplicates(subset=["title", "start_date", "location_name"], keep="last")

    df = df.sort_values("start_date").reset_index(drop=True)
    df["text"] = [build_event_text(row) for _, row in df.iterrows()]
    logger.info("Après dédoublonnage : %d", len(df))
    return df[FINAL_COLUMNS]


# ----------------------------------------------------------------------------
# 4. Sauvegarde / chargement et pipeline complet
# ----------------------------------------------------------------------------
def save_clean_events(df: pd.DataFrame, path=None) -> None:
    """Enregistre le DataFrame nettoyé en CSV (UTF-8, dates au format ISO).

    Args:
        df: DataFrame nettoyé.
        path: fichier de sortie (par défaut config.CLEAN_PATH ; dossier créé si besoin).
    """
    path = Path(path or config.CLEAN_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def load_clean_events(path=None) -> pd.DataFrame:
    """Recharge le CSV nettoyé en reconvertissant les dates.

    Args:
        path: fichier CSV produit par `save_clean_events` (par défaut config.CLEAN_PATH).

    Returns:
        Un DataFrame avec start_date / end_date en datetime UTC.
    """
    df = pd.read_csv(path or config.CLEAN_PATH, encoding="utf-8", keep_default_na=False,
                     dtype={"uid": str, "postal_code": str})
    for col in ("start_date", "end_date"):
        df[col] = pd.to_datetime(df[col], utc=True)
    return df


def write_meta(df: pd.DataFrame, extracted_at: datetime, region: str = config.REGION,
               days: int = config.DAYS_HISTORY, path=None) -> dict:
    """Écrit la « carte d'identité » du fichier de données : quand et comment il a été extrait.

    Un jeu de données est un instantané. Les tests de fraîcheur se réfèrent à cette date
    d'extraction, et non à la date du jour : sinon ils échoueraient mécaniquement un jour.

    Args:
        df: DataFrame nettoyé (sert à compter les événements).
        extracted_at: date et heure (UTC) de l'extraction.
        region: région filtrée.
        days: jours d'historique conservés au moment de l'extraction.
        path: fichier de sortie (par défaut config.CLEAN_META_PATH).

    Returns:
        Le dictionnaire écrit : extracted_at, cutoff, region, days_history,
        max_future_days, n_events (dates au format ISO 8601).
    """
    meta = {"extracted_at": extracted_at.isoformat(),
            "cutoff": get_cutoff_date(days, now=extracted_at).isoformat(),
            "region": region, "days_history": days,
            "max_future_days": config.MAX_FUTURE_DAYS, "n_events": int(len(df))}
    path = Path(path or config.CLEAN_META_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def load_meta(path=None) -> dict:
    """Relit la carte d'identité du fichier de données.

    Args:
        path: fichier JSON produit par `write_meta` (par défaut config.CLEAN_META_PATH).

    Returns:
        Le dictionnaire, avec `extracted_at` et `cutoff` convertis en datetime (UTC).
    """
    meta = json.loads(Path(path or config.CLEAN_META_PATH).read_text(encoding="utf-8"))
    for key in ("extracted_at", "cutoff"):
        meta[key] = datetime.fromisoformat(meta[key])
    return meta


def run_pipeline(region: str = config.REGION, days: int = config.DAYS_HISTORY,
                 limit: int | None = None) -> pd.DataFrame:
    """Exécute tout le pré-processing : téléchargement, nettoyage, sauvegarde.

    Args:
        region: région à conserver.
        days: jours d'historique à conserver.
        limit: nombre max d'événements à télécharger (None = tous).

    Returns:
        Le DataFrame nettoyé (également écrit dans config.CLEAN_PATH).

    Raises:
        RuntimeError: si aucun événement ne survit au nettoyage.
    """
    now = datetime.now(timezone.utc)
    cutoff = get_cutoff_date(days, now=now)
    records = fetch_raw_events(region, cutoff, limit)
    logger.info("Événements bruts reçus : %d", len(records))
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.RAW_PATH.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    df = clean_events(records_to_dataframe(records), region, cutoff, now=now)
    if df.empty:
        raise RuntimeError("Aucun événement après nettoyage : vérifiez la région et les champs "
                           "avec `python -m src.explore_schema`.")
    save_clean_events(df)
    write_meta(df, now, region, days)
    logger.info("Fichier écrit : %s (%d événements)", config.CLEAN_PATH, len(df))
    return df


def main() -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Pré-processing des événements OpenAgenda")
    parser.add_argument("--region", default=config.REGION)
    parser.add_argument("--days", type=int, default=config.DAYS_HISTORY)
    parser.add_argument("--limit", type=int, default=None,
                        help="nombre max d'événements (échantillon)")
    parser.add_argument("--init-meta", metavar="AAAA-MM-JJ", default=None,
                        help="crée la carte d'identité d'un CSV déjà extrait à cette date, sans retélécharger")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    if args.init_meta:
        extracted = datetime.fromisoformat(args.init_meta).replace(tzinfo=timezone.utc)
        meta = write_meta(load_clean_events(), extracted, args.region, args.days)
        print(f"Carte d'identité écrite dans {config.CLEAN_META_PATH} : {meta}")
        return
    df = run_pipeline(args.region, args.days, args.limit)
    print(f"\n{len(df)} événements propres enregistrés dans {config.CLEAN_PATH}")
    print(f"Période : {df['start_date'].min():%d/%m/%Y} -> {df['end_date'].max():%d/%m/%Y}")


if __name__ == "__main__":
    main()
