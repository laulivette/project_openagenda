"""Tests unitaires des données d'événements.

Deux familles de tests :
1. Tests de la logique de nettoyage, sur des données fictives (tournent partout,
   y compris en intégration continue).
2. Tests sur le vrai fichier data/events_clean.csv : région, fraîcheur, doublons.
   Ils sont ignorés (skip) si le fichier n'existe pas encore.
"""
import warnings
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src import config, preprocess

NOW = datetime(2026, 11, 27, tzinfo=timezone.utc)
CUTOFF = preprocess.get_cutoff_date(365, now=NOW)
STALE_AFTER_DAYS = 60  # au-delà, un avertissement (non bloquant) invite à rafraîchir les données


def make_record(**overrides) -> dict:
    """Construit un événement brut fictif valide ; `overrides` remplace des champs."""
    base = {
        "uid": "1", "title_fr": "Concert de jazz", "description_fr": "<p>Une soirée jazz.</p>",
        "longdescription_fr": None, "keywords_fr": ["jazz", "musique"],
        "firstdate_begin": "2026-12-10T19:00:00+00:00", "lastdate_end": "2026-12-10T22:00:00+00:00",
        "location_name": "Le Sunset", "location_address": "60 rue des Lombards",
        "location_postalcode": "75001", "location_city": "Paris", "location_department": "Paris",
        "location_region": "Île-de-France", "location_coordinates": {"lat": 48.86, "lon": 2.35},
        "canonicalurl": "https://openagenda.com/x",
    }
    return {**base, **overrides}


def run_clean(records: list[dict]) -> pd.DataFrame:
    """Applique le nettoyage sur des enregistrements fictifs."""
    return preprocess.clean_events(preprocess.records_to_dataframe(records),
                                   region="Île-de-France", cutoff=CUTOFF, now=NOW)


# --- 1. Logique de nettoyage -------------------------------------------------
def test_where_clause_contains_region_and_date():
    clause = preprocess.build_where_clause("Île-de-France", CUTOFF)
    assert 'location_region="Île-de-France"' in clause
    assert 'location_region="Ile-de-France"' in clause  # graphie sans accent
    assert "firstdate_begin >= date'2025-11-27'" in clause


def test_valid_event_is_kept_and_html_removed():
    df = run_clean([make_record()])
    assert len(df) == 1
    assert df.loc[0, "description"] == "Une soirée jazz."
    assert "Concert de jazz" in str(df.loc[0, "text"])


def test_old_events_are_removed():
    old = make_record(uid="2", lastdate_end="2025-01-01T10:00:00+00:00",
                      firstdate_begin="2025-01-01T08:00:00+00:00")
    assert run_clean([make_record(), old])["uid"].tolist() == ["1"]


def test_event_started_more_than_a_year_ago_is_removed():
    """Même si elle dure encore, une exposition commencée il y a 2 ans est écartée."""
    expo = make_record(uid="3", firstdate_begin="2024-01-01T10:00:00+00:00",
                       lastdate_end="2027-01-01T10:00:00+00:00")
    assert run_clean([expo]).empty


def test_upcoming_event_is_kept():
    assert len(run_clean([make_record(firstdate_begin="2027-03-01T10:00:00+00:00",
                                      lastdate_end="2027-03-01T12:00:00+00:00")])) == 1


def test_event_too_far_in_the_future_is_removed():
    """Date aberrante (ex. année 2032) : l'événement est écarté."""
    assert run_clean([make_record(firstdate_begin="2032-01-01T10:00:00+00:00",
                                  lastdate_end="2032-01-01T12:00:00+00:00")]).empty


def test_other_regions_are_removed():
    lyon = make_record(uid="4", location_region="Auvergne-Rhône-Alpes")
    assert run_clean([lyon]).empty


def test_region_comparison_ignores_accents_and_case():
    assert len(run_clean([make_record(location_region="ile-de-france")])) == 1


def test_events_without_title_or_description_are_removed():
    no_title = make_record(uid="5", title_fr="")
    no_desc = make_record(uid="6", description_fr=None)
    assert run_clean([no_title, no_desc]).empty


def test_events_with_invalid_dates_are_removed():
    assert run_clean([make_record(uid="7", lastdate_end="pas une date")]).empty


def test_duplicates_are_removed():
    assert len(run_clean([make_record(), make_record()])) == 1


def test_missing_columns_do_not_crash():
    assert isinstance(run_clean([{"uid": "8"}]), pd.DataFrame)


def test_meta_roundtrip(tmp_path):
    """La carte d'identité du fichier garde la date d'extraction et la date limite."""
    df = run_clean([make_record()])
    written = preprocess.write_meta(df, NOW, path=tmp_path / "meta.json")
    loaded = preprocess.load_meta(tmp_path / "meta.json")
    assert loaded["extracted_at"] == NOW
    assert loaded["cutoff"] == CUTOFF == preprocess.get_cutoff_date(365, now=NOW)
    assert loaded["n_events"] == written["n_events"] == 1


# --- 2. Vrai fichier de données ------------------------------------------------
# Les contrôles de fraîcheur se font par rapport à la DATE D'EXTRACTION (events_clean.meta.json),
# pas à la date du jour : un jeu de données est un instantané qui ne doit pas « expirer » dans les tests.
needs_data = pytest.mark.skipif(
    not (config.CLEAN_PATH.exists() and config.CLEAN_META_PATH.exists()),
    reason="Lancez d'abord : python -m src.preprocess (ou --init-meta AAAA-MM-JJ pour un CSV existant)")


@pytest.fixture(scope="module")
def events() -> pd.DataFrame:
    """Charge le fichier d'événements nettoyés."""
    return preprocess.load_clean_events()


@pytest.fixture(scope="module")
def meta() -> dict:
    """Charge la date d'extraction et les paramètres du fichier de données."""
    return preprocess.load_meta()


@needs_data
def test_dataset_is_not_empty(events):
    assert len(events) > 0


@needs_data
def test_meta_matches_dataset(events, meta):
    assert meta["n_events"] == len(events)
    assert preprocess.normalize_text(meta["region"]) == preprocess.normalize_text(config.REGION)


@needs_data
def test_all_events_in_selected_region(events):
    regions = events["region"].map(preprocess.normalize_text).unique()
    assert list(regions) == [preprocess.normalize_text(config.REGION)]


@needs_data
def test_all_events_less_than_one_year_old(events, meta):
    """Aucun événement commencé plus d'un an avant la date d'extraction."""
    assert events["start_date"].min() >= meta["cutoff"]


@needs_data
def test_no_event_too_far_in_the_future(events, meta):
    """Aucune date de début aberrante (au-delà de MAX_FUTURE_DAYS après l'extraction)."""
    assert events["start_date"].max() <= meta["extracted_at"] + timedelta(days=meta["max_future_days"])


@needs_data
def test_dates_are_consistent(events):
    assert (events["end_date"] >= events["start_date"]).all()


@needs_data
def test_no_duplicate_uid(events):
    assert events["uid"].is_unique


@needs_data
def test_text_column_is_filled(events):
    assert (events["text"].str.len() > 20).all()


@needs_data
def test_data_freshness_warning(meta):
    """Ne fait jamais échouer les tests : signale seulement des données anciennes."""
    age = (datetime.now(timezone.utc) - meta["extracted_at"]).days
    if age > STALE_AFTER_DAYS:
        warnings.warn(f"Données extraites il y a {age} jours : pensez à relancer "
                      f"`python -m src.preprocess` puis `python -m src.build_index`.", stacklevel=1)
