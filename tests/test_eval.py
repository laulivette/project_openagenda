"""Tests du jeu de test annoté et du script d'évaluation (faux modèles, sans clé API)."""
import json
import math

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda

from src import build_index, config, make_eval_set
from src.chunking import chunk_events
from src.evaluate import content_to_text, evaluate, judge_answer, parse_verdict, retrieval_recall, summarize
from src.rag_chain import build_chain
from tests.test_data import make_record
from tests.test_vectorstore import make_df

FAKE = DeterministicFakeEmbedding(size=32)


def make_events_df():
    """30 événements : titres uniques, 6 villes, répartis sur plusieurs mois, + 2 homonymes."""
    records = [make_record(uid=str(i), title_fr=f"Spectacle numéro {i}", location_city=f"Ville{i % 6}",
                           firstdate_begin=f"2026-{12 if i < 15 else 3:02d}-{i % 27 + 1:02d}T18:00:00+00:00",
                           lastdate_end=f"2026-{12 if i < 15 else 3:02d}-{i % 27 + 1:02d}T20:00:00+00:00")
               for i in range(30)]
    records += [make_record(uid="100", title_fr="Atelier théâtre", location_name="Salle A"),
                make_record(uid="101", title_fr="Atelier théâtre", location_name="Salle B")]
    return make_df(records)


# --- Génération du jeu de test -------------------------------------------------
def test_homonymous_titles_are_excluded():
    titles = make_eval_set.eligible_events(make_events_df())["title"]
    assert "Atelier théâtre" not in set(titles)
    assert len(titles) == 30


def test_eval_set_has_all_types_and_unique_ids():
    items = make_eval_set.build_eval_set(make_events_df(), n_date=3, n_place=3, n_city=2)
    assert {i["type"] for i in items} == {"date", "lieu", "ville_mois", "hors_perimetre"}
    assert len({i["id"] for i in items}) == len(items)


def test_expected_uids_are_correct_for_single_event_questions():
    df = make_events_df()
    for item in make_eval_set.build_eval_set(df, n_date=3, n_place=3, n_city=0):
        if item["type"] in ("date", "lieu"):
            (uid,) = item["expected_uids"]
            title = df[df["uid"] == uid]["title"].iloc[0]
            assert title in item["question"] and title in item["reference_answer"]


def test_city_month_questions_list_all_overlapping_events():
    df = make_events_df()
    items = [i for i in make_eval_set.build_eval_set(df, 0, 0, 5) if i["type"] == "ville_mois"]
    assert items
    for item in items:
        assert 1 <= len(item["expected_uids"]) <= 3
        for uid in item["expected_uids"]:
            assert df[df["uid"] == uid]["title"].iloc[0] in item["reference_answer"]


def test_out_of_scope_questions_expect_no_event():
    items = make_eval_set.build_eval_set(make_events_df(), 1, 1, 0)
    assert all(i["expected_uids"] == [] for i in items if i["type"] == "hors_perimetre")


def test_generation_is_reproducible():
    df = make_events_df()
    assert make_eval_set.build_eval_set(df) == make_eval_set.build_eval_set(df)


# --- Métriques --------------------------------------------------------------------
def test_retrieval_recall():
    assert retrieval_recall(["1", "2"], ["2", "9"]) == 0.5
    assert retrieval_recall(["1"], ["1", "2"]) == 1.0
    assert math.isnan(retrieval_recall([], ["1"]))


@pytest.mark.parametrize("text,expected", [
    ('{"correct": true, "explication": "ok"}', True),
    ('Voici : ```json\n{"correct": false, "explication": "date fausse"}\n```', False),
    ('{"correct": "true", "explication": "ok"}', True),
    ("je ne sais pas", False),
])
def test_parse_verdict(text, expected):
    assert parse_verdict(text)[0] is expected


def test_content_to_text_handles_block_lists():
    """mistral-large renvoie parfois une liste de blocs au lieu d'un texte."""
    blocks = [{"type": "text", "text": '{"correct": true, '}, {"type": "text", "text": '"explication": "ok"}'}]
    assert content_to_text(blocks) == '{"correct": true, "explication": "ok"}'
    assert content_to_text("simple") == "simple"
    assert content_to_text([{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "x"}]) == "x"


def test_parse_verdict_accepts_block_lists():
    assert parse_verdict([{"type": "text", "text": '{"correct": true, "explication": "ok"}'}]) == (True, "ok")


def test_judge_prompt_contains_today_s_date_and_both_answers():
    seen = {}

    def spy(prompt):
        seen["prompt"] = prompt
        return '{"correct": true, "explication": "ok"}'

    judge_answer(RunnableLambda(spy), "Q ?", "réf annotée", "rép du chatbot", today="jeudi 17/12/2026")
    assert "jeudi 17/12/2026" in seen["prompt"]
    assert "réf annotée" in seen["prompt"] and "rép du chatbot" in seen["prompt"]
    assert "PAS" in seen["prompt"]  # consigne : « a eu lieu » / « terminé » n'est pas une erreur


def test_judge_answer_uses_model_verdict():
    judge = RunnableLambda(lambda prompt: '{"correct": true, "explication": "identique"}')
    assert judge_answer(judge, "Q ?", "réf", "rép") == (True, "identique")


# --- Évaluation de bout en bout (faux modèles) -----------------------------------
def test_evaluate_and_summarize():
    df = make_events_df()
    store = build_index.build_vectorstore(chunk_events(df), FAKE)
    eval_set = make_eval_set.build_eval_set(df, n_date=2, n_place=2, n_city=1)
    chain = build_chain(store=store, llm=RunnableLambda(lambda pv: "une réponse"), k=3)
    judge = RunnableLambda(lambda prompt: '{"correct": true, "explication": "ok"}')
    results = evaluate(chain, store, judge, eval_set, k=3)
    assert len(results) == len(eval_set)
    summary = summarize(results)
    assert summary["accuracy"] == 1.0 and 0 <= summary["retrieval_recall"] <= 1
    assert set(summary["by_type"]) == {"date", "lieu", "ville_mois", "hors_perimetre"}


def test_one_failing_question_does_not_stop_the_evaluation():
    df = make_events_df()
    store = build_index.build_vectorstore(chunk_events(df), FAKE)
    eval_set = make_eval_set.build_eval_set(df, n_date=2, n_place=1, n_city=0)
    calls = {"n": 0}

    def flaky(prompt_value):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("429 trop de requêtes")
        return "une réponse"

    judge = RunnableLambda(lambda prompt: [{"type": "text", "text": '{"correct": true, "explication": "ok"}'}])
    results = evaluate(build_chain(store=store, llm=RunnableLambda(flaky), k=2), store, judge, eval_set, k=2)
    assert len(results) == len(eval_set)
    assert summarize(results)["n_errors"] == 1
    assert results["correct"].notna().sum() == len(eval_set) - 1


def test_authentication_error_stops_the_evaluation():
    df = make_events_df()
    store = build_index.build_vectorstore(chunk_events(df), FAKE)

    def refuse(prompt_value):
        raise RuntimeError("401 Unauthorized")

    with pytest.raises(RuntimeError):
        evaluate(build_chain(store=store, llm=RunnableLambda(refuse), k=2), store, None,
                 make_eval_set.build_eval_set(df, 1, 1, 0), k=2)


def test_retrieval_only_mode_makes_no_model_call():
    df = make_events_df()
    store = build_index.build_vectorstore(chunk_events(df), FAKE)
    results = evaluate(None, store, None, make_eval_set.build_eval_set(df, 2, 2, 0), retrieval_only=True)
    assert results["answer"].isna().all()
    assert "accuracy" not in summarize(results)


# --- Vrai fichier de test ---------------------------------------------------------
needs_eval = pytest.mark.skipif(not (make_eval_set.EVAL_PATH.exists() and config.CLEAN_PATH.exists()),
                                reason="Lancez d'abord : python -m src.make_eval_set")


@needs_eval
def test_real_eval_set_is_well_formed():
    """Le fichier relu à la main reste cohérent : champs présents, ids uniques, uid existants."""
    from src.preprocess import load_clean_events
    items = json.loads(make_eval_set.EVAL_PATH.read_text(encoding="utf-8"))
    known_uids = set(load_clean_events()["uid"].astype(str))
    assert len(items) >= 10
    assert len({i["id"] for i in items}) == len(items)
    for item in items:
        assert {"id", "type", "question", "reference_answer", "expected_uids"} <= set(item)
        assert item["question"].strip() and item["reference_answer"].strip()
        assert set(item["expected_uids"]) <= known_uids
