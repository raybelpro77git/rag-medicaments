"""Vérifie que le jeu de test reste séparé du jeu de validation."""

from pathlib import Path

from rag_medicaments.evaluation.evaluer_recherche import lire_questions

DOSSIER = Path(__file__).parents[2] / "data" / "evaluation"
VALIDATION = lire_questions(DOSSIER / "questions.jsonl")
TEST = lire_questions(DOSSIER / "questions_test.jsonl")


def lister_medicaments(questions: list[dict]) -> set[str]:
    """Donne le code CIS des médicaments qui contiennent les réponses."""
    return {a["id_section"].split("-")[0] for q in questions for a in q["attendus"]}


def test_les_identifiants_sont_uniques():
    """Un verdict doit désigner une seule question."""
    identifiants = [q["id"] for q in VALIDATION + TEST]

    assert len(identifiants) == len(set(identifiants))


def test_les_deux_jeux_ne_partagent_aucun_medicament():
    """Régler la consigne sur la validation ne doit rien apprendre sur le test."""
    assert not lister_medicaments(VALIDATION) & lister_medicaments(TEST)
