"""Vérifie que le jeu de test reste séparé des jeux qui servent à régler."""

from pathlib import Path

from rag_medicaments.evaluation.evaluer_recherche import lire_questions

DOSSIER = Path(__file__).parents[2] / "data" / "evaluation"
VALIDATION = lire_questions(DOSSIER / "questions.jsonl")
RECHERCHE = lire_questions(DOSSIER / "questions_recherche.jsonl")
TEST = lire_questions(DOSSIER / "questions_test.jsonl")


def lister_medicaments(questions: list[dict]) -> set[str]:
    """Donne le code CIS des médicaments qui contiennent les réponses."""
    return {a["id_section"].split("-")[0] for q in questions for a in q["attendus"]}


def test_les_identifiants_sont_uniques():
    """Un verdict doit désigner une seule question."""
    identifiants = [q["id"] for q in VALIDATION + RECHERCHE + TEST]

    assert len(identifiants) == len(set(identifiants))


def test_le_jeu_de_test_ne_partage_aucun_medicament():
    """Régler le système sur les autres jeux ne doit rien apprendre sur le test."""
    medicaments = lister_medicaments(VALIDATION + RECHERCHE)

    assert not medicaments & lister_medicaments(TEST)


def test_chaque_question_de_recherche_a_une_reponse_attendue():
    """Sans passage attendu, la question serait ignorée sans prévenir."""
    assert all(question["attendus"] for question in RECHERCHE)
