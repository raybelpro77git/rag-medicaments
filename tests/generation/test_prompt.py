"""Tests du texte envoyé au LLM."""

from qdrant_client import models

from rag_medicaments.generation.prompt import construire_prompt


def creer_passage(contexte: str, texte: str) -> models.ScoredPoint:
    """Fabrique un résultat de recherche comme ceux de Qdrant."""
    fiche = {"contexte": contexte, "texte": texte}
    return models.ScoredPoint(id=0, version=0, score=0.5, payload=fiche)


DOSE = creer_passage("DOLIPRANE > 4.2 Posologie", "8 heures minimum.")
FOIE = creer_passage(
    "DOLIPRANE > 4.3 Contre-indications", "Insuffisance hépatique sévère."
)


def test_construire_prompt_assemble_les_passages_puis_la_question():
    """Le texte suit exactement le format donné dans la docstring."""
    prompt = construire_prompt("Quel délai entre deux prises ?", [DOSE, FOIE])

    assert prompt == (
        "Passages :\n\n"
        "[1] DOLIPRANE > 4.2 Posologie\n"
        "8 heures minimum.\n\n"
        "[2] DOLIPRANE > 4.3 Contre-indications\n"
        "Insuffisance hépatique sévère.\n\n"
        "Question : Quel délai entre deux prises ?"
    )


def test_construire_prompt_garde_l_ordre_de_la_recherche():
    """Le numéro 1 est toujours le passage le plus proche de la question."""
    prompt = construire_prompt("Et le foie ?", [FOIE, DOSE])

    assert "[1] DOLIPRANE > 4.3 Contre-indications" in prompt
    assert "[2] DOLIPRANE > 4.2 Posologie" in prompt
