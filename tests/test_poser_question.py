"""Tests de l'affichage d'une réponse."""

import pytest
from qdrant_client import models

from rag_medicaments.poser_question import afficher_reponse
from rag_medicaments.rag import Reponse


def creer_passage(contexte: str, url_source: str) -> models.ScoredPoint:
    """Crée un passage comme ceux que renvoie Qdrant."""
    fiche = {"contexte": contexte, "url_source": url_source}
    return models.ScoredPoint(id=0, version=0, score=0.7, payload=fiche)


def test_afficher_reponse_montre_le_texte_puis_les_passages_numerotes(
    capsys: pytest.CaptureFixture[str],
):
    """Les numéros commencent à 1, comme dans le prompt."""
    passages = [
        creer_passage("DOLIPRANE > 4.2", "https://exemple.fr/1.html"),
        creer_passage("DOLIPRANE > 4.3", "https://exemple.fr/2.html"),
    ]

    afficher_reponse(Reponse(texte="8 heures [1].", passages=passages))

    assert capsys.readouterr().out == (
        "\n8 heures [1].\n"
        "\n"
        "Passages :\n"
        "[1] DOLIPRANE > 4.2\n"
        "    https://exemple.fr/1.html\n"
        "[2] DOLIPRANE > 4.3\n"
        "    https://exemple.fr/2.html\n"
    )
