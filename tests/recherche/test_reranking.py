"""Tests du reclassement des passages."""

import numpy as np
import pytest
from qdrant_client import models

from rag_medicaments.recherche import reranking
from rag_medicaments.recherche.reranking import (
    fusionner_classements,
    reclasser_passages,
    trouver_passages,
)


class FauxReranker:
    """Remplace bge : le score est écrit dans le texte du passage."""

    def predict(self, paires: list[tuple[str, str]], **options) -> np.ndarray:
        """Garde les paires reçues, puis lit le score à la fin de chaque passage."""
        self.paires = paires
        return np.array([float(texte.split()[-1]) for _, texte in paires])


def creer_passage(nom: str, score: float, id: int = 0) -> models.ScoredPoint:
    """Crée un passage auquel le faux reranker donnera ce score."""
    fiche = {"id": nom, "contexte": f"{nom} > 4.2", "texte": f"note {score}"}
    return models.ScoredPoint(id=id, version=0, score=0.5, payload=fiche)


def test_reclasser_passages_met_le_meilleur_score_en_premier():
    """Le passage le mieux noté passe devant, même s'il était le dernier."""
    passages = [
        creer_passage("moyen", 0.4),
        creer_passage("mauvais", 0.1),
        creer_passage("bon", 0.9),
    ]

    resultats = reclasser_passages(FauxReranker(), "Quelle dose ?", passages)

    assert [r.payload["id"] for r in resultats] == ["bon", "moyen", "mauvais"]


def test_reclasser_passages_respecte_la_limite():
    """Le tri est fait avant la coupe : le bon passage était le dernier."""
    passages = [creer_passage(f"passage {n}", n) for n in range(4)]

    resultats = reclasser_passages(FauxReranker(), "Quelle dose ?", passages, limite=2)

    assert [r.payload["id"] for r in resultats] == ["passage 3", "passage 2"]


def test_reclasser_passages_donne_la_question_puis_le_passage():
    """L'ordre compte : inversé, bge donnerait de mauvais scores sans erreur."""
    reranker = FauxReranker()

    reclasser_passages(reranker, "Quelle dose ?", [creer_passage("DOLIPRANE", 1)])

    paire = tuple(reranker.paires[0])
    assert paire == ("Quelle dose ?", "DOLIPRANE > 4.2\nnote 1")


def test_reclasser_passages_accepte_deux_scores_egaux():
    """À égalité, l'ordre de harrier est gardé."""
    passages = [creer_passage("premier", 1), creer_passage("second", 1)]

    resultats = reclasser_passages(FauxReranker(), "Quelle dose ?", passages)

    assert [r.payload["id"] for r in resultats] == ["premier", "second"]


def test_reclasser_passages_remplace_le_score_sans_toucher_aux_passages_recus():
    """Le score renvoyé est celui de bge, et l'original garde celui de harrier."""
    passage = creer_passage("DOLIPRANE", 0.9)

    resultats = reclasser_passages(FauxReranker(), "Quelle dose ?", [passage])

    assert resultats[0].score == 0.9
    assert passage.score == 0.5


def test_fusionner_classements_prefere_un_passage_bien_place_partout():
    """Être 2e chez les deux vaut mieux qu'être 1er puis dernier."""
    a, b, c, d = (creer_passage(nom, 0, id) for id, nom in enumerate("abcd"))

    resultats = fusionner_classements([[a, b, c, d], [d, b, c, a]])

    assert [r.payload["id"] for r in resultats] == ["b", "a", "d", "c"]


def test_fusionner_classements_respecte_la_limite_et_donne_le_total():
    """Le score renvoyé est le total des points, sans changer les originaux."""
    a, b = creer_passage("a", 0, 1), creer_passage("b", 0, 2)

    (premier,) = fusionner_classements([[a, b], [a, b]], limite=1)

    assert premier.payload["id"] == "a"
    assert premier.score == pytest.approx(2 / 61)
    assert a.score == 0.5


def test_trouver_passages_combine_les_20_candidats_et_en_garde_5(
    monkeypatch: pytest.MonkeyPatch,
):
    """Le bon passage, 1er chez harrier mais 6e chez bge, n'est plus perdu."""

    def fausse_recherche(client, modele, question, limite):
        autres = [creer_passage(f"passage {n}", n, n) for n in range(1, limite)]
        # Cinq passages, de 15 à 19, ont une meilleure note
        return [creer_passage("bon", 14.5, 0), *autres]

    monkeypatch.setattr(reranking, "chercher_passages", fausse_recherche)

    resultats = trouver_passages(None, None, FauxReranker(), {}, "Quelle dose ?")

    assert len(resultats) == 5
    assert resultats[0].payload["id"] == "bon"


def test_trouver_passages_complete_la_question_pour_harrier_et_pour_bge(
    monkeypatch: pytest.MonkeyPatch,
):
    """Les deux modèles doivent lire la molécule à côté de la marque."""
    questions_recues = []

    def fausse_recherche(client, modele, question, limite):
        questions_recues.append(question)
        return [creer_passage("clopidogrel", 1)]

    monkeypatch.setattr(reranking, "chercher_passages", fausse_recherche)
    reranker = FauxReranker()

    trouver_passages(
        None, None, reranker, {"plavix": "clopidogrel"}, "Garder le Plavix ?"
    )

    attendue = "Garder le Plavix (clopidogrel) ?"
    assert questions_recues == [attendue]
    assert reranker.paires[0][0] == attendue
