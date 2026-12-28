"""Tests du reclassement des passages."""

import numpy as np
import pytest
from qdrant_client import models

from rag_medicaments.recherche import reranking
from rag_medicaments.recherche.reranking import reclasser_passages, trouver_passages


class FauxReranker:
    """Remplace bge : le score est écrit dans le texte du passage."""

    def predict(self, paires: list[tuple[str, str]], **options) -> np.ndarray:
        """Garde les paires reçues, puis lit le score à la fin de chaque passage."""
        self.paires = paires
        return np.array([float(texte.split()[-1]) for _, texte in paires])


def creer_passage(nom: str, score: float) -> models.ScoredPoint:
    """Crée un passage auquel le faux reranker donnera ce score."""
    fiche = {"id": nom, "contexte": f"{nom} > 4.2", "texte": f"note {score}"}
    return models.ScoredPoint(id=0, version=0, score=0.5, payload=fiche)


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


def test_trouver_passages_trie_20_candidats_et_en_garde_5(
    monkeypatch: pytest.MonkeyPatch,
):
    """Le bon passage est sauvé même si harrier l'avait mis en dernier."""

    def fausse_recherche(client, modele, question, limite):
        return [creer_passage(f"passage {n}", n) for n in range(limite)]

    monkeypatch.setattr(reranking, "chercher_passages", fausse_recherche)

    resultats = trouver_passages(None, None, FauxReranker(), {}, "Quelle dose ?")

    assert [r.payload["id"] for r in resultats] == [
        "passage 19",
        "passage 18",
        "passage 17",
        "passage 16",
        "passage 15",
    ]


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
