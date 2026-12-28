"""Tests de l'évaluation de la recherche."""

import logging

import numpy as np
import pandas as pd
import pytest
from qdrant_client import QdrantClient

from rag_medicaments.evaluation.evaluer_recherche import (
    afficher_bilan,
    evaluer_recherche,
)
from rag_medicaments.vecteurs.preparer_index import (
    TAILLE_VECTEUR,
    creer_collection,
    indexer_passages,
)

DOSE = {
    "id": "q001",
    "type": "posologie",
    "question": "dose",
    "attendus": [{"id_section": "111-4.2", "extrait": "8 heures"}],
}
FOIE = {
    "id": "q002",
    "type": "contre-indication",
    "question": "foie",
    "attendus": [{"id_section": "222-4.3", "extrait": "hépatique"}],
}
RATEE = {
    "id": "q003",
    "type": "posologie",
    "question": "dose",
    "attendus": [{"id_section": "999-4.2", "extrait": "introuvable"}],
}
PIEGE = {
    "id": "q004",
    "type": "médicament absent",
    "question": "dose",
    "attendus": [],
}


class FauxModele:
    """Remplace harrier : tout ressemble surtout au deuxième passage."""

    def encode(self, texte: str, prompt_name: str | None = None) -> np.ndarray:
        """Renvoie toujours le même vecteur."""
        vecteur = np.zeros(TAILLE_VECTEUR, dtype=np.float32)
        # Le faux reranker inverse ensuite cet ordre : la dose passe devant
        vecteur[:2] = [0.6, 0.8]
        return vecteur


class FauxReranker:
    """Remplace bge : inverse l'ordre de harrier, pour voir s'il est utilisé."""

    def predict(self, paires: list[tuple[str, str]], **options) -> np.ndarray:
        """Donne le meilleur score au dernier passage."""
        return np.arange(len(paires))


@pytest.fixture
def client() -> QdrantClient:
    """Ouvre un Qdrant en mémoire avec un passage par direction."""
    client = QdrantClient(":memory:")
    passages = pd.DataFrame(
        {
            "id_section": ["111-4.2", "222-4.3"],
            "contexte": ["Posologie", "Contre-indications"],
            "texte": ["Toutes les 8 heures.", "Insuffisance hépatique."],
        }
    )
    creer_collection(client)
    indexer_passages(client, passages, np.eye(2, TAILLE_VECTEUR, dtype=np.float32))
    return client


def test_evaluer_recherche_donne_le_rang_de_chaque_question(client: QdrantClient):
    """Une fiche par question, dans le même ordre, avec None si elle est ratée."""
    resultats = evaluer_recherche(
        client, FauxModele(), FauxReranker(), {}, [DOSE, FOIE, RATEE]
    )

    assert resultats == [
        {"id": "q001", "type": "posologie", "question": "dose", "rang": 1},
        {"id": "q002", "type": "contre-indication", "question": "foie", "rang": 2},
        {"id": "q003", "type": "posologie", "question": "dose", "rang": None},
    ]


def test_evaluer_recherche_ignore_les_pieges(client: QdrantClient):
    """Une question sans réponse attendue n'a pas de rang."""
    resultats = evaluer_recherche(
        client, FauxModele(), FauxReranker(), {}, [PIEGE, DOSE]
    )

    assert [resultat["id"] for resultat in resultats] == ["q001"]


def test_evaluer_recherche_garde_la_difficulte(client: QdrantClient):
    """Elle sert à savoir quelles questions une amélioration aide."""
    question = {**DOSE, "difficulte": "abréviation"}

    resultats = evaluer_recherche(client, FauxModele(), FauxReranker(), {}, [question])

    assert resultats[0]["difficulte"] == "abréviation"


def test_afficher_bilan_donne_les_scores_et_les_questions_ratees(
    caplog: pytest.LogCaptureFixture,
):
    """Le total, chaque type et les questions ratées sont affichés."""
    resultats = [
        {"id": "q001", "type": "posologie", "question": "dose", "rang": 1},
        {"id": "q002", "type": "contre-indication", "question": "foie", "rang": 2},
        {"id": "q003", "type": "posologie", "question": "autre", "rang": None},
    ]

    with caplog.at_level(logging.INFO):
        afficher_bilan(resultats)

    total, posologie, contre_indication, ratee = caplog.messages
    assert "3 questions | Recall@5 :  67 % | MRR : 0.50" in total
    assert "2 questions | Recall@5 :  50 % | MRR : 0.50" in posologie
    assert "1 questions | Recall@5 : 100 % | MRR : 0.50" in contre_indication
    assert ratee == "Ratée : q003 autre"


def test_afficher_bilan_ajoute_les_scores_par_difficulte(
    caplog: pytest.LogCaptureFixture,
):
    """Une ligne par difficulté, après les types."""
    resultats = [
        {
            "id": "r001",
            "type": "posologie",
            "difficulte": "autre nom",
            "question": "dose",
            "rang": 1,
        },
        {
            "id": "r002",
            "type": "posologie",
            "difficulte": "abréviation",
            "question": "foie",
            "rang": 4,
        },
    ]

    with caplog.at_level(logging.INFO):
        afficher_bilan(resultats)

    _, _, autre_nom, abreviation = caplog.messages
    assert "autre nom" in autre_nom
    assert "1 questions | Recall@5 : 100 % | MRR : 1.00" in autre_nom
    assert "abréviation" in abreviation
    assert "1 questions | Recall@5 : 100 % | MRR : 0.25" in abreviation
