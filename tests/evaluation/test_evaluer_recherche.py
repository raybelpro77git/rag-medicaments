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
    """Remplace harrier : chaque question connue a sa propre direction."""

    def encode(self, texte: str, prompt_name: str | None = None) -> np.ndarray:
        """Renvoie un vecteur proche du premier ou du deuxième passage."""
        vecteur = np.zeros(TAILLE_VECTEUR, dtype=np.float32)
        # « foie » reste plus proche du passage sur la dose : son rang est 2
        vecteur[:2] = {"dose": [1, 0], "foie": [0.8, 0.6]}[texte]
        return vecteur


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
    resultats = evaluer_recherche(client, FauxModele(), [DOSE, FOIE, RATEE])

    assert resultats == [
        {"id": "q001", "type": "posologie", "question": "dose", "rang": 1},
        {"id": "q002", "type": "contre-indication", "question": "foie", "rang": 2},
        {"id": "q003", "type": "posologie", "question": "dose", "rang": None},
    ]


def test_evaluer_recherche_ignore_les_pieges(client: QdrantClient):
    """Une question sans réponse attendue n'a pas de rang."""
    resultats = evaluer_recherche(client, FauxModele(), [PIEGE, DOSE])

    assert [resultat["id"] for resultat in resultats] == ["q001"]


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
