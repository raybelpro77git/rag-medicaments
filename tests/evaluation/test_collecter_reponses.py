"""Tests de la collecte des réponses, sans harrier, ni bge, ni Ollama."""

import numpy as np
import pandas as pd
import pytest
from ollama import ChatResponse, Message
from qdrant_client import QdrantClient

from rag_medicaments.evaluation.collecter_reponses import collecter_reponses
from rag_medicaments.vecteurs.preparer_index import (
    TAILLE_VECTEUR,
    creer_collection,
    indexer_passages,
)

NORMALE = {
    "id": "q001",
    "type": "contre-indication",
    "question": "Et le foie ?",
    "attendus": [{"id_section": "111-4.3", "extrait": "hépatique"}],
}
PIEGE = {
    "id": "q002",
    "type": "médicament absent",
    "question": "Et l'Efferalgan ?",
    "attendus": [],
}


class FauxModele:
    """Remplace harrier : tout ressemble surtout au premier passage."""

    def encode(self, texte: str, prompt_name: str | None = None) -> np.ndarray:
        """Renvoie toujours le même vecteur."""
        vecteur = np.zeros(TAILLE_VECTEUR, dtype=np.float32)
        vecteur[:2] = [0.8, 0.6]
        return vecteur


class FauxReranker:
    """Remplace bge : inverse l'ordre de harrier, pour voir s'il est utilisé."""

    def predict(self, paires: list[tuple[str, str]], **options) -> np.ndarray:
        """Donne le meilleur score au dernier passage."""
        return np.arange(len(paires))


class FauxOllama:
    """Remplace Ollama : répète la question reçue."""

    def chat(self, model: str, messages: list[dict], options: dict) -> ChatResponse:
        """Renvoie la dernière partie du prompt, celle de la question."""
        question = messages[-1]["content"].split("\n\n")[-1]
        return ChatResponse(message=Message(role="assistant", content=question))


@pytest.fixture
def client_qdrant() -> QdrantClient:
    """Ouvre un Qdrant en mémoire avec deux passages."""
    client = QdrantClient(":memory:")
    passages = pd.DataFrame(
        {
            "id": ["111-4.2-1", "111-4.3-1"],
            "id_section": ["111-4.2", "111-4.3"],
            "contexte": ["DOLIPRANE > 4.2", "DOLIPRANE > 4.3"],
            "texte": ["8 heures minimum.", "Insuffisance hépatique sévère."],
        }
    )
    creer_collection(client)
    indexer_passages(client, passages, np.eye(2, TAILLE_VECTEUR, dtype=np.float32))
    return client


def test_collecter_reponses_garde_de_quoi_juger(client_qdrant: QdrantClient):
    """Une fiche par question, avec la réponse, les passages et le rang."""
    fiches = collecter_reponses(
        client_qdrant, FauxModele(), FauxReranker(), {}, FauxOllama(), [NORMALE]
    )

    assert fiches == [
        {
            **NORMALE,
            "reponse": "Question : Et le foie ?",
            "passages": ["111-4.3-1", "111-4.2-1"],
            "rang": 1,
        }
    ]


def test_collecter_reponses_pose_aussi_les_pieges(client_qdrant: QdrantClient):
    """Un piège a une réponse, mais pas de rang."""
    fiches = collecter_reponses(
        client_qdrant, FauxModele(), FauxReranker(), {}, FauxOllama(), [NORMALE, PIEGE]
    )

    assert [fiche["id"] for fiche in fiches] == ["q001", "q002"]
    assert fiches[1]["reponse"] == "Question : Et l'Efferalgan ?"
    assert fiches[1]["rang"] is None
