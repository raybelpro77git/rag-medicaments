"""Tests du RAG complet, sans harrier, ni bge, ni Ollama."""

import numpy as np
import pandas as pd
import pytest
from ollama import ChatResponse, Message
from qdrant_client import QdrantClient

from rag_medicaments.rag import Reponse, repondre
from rag_medicaments.vecteurs.preparer_index import (
    TAILLE_VECTEUR,
    creer_collection,
    indexer_passages,
)

QUESTION = "Et le foie ?"


class FauxModele:
    """Remplace harrier : la question ressemble surtout au premier passage."""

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
    """Remplace Ollama : garde le texte reçu et renvoie une réponse fixe."""

    def chat(self, model: str, messages: list[dict], options: dict) -> ChatResponse:
        """Garde le dernier message, celui qui contient les passages."""
        self.prompt = messages[-1]["content"]
        return ChatResponse(message=Message(role="assistant", content="Non [1]."))


@pytest.fixture
def client_qdrant() -> QdrantClient:
    """Ouvre un Qdrant en mémoire avec deux passages."""
    client = QdrantClient(":memory:")
    passages = pd.DataFrame(
        {
            "contexte": ["DOLIPRANE > 4.2", "DOLIPRANE > 4.3"],
            "texte": ["8 heures minimum.", "Insuffisance hépatique sévère."],
        }
    )
    creer_collection(client)
    indexer_passages(client, passages, np.eye(2, TAILLE_VECTEUR, dtype=np.float32))
    return client


def test_repondre_renvoie_le_texte_et_les_passages(client_qdrant: QdrantClient):
    """Les passages accompagnent la réponse, dans l'ordre du reranker."""
    reponse = repondre(
        client_qdrant, FauxModele(), FauxReranker(), {}, FauxOllama(), QUESTION
    )

    assert isinstance(reponse, Reponse)
    assert reponse.texte == "Non [1]."
    assert [passage.payload["contexte"] for passage in reponse.passages] == [
        "DOLIPRANE > 4.3",
        "DOLIPRANE > 4.2",
    ]


def test_repondre_donne_au_llm_la_question_et_les_passages_trouves(
    client_qdrant: QdrantClient,
):
    """Le LLM lit bien ce que la recherche a trouvé."""
    ollama = FauxOllama()

    repondre(client_qdrant, FauxModele(), FauxReranker(), {}, ollama, QUESTION)

    assert "[1] DOLIPRANE > 4.3\nInsuffisance hépatique sévère." in ollama.prompt
    assert ollama.prompt.endswith("Question : Et le foie ?")


def test_repondre_donne_au_llm_la_molecule_de_la_marque(client_qdrant: QdrantClient):
    """Le LLM doit pouvoir relier la marque aux passages sur la molécule."""
    ollama = FauxOllama()

    repondre(
        client_qdrant,
        FauxModele(),
        FauxReranker(),
        {"plavix": "clopidogrel"},
        ollama,
        "Garder le Plavix ?",
    )

    assert ollama.prompt.endswith("Question : Garder le Plavix (clopidogrel) ?")
