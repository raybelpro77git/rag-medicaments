"""Tests de la recherche sémantique."""

import numpy as np
import pandas as pd
import pytest
from qdrant_client import QdrantClient

from rag_medicaments.recherche.semantique import CONSIGNE_QUESTION, chercher_passages
from rag_medicaments.vecteurs.preparer_index import (
    TAILLE_VECTEUR,
    creer_collection,
    indexer_passages,
)


class FauxModele:
    """Remplace harrier : toutes les questions vont dans la même direction."""

    def encode(self, texte: str, prompt_name: str | None = None) -> np.ndarray:
        """Note la question et la consigne reçues, puis renvoie un vecteur fixe."""
        self.recu = (texte, prompt_name)
        vecteur = np.zeros(TAILLE_VECTEUR, dtype=np.float32)
        vecteur[0] = 1
        return vecteur


@pytest.fixture
def client() -> QdrantClient:
    """Ouvre un Qdrant en mémoire avec trois passages, du plus loin au plus proche."""
    client = QdrantClient(":memory:")
    vecteurs = np.zeros((3, TAILLE_VECTEUR), dtype=np.float32)
    vecteurs[0, 1] = 1  # perpendiculaire à la question : score de 0
    vecteurs[1, :2] = [0.6, 0.8]  # score de 0,6
    vecteurs[2, 0] = 1  # même direction que la question : score de 1
    creer_collection(client)
    indexer_passages(
        client, pd.DataFrame({"id": ["loin", "moyen", "proche"]}), vecteurs
    )
    return client


def test_chercher_passages_classe_du_plus_proche_au_moins_proche(client: QdrantClient):
    """Chaque résultat contient la fiche du passage et son score."""
    resultats = chercher_passages(client, FauxModele(), "Quelle dose ?")

    assert [r.payload["id"] for r in resultats] == ["proche", "moyen", "loin"]
    assert [r.score for r in resultats] == pytest.approx([1, 0.6, 0], abs=1e-6)


def test_chercher_passages_respecte_la_limite(client: QdrantClient):
    """Seuls les meilleurs passages sont renvoyés."""
    resultats = chercher_passages(client, FauxModele(), "Quelle dose ?", limite=1)

    assert [r.payload["id"] for r in resultats] == ["proche"]


def test_chercher_passages_ajoute_la_consigne(client: QdrantClient):
    """La question est transformée avec la consigne prévue pour les questions."""
    modele = FauxModele()

    chercher_passages(client, modele, "Quelle dose ?")

    assert modele.recu == ("Quelle dose ?", CONSIGNE_QUESTION)
