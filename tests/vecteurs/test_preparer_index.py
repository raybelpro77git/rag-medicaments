"""Tests du rangement des passages dans Qdrant."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from qdrant_client import QdrantClient, models

from rag_medicaments.vecteurs.embeddings import VERSION_MODELE
from rag_medicaments.vecteurs.preparer_index import (
    COLLECTION,
    TAILLE_VECTEUR,
    creer_collection,
    indexer_passages,
    preparer_index,
)


@pytest.fixture
def client() -> QdrantClient:
    """Ouvre un Qdrant vide, gardé seulement en mémoire."""
    return QdrantClient(":memory:")


def test_creer_collection_prepare_une_collection_vide(client: QdrantClient):
    """La collection attend des vecteurs de la bonne taille, comparés en cosinus."""
    creer_collection(client)

    parametres = client.get_collection(COLLECTION).config.params.vectors
    assert parametres.size == TAILLE_VECTEUR
    assert parametres.distance == models.Distance.COSINE
    assert client.count(COLLECTION).count == 0


def test_creer_collection_remplace_l_ancienne(client: QdrantClient):
    """Relancer la fonction vide la collection, sans erreur."""
    creer_collection(client)
    client.upsert(COLLECTION, [models.PointStruct(id=0, vector=[1.0] * TAILLE_VECTEUR)])

    creer_collection(client)

    assert client.count(COLLECTION).count == 0


def test_indexer_passages_range_chaque_fiche_avec_son_vecteur(client: QdrantClient):
    """La recherche d'un vecteur renvoie la fiche complète du bon passage.

    Une date absente reste vide (None).
    """
    fiches = [
        {"id": "00000001-4.2-1", "texte": "2000 mg/j", "date_notification": None},
        {
            "id": "00000002-4.6-1",
            "texte": "À éviter.",
            "date_notification": "2026-01-15",
        },
    ]
    vecteurs = np.zeros((2, TAILLE_VECTEUR), dtype=np.float32)
    vecteurs[0, 0] = vecteurs[1, 1] = 1  # deux vecteurs perpendiculaires
    creer_collection(client)

    indexer_passages(client, pd.DataFrame(fiches), vecteurs)

    assert client.count(COLLECTION).count == 2
    for vecteur, fiche in zip(vecteurs, fiches, strict=True):
        resultat = client.query_points(COLLECTION, query=vecteur, limit=1).points[0]
        assert resultat.payload == fiche
        assert resultat.score == pytest.approx(1)


def test_indexer_passages_refuse_des_tailles_differentes(client: QdrantClient):
    """Un passage sans vecteur serait oublié sans aucun message."""
    creer_collection(client)
    vecteur = np.ones((1, TAILLE_VECTEUR), dtype=np.float32)

    with pytest.raises(ValueError, match="2 passages, mais 1 vecteurs"):
        indexer_passages(client, pd.DataFrame({"id": ["a", "b"]}), vecteur)


@pytest.fixture
def ecrire_fichiers(tmp_path: Path):
    """Renvoie une fonction qui écrit un passage et son vecteur."""

    def ecrire(id_vecteur: str, version: str) -> tuple[Path, Path, Path]:
        fiche = {"id": "00000001-4.2-1", "code_cis": "00000001", "texte": "2000 mg/j"}
        chemin_passages = tmp_path / "passages.jsonl"
        chemin_passages.write_text(json.dumps(fiche), encoding="utf-8")
        chemin_vecteurs = tmp_path / "vecteurs.npz"
        np.savez(
            chemin_vecteurs,
            ids=[id_vecteur],
            vecteurs=np.ones((1, TAILLE_VECTEUR), dtype=np.float32),
            version_modele=version,
        )
        return chemin_passages, chemin_vecteurs, tmp_path / "qdrant"

    return ecrire


def test_preparer_index_enregistre_les_passages_sur_le_disque(ecrire_fichiers):
    """Les passages sont encore là quand on rouvre le dossier."""
    chemins = ecrire_fichiers("00000001-4.2-1", VERSION_MODELE)

    preparer_index(*chemins)

    client = QdrantClient(path=str(chemins[2]))
    fiche = client.retrieve(COLLECTION, [0])[0].payload
    client.close()
    assert fiche == {
        "id": "00000001-4.2-1",
        "code_cis": "00000001",
        "texte": "2000 mg/j",
    }


@pytest.mark.parametrize(
    ("id_vecteur", "version", "message"),
    [
        ("00000002-4.2-1", VERSION_MODELE, "ne correspondent pas"),
        ("00000001-4.2-1", "autre", "autre version"),
    ],
)
def test_preparer_index_refuse_des_vecteurs_perimes(
    ecrire_fichiers, id_vecteur: str, version: str, message: str
):
    """Rien n'est rangé si les vecteurs ne sont pas ceux des passages."""
    chemins = ecrire_fichiers(id_vecteur, version)

    with pytest.raises(ValueError, match=message):
        preparer_index(*chemins)
    assert not chemins[2].exists()
