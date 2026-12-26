"""Range les vecteurs et les fiches des passages dans Qdrant.

Usage, depuis la racine du projet, après preparer_vecteurs :
    uv run python -m rag_medicaments.vecteurs.preparer_index
"""

import logging
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models

from rag_medicaments.passages.preparer_passages import FICHIER_PASSAGES
from rag_medicaments.vecteurs.embeddings import VERSION_MODELE
from rag_medicaments.vecteurs.preparer_vecteurs import FICHIER_VECTEURS

logger = logging.getLogger(__name__)

# Dossier où Qdrant enregistre ses données : il est créé automatiquement
DOSSIER_QDRANT = Path("data/qdrant")

COLLECTION = "passages"
TAILLE_VECTEUR = 1024


def creer_collection(client: QdrantClient) -> None:
    """Crée une collection vide pour les passages.

    Si la collection existe déjà, elle est supprimée puis recréée : relancer la
    commande ne laisse donc jamais d'anciens passages.

    Args:
        client: Connexion à Qdrant.
    """
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(
            size=TAILLE_VECTEUR, distance=models.Distance.COSINE
        ),
    )


def indexer_passages(
    client: QdrantClient, passages: pd.DataFrame, vecteurs: np.ndarray
) -> None:
    """Range chaque vecteur dans la collection, avec la fiche de son passage.

    Args:
        client: Connexion à Qdrant, avec une collection déjà créée.
        passages: Tableau écrit par preparer_passages. Toutes ses colonnes sont
            gardées dans le payload.
        vecteurs: Une ligne par passage, dans le même ordre que « passages ».
    """
    # pandas note une date absente NaN, que Qdrant ne sait pas enregistrer comme
    # une valeur vide : on la remplace par None
    passages = passages.astype(object).where(passages.notna(), None)
    n = len(passages)

    if n != len(vecteurs):
        raise ValueError(f"{n} passages, mais {len(vecteurs)} vecteurs")

    client.upload_collection(
        COLLECTION,
        vectors=vecteurs,
        payload=passages.to_dict("records"),
        ids=range(n),
    )


def preparer_index(
    chemin_passages: Path, chemin_vecteurs: Path, dossier_qdrant: Path
) -> None:
    """Lit les passages et leurs vecteurs, puis les range dans Qdrant.

    Args:
        chemin_passages: Fichier JSONL écrit par preparer_passages.
        chemin_vecteurs: Fichier NumPy écrit par preparer_vecteurs.
        dossier_qdrant: Dossier où Qdrant enregistre ses données.

    Raises:
        ValueError: Si les vecteurs ne correspondent pas aux passages, ou s'ils
            viennent d'une autre version de harrier.
    """
    # dtype=False : garder les codes et les dates en texte
    passages = pd.read_json(chemin_passages, lines=True, dtype=False)
    with np.load(chemin_vecteurs) as fichier:
        ids = fichier["ids"].tolist()
        vecteurs = fichier["vecteurs"]
        version = str(fichier["version_modele"])

    # Tout vérifier avant de toucher à la collection : un vecteur relié au mauvais
    # passage donnerait la dose d'un autre médicament
    if ids != passages["id"].tolist():
        raise ValueError(
            "Les vecteurs ne correspondent pas aux passages : relancer "
            "preparer_vecteurs"
        )
    if version != VERSION_MODELE:
        raise ValueError(
            "Les vecteurs viennent d'une autre version du modèle : relancer "
            "preparer_vecteurs"
        )

    # closing ferme la connexion à la fin, même en cas d'erreur
    with closing(QdrantClient(path=str(dossier_qdrant))) as client:
        creer_collection(client)
        indexer_passages(client, passages, vecteurs)
        nombre = client.count(COLLECTION).count
    logger.info("%d passages rangés dans %s", nombre, dossier_qdrant)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    preparer_index(FICHIER_PASSAGES, FICHIER_VECTEURS, DOSSIER_QDRANT)
