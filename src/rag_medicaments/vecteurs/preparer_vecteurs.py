"""Calcule et enregistre le vecteur de chaque passage.

Usage, depuis la racine du projet, après preparer_passages :
    uv run python -m rag_medicaments.vecteurs.preparer_vecteurs
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from rag_medicaments.passages.preparer_passages import FICHIER_PASSAGES
from rag_medicaments.vecteurs.embeddings import (
    VERSION_MODELE,
    charger_modele,
    vectoriser,
)

logger = logging.getLogger(__name__)

FICHIER_VECTEURS = Path("data/processed/vecteurs.npz")


def assembler_textes(passages: pd.DataFrame) -> list[str]:
    """Réunit l'étiquette et le texte de chaque passage, pour le modèle.

    Args:
        passages: Tableau écrit par preparer_passages, avec les colonnes
            « contexte » et « texte ».

    Returns:
        Un texte par passage, dans l'ordre des lignes du tableau.
    """
    # L'étiquette est placée en premier : le modèle lit de gauche à droite, donc
    # tous les mots du passage peuvent en tenir compte
    return (passages["contexte"] + "\n\n" + passages["texte"]).tolist()


def preparer_vecteurs(chemin_passages: Path, sortie: Path) -> np.ndarray:
    """Lit les passages, calcule leurs vecteurs et les enregistre.

    Le fichier écrit contient trois tableaux :
        - « ids » : l'identifiant de chaque passage ;
        - « vecteurs » : une ligne par passage, dans le même ordre que « ids » ;
        - « version_modele » : la version de harrier utilisée.

    Args:
        chemin_passages: Fichier JSONL écrit par preparer_passages.
        sortie: Fichier NumPy (.npz) à écrire.

    Returns:
        Les vecteurs enregistrés.
    """
    # dtype et convert_dates : garder les codes et les dates en texte
    passages = pd.read_json(
        chemin_passages, lines=True, dtype=False, convert_dates=False
    )
    vecteurs = vectoriser(charger_modele(), assembler_textes(passages))

    sortie.parent.mkdir(parents=True, exist_ok=True)
    # Les identifiants sont enregistrés avec les vecteurs : se fier seulement à
    # l'ordre des lignes pourrait attribuer une dose au mauvais médicament
    np.savez(
        sortie,
        ids=passages["id"].to_numpy(dtype=str),
        vecteurs=vecteurs,
        version_modele=VERSION_MODELE,
    )
    logger.info(
        "%d vecteurs de %d nombres enregistrés dans %s", *vecteurs.shape, sortie
    )
    return vecteurs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    preparer_vecteurs(FICHIER_PASSAGES, FICHIER_VECTEURS)
