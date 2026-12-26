"""Transformation des passages en vecteurs, avec le modèle harrier."""

import numpy as np
from sentence_transformers import SentenceTransformer

MODELE = "microsoft/harrier-oss-v1-0.6b"
# Version exacte du modèle : une mise à jour changerait les vecteurs, et ceux
# déjà enregistrés ne seraient plus comparables à ceux des questions
VERSION_MODELE = "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee"

# Textes traités en même temps par la carte graphique (8 Go)
BATCH_SIZE = 8


def charger_modele() -> SentenceTransformer:
    """Charge harrier, sur la carte graphique s'il y en a une.

    Le modèle (1,2 Go) est téléchargé au premier appel, puis relu sur le disque.

    Returns:
        Le modèle complet : 28 blocs, dernier token, puis normalisation.
    """
    # « auto » garde le format d'origine des poids (bfloat16), deux fois plus
    # léger que float32
    return SentenceTransformer(
        MODELE, revision=VERSION_MODELE, model_kwargs={"dtype": "auto"}
    )


def vectoriser(
    modele: SentenceTransformer, textes: list[str], batch_size: int = BATCH_SIZE
) -> np.ndarray:
    """Transforme chaque texte en un vecteur de longueur 1.

    Aucune consigne n'est ajoutée : le modèle en attend une devant les
    questions, mais pas devant les passages.

    Args:
        modele: Modèle renvoyé par charger_modele.
        textes: Textes à transformer.
        batch_size: Nombre de textes traités en même temps. À baisser si la
            mémoire de la carte graphique ne suffit pas.

    Returns:
        Un tableau d'une ligne par texte, dans le même ordre, et de 1 024
        colonnes.
    """
    vecteurs = modele.encode(
        textes, batch_size=batch_size, show_progress_bar=len(textes) > batch_size
    ).astype(np.float32)
    # La normalisation du modèle est faite en bfloat16, peu précis : la longueur
    # vaut 0,999. On la refait en float32 pour que le score soit un vrai cosinus
    return vecteurs / np.linalg.norm(vecteurs, axis=1, keepdims=True)
