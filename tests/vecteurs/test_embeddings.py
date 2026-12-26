"""Tests de la transformation des passages en vecteurs."""

import numpy as np

from rag_medicaments.vecteurs.embeddings import vectoriser


class FauxModele:
    """Remplace harrier, pour tester sans télécharger 1,2 Go."""

    def encode(self, textes: list[str], **options) -> np.ndarray:
        """Donne à chaque texte un vecteur qui dépend de sa longueur."""
        return np.array([[len(texte), 1.0] for texte in textes], dtype=np.float16)


def test_vectoriser_renvoie_des_vecteurs_de_longueur_1_dans_l_ordre():
    """Chaque ligne correspond à son texte, et sa longueur vaut 1."""
    vecteurs = vectoriser(FauxModele(), ["abc", "a"])

    assert vecteurs.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vecteurs, axis=1), 1, rtol=1e-6)
    np.testing.assert_allclose(vecteurs[0], np.array([3, 1]) / np.sqrt(10), rtol=1e-6)
    np.testing.assert_allclose(vecteurs[1], np.array([1, 1]) / np.sqrt(2), rtol=1e-6)
