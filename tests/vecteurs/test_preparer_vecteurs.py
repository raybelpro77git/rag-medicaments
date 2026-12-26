"""Tests de la préparation des vecteurs."""

import json

import numpy as np
import pandas as pd

from rag_medicaments.vecteurs import preparer_vecteurs as module
from rag_medicaments.vecteurs.preparer_vecteurs import (
    assembler_textes,
    preparer_vecteurs,
)


def test_assembler_textes_place_l_etiquette_avant_le_texte():
    """Chaque étiquette reste avec son texte, dans l'ordre des lignes."""
    passages = pd.DataFrame(
        {
            "contexte": ["DOLIPRANE > 4.2 Posologie", "RAMIPRIL > 4.6 Grossesse"],
            "texte": ["2000 mg/j", "Contre-indiqué."],
        }
    )

    assert assembler_textes(passages) == [
        "DOLIPRANE > 4.2 Posologie\n\n2000 mg/j",
        "RAMIPRIL > 4.6 Grossesse\n\nContre-indiqué.",
    ]


def test_preparer_vecteurs_garde_le_lien_entre_un_vecteur_et_son_passage(
    tmp_path, monkeypatch
):
    """Chaque identifiant est enregistré sur la même ligne que son vecteur."""
    # Un faux calcul remplace harrier : le vecteur contient la longueur du texte
    monkeypatch.setattr(module, "charger_modele", lambda: None)
    monkeypatch.setattr(
        module,
        "vectoriser",
        lambda modele, textes: np.array([[len(t)] for t in textes], dtype=np.float32),
    )
    passages = [
        {"id": "00000001-4.2-1", "contexte": "A", "texte": "1"},
        {"id": "00000002-4.2-1", "contexte": "B", "texte": "12345"},
    ]
    entree = tmp_path / "passages.jsonl"
    entree.write_text("\n".join(map(json.dumps, passages)), encoding="utf-8")
    sortie = tmp_path / "processed" / "vecteurs.npz"

    preparer_vecteurs(entree, sortie)

    with np.load(sortie) as fichier:
        assert fichier["ids"].tolist() == ["00000001-4.2-1", "00000002-4.2-1"]
        assert fichier["vecteurs"].tolist() == [[4.0], [8.0]]
        assert str(fichier["version_modele"]) == module.VERSION_MODELE
