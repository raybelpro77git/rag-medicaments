"""Tests du chargement des fichiers de la BDPM."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from rag_medicaments.bdpm import COLONNES_SPECIALITES, charger_specialites

# Deux lignes au format BDPM : 12 colonnes séparées par des tabulations
LIGNES = (
    "00000001\tEXEMPLOL 100 mg, comprimé\tcomprimé\torale\tAutorisation active\t"
    "Procédure nationale\tCommercialisée\t01/01/2020\t\t\t LABO TEST\tNon\n"
    "00000002\tFICTIVINE 5 mg, gélule\tgélule\torale\tAutorisation active\t"
    "Procédure nationale\tNon commercialisée\t02/02/2021\t\t\t LABO TEST\tNon\n"
)


@pytest.fixture
def fichier_bdpm(tmp_path: Path) -> Callable[..., Path]:
    """Retourne une fabrique qui écrit LIGNES dans un fichier temporaire."""

    def _creer(encodage: str = "utf-8") -> Path:
        fichier = tmp_path / "CIS_bdpm.txt"
        fichier.write_text(LIGNES, encoding=encodage)
        return fichier

    return _creer


@pytest.mark.parametrize("encodage", ["utf-8", "cp1252"])
def test_charger_specialites_lit_les_deux_encodages(
    fichier_bdpm: Callable[..., Path], encodage: str
) -> None:
    """Vérifie que la fonction lit correctement un fichier en UTF-8 et en cp1252."""
    df = charger_specialites(fichier_bdpm(encodage))

    assert len(df) == 2
    assert list(df.columns) == COLONNES_SPECIALITES
    assert df.loc[0, "forme_pharmaceutique"] == "comprimé"


def test_charger_specialites_nettoie_et_garde_les_zeros(
    fichier_bdpm: Callable[..., Path],
) -> None:
    """Vérifie le nettoyage des espaces, les zéros en tête et les NaN conservés."""
    df = charger_specialites(fichier_bdpm())

    assert df.loc[0, "titulaires"] == "LABO TEST"
    assert df.loc[0, "code_cis"] == "00000001"
    assert pd.isna(df.loc[0, "statut_bdm"])