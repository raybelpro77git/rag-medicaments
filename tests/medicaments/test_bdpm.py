"""Tests du chargement des fichiers de la BDPM."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from rag_medicaments.medicaments.bdpm import (
    COLONNES_COMPOSITIONS,
    COLONNES_PRESENTATIONS,
    COLONNES_SPECIALITES,
    charger_compositions,
    charger_presentations,
    charger_specialites,
)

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


def test_charger_presentations_relie_les_boites_au_medicament(tmp_path: Path) -> None:
    """Vérifie que deux boîtes d'un même médicament gardent leurs deux codes."""
    # Deux boîtes (CIP13 différents) du même médicament (même code CIS)
    fichier = tmp_path / "CIS_CIP_bdpm.txt"
    fichier.write_text(
        "00000001\t0000011\tplaquette de 30 comprimés\tPrésentation active\t"
        "Déclaration de commercialisation\t01/01/2020\t3400900000011\toui\t65%\t"
        "2,00\t3,02\t1,02\t\n"
        "00000001\t0000012\tplaquette de 90 comprimés\tPrésentation active\t"
        "Déclaration de commercialisation\t01/01/2020\t3400900000012\toui\t65%\t"
        "5,00\t7,76\t2,76\t\n",
        encoding="utf-8",
    )

    df = charger_presentations(fichier)

    assert list(df.columns) == COLONNES_PRESENTATIONS
    assert df["code_cis"].tolist() == ["00000001", "00000001"]
    assert df["cip13"].tolist() == ["3400900000011", "3400900000012"]


def test_charger_compositions_garde_le_sel_et_la_molecule(tmp_path: Path) -> None:
    """Vérifie que les formes SA et FT d'une molécule restent reliées."""
    # Une molécule décrite deux fois : son sel (SA) et sa partie active (FT).
    # Le nom du sel se termine par un espace, comme dans le vrai fichier.
    fichier = tmp_path / "CIS_COMPO_bdpm.txt"
    fichier.write_text(
        "00000001\tcomprimé\t00011\tBÉSILATE D'EXEMPLOL \t6,94 mg\t"
        "un comprimé\tSA\t1\n"
        "00000001\tcomprimé\t00012\tEXEMPLOL\t5 mg\tun comprimé\tFT\t1\n",
        encoding="cp1252",
    )

    df = charger_compositions(fichier)

    assert list(df.columns) == COLONNES_COMPOSITIONS
    assert df["substance"].tolist() == ["BÉSILATE D'EXEMPLOL", "EXEMPLOL"]
    assert df["nature_composant"].tolist() == ["SA", "FT"]
    assert df["numero_liaison"].nunique() == 1
