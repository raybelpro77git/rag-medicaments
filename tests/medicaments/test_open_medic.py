"""Tests du chargement des données Open Medic."""

from collections.abc import Callable
from pathlib import Path

import pytest

from rag_medicaments.medicaments.open_medic import (
    CODE_CIP13_INCONNU,
    charger_open_medic,
)

LIGNES = (
    "CIP13;l_cip13;nbc;REM;BSE;BOITES\n"
    "3400935955838;EXEMPLOL 1G CPR 8;10;1.234,56;2.000,00;25\n"
    f"{CODE_CIP13_INCONNU};INCONNU;5;100,00;150,00;5\n"
)

LIGNES_SANS_BOITES = (
    "CIP13;l_cip13;nbc;REM;BSE\n3400935955838;EXEMPLOL 1G CPR 8;10;1.234,56;2.000,00\n"
)


@pytest.fixture
def fichier_open_medic(tmp_path: Path) -> Callable[..., Path]:
    """Retourne une fabrique qui écrit un contenu CSV dans un fichier temporaire."""

    def _creer(contenu: str = LIGNES) -> Path:
        fichier = tmp_path / "open_medic.csv"
        fichier.write_text(contenu, encoding="utf-8")
        return fichier

    return _creer


def test_charger_open_medic_nettoie_et_renomme(
    fichier_open_medic: Callable[..., Path],
) -> None:
    """Vérifie la suppression de la ligne INCONNU et le renommage des colonnes."""
    df = charger_open_medic(fichier_open_medic())

    assert len(df) == 1
    assert list(df.columns) == [
        "cip13",
        "libelle",
        "nb_beneficiaires",
        "montant_rembourse",
        "base_remboursement",
        "nb_boites",
    ]
    assert df.loc[0, "cip13"] == "3400935955838"


def test_charger_open_medic_convertit_les_nombres(
    fichier_open_medic: Callable[..., Path],
) -> None:
    """Vérifie que les montants au format français sont bien convertis en float."""
    df = charger_open_medic(fichier_open_medic())

    assert df.loc[0, "montant_rembourse"] == 1234.56
    assert df.loc[0, "base_remboursement"] == 2000.0


def test_charger_open_medic_colonne_manquante(
    fichier_open_medic: Callable[..., Path],
) -> None:
    """Vérifie qu'une ValueError est levée si la colonne BOITES est absente."""
    fichier = fichier_open_medic(LIGNES_SANS_BOITES)

    with pytest.raises(ValueError, match="BOITES"):
        charger_open_medic(fichier)
