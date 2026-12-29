"""Tests du choix des molécules de mesure et d'entraînement."""

import pandas as pd
import pytest

from rag_medicaments.lecture.groupes import (
    GROUPE_ENTRAINEMENT,
    GROUPE_MESURE,
    choisir_molecules_distinctes,
    lister_substances,
    ont_une_substance_commune,
    repartir_groupes,
)


@pytest.mark.parametrize(
    ("molecule", "attendu"),
    [
        ("METFORMINE + SITAGLIPTINE", {"METFORMINE", "SITAGLIPTINE"}),
        ("ACÉTATE DE FLÉCAÏNIDE", {"FLÉCAÏNIDE"}),
        ("ACIDE VALPROÏQUE + VALPROATE DE SODIUM", {"VALPROÏQUE"}),
        ("CHLORURE DE SODIUM", {"CHLORURE", "SODIUM"}),
        ("MACROGOL 4000", {"MACROGOL"}),
    ],
)
def test_lister_substances(molecule: str, attendu: set[str]) -> None:
    """Vérifie que les sels et les nombres ne comptent pas."""
    assert lister_substances(molecule) == attendu


@pytest.mark.parametrize(
    ("premiere", "seconde", "attendu"),
    [
        ("METFORMINE", "METFORMINE + SITAGLIPTINE", True),
        ("CÉTIRIZINE", "LÉVOCÉTIRIZINE", True),  # deux formes d'une molécule
        ("VALPROMIDE", "ACIDE VALPROÏQUE", True),  # synonymes
        ("ACIDE FOLIQUE", "ACIDE TRANEXAMIQUE", False),  # « acide » ne compte pas
        ("BICARBONATE DE SODIUM", "ALGINATE + BICARBONATE DE SODIUM", True),
        ("FER", "FÉNOFIBRATE", False),
    ],
)
def test_ont_une_substance_commune(premiere: str, seconde: str, attendu: bool) -> None:
    """Vérifie les cas qui créeraient une fuite, et ceux qui n'en sont pas."""
    a, b = lister_substances(premiere), lister_substances(seconde)
    assert ont_une_substance_commune(a, b) is attendu
    assert ont_une_substance_commune(b, a) is attendu


def test_choisir_molecules_distinctes() -> None:
    """Vérifie qu'on évite le RAG, puis les molécules déjà gardées."""
    classement = pd.DataFrame(
        {
            "molecule": [
                "METFORMINE + SITAGLIPTINE",  # partage la metformine du RAG
                "LÉVODOPA + BENSÉRAZIDE",
                "CARBIDOPA + LÉVODOPA",  # partage la lévodopa déjà gardée
                "DIGOXINE",
                "WARFARINE",
            ]
        }
    )
    choix = choisir_molecules_distinctes(classement, ["METFORMINE"], 2)
    assert choix["molecule"].tolist() == ["LÉVODOPA + BENSÉRAZIDE", "DIGOXINE"]


def test_choisir_molecules_distinctes_refuse_un_groupe_trop_petit() -> None:
    """Vérifie qu'on n'obtient jamais moins de molécules que demandé."""
    classement = pd.DataFrame({"molecule": ["DIGOXINE"]})
    with pytest.raises(ValueError, match="1 molécules sur 2"):
        choisir_molecules_distinctes(classement, [], 2)


def test_repartir_groupes_est_reproductible() -> None:
    """Vérifie les tailles, et que la même graine donne le même tirage."""
    medicaments = pd.DataFrame({"code_cis": [str(i) for i in range(10)]})
    groupes = repartir_groupes(medicaments, 3, graine=42)
    assert groupes["groupe"].value_counts().to_dict() == {
        GROUPE_ENTRAINEMENT: 7,
        GROUPE_MESURE: 3,
    }
    pd.testing.assert_frame_equal(groupes, repartir_groupes(medicaments, 3, graine=42))
