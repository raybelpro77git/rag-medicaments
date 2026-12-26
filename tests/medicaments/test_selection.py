"""Tests du choix des molécules."""

import pandas as pd
import pytest

from rag_medicaments.medicaments.selection import (
    choisir_medicaments,
    choisir_molecules,
    classer_molecules,
    relier_boites,
)


@pytest.fixture
def tableaux() -> dict[str, pd.DataFrame]:
    """Retourne quatre petits tableaux reliés entre eux.

    EXEMPLOL a deux médicaments (3 boîtes), FICTIVINE un seul, et ANCIENOL
    n'est plus commercialisé.
    """
    return {
        "open_medic": pd.DataFrame(
            {
                "cip13": ["A1", "A2", "B1", "C1", "D1", "INCONNU"],
                "nb_boites": [10, 20, 30, 50, 999, 999],
            }
        ),
        "presentations": pd.DataFrame(
            {
                "cip13": ["A1", "A2", "B1", "C1", "D1"],
                "code_cis": ["A", "A", "B", "C", "D"],
            }
        ),
        "specialites": pd.DataFrame(
            {
                "code_cis": ["A", "B", "C", "D"],
                "denomination": ["EXEMPLOL 1", "EXEMPLOL 2", "FICTIVINE", "ANCIENOL"],
                "voies_administration": ["orale"] * 4,
                "etat_commercialisation": ["Commercialisée"] * 3
                + ["Non commercialisée"],
            }
        ),
        "molecules": pd.DataFrame(
            {
                "code_cis": ["A", "B", "C", "D"],
                "molecule": ["EXEMPLOL", "EXEMPLOL", "FICTIVINE", "ANCIENOL"],
            }
        ),
    }


def test_classer_molecules_additionne_et_trie(
    tableaux: dict[str, pd.DataFrame],
) -> None:
    """Vérifie les sommes, le tri et l'exclusion des non commercialisés."""
    classement = classer_molecules(relier_boites(**tableaux))

    assert classement["molecule"].tolist() == ["EXEMPLOL", "FICTIVINE"]
    assert classement["nb_boites"].tolist() == [60, 50]
    assert classement["nb_medicaments"].tolist() == [2, 1]


def test_relier_boites_refuse_un_code_en_double(
    tableaux: dict[str, pd.DataFrame],
) -> None:
    """Vérifie qu'un CIP13 en double est signalé, au lieu de fausser les sommes."""
    presentations = tableaux["presentations"]
    tableaux["presentations"] = pd.concat([presentations, presentations.head(1)])

    with pytest.raises(pd.errors.MergeError):
        relier_boites(**tableaux)


def test_choisir_molecules_remplace_les_exclusions() -> None:
    """Vérifie que les produits exclus laissent leur place aux suivants."""
    classement = pd.DataFrame(
        {
            "molecule": [
                "EXEMPLOL",
                "CHLORHEXIDINE",
                "ANTIGÈNES DE SURFACE DU VIRUS DE LA GRIPPE, SOUCHE A/TEST/2025",
                "FICTIVINE",
                "ANCIENOL",
            ],
            "nb_boites": [50, 40, 30, 20, 10],
        }
    )

    choix = choisir_molecules(classement, nombre=2)

    assert choix["molecule"].tolist() == ["EXEMPLOL", "FICTIVINE"]
    # Le rang d'origine est gardé : FICTIVINE était quatrième
    assert choix["rang"].tolist() == [1, 4]


def test_choisir_medicaments_prefere_la_voie_orale() -> None:
    """Vérifie la préférence pour la voie orale, seulement si elle est fréquente."""
    boites = pd.DataFrame(
        [
            # EXEMPLOL : le gel est premier, mais 60 % des boîtes sont orales
            ("EXEMPLOL", "A", "EXEMPLOL gel", "cutanée", 40),
            ("EXEMPLOL", "B", "EXEMPLOL 200 mg", "orale", 35),
            ("EXEMPLOL", "C", "EXEMPLOL 400 mg", "orale", 25),
            # FICTIVINE : la voie orale est rare (5 %), on garde le collyre
            ("FICTIVINE", "D", "FICTIVINE collyre", "ophtalmique", 95),
            ("FICTIVINE", "E", "FICTIVINE comprimé", "orale", 5),
        ],
        columns=[
            "molecule",
            "code_cis",
            "denomination",
            "voies_administration",
            "nb_boites",
        ],
    )
    choix = pd.DataFrame({"rang": [1, 2], "molecule": ["EXEMPLOL", "FICTIVINE"]})

    medicaments = choisir_medicaments(boites, choix)

    assert medicaments["molecule"].tolist() == ["EXEMPLOL", "FICTIVINE"]
    assert medicaments["code_cis"].tolist() == ["B", "D"]


def test_choisir_medicaments_remplace_un_code_exclu() -> None:
    """Vérifie le remplacement d'un médicament, et l'erreur s'il n'en reste pas."""
    boites = pd.DataFrame(
        {
            "molecule": ["EXEMPLOL", "EXEMPLOL"],
            "code_cis": ["A", "B"],
            "denomination": ["EXEMPLOL 1", "EXEMPLOL 2"],
            "voies_administration": ["orale", "orale"],
            "nb_boites": [20, 10],
        }
    )
    choix = pd.DataFrame({"rang": [1], "molecule": ["EXEMPLOL"]})

    medicaments = choisir_medicaments(boites, choix, codes_exclus={"A"})

    assert medicaments["code_cis"].tolist() == ["B"]
    with pytest.raises(ValueError, match="EXEMPLOL"):
        choisir_medicaments(boites, choix, codes_exclus={"A", "B"})


def test_choisir_medicaments_evite_les_formes_pour_enfants() -> None:
    """Vérifie qu'une forme pour enfants n'est retenue qu'en dernier recours."""
    boites = pd.DataFrame(
        [
            # EXEMPLOL : la forme pour enfants est première, mais une autre existe
            ("EXEMPLOL", "A", "EXEMPLOL 30 mg ENFANTS, poudre", 50),
            ("EXEMPLOL", "B", "EXEMPLOL 175 mg, comprimé", 40),
            # FICTIVINE : le nom cite aussi les adultes, rien à éviter
            ("FICTIVINE", "C", "FICTIVINE ENFANTS ET ADULTES, sirop", 50),
            ("FICTIVINE", "D", "FICTIVINE 80 mg, comprimé", 40),
            # INVENTINE : il n'existe rien d'autre
            ("INVENTINE", "E", "INVENTINE NOURRISSONS, sirop", 50),
        ],
        columns=["molecule", "code_cis", "denomination", "nb_boites"],
    ).assign(voies_administration="orale")
    choix = pd.DataFrame(
        {"rang": [1, 2, 3], "molecule": ["EXEMPLOL", "FICTIVINE", "INVENTINE"]}
    )

    medicaments = choisir_medicaments(boites, choix)

    assert medicaments["code_cis"].tolist() == ["B", "C", "E"]
