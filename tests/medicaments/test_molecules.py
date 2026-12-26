"""Tests de l'identification des molécules."""

import pandas as pd
import pytest

from rag_medicaments.medicaments.molecules import (
    garder_forme_active,
    identifier_molecules,
    normaliser_nom,
)


def test_garder_forme_active_prefere_ft_sinon_sa() -> None:
    """Vérifie le choix FT ou SA, médicament par médicament."""
    compositions = pd.DataFrame(
        [
            # Médicament 1 : molécule 1 sans FT, molécule 2 avec un sel et une FT
            ("00000001", "VALSAREX", "SA", "1"),
            ("00000001", "EXEMPLOL", "FT", "2"),
            ("00000001", "BÉSILATE D'EXEMPLOL", "SA", "2"),
            # Médicament 2 : même numéro de liaison, mais pas de FT
            ("00000002", "FICTIVINE", "SA", "2"),
        ],
        columns=["code_cis", "substance", "nature_composant", "numero_liaison"],
    )

    resultat = garder_forme_active(compositions)

    assert resultat["substance"].tolist() == ["VALSAREX", "EXEMPLOL", "FICTIVINE"]


@pytest.mark.parametrize(
    ("nom", "attendu"),
    [
        # Le sel est retiré, où qu'il soit placé
        ("FUMARATE DE BISOPROLOL", "BISOPROLOL"),
        ("BISOPROLOL (FUMARATE ACIDE DE)", "BISOPROLOL"),
        ("CHLORHYDRATE D'HYDROXYZINE", "HYDROXYZINE"),
        ("ALVÉRINE (CITRATE D')", "ALVÉRINE"),
        # Les précisions de fin sont retirées
        ("METFORMINE BASE", "METFORMINE"),
        ("DICLOFÉNAC SODIQUE", "DICLOFÉNAC"),
        ("PHOSPHATE DE CODÉINE HÉMIHYDRATÉ", "CODÉINE"),
        ("CODÉINE (PHOSPHATE DE) HÉMIHYDRATÉ", "CODÉINE"),
        # Ce qui ne doit pas changer
        ("PARACÉTAMOL", "PARACÉTAMOL"),
        ("SULFATE DE MAGNÉSIUM", "SULFATE DE MAGNÉSIUM"),
        ("FUROATE DE FLUTICASONE", "FUROATE DE FLUTICASONE"),
    ],
)
def test_normaliser_nom(nom: str, attendu: str) -> None:
    """Vérifie le nom obtenu sur des cas réels de la BDPM."""
    assert normaliser_nom(nom) == attendu


def test_identifier_molecules_nomme_les_associations() -> None:
    """Vérifie l'ordre des associations et l'absence de répétition."""
    compositions = pd.DataFrame(
        [
            # Médicaments 1 et 2 : même association, dans un ordre différent
            ("00000001", "CHLORHYDRATE DE TRAMADOL", "SA", "1"),
            ("00000001", "PARACÉTAMOL", "SA", "2"),
            ("00000002", "PARACÉTAMOL", "SA", "1"),
            ("00000002", "TRAMADOL", "SA", "2"),
            # Médicament 3 : la même molécule sur deux lignes
            ("00000003", "EXEMPLOL", "SA", "1"),
            ("00000003", "EXEMPLOL", "SA", "2"),
        ],
        columns=["code_cis", "substance", "nature_composant", "numero_liaison"],
    )

    resultat = identifier_molecules(compositions)

    assert resultat["code_cis"].tolist() == ["00000001", "00000002", "00000003"]
    assert resultat["molecule"].tolist() == [
        "PARACÉTAMOL + TRAMADOL",
        "PARACÉTAMOL + TRAMADOL",
        "EXEMPLOL",
    ]
