"""Tests du dictionnaire des marques de médicaments."""

import pandas as pd
import pytest

from rag_medicaments.recherche.marques import (
    ajouter_molecules,
    construire_dictionnaire,
    lister_mots_connus,
    simplifier,
)

DICTIONNAIRE = {
    "entresto": "sacubitril + valsartan",
    "plavix": "clopidogrel",
    "tegretol": "carbamazépine",
}

AUCUN_TEXTE = pd.Series([], dtype=str)


def construire(
    medicaments: list[tuple[str, str]], textes: pd.Series = AUCUN_TEXTE
) -> dict[str, str]:
    """Construit le dictionnaire à partir de paires (dénomination, molécule)."""
    codes = [str(numero) for numero in range(len(medicaments))]
    denominations, molecules = zip(*medicaments, strict=True)
    return construire_dictionnaire(
        pd.DataFrame({"code_cis": codes, "denomination": denominations}),
        pd.DataFrame({"code_cis": codes, "molecule": molecules}),
        textes,
    )


def test_simplifier_retire_les_accents_et_les_majuscules():
    """« Tégrétol » et « TEGRETOL » doivent donner le même mot."""
    assert simplifier("Tégrétol") == simplifier("TEGRETOL") == "tegretol"


def test_lister_mots_connus_garde_seulement_les_minuscules():
    """Un mot avec une majuscule peut être une marque."""
    textes = pd.Series(["Associer un gel à Plavix.", "PLAVIX, pas d'Entresto"])

    # Une apostrophe sépare deux mots : « d » et « Entresto »
    assert lister_mots_connus(textes) == {"un", "gel", "a", "pas", "d"}


def test_construire_dictionnaire_associe_la_marque_a_sa_molecule():
    """Tous les dosages d'une marque donnent une seule entrée."""
    dictionnaire = construire(
        [
            ("PLAVIX 75 mg, comprimé", "CLOPIDOGREL"),
            ("PLAVIX 300 mg, comprimé", "CLOPIDOGREL"),
            ("COAPROVEL 300 mg/25 mg", "HYDROCHLOROTHIAZIDE + IRBÉSARTAN"),
        ]
    )

    assert dictionnaire == {
        "plavix": "clopidogrel",
        "coaprovel": "hydrochlorothiazide + irbésartan",
    }


def test_construire_dictionnaire_ecarte_les_mots_courants():
    """« UN ALFA » ne doit pas ajouter une molécule à chaque « un »."""
    dictionnaire = construire(
        [
            ("UN ALFA 1 microgramme, capsule", "ALFACALCIDOL"),
            ("GEL DE CALAMINE", "CALAMINE"),
            ("LARMES ARTIFICIELLES", "CHLORURE DE SODIUM"),
            ("LAMISIL 1 %, gel", "TERBINAFINE"),
        ],
        textes=pd.Series(["Prendre un comprimé."]),
    )

    assert dictionnaire == {"lamisil": "terbinafine"}


def test_construire_dictionnaire_ecarte_les_generiques():
    """« TRAMADOL » n'a pas besoin de traduction."""
    dictionnaire = construire(
        [
            ("TRAMADOL VIATRIS 50 mg, gélule", "TRAMADOL"),
            ("PREGABALINE EG 75 mg, gélule", "PRÉGABALINE"),
        ]
    )

    assert dictionnaire == {}


def test_construire_dictionnaire_ecarte_homeopathie_et_longues_listes():
    """Ces noms n'aideraient pas à trouver un passage."""
    dictionnaire = construire(
        [
            ("IRIS BOIRON", "IRIS TENAX POUR PRÉPARATIONS HOMÉOPATHIQUES"),
            ("SMOFKABIVEN, émulsion", "ALANINE + ARGININE + GLUCOSE + LYSINE + VALINE"),
            ("GENVOYA, comprimé", "COBICISTAT + ELVITÉGRAVIR + EMTRICITABINE + TAF"),
        ]
    )

    assert list(dictionnaire) == ["genvoya"]


def test_construire_dictionnaire_garde_la_molecule_principale():
    """Une marque sans molécule principale est trop ambiguë."""
    dictionnaire = construire(
        [
            ("DAFALGAN 500 mg", "PARACÉTAMOL"),
            ("DAFALGAN 1 g", "PARACÉTAMOL"),
            ("DAFALGAN CODEINE", "CODÉINE + PARACÉTAMOL"),
            ("GRANIONS DE CUIVRE", "CUIVRE"),
            ("GRANIONS D'OR", "OR"),
            ("GRANIONS DE ZINC", "ZINC"),
        ]
    )

    assert dictionnaire == {"dafalgan": "paracétamol"}


@pytest.mark.parametrize(
    ("question", "attendue"),
    [
        ("Garder le Plavix ?", "Garder le Plavix (clopidogrel) ?"),
        ("Tégrétol et PLAVIX", "Tégrétol (carbamazépine) et PLAVIX (clopidogrel)"),
        ("Relais d'Entresto", "Relais d'Entresto (sacubitril + valsartan)"),
    ],
)
def test_ajouter_molecules_complete_chaque_marque(question: str, attendue: str):
    """Les accents, les majuscules et l'apostrophe ne gênent pas."""
    assert ajouter_molecules(question, DICTIONNAIRE) == attendue


@pytest.mark.parametrize(
    "question", ["Dose de tramadol ?", "Le Plavix (clopidogrel) à jeun ?", ""]
)
def test_ajouter_molecules_ne_change_rien_sinon(question: str):
    """Sans marque, ou si la molécule est déjà écrite, la question reste la même."""
    assert ajouter_molecules(question, DICTIONNAIRE) == question
