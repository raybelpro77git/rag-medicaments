"""Tests de la conversion des tableaux en texte."""

import pytest
from bs4 import BeautifulSoup

from rag_medicaments.rcp.tableaux import (
    convertir_tableau,
    extraire_texte,
    nettoyer_texte,
)


def convertir(lignes: str) -> str:
    """Convertit un tableau décrit par ses lignes HTML."""
    page = BeautifulSoup(f"<table>{lignes}</table>", "html.parser")
    return convertir_tableau(page.table)


@pytest.mark.parametrize(
    ("brut", "attendu"),
    [
        ("Fréquent (³ 1/100, £ 1/10)", "Fréquent (≥ 1/100, ≤ 1/10)"),
        ("10 mg/m³ 2 fois", "10 mg/m³ 2 fois"),  # un vrai "cube" ne change pas
        ("l’effet\xa0 indésirable", "l'effet indésirable"),
    ],
)
def test_nettoyer_texte(brut, attendu):
    assert nettoyer_texte(brut) == attendu


@pytest.mark.parametrize(
    ("html", "attendu"),
    [
        ("30 kg/m<sup>2</sup>", "30 kg/m²"),
        ("Céphalées<sup>a</sup>", "Céphalées (a)"),
        ("le 2<sup>e</sup> jour", "le 2e jour"),
    ],
)
def test_extraire_texte_exposants(html, attendu):
    assert extraire_texte(BeautifulSoup(html, "html.parser")) == attendu


def test_chaque_valeur_porte_le_nom_de_sa_colonne():
    texte = convertir(
        "<tr><td>Clairance</td><td>Intervalle</td><td>Dose</td></tr>"
        "<tr><td>10-50 mL/min</td><td>6 heures</td><td>3 g</td></tr>"
        "<tr><td>&lt;10 mL/min</td><td>8 heures</td><td></td></tr>"
    )

    assert texte == (
        "Clairance : 10-50 mL/min | Intervalle : 6 heures | Dose : 3 g\n"
        "Clairance : <10 mL/min | Intervalle : 8 heures"
    )


def test_entete_sur_deux_lignes():
    texte = convertir(
        "<tr><td rowspan=2>Poids</td><td colspan=2>Jours 1 à 7</td></tr>"
        "<tr><td>Schéma</td><td>Maximum</td></tr>"
        "<tr><td>≥ 35 kg</td><td>10 mg x 2</td><td>20 mg</td></tr>"
    )

    assert texte == (
        "Poids : ≥ 35 kg | Jours 1 à 7 - Schéma : 10 mg x 2 "
        "| Jours 1 à 7 - Maximum : 20 mg"
    )


def test_cellule_fusionnee_repetee_sur_chaque_ligne():
    texte = convertir(
        "<tr><td>Organe</td><td>Fréquence</td><td>Effet</td></tr>"
        "<tr><td rowspan=2>Sang</td><td>Rare</td><td>Anémie</td></tr>"
        "<tr><td>Très rare</td><td>Leucopénie</td></tr>"
    )

    assert texte.splitlines()[1] == (
        "Organe : Sang | Fréquence : Très rare | Effet : Leucopénie"
    )


def test_colonne_fusionnee_ne_transforme_pas_les_donnees_en_entete():
    # Cas de l'amlodipine : "Fréquence" est fusionnée sur toutes les lignes
    ligne = "<tr><td>{}</td><td colspan=2>{}</td></tr>"
    texte = convertir(
        ligne.format("Organe", "Fréquence")
        + ligne.format("Sang", "Rare")
        + ligne.format("Peau", "Fréquent")
    )

    assert texte == (
        "Organe : Sang | Fréquence : Rare\nOrgane : Peau | Fréquence : Fréquent"
    )


def test_titre_intermediaire_seul_sur_sa_ligne():
    texte = convertir(
        "<tr><td>Effet</td><td>Fréquence</td></tr>"
        "<tr><td colspan=2>Affections cardiaques</td></tr>"
        "<tr><td>Palpitations</td><td>Rare</td></tr>"
    )

    assert texte == "Affections cardiaques\nEffet : Palpitations | Fréquence : Rare"


@pytest.mark.parametrize(
    ("premiere", "seconde"),
    [
        ("Très fréquent :", "Fréquent :"),  # légende (allopurinol)
        ("Affections cardiaques", "Affections oculaires"),
    ],
)
def test_sans_entete_aucun_nom_invente(premiere, seconde):
    texte = convertir(
        f"<tr><td>{premiere}</td><td>A</td></tr><tr><td>{seconde}</td><td>B</td></tr>"
    )

    assert texte == f"{premiere} | A\n{seconde} | B"


def test_paragraphes_separes_par_des_virgules():
    texte = convertir(
        "<tr><td>Organe</td><td>Rare</td></tr>"
        "<tr><td>Peau</td><td><p>Prurit</p><p>Urticaire</p></td></tr>"
    )

    assert texte == "Organe : Peau | Rare : Prurit, Urticaire"


def test_cellule_qui_melange_plusieurs_balises():
    # Cas du Doliprane : une partie des effets indésirables est dans un h4
    texte = convertir(
        "<tr><td>Organe</td><td><p>Rare</p><h4>(&lt; 1/1000)</h4></td></tr>"
        "<tr><td>Sang</td><td><p>Leucopénie,</p><h4>Neutropénie</h4>Anémie</td></tr>"
    )

    assert texte == "Organe : Sang | Rare (< 1/1000) : Leucopénie, Neutropénie, Anémie"
