"""Choix des molécules du projet, d'après les volumes délivrés en France."""

import logging
import re
from collections.abc import Collection

import pandas as pd

logger = logging.getLogger(__name__)

COMMERCIALISEE = "Commercialisée"

# Produits très délivrés mais écartés du projet, avec la raison : leurs RCP se
# prêtent mal aux questions de dose, d'interaction ou de grossesse
EXCLUSIONS = {
    "ACIDE BORIQUE + BORAX": "lavage oculaire",
    "ALCOOL BENZYLIQUE + CHLORHEXIDINE + CHLORURE DE BENZALKONIUM": "antiseptique",
    "CHLORHEXIDINE": "bain de bouche et antiseptique",
    "CHLORHEXIDINE + CHLOROBUTANOL": "bain de bouche",
    "CHLORURE DE SODIUM": "solution de dilution pour perfusion",
    "GLYCÉROL + PARAFFINE LIQUIDE + VASELINE": "crème hydratante",
    "POVIDONE IODÉE": "antiseptique",
}

# Le nom complet d'un vaccin contre la grippe contient ses souches et change
# chaque année : on le reconnaît à cette partie fixe
TEXTE_VACCIN_GRIPPE = "VIRUS DE LA GRIPPE"

VOIE_ORALE = "orale"

# Part des boîtes à partir de laquelle on préfère la voie orale
PART_ORALE_MINIMALE = 0.10

# Le RCP d'un médicament pour enfants ne donne pas la posologie de l'adulte
MOTIF_ENFANT = re.compile(r"\b(?:ENFANT|NOURRISSON|P[ÉE]DIATRIQUE)S?\b", re.IGNORECASE)
MOTIF_ADULTE = re.compile(r"\bADULTES?\b", re.IGNORECASE)


def relier_boites(
    open_medic: pd.DataFrame,
    presentations: pd.DataFrame,
    specialites: pd.DataFrame,
    molecules: pd.DataFrame,
) -> pd.DataFrame:
    """Relie chaque boîte délivrée à son médicament et à sa molécule.

    Le CIP13 d'une boîte donne le code CIS de son médicament, qui donne sa
    molécule. Les médicaments qui ne sont plus commercialisés sont ignorés.

    Args:
        open_medic: DataFrame renvoyé par charger_open_medic.
        presentations: DataFrame renvoyé par charger_presentations.
        specialites: DataFrame renvoyé par charger_specialites.
        molecules: DataFrame renvoyé par identifier_molecules.

    Returns:
        Un DataFrame avec une ligne par boîte et les colonnes : cip13,
        nb_boites, code_cis, denomination, voies_administration, molecule.
    """
    est_commercialisee = specialites["etat_commercialisation"] == COMMERCIALISEE
    commercialises = specialites.loc[
        est_commercialisee, ["code_cis", "denomination", "voies_administration"]
    ]

    # validate="many_to_one" : erreur si un code existe en double à droite,
    # car ses boîtes seraient comptées plusieurs fois
    return (
        open_medic[["cip13", "nb_boites"]]
        .merge(presentations[["cip13", "code_cis"]], on="cip13", validate="many_to_one")
        .merge(commercialises, on="code_cis", validate="many_to_one")
        .merge(molecules, on="code_cis", validate="many_to_one")
    )


def classer_molecules(boites: pd.DataFrame) -> pd.DataFrame:
    """Classe les molécules par nombre de boîtes délivrées.

    Les bénéficiaires ne sont pas additionnés : une personne qui a pris deux
    médicaments de la même molécule serait comptée deux fois.

    Args:
        boites: DataFrame renvoyé par relier_boites.

    Returns:
        Un DataFrame trié du plus au moins délivré, avec les colonnes :
        molecule, nb_boites, nb_medicaments.
    """
    return (
        boites.groupby("molecule")
        .agg(nb_boites=("nb_boites", "sum"), nb_medicaments=("code_cis", "nunique"))
        .sort_values("nb_boites", ascending=False)
        .reset_index()
    )


def choisir_molecules(classement: pd.DataFrame, nombre: int = 100) -> pd.DataFrame:
    """Choisit les molécules les plus délivrées, sans les produits exclus.

    Les produits de EXCLUSIONS et les vaccins contre la grippe sont écartés,
    puis remplacés par les molécules suivantes du classement.

    Args:
        classement: DataFrame renvoyé par classer_molecules, déjà trié.
        nombre: Nombre de molécules à garder.

    Returns:
        Les premières lignes du classement, avec une colonne rang en tête :
        la place de la molécule avant les exclusions.
    """
    # Une exclusion introuvable a sans doute changé de nom : elle ne serait
    # plus appliquée, donc on le signale
    for molecule in EXCLUSIONS.keys() - set(classement["molecule"]):
        logger.warning("Exclusion introuvable dans le classement : %s", molecule)

    choix = classement.reset_index(drop=True)
    choix.insert(0, "rang", choix.index + 1)

    est_exclue = choix["molecule"].isin(EXCLUSIONS)
    est_vaccin = choix["molecule"].str.contains(TEXTE_VACCIN_GRIPPE, regex=False)

    return choix[~est_exclue & ~est_vaccin].head(nombre).reset_index(drop=True)


def _est_reserve_aux_enfants(denomination: str) -> bool:
    """Dit si le nom d'un médicament le destine aux enfants, mais pas aux adultes."""
    return bool(
        MOTIF_ENFANT.search(denomination) and not MOTIF_ADULTE.search(denomination)
    )


def choisir_medicaments(
    boites: pd.DataFrame,
    choix: pd.DataFrame,
    codes_exclus: Collection[str] = (),
) -> pd.DataFrame:
    """Choisit le médicament qui représente chaque molécule.

    On prend le médicament le plus délivré, en préférant la voie orale quand
    elle représente au moins PART_ORALE_MINIMALE des boîtes de la molécule.
    Sans cette préférence, l'ibuprofène serait représenté par un gel, dont le
    RCP dit peu de choses sur les interactions ou la posologie des comprimés.

    Un médicament réservé aux enfants n'est retenu que si aucun autre ne
    convient, même s'il est plus délivré.

    Args:
        boites: DataFrame renvoyé par relier_boites.
        choix: DataFrame renvoyé par choisir_molecules.
        codes_exclus: Codes CIS à ne pas retenir, par exemple parce que leur
            RCP est incomplet. Le médicament suivant prend leur place.

    Returns:
        Le tableau choix, complété par le code_cis, la denomination et les
        voies_administration du médicament retenu.

    Raises:
        ValueError: Si une molécule n'a plus aucun médicament possible.
    """
    # Boîtes par médicament : un médicament peut avoir plusieurs tailles de boîte
    colonnes = ["molecule", "code_cis", "denomination", "voies_administration"]
    medicaments = boites.groupby(colonnes, as_index=False)["nb_boites"].sum()

    # Part de la voie orale dans les boîtes de chaque molécule
    est_orale = medicaments["voies_administration"].str.contains(VOIE_ORALE)
    molecule = medicaments["molecule"]
    total = medicaments["nb_boites"].groupby(molecule).transform("sum")
    total_oral = (
        medicaments["nb_boites"].where(est_orale, 0).groupby(molecule).transform("sum")
    )
    part_orale = total_oral / total

    # Voie orale fréquente : seuls les médicaments oraux restent candidats
    candidats = medicaments[est_orale | (part_orale < PART_ORALE_MINIMALE)]
    candidats = candidats[~candidats["code_cis"].isin(set(codes_exclus))]

    # Ordre de choix : pas réservé aux enfants, puis le plus délivré. À égalité,
    # le code CIS départage : le résultat est reproductible
    pour_enfants = candidats["denomination"].map(_est_reserve_aux_enfants)
    retenus = (
        candidats.assign(pour_enfants=pour_enfants)
        .sort_values(
            ["pour_enfants", "nb_boites", "code_cis"], ascending=[True, False, True]
        )
        .drop_duplicates("molecule")
    )

    sans_medicament = set(choix["molecule"]) - set(retenus["molecule"])
    if sans_medicament:
        raise ValueError(f"Aucun médicament possible pour : {sorted(sans_medicament)}")

    return choix.merge(retenus[colonnes], on="molecule", validate="one_to_one")
