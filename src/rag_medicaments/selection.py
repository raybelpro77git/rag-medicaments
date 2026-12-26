"""Choix des molécules du projet, d'après les volumes délivrés en France."""

import logging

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


def classer_molecules(
    open_medic: pd.DataFrame,
    presentations: pd.DataFrame,
    specialites: pd.DataFrame,
    molecules: pd.DataFrame,
) -> pd.DataFrame:
    """Classe les molécules par nombre de boîtes délivrées.

    Relie les quatre tableaux grâce à leurs codes : le CIP13 d'une boîte donne
    le code CIS de son médicament, qui donne sa molécule. Les médicaments qui
    ne sont plus commercialisés sont ignorés.

    Les bénéficiaires ne sont pas additionnés : une personne qui a pris deux
    médicaments de la même molécule serait comptée deux fois.

    Args:
        open_medic: DataFrame renvoyé par charger_open_medic.
        presentations: DataFrame renvoyé par charger_presentations.
        specialites: DataFrame renvoyé par charger_specialites.
        molecules: DataFrame renvoyé par identifier_molecules.

    Returns:
        Un DataFrame trié du plus au moins délivré, avec les colonnes :
        molecule, nb_boites, nb_medicaments.
    """
    est_commercialisee = specialites["etat_commercialisation"] == COMMERCIALISEE
    commercialises = specialites.loc[est_commercialisee, ["code_cis"]]

    # validate="many_to_one" : erreur si un code existe en double à droite,
    # car ses boîtes seraient comptées plusieurs fois
    boites = (
        open_medic[["cip13", "nb_boites"]]
        .merge(presentations[["cip13", "code_cis"]], on="cip13", validate="many_to_one")
        .merge(commercialises, on="code_cis", validate="many_to_one")
        .merge(molecules, on="code_cis", validate="many_to_one")
    )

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
