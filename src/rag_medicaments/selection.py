"""Choix des molécules du projet, d'après les volumes délivrés en France."""

import pandas as pd

COMMERCIALISEE = "Commercialisée"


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
