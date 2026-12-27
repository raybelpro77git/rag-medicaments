"""Chargement des données Open Medic de l'Assurance Maladie."""

from pathlib import Path

import pandas as pd

CODE_CIP13_INCONNU = "9999999999999"

COLONNES_OPEN_MEDIC = {
    "CIP13": "cip13",
    "l_cip13": "libelle",
    "nbc": "nb_beneficiaires",
    "REM": "montant_rembourse",
    "BSE": "base_remboursement",
    "BOITES": "nb_boites",
}


def charger_open_medic(chemin: Path) -> pd.DataFrame:
    """Charge un fichier Open Medic (.csv ou .csv.gz) dans un DataFrame pandas.

    Les colonnes attendues sont vérifiées dès la lecture, renommées en
    français, les montants sont convertis en nombres (format français : point
    pour les milliers, virgule pour les décimales) et la ligne correspondant
    au code CIP13 inconnu est exclue.

    Args:
        chemin: Chemin vers le fichier Open Medic (ex. .gz).

    Returns:
        Un DataFrame contenant les données de délivrance avec les colonnes :
        cip13, libelle, nb_beneficiaires, montant_rembourse,
        base_remboursement, nb_boites.
    """
    # pandas détecte et décompresse automatiquement les fichiers .gz
    df = pd.read_csv(
        chemin,
        sep=";",
        usecols=list(COLONNES_OPEN_MEDIC),  # erreur immédiate si une colonne manque
        dtype={"CIP13": str},
        decimal=",",
        thousands=".",
    )

    # Renommage des colonnes d'après l'en-tête du fichier
    df = df.rename(columns=COLONNES_OPEN_MEDIC)

    # Exclusion de la ligne "INCONNU" (code 9999999999999)
    return df[df["cip13"] != CODE_CIP13_INCONNU].reset_index(drop=True)
