"""Chargement des fichiers de la Base de données publique des médicaments."""

import csv
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

COLONNES_SPECIALITES = [
    "code_cis",
    "denomination",
    "forme_pharmaceutique",
    "voies_administration",
    "statut_amm",
    "type_procedure_amm",
    "etat_commercialisation",
    "date_amm",
    "statut_bdm",
    "numero_autorisation_europeenne",
    "titulaires",
    "surveillance_renforcee",
]


def charger_specialites(chemin: Path) -> pd.DataFrame:
    """Charge le fichier CIS_bdpm.txt dans un DataFrame pandas.

    Les espaces en début et fin de chaîne sont supprimés sur l'ensemble des
    colonnes, en préservant les valeurs manquantes (NaN).

    Args:
        chemin: Chemin vers le fichier CIS_bdpm.txt.

    Returns:
        Un DataFrame contenant les spécialités pharmaceutiques avec 12 colonnes
        nommées, typées en chaînes de caractères et nettoyées.
    """
    options = {
        "sep": "\t",
        "header": None,
        "names": COLONNES_SPECIALITES,
        "dtype": str,
        "quoting": csv.QUOTE_NONE,
        "index_col": False,
    }
    try:
        df = pd.read_csv(chemin, encoding="utf-8", **options)
    except UnicodeDecodeError:
        logger.info("%s n'est pas en UTF-8, lecture en cp1252", chemin.name)
        df = pd.read_csv(chemin, encoding="cp1252", **options)

    return df.apply(lambda col: col.str.strip())