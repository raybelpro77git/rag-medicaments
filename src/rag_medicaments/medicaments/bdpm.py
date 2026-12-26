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

COLONNES_PRESENTATIONS = [
    "code_cis",
    "cip7",
    "libelle",
    "statut_administratif",
    "etat_commercialisation",
    "date_declaration",
    "cip13",
    "agrement_collectivites",
    "taux_remboursement",
    "prix_hors_honoraires",
    "prix_public",
    "honoraires",
    "indications_remboursement",
]

COLONNES_COMPOSITIONS = [
    "code_cis",
    "element_pharmaceutique",
    "code_substance",
    "substance",
    "dosage",
    "reference_dosage",
    "nature_composant",
    "numero_liaison",
]


def _lire_fichier_bdpm(chemin: Path, colonnes: list[str]) -> pd.DataFrame:
    """Lit un fichier texte de la BDPM dans un DataFrame pandas.

    Fonction interne, commune à tous les fichiers de la BDPM : ils ont le même
    format (tabulations, pas d'en-tête) mais pas tous le même encodage.
    Les espaces en début et fin de chaîne sont supprimés sur l'ensemble des
    colonnes, en préservant les valeurs manquantes (NaN).

    Args:
        chemin: Chemin vers le fichier à lire.
        colonnes: Noms à donner aux colonnes, dans l'ordre du fichier.

    Returns:
        Un DataFrame dont les colonnes sont nommées, typées en chaînes de
        caractères et nettoyées.
    """
    options = {
        "sep": "\t",
        "header": None,
        "names": colonnes,
        "dtype": str,  # garde les zéros en tête des codes
        "quoting": csv.QUOTE_NONE,  # un guillemet est un caractère ordinaire
        "index_col": False,
    }
    # UTF-8 d'abord : il échoue sur un fichier cp1252, alors que l'inverse
    # réussirait souvent en produisant des accents illisibles
    try:
        df = pd.read_csv(chemin, encoding="utf-8", **options)
    except UnicodeDecodeError:
        logger.info("%s n'est pas en UTF-8, lecture en cp1252", chemin.name)
        df = pd.read_csv(chemin, encoding="cp1252", **options)

    return df.apply(lambda col: col.str.strip())


def charger_specialites(chemin: Path) -> pd.DataFrame:
    """Charge la liste des médicaments (fichier CIS_bdpm.txt).

    Args:
        chemin: Chemin vers le fichier CIS_bdpm.txt.

    Returns:
        Un DataFrame avec une ligne par médicament et les 12 colonnes de
        COLONNES_SPECIALITES.
    """
    return _lire_fichier_bdpm(chemin, COLONNES_SPECIALITES)


def charger_presentations(chemin: Path) -> pd.DataFrame:
    """Charge la liste des boîtes de médicaments (fichier CIS_CIP_bdpm.txt).

    Ce fichier fait le lien entre une boîte (code CIP13, utilisé par Open
    Medic) et son médicament (code CIS, utilisé par la BDPM). Un médicament
    peut avoir plusieurs boîtes, par exemple de 30 et de 90 comprimés.

    Args:
        chemin: Chemin vers le fichier CIS_CIP_bdpm.txt.

    Returns:
        Un DataFrame avec une ligne par boîte et les 13 colonnes de
        COLONNES_PRESENTATIONS. Les prix restent en texte.
    """
    return _lire_fichier_bdpm(chemin, COLONNES_PRESENTATIONS)


def charger_compositions(chemin: Path) -> pd.DataFrame:
    """Charge la composition des médicaments (fichier CIS_COMPO_bdpm.txt).

    Un médicament occupe plusieurs lignes s'il contient plusieurs molécules,
    ou si sa molécule est décrite sous deux formes. La colonne
    nature_composant distingue ces formes :

    - "SA" : substance active, telle qu'elle est dans le comprimé (souvent
      un sel, par exemple BÉSILATE D'AMLODIPINE) ;
    - "FT" : fraction thérapeutique, la partie qui agit (AMLODIPINE).

    Les lignes SA et FT d'une même molécule partagent le même
    numero_liaison pour un médicament donné.

    Args:
        chemin: Chemin vers le fichier CIS_COMPO_bdpm.txt.

    Returns:
        Un DataFrame avec une ligne par composant et les 8 colonnes de
        COLONNES_COMPOSITIONS.
    """
    return _lire_fichier_bdpm(chemin, COLONNES_COMPOSITIONS)
