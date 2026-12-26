"""Prépare la liste des médicaments du projet, à partir des fichiers bruts.

Usage, depuis la racine du projet :
    uv run python -m rag_medicaments.medicaments.preparer_medicaments
"""

import logging
from pathlib import Path

import pandas as pd

from rag_medicaments.medicaments.bdpm import (
    charger_compositions,
    charger_presentations,
    charger_specialites,
)
from rag_medicaments.medicaments.molecules import identifier_molecules
from rag_medicaments.medicaments.open_medic import charger_open_medic
from rag_medicaments.medicaments.selection import (
    choisir_medicaments,
    choisir_molecules,
    classer_molecules,
    relier_boites,
)
from rag_medicaments.rcp.originaux import charger_rcp
from rag_medicaments.rcp.sections import trouver_incomplets

logger = logging.getLogger(__name__)

DOSSIER_BRUT = Path("data/raw")
FICHIER_RCP = "rcps-20261208t103550z-aeae274b3758.csv.gz"
DOSSIER_ORIGINAUX = "rcp_originaux"  # créé dans le dossier des données brutes
FICHIER_MEDICAMENTS = Path("data/processed/medicaments.csv")


def choisir_avec_rcp_complet(
    boites: pd.DataFrame, choix: pd.DataFrame, dossier_brut: Path
) -> pd.DataFrame:
    """Choisit un médicament par molécule, en écartant les RCP incomplets.

    On choisit, on vérifie les RCP obtenus, et on recommence sans les
    médicaments dont le RCP est absent ou incomplet, jusqu'à ce que tous
    conviennent. Chaque tour relit l'export, ce qui prend environ 20 secondes.

    Args:
        boites: DataFrame renvoyé par relier_boites.
        choix: DataFrame renvoyé par choisir_molecules.
        dossier_brut: Dossier contenant l'export des RCP, où les RCP d'origine
            sont aussi enregistrés.

    Returns:
        Le DataFrame de choisir_medicaments, où chaque RCP est complet.
    """
    exclus: set[str] = set()
    while True:
        medicaments = choisir_medicaments(boites, choix, exclus)
        codes = set(medicaments["code_cis"])
        rcp = charger_rcp(
            dossier_brut / FICHIER_RCP, codes, dossier_brut / DOSSIER_ORIGINAUX
        )

        absents = codes - set(rcp["code_cis"])
        a_remplacer = absents | trouver_incomplets(rcp)
        if not a_remplacer:
            return medicaments

        est_a_remplacer = medicaments["code_cis"].isin(a_remplacer)
        for nom in medicaments.loc[est_a_remplacer, "denomination"]:
            logger.info("RCP incomplet, médicament remplacé : %s", nom)
        exclus |= a_remplacer


def preparer_medicaments(dossier_brut: Path, sortie: Path) -> pd.DataFrame:
    """Enchaîne toutes les étapes et enregistre la liste des médicaments.

    Args:
        dossier_brut: Dossier contenant les cinq fichiers téléchargés.
        sortie: Fichier CSV à écrire ; son dossier est créé si besoin.

    Returns:
        Le tableau enregistré, avec une ligne par molécule choisie.
    """
    # 1. Charger les quatre tableaux et les relier
    boites = relier_boites(
        open_medic=charger_open_medic(dossier_brut / "NB_2025_cip13.CSV.gz"),
        presentations=charger_presentations(dossier_brut / "CIS_CIP_bdpm.txt"),
        specialites=charger_specialites(dossier_brut / "CIS_bdpm.txt"),
        molecules=identifier_molecules(
            charger_compositions(dossier_brut / "CIS_COMPO_bdpm.txt")
        ),
    )

    # 2. Choisir les molécules, puis un médicament au RCP complet pour chacune
    choix = choisir_molecules(classer_molecules(boites))
    medicaments = choisir_avec_rcp_complet(boites, choix, dossier_brut)

    # 3. Enregistrer
    sortie.parent.mkdir(parents=True, exist_ok=True)
    medicaments.to_csv(sortie, index=False, encoding="utf-8")

    part = medicaments["nb_boites"].sum() / boites["nb_boites"].sum()
    logger.info(
        "%d médicaments enregistrés dans %s (%.0f %% des boîtes reliées)",
        len(medicaments),
        sortie,
        100 * part,
    )
    return medicaments


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    preparer_medicaments(DOSSIER_BRUT, FICHIER_MEDICAMENTS)
