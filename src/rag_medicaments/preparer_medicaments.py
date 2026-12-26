"""Prépare la liste des médicaments du projet, à partir des fichiers bruts.

Usage, depuis la racine du projet :
    uv run python -m rag_medicaments.preparer_medicaments
"""

import logging
from pathlib import Path

import pandas as pd

from rag_medicaments.bdpm import (
    charger_compositions,
    charger_presentations,
    charger_specialites,
)
from rag_medicaments.molecules import identifier_molecules
from rag_medicaments.open_medic import charger_open_medic
from rag_medicaments.selection import (
    choisir_medicaments,
    choisir_molecules,
    classer_molecules,
    relier_boites,
)

logger = logging.getLogger(__name__)

DOSSIER_BRUT = Path("data/raw")
FICHIER_MEDICAMENTS = Path("data/processed/medicaments.csv")


def preparer_medicaments(dossier_brut: Path, sortie: Path) -> pd.DataFrame:
    """Enchaîne toutes les étapes et enregistre la liste des médicaments.

    Args:
        dossier_brut: Dossier contenant les quatre fichiers téléchargés.
        sortie: Fichier CSV à écrire ; son dossier est créé si besoin.

    Returns:
        Le tableau enregistré, avec une ligne par molécule choisie.
    """
    # 1. Charger les quatre fichiers et les relier
    boites = relier_boites(
        open_medic=charger_open_medic(dossier_brut / "NB_2025_cip13.CSV.gz"),
        presentations=charger_presentations(dossier_brut / "CIS_CIP_bdpm.txt"),
        specialites=charger_specialites(dossier_brut / "CIS_bdpm.txt"),
        molecules=identifier_molecules(
            charger_compositions(dossier_brut / "CIS_COMPO_bdpm.txt")
        ),
    )

    # 2. Choisir les molécules, puis un médicament pour chacune
    choix = choisir_molecules(classer_molecules(boites))
    medicaments = choisir_medicaments(boites, choix)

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
