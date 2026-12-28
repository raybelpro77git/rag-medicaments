"""Prépare le dictionnaire des marques, à partir de la BDPM et des passages.

Usage, depuis la racine du projet, après preparer_passages :
    uv run python -m rag_medicaments.recherche.preparer_marques
"""

import json
import logging
from pathlib import Path

import pandas as pd

from rag_medicaments.medicaments.bdpm import charger_compositions, charger_specialites
from rag_medicaments.medicaments.molecules import identifier_molecules
from rag_medicaments.medicaments.preparer_medicaments import DOSSIER_BRUT
from rag_medicaments.passages.preparer_passages import FICHIER_PASSAGES
from rag_medicaments.recherche.marques import construire_dictionnaire

logger = logging.getLogger(__name__)

FICHIER_MARQUES = Path("data/processed/marques.json")


def preparer_marques(
    dossier_brut: Path, chemin_passages: Path, sortie: Path
) -> dict[str, str]:
    """Construit le dictionnaire des marques et l'enregistre.

    Args:
        dossier_brut: Dossier contenant CIS_bdpm.txt et CIS_COMPO_bdpm.txt.
        chemin_passages: Fichier JSONL écrit par preparer_passages.
        sortie: Fichier JSON à écrire ; son dossier est créé si besoin.

    Returns:
        Le dictionnaire enregistré.
    """
    # dtype=False : garder les codes et les dates en texte
    passages = pd.read_json(chemin_passages, lines=True, dtype=False)
    dictionnaire = construire_dictionnaire(
        specialites=charger_specialites(dossier_brut / "CIS_bdpm.txt"),
        molecules=identifier_molecules(
            charger_compositions(dossier_brut / "CIS_COMPO_bdpm.txt")
        ),
        textes=passages["texte"],
    )

    # Une marque par ligne, dans l'ordre alphabétique : facile à relire
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(
        json.dumps(dictionnaire, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    logger.info("%d marques enregistrées dans %s", len(dictionnaire), sortie)
    return dictionnaire


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    preparer_marques(DOSSIER_BRUT, FICHIER_PASSAGES, FICHIER_MARQUES)
