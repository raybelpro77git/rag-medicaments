"""Extraction des RCP du projet depuis l'export HTML de l'ANSM."""

import logging
from collections.abc import Collection
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Colonnes utiles de l'export, et leur nouveau nom
COLONNES_RCP = {
    "cis": "code_cis",
    "rcp_html": "html",
    "rcp_date_notif": "date_notification",
    "rcp_catalog_url": "url_source",
}

# Nombre de RCP lus à la fois : assez petit pour tenir en mémoire
TAILLE_MORCEAU = 1_000


def extraire_rcp(chemin: Path, codes_cis: Collection[str]) -> pd.DataFrame:
    """Extrait les RCP demandés, sans charger tout l'export en mémoire.

    L'export contient environ 30 000 RCP, soit près de 2 Go de texte. Il est
    lu par morceaux, et chaque morceau est filtré avant de lire le suivant.

    Args:
        chemin: Chemin vers l'export des RCP (.csv ou .csv.gz).
        codes_cis: Codes CIS des médicaments à garder.

    Returns:
        Un DataFrame avec une ligne par RCP trouvé et les colonnes :
        code_cis, html, date_notification, url_source.
    """
    codes = set(codes_cis)
    gardes = []

    with pd.read_csv(
        chemin,
        usecols=list(COLONNES_RCP),  # erreur immédiate si une colonne manque
        dtype=str,
        encoding="utf-8",
        chunksize=TAILLE_MORCEAU,
    ) as morceaux:
        for morceau in morceaux:
            gardes.append(morceau[morceau["cis"].isin(codes)])

    rcp = pd.concat(gardes, ignore_index=True).rename(columns=COLONNES_RCP)

    # Un RCP absent n'arrête pas le programme, mais il ne doit pas passer inaperçu
    for code in sorted(codes - set(rcp["code_cis"])):
        logger.warning("Aucun RCP trouvé pour le code CIS %s", code)

    return rcp
