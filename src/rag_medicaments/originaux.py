"""Téléchargement des RCP d'origine, publiés par l'ANSM.

L'export des RCP a perdu une partie du texte, surtout la première puce des
contre-indications. Les fichiers d'origine, eux, sont complets.
"""

import logging
import time
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

logger = logging.getLogger(__name__)

# Présent dans tout RCP d'origine : permet de refuser une page d'erreur
REPERE_RCP = b"RcpTitre"

DELAI_MAXIMAL = 30  # secondes d'attente pour un fichier
PAUSE = 0.2  # secondes entre deux fichiers, pour ne pas surcharger le serveur


def telecharger_originaux(rcp: pd.DataFrame, dossier: Path) -> dict[str, Path]:
    """Télécharge le RCP d'origine de chaque médicament qui a un lien.

    Un fichier déjà présent n'est pas téléchargé de nouveau : après une coupure
    de connexion, il suffit de relancer. Pour obtenir une version plus récente
    d'un RCP, il faut supprimer son fichier.

    Args:
        rcp: DataFrame renvoyé par extraire_rcp.
        dossier: Dossier où enregistrer les fichiers ; créé si besoin.

    Returns:
        Le chemin du fichier de chaque code CIS. Les médicaments sans lien n'y
        sont pas.

    Raises:
        OSError: Si un fichier ne peut pas être téléchargé.
        ValueError: Si le contenu reçu n'est pas un RCP.
    """
    dossier.mkdir(parents=True, exist_ok=True)
    avec_lien = rcp.dropna(subset=["url_source"])
    chemins = {}
    nb_telecharges = 0

    for code, url in zip(avec_lien["code_cis"], avec_lien["url_source"], strict=True):
        chemin = dossier / f"{code}.html"
        chemins[code] = chemin
        if chemin.exists():
            continue

        with urlopen(url, timeout=DELAI_MAXIMAL) as reponse:
            contenu = reponse.read()
        if REPERE_RCP not in contenu:
            raise ValueError(f"Ce n'est pas un RCP : {url}")

        # Écrit seulement après la vérification : un fichier présent est complet
        chemin.write_bytes(contenu)
        nb_telecharges += 1
        time.sleep(PAUSE)

    logger.info(
        "RCP d'origine : %d téléchargés, %d déjà présents, %d sans lien",
        nb_telecharges,
        len(chemins) - nb_telecharges,
        len(rcp) - len(avec_lien),
    )
    return chemins
