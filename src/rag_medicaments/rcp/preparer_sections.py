"""Enregistre en texte les sections utiles des RCP des médicaments choisis.

Usage, depuis la racine du projet, après preparer_medicaments :
    uv run python -m rag_medicaments.rcp.preparer_sections
"""

import logging
from pathlib import Path

import pandas as pd

from rag_medicaments.medicaments.preparer_medicaments import (
    DOSSIER_BRUT,
    DOSSIER_ORIGINAUX,
    FICHIER_MEDICAMENTS,
    FICHIER_RCP,
)
from rag_medicaments.rcp.originaux import charger_rcp
from rag_medicaments.rcp.sections import SECTIONS_REQUISES, decouper_sections
from rag_medicaments.rcp.texte import convertir_section

logger = logging.getLogger(__name__)

FICHIER_SECTIONS = Path("data/processed/sections.jsonl")


def construire_sections(medicaments: pd.DataFrame, rcp: pd.DataFrame) -> pd.DataFrame:
    """Construit le tableau des sections, une ligne par médicament et section.

    Chaque ligne se suffit à elle-même : elle porte le texte, mais aussi le
    médicament, la date et la source, que le système devra citer.

    Args:
        medicaments: Liste enregistrée par preparer_medicaments.
        rcp: DataFrame renvoyé par charger_rcp.

    Returns:
        Un DataFrame avec les colonnes : id, code_cis, molecule, denomination,
        numero, titre, texte, date_notification, url_source.

    Raises:
        ValueError: Si une section requise manque ou existe en double.
    """
    documents = medicaments[["code_cis", "molecule", "denomination"]].merge(
        rcp, on="code_cis", how="left", validate="one_to_one"
    )

    lignes = []
    for document in documents.itertuples():
        # Un RCP absent de l'export donne une valeur vide au lieu du HTML
        html = document.html if isinstance(document.html, str) else ""
        sections = [s for s in decouper_sections(html) if s.numero in SECTIONS_REQUISES]

        # Mieux vaut s'arrêter que d'enregistrer un RCP auquel il manque
        # les contre-indications
        if sorted(s.numero for s in sections) != sorted(SECTIONS_REQUISES):
            raise ValueError(
                f"Sections manquantes ou en double : {document.denomination}. "
                "Relancer preparer_medicaments ?"
            )

        for section in sections:
            lignes.append(
                {
                    "id": f"{document.code_cis}-{section.numero}",
                    "code_cis": document.code_cis,
                    "molecule": document.molecule,
                    "denomination": document.denomination,
                    "numero": section.numero,
                    "titre": section.titre,
                    "texte": convertir_section(section.html),
                    "date_notification": document.date_notification,
                    "url_source": document.url_source,
                }
            )
    return pd.DataFrame(lignes)


def preparer_sections(
    chemin_medicaments: Path, dossier_brut: Path, sortie: Path
) -> pd.DataFrame:
    """Lit la liste des médicaments et enregistre leurs sections en texte.

    Args:
        chemin_medicaments: Fichier CSV écrit par preparer_medicaments.
        dossier_brut: Dossier contenant l'export des RCP et les RCP d'origine.
        sortie: Fichier JSONL à écrire, avec une section par ligne.

    Returns:
        Le tableau enregistré.
    """
    # dtype=str : garde les zéros au début des codes CIS
    medicaments = pd.read_csv(chemin_medicaments, dtype=str)
    rcp = charger_rcp(
        dossier_brut / FICHIER_RCP,
        medicaments["code_cis"],
        dossier_brut / DOSSIER_ORIGINAUX,
    )
    sections = construire_sections(medicaments, rcp)

    # force_ascii=False : écrit « é » et non « \u00e9 »
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sections.to_json(sortie, orient="records", lines=True, force_ascii=False)
    logger.info("%d sections enregistrées dans %s", len(sections), sortie)

    sans_source = sections.loc[sections["url_source"].isna(), "denomination"].unique()
    if len(sans_source):
        logger.warning("Sans lien vers la source : %s", " ; ".join(sans_source))
    return sections


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    preparer_sections(FICHIER_MEDICAMENTS, DOSSIER_BRUT, FICHIER_SECTIONS)
