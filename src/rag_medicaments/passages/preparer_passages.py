"""Découpe les sections en passages, avec le contexte de chacun.

Usage, depuis la racine du projet, après preparer_sections :
    uv run python -m rag_medicaments.passages.preparer_passages
"""

import logging
from pathlib import Path

import pandas as pd

from rag_medicaments.passages.decoupage import couper_sujet, decouper_sujets
from rag_medicaments.rcp.preparer_sections import FICHIER_SECTIONS

logger = logging.getLogger(__name__)

FICHIER_PASSAGES = Path("data/processed/passages.jsonl")

SEPARATEUR = " > "


def ecrire_contexte(
    molecule: str, denomination: str, numero: str, titre: str, titres: list[str]
) -> str:
    """Écrit l'étiquette qui dit de quoi parle un passage.

    La molécule et le médicament y sont tous les deux : un soignant peut
    chercher « paracétamol » ou « Doliprane ».

    Args:
        molecule: Molécule ou association du médicament.
        denomination: Nom du médicament.
        numero: Numéro de la section ("4.2").
        titre: Titre de la section.
        titres: Chemin des sous-titres qui mènent au passage.

    Returns:
        Une ligne, du plus général au plus précis :
        "PARACÉTAMOL – DOLIPRANE 1000 mg > 4.2 Posologie > Insuffisance rénale".
    """
    return SEPARATEUR.join(
        [f"{molecule} – {denomination}", f"{numero} {titre}", *titres]
    )


def construire_passages(sections: pd.DataFrame) -> pd.DataFrame:
    """Construit le tableau des passages, avec une fiche par passage.

    Args:
        sections: DataFrame écrit par preparer_sections.

    Returns:
        Un DataFrame avec les colonnes : id, id_section, code_cis, molecule,
        denomination, numero, contexte, texte, date_notification, url_source.
        L'id finit par la place du passage dans sa section, à partir de 1.
    """
    lignes = []
    for section in sections.itertuples():
        morceaux = [
            morceau
            for sujet in decouper_sujets(section.texte)
            for morceau in couper_sujet(sujet)
        ]
        for place, morceau in enumerate(morceaux, start=1):
            lignes.append(
                {
                    "id": f"{section.id}-{place}",
                    "id_section": section.id,
                    "code_cis": section.code_cis,
                    "molecule": section.molecule,
                    "denomination": section.denomination,
                    "numero": section.numero,
                    "contexte": ecrire_contexte(
                        section.molecule,
                        section.denomination,
                        section.numero,
                        section.titre,
                        morceau.titres,
                    ),
                    "texte": "\n\n".join(morceau.blocs),
                    "date_notification": section.date_notification,
                    "url_source": section.url_source,
                }
            )
    return pd.DataFrame(lignes)


def preparer_passages(chemin_sections: Path, sortie: Path) -> pd.DataFrame:
    """Lit les sections, les découpe et enregistre les passages.

    Args:
        chemin_sections: Fichier JSONL écrit par preparer_sections.
        sortie: Fichier JSONL à écrire, avec un passage par ligne.

    Returns:
        Le tableau enregistré.
    """
    # dtype et convert_dates : garder les codes et les dates en texte
    sections = pd.read_json(
        chemin_sections, lines=True, dtype=False, convert_dates=False
    )
    passages = construire_passages(sections)

    sortie.parent.mkdir(parents=True, exist_ok=True)
    passages.to_json(sortie, orient="records", lines=True, force_ascii=False)

    mots = passages["texte"].str.split().str.len()
    logger.info(
        "%d passages enregistrés dans %s (%d mots en médiane, %d au maximum)",
        len(passages),
        sortie,
        mots.median(),
        mots.max(),
    )
    return passages


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    preparer_passages(FICHIER_SECTIONS, FICHIER_PASSAGES)
