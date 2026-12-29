"""Choisit les médicaments de mesure et d'entraînement, et découpe leurs RCP.

Usage, depuis la racine du projet, après preparer_medicaments :
    uv run python -m rag_medicaments.lecture.preparer_groupes
"""

import logging
from pathlib import Path
from urllib.error import HTTPError

import pandas as pd

from rag_medicaments.lecture.groupes import (
    choisir_molecules_distinctes,
    repartir_groupes,
)
from rag_medicaments.medicaments.bdpm import (
    charger_compositions,
    charger_presentations,
    charger_specialites,
)
from rag_medicaments.medicaments.molecules import identifier_molecules
from rag_medicaments.medicaments.open_medic import charger_open_medic
from rag_medicaments.medicaments.preparer_medicaments import (
    DOSSIER_BRUT,
    DOSSIER_ORIGINAUX,
    FICHIER_MEDICAMENTS,
    FICHIER_RCP,
)
from rag_medicaments.medicaments.selection import (
    TEXTE_VACCIN_GRIPPE,
    VOIE_ORALE,
    choisir_medicaments,
    classer_molecules,
    relier_boites,
)
from rag_medicaments.passages.preparer_passages import construire_passages
from rag_medicaments.rcp import originaux
from rag_medicaments.rcp.extraction import TAILLE_MORCEAU, extraire_rcp
from rag_medicaments.rcp.preparer_sections import construire_sections
from rag_medicaments.rcp.sections import SECTIONS_REQUISES, decouper_sections

logger = logging.getLogger(__name__)

FICHIER_GROUPES = Path("data/lecture/medicaments.csv")
FICHIER_PASSAGES_LECTURE = Path("data/processed/passages_lecture.jsonl")

NOMBRE_MESURE = 40
NOMBRE_ENTRAINEMENT = 150
GRAINE = 42

# Pris par la bouche, mais ce ne sont pas des traitements
MOLECULES_EXCLUES = {
    "IODE",  # produit de contraste pour la radiologie
    "URÉE [13C]",  # test diagnostique
}


def lister_codes_avec_lien(chemin_export: Path) -> set[str]:
    """Liste les médicaments dont le RCP d'origine peut être téléchargé.

    Le texte de l'export peut être incomplet : sans l'original, une réponse
    attendue pourrait manquer sans qu'on le voie.

    Args:
        chemin_export: Chemin vers l'export des RCP.

    Returns:
        Les codes CIS des médicaments qui ont un lien.
    """
    codes: set[str] = set()
    with pd.read_csv(
        chemin_export,
        usecols=["cis", "rcp_catalog_url"],
        dtype=str,
        chunksize=TAILLE_MORCEAU,
    ) as morceaux:
        for morceau in morceaux:
            codes.update(morceau.dropna(subset=["rcp_catalog_url"])["cis"])
    return codes


def charger_originaux(
    chemin_export: Path, codes_cis: set[str], dossier: Path
) -> pd.DataFrame:
    """Charge les RCP d'origine, sans ceux qui n'existent plus.

    Une coupure du réseau arrête le programme : il suffit de le relancer, car
    les fichiers déjà téléchargés sont gardés. Un médicament n'est écarté que
    si son RCP est introuvable, pour que le choix reste reproductible.

    Args:
        chemin_export: Chemin vers l'export des RCP.
        codes_cis: Codes CIS des médicaments à charger.
        dossier: Dossier des RCP d'origine, complété si besoin.

    Returns:
        Le DataFrame d'extraire_rcp, avec le HTML d'origine converti.

    Raises:
        HTTPError: Si le serveur a un problème, autre qu'une page introuvable.
    """
    rcp = extraire_rcp(chemin_export, codes_cis)
    html = {}
    for place in range(len(rcp)):
        ligne = rcp.iloc[[place]]
        code = ligne["code_cis"].item()
        try:
            chemins = originaux.telecharger_originaux(ligne, dossier)
        except HTTPError as erreur:
            if erreur.code != 404:
                raise
            continue
        except ValueError:  # la page reçue n'est pas un RCP
            continue
        texte = chemins[code].read_text(encoding="utf-8")
        html[code] = originaux.convertir_original(texte)
        if (place + 1) % 25 == 0:
            logger.info("%d RCP chargés sur %d", place + 1, len(rcp))

    charges = rcp[rcp["code_cis"].isin(html)]
    return charges.assign(html=charges["code_cis"].map(html)).reset_index(drop=True)


def trouver_inutilisables(rcp: pd.DataFrame) -> set[str]:
    """Trouve les RCP où une section requise manque ou existe en double.

    Args:
        rcp: DataFrame renvoyé par charger_originaux.

    Returns:
        Les codes CIS de ces RCP.
    """
    inutilisables = set()
    for code, html in zip(rcp["code_cis"], rcp["html"], strict=True):
        numeros = [
            section.numero
            for section in decouper_sections(html)
            if section.numero in SECTIONS_REQUISES
        ]
        if sorted(numeros) != sorted(SECTIONS_REQUISES):
            inutilisables.add(code)
    return inutilisables


def choisir_avec_original(
    boites: pd.DataFrame,
    molecules_rag: list[str],
    nombre: int,
    chemin_export: Path,
    dossier_originaux: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choisit un médicament par molécule, avec un RCP d'origine utilisable.

    On choisit, on vérifie les RCP, et on recommence sans les médicaments qui ne
    conviennent pas. Une molécule qui n'a plus de médicament est remplacée par
    la suivante du classement.

    Args:
        boites: Boîtes qui peuvent être choisies.
        molecules_rag: Molécules des documents du RAG.
        nombre: Nombre de médicaments à choisir.
        chemin_export: Chemin vers l'export des RCP.
        dossier_originaux: Dossier des RCP d'origine.

    Returns:
        Le DataFrame de choisir_medicaments, et les RCP correspondants.
    """
    while True:
        choix = choisir_molecules_distinctes(
            classer_molecules(boites), molecules_rag, nombre
        )
        medicaments = choisir_medicaments(boites, choix)
        codes = set(medicaments["code_cis"])
        rcp = charger_originaux(chemin_export, codes, dossier_originaux)

        a_remplacer = codes - set(rcp["code_cis"]) | trouver_inutilisables(rcp)
        if not a_remplacer:
            return medicaments, rcp
        logger.info("%d médicaments à remplacer", len(a_remplacer))
        boites = boites[~boites["code_cis"].isin(a_remplacer)]


def preparer_groupes(
    dossier_brut: Path, chemin_rag: Path, sortie_groupes: Path, sortie_passages: Path
) -> pd.DataFrame:
    """Enchaîne toutes les étapes et enregistre les groupes et leurs passages.

    Args:
        dossier_brut: Dossier contenant les fichiers téléchargés.
        chemin_rag: Liste des médicaments du RAG, écrite par preparer_medicaments.
        sortie_groupes: Fichier CSV à écrire, avec le groupe de chaque médicament.
        sortie_passages: Fichier JSONL à écrire, avec un passage par ligne.

    Returns:
        Le tableau des médicaments, avec leur groupe.
    """
    # 1. Garder les traitements pris par la bouche dont le RCP est téléchargeable
    boites = relier_boites(
        open_medic=charger_open_medic(dossier_brut / "NB_2025_cip13.CSV.gz"),
        presentations=charger_presentations(dossier_brut / "CIS_CIP_bdpm.txt"),
        specialites=charger_specialites(dossier_brut / "CIS_bdpm.txt"),
        molecules=identifier_molecules(
            charger_compositions(dossier_brut / "CIS_COMPO_bdpm.txt")
        ),
    )
    chemin_export = dossier_brut / FICHIER_RCP
    est_oral = boites["voies_administration"].str.contains(VOIE_ORALE)
    a_un_lien = boites["code_cis"].isin(lister_codes_avec_lien(chemin_export))
    est_exclue = boites["molecule"].isin(MOLECULES_EXCLUES) | boites[
        "molecule"
    ].str.contains(TEXTE_VACCIN_GRIPPE, regex=False)

    # 2. Choisir des molécules sans rien en commun, puis tirer les groupes
    medicaments, rcp = choisir_avec_original(
        boites[est_oral & a_un_lien & ~est_exclue],
        pd.read_csv(chemin_rag)["molecule"].tolist(),
        NOMBRE_MESURE + NOMBRE_ENTRAINEMENT,
        chemin_export,
        dossier_brut / DOSSIER_ORIGINAUX,
    )
    medicaments = repartir_groupes(medicaments, NOMBRE_MESURE, GRAINE)

    # 3. Découper les RCP comme ceux du RAG, en notant le groupe de chaque passage
    passages = construire_passages(construire_sections(medicaments, rcp))
    passages["groupe"] = passages["code_cis"].map(
        medicaments.set_index("code_cis")["groupe"]
    )

    # 4. Enregistrer
    for sortie in (sortie_groupes, sortie_passages):
        sortie.parent.mkdir(parents=True, exist_ok=True)
    medicaments.to_csv(sortie_groupes, index=False, encoding="utf-8")
    passages.to_json(sortie_passages, orient="records", lines=True, force_ascii=False)

    for groupe, nombre in medicaments["groupe"].value_counts().items():
        nb_passages = (passages["groupe"] == groupe).sum()
        logger.info("%s : %d médicaments, %d passages", groupe, nombre, nb_passages)
    return medicaments


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    # Un message par fichier téléchargé serait illisible
    originaux.logger.setLevel(logging.WARNING)
    preparer_groupes(
        DOSSIER_BRUT, FICHIER_MEDICAMENTS, FICHIER_GROUPES, FICHIER_PASSAGES_LECTURE
    )
