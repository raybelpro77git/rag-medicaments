"""Choix des molécules qui mesurent ou entraînent la lecture du LLM.

Trois groupes ne doivent jamais partager une molécule : les documents du RAG,
le groupe de mesure et le groupe d'entraînement. Sinon le LLM pourrait avoir
déjà vu une réponse, et la mesure serait faussée (fuite de données).
"""

import re
from collections.abc import Collection

import pandas as pd

GROUPE_MESURE = "mesure"
GROUPE_ENTRAINEMENT = "entrainement"

MOTIF_MOT = re.compile(r"\w+")

# Mots qui décrivent un sel, un ester ou une forme : deux médicaments qui n'ont
# que ces mots en commun n'ont pas la même molécule
MOTS_NEUTRES = {
    "ACIDE",
    "ACÉTATE",
    "ARGININE",
    "BROMURE",
    "CALCIUM",
    "CARBONATE",
    "CHLORURE",
    "CILEXÉTIL",
    "CITRATE",
    "DIPROPIONATE",
    "DISOPROXIL",
    "FUROATE",
    "HYDROXYDE",
    "MAGNÉSIUM",
    "MOFÉTIL",
    "OXYDE",
    "PIVALATE",
    "PROPIONATE",
    "SODIUM",
}

# Autres noms d'une même molécule, qu'aucune comparaison de mots ne rapproche
SYNONYMES = {
    "ALENDRONATE": "ALENDRONIQUE",
    "COLÉCALCIFÉROL": "CHOLÉCALCIFÉROL",
    "RISÉDRONATE": "RISÉDRONIQUE",
    "URSODÉOXYCHOLIQUE": "URSODÉSOXYCHOLIQUE",
    "VALPROATE": "VALPROÏQUE",
    "VALPROMIDE": "VALPROÏQUE",
}

# En dessous, un mot contenu dans un autre l'est souvent par hasard
LONGUEUR_MINIMALE = 6


def lister_substances(molecule: str) -> set[str]:
    """Liste les mots qui identifient une molécule ou une association.

    Args:
        molecule: Nom écrit par identifier_molecules.

    Returns:
        Les mots utiles, par exemple {"METFORMINE", "SITAGLIPTINE"} pour
        "METFORMINE + SITAGLIPTINE". Si le nom n'a que des mots neutres, comme
        "CHLORURE DE SODIUM", ils sont tous gardés.
    """
    mots = {
        SYNONYMES.get(mot, mot)
        for mot in MOTIF_MOT.findall(molecule)
        if len(mot) > 2 and not mot.isdigit()
    }
    return mots - MOTS_NEUTRES or mots


def ont_une_substance_commune(premiere: set[str], seconde: set[str]) -> bool:
    """Dit si deux médicaments partagent une molécule, ou presque la même.

    Un mot contenu dans un autre compte aussi : LÉVOCÉTIRIZINE et CÉTIRIZINE
    sont deux formes d'une même molécule, et leurs RCP se ressemblent beaucoup.

    Args:
        premiere: Mots renvoyés par lister_substances.
        seconde: Mots renvoyés par lister_substances.

    Returns:
        True si les deux médicaments ne doivent pas être dans deux groupes.
    """
    return any(
        a == b or (min(len(a), len(b)) >= LONGUEUR_MINIMALE and (a in b or b in a))
        for a in premiere
        for b in seconde
    )


def choisir_molecules_distinctes(
    classement: pd.DataFrame, deja_prises: Collection[str], nombre: int
) -> pd.DataFrame:
    """Choisit les molécules les plus délivrées, toutes différentes.

    On parcourt le classement dans l'ordre. Une molécule est gardée si elle n'a
    rien en commun avec celles du RAG, ni avec celles déjà gardées. Les groupes
    peuvent ensuite être tirés au hasard sans risque de fuite.

    Args:
        classement: DataFrame renvoyé par classer_molecules, déjà trié.
        deja_prises: Molécules des documents du RAG.
        nombre: Nombre de molécules à garder.

    Returns:
        Les lignes gardées du classement, dans le même ordre.

    Raises:
        ValueError: S'il n'y a pas assez de molécules différentes.
    """
    prises = [lister_substances(molecule) for molecule in deja_prises]
    gardees = []

    for place, molecule in enumerate(classement["molecule"]):
        if len(gardees) == nombre:
            break
        substances = lister_substances(molecule)
        if not any(ont_une_substance_commune(substances, prise) for prise in prises):
            prises.append(substances)
            gardees.append(place)

    if len(gardees) < nombre:
        raise ValueError(f"Seulement {len(gardees)} molécules sur {nombre} demandées")
    return classement.iloc[gardees].reset_index(drop=True)


def repartir_groupes(
    medicaments: pd.DataFrame, nombre_mesure: int, graine: int
) -> pd.DataFrame:
    """Répartit les médicaments au hasard entre la mesure et l'entraînement.

    Args:
        medicaments: DataFrame renvoyé par choisir_medicaments.
        nombre_mesure: Nombre de médicaments du groupe de mesure ; les autres
            vont à l'entraînement.
        graine: Graine du hasard : la même graine donne le même tirage.

    Returns:
        Le même DataFrame, avec une colonne groupe.
    """
    tires = medicaments.sample(n=nombre_mesure, random_state=graine).index
    groupes = pd.Series(GROUPE_ENTRAINEMENT, index=medicaments.index)
    groupes[tires] = GROUPE_MESURE
    return medicaments.assign(groupe=groupes)
