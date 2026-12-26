"""Identification des molécules à partir des compositions de la BDPM."""

import re

import pandas as pd

FRACTION_THERAPEUTIQUE = "FT"

# Sels courants : ils changent la forme de la molécule, pas son action.
# Les esters (PROPIONATE, FUROATE...) n'y sont pas : ils peuvent désigner des
# médicaments différents, comme le furoate et le propionate de fluticasone.
SELS = [
    "BÉSILATE",
    "BÉSYLATE",
    "BROMHYDRATE",
    "CHLORHYDRATE",
    "CITRATE",
    "DICHLORHYDRATE",
    "DIGLUCONATE",
    "FUMARATE",
    "FUMARATE ACIDE",
    "HÉMIFUMARATE",
    "MALÉATE",
    "MÉSILATE",
    "NITRATE",
    "OXALATE",
    "PHOSPHATE",
    "SUCCINATE",
    "SULFATE",
    "TARTRATE",
    "TARTRATE ACIDE",
]

# Pour ces éléments, le sel est le médicament : SULFATE DE MAGNÉSIUM et
# CITRATE DE MAGNÉSIUM ne doivent pas devenir tous les deux MAGNÉSIUM
MINERAUX = [
    "ALUMINIUM",
    "AMMONIUM",
    "ARGENT",
    "CALCIUM",
    "CUIVRE",
    "FER",
    "LITHIUM",
    "MAGNÉSIUM",
    "MANGANÈSE",
    "POTASSIUM",
    "SODIUM",
    "ZINC",
]

# "BISOPROLOL (FUMARATE DE)" ou "BORIQUE (ACIDE)"
MOTIF_INVERSE = re.compile(r"^([^()]+) \(([^()]+ DE|[^()]+ D'|ACIDE)\)$")

# "FUMARATE DE BISOPROLOL", sauf si la suite est un minéral
MOTIF_SEL = re.compile(
    rf"^(?:{'|'.join(SELS)}) (?:DE |D')(?!(?:{'|'.join(MINERAUX)})\b)"
)

# "METFORMINE BASE", "AMOXICILLINE TRIHYDRATÉE", "DICLOFÉNAC SODIQUE"
MOTIF_SUFFIXE = re.compile(
    r"(?: (?:BASE|ANHYDRE|\w*HYDRATÉE?|SODIQUE|POTASSIQUE|CALCIQUE))+$"
)


def garder_forme_active(compositions: pd.DataFrame) -> pd.DataFrame:
    """Garde une seule ligne par molécule dans chaque médicament.

    La BDPM décrit souvent une molécule deux fois : sous sa forme de sel (SA)
    et par la partie qui agit (FT). On garde la ligne FT quand elle existe,
    sinon la ligne SA. Les deux lignes sont reliées par leur numero_liaison.

    Args:
        compositions: DataFrame renvoyé par charger_compositions.

    Returns:
        Un DataFrame avec les mêmes colonnes, sans les lignes SA dont la
        molécule a aussi une ligne FT.
    """
    est_ft = compositions["nature_composant"] == FRACTION_THERAPEUTIQUE

    # Pour chaque ligne : sa molécule a-t-elle une forme FT dans ce médicament ?
    # Le numéro de liaison ne vaut que dans un médicament : on groupe sur les deux
    a_une_ft = est_ft.groupby(
        [compositions["code_cis"], compositions["numero_liaison"]]
    ).transform("any")

    return compositions[est_ft | ~a_une_ft].reset_index(drop=True)


def normaliser_nom(nom: str) -> str:
    """Ramène les différents noms d'une molécule à un nom unique.

    Trois étapes, dans cet ordre :

    1. retirer les précisions placées à la fin (BASE, ANHYDRE, SODIQUE...) ;
    2. remettre à l'endroit les noms inversés
       ("BISOPROLOL (FUMARATE DE)" devient "FUMARATE DE BISOPROLOL") ;
    3. retirer le sel placé devant ("BISOPROLOL"), sauf pour les minéraux.

    Args:
        nom: Nom de la substance, tel qu'il est écrit dans la BDPM.

    Returns:
        Le nom de la molécule, sans son sel ni son degré d'hydratation.
    """
    nom = MOTIF_SUFFIXE.sub("", nom)

    inverse = MOTIF_INVERSE.match(nom)
    if inverse:
        molecule, prefixe = inverse.groups()
        # Pas d'espace après une apostrophe : "MALÉATE D'" + "ÉNALAPRIL"
        espace = "" if prefixe.endswith("'") else " "
        nom = f"{prefixe}{espace}{molecule}"

    return MOTIF_SEL.sub("", nom)


def identifier_molecules(compositions: pd.DataFrame) -> pd.DataFrame:
    """Associe à chaque médicament sa molécule, ou son association.

    Une association est écrite avec ses molécules triées par ordre
    alphabétique et séparées par " + ", par exemple "PARACÉTAMOL + TRAMADOL".
    Le tri garantit le même nom quel que soit l'ordre dans le fichier.

    Args:
        compositions: DataFrame renvoyé par charger_compositions.

    Returns:
        Un DataFrame avec une ligne par médicament et deux colonnes :
        code_cis et molecule.
    """
    actives = garder_forme_active(compositions)
    noms = actives["substance"].map(normaliser_nom)

    # set() évite de répéter une molécule présente sur plusieurs lignes,
    # par exemple une plaquette de comprimés de deux dosages différents
    return (
        noms.groupby(actives["code_cis"])
        .agg(lambda groupe: " + ".join(sorted(set(groupe))))
        .rename("molecule")
        .reset_index()
    )
