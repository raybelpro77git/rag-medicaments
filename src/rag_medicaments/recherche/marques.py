"""Dictionnaire qui donne la molécule de chaque marque de médicament.

Un médecin dit souvent « Plavix », alors que la base contient « clopidogrel ».
"""

import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

# Lettres et chiffres, avec des tirets au milieu : « di-hydan ». L'apostrophe sépare
# deux mots, pour trouver « Entresto » dans « d'Entresto »
MOTIF_MOT = re.compile(r"\w+(?:-\w+)*")

# Au-delà, la liste des molécules prendrait plus de place que la question
NOMBRE_MOLECULES_MAX = 4

# Part des médicaments d'une marque qui doivent contenir la même molécule
PART_MINIMALE = 0.5

# Mots courants qui sont aussi des marques, mais absents des passages
MOTS_COURANTS = {"art", "cristal", "essence", "feuille", "grains", "huile", "larmes"}


def simplifier(texte: str) -> str:
    """Met un texte en minuscules et retire ses accents.

    Sans cela, « Tégrétol » dans une question ne correspondrait pas à
    « TEGRETOL » dans la BDPM.

    Args:
        texte: Mot ou phrase à simplifier.

    Returns:
        Le même texte, par exemple « tegretol » pour « Tégrétol ».
    """
    # NFD sépare chaque lettre de son accent ; « Mn » désigne les accents seuls
    lettres = unicodedata.normalize("NFD", texte.lower())
    return "".join(lettre for lettre in lettres if unicodedata.category(lettre) != "Mn")


def lister_mots_connus(textes: pd.Series) -> set[str]:
    """Liste les mots écrits en minuscules dans des textes.

    Ce sont les mots courants (« un », « gel ») et les noms de molécules
    (« clopidogrel »). Une marque commence toujours par une majuscule.

    Args:
        textes: Textes des passages et noms complets de la BDPM.

    Returns:
        Les mots trouvés, sans leurs accents.
    """
    return {
        simplifier(mot)
        for texte in textes
        for mot in MOTIF_MOT.findall(texte)
        if mot.islower()
    }


def construire_dictionnaire(
    specialites: pd.DataFrame, molecules: pd.DataFrame, textes: pd.Series
) -> dict[str, str]:
    """Associe chaque marque de la BDPM à sa molécule.

    La marque est le premier mot du nom : « PLAVIX 75 mg, comprimé » donne
    « plavix ». Cinq sortes de noms sont écartées :

    - les médicaments homéopathiques, dont les noms sont souvent des mots
      courants (« IRIS », « OR ») ;
    - les associations de plus de NOMBRE_MOLECULES_MAX molécules ;
    - les mots déjà connus : ils n'ont pas besoin d'être traduits ;
    - les génériques qui portent le nom de leur molécule ;
    - les marques qui désignent surtout des molécules différentes.

    Args:
        specialites: DataFrame renvoyé par charger_specialites.
        molecules: DataFrame renvoyé par identifier_molecules.
        textes: Textes des passages, pour reconnaître les mots déjà connus.

    Returns:
        La molécule de chaque marque, en minuscules, par exemple
        {"plavix": "clopidogrel"}. Les marques n'ont pas d'accents.
    """
    tableau = specialites.merge(molecules, on="code_cis")
    tableau["marque"] = tableau["denomination"].map(
        lambda nom: simplifier(mot.group()) if (mot := MOTIF_MOT.search(nom)) else ""
    )

    homeopathique = tableau["molecule"].map(simplifier).str.contains("homeopathique")
    trop_longue = tableau["molecule"].str.count(r" \+ ") >= NOMBRE_MOLECULES_MAX
    # Dans « PLAVIX 75 mg, comprimé », la fin donne aussi des mots courants
    mots_connus = lister_mots_connus(pd.concat([textes, specialites["denomination"]]))
    connue = tableau["marque"].isin(mots_connus | MOTS_COURANTS | {""})
    tableau = tableau[~homeopathique & ~trop_longue & ~connue]

    dictionnaire: dict[str, str] = {}
    for marque, noms in tableau.groupby("marque")["molecule"]:
        # value_counts trie de la molécule la plus fréquente à la moins fréquente
        parts = noms.value_counts(normalize=True)
        molecule = parts.index[0].lower()
        generique = marque in MOTIF_MOT.findall(simplifier(molecule))
        # Une marque trop ambiguë donnerait une mauvaise molécule
        if parts.iloc[0] >= PART_MINIMALE and not generique:
            dictionnaire[marque] = molecule

    return dictionnaire


def charger_marques(chemin: Path) -> dict[str, str]:
    """Relit le dictionnaire des marques enregistré par preparer_marques.

    Args:
        chemin: Fichier JSON du dictionnaire.

    Returns:
        La molécule de chaque marque.
    """
    return json.loads(chemin.read_text(encoding="utf-8"))


def ajouter_molecules(question: str, dictionnaire: dict[str, str]) -> str:
    """Écrit la molécule entre parenthèses après chaque marque de la question.

    La marque est gardée, car certaines sont aussi dans les passages. Une
    molécule déjà écrite dans la question n'est pas ajoutée une deuxième fois.

    Args:
        question: Question posée par l'utilisateur.
        dictionnaire: Dictionnaire renvoyé par charger_marques.

    Returns:
        La question complétée, par exemple « Garder le Plavix (clopidogrel) ? ».
        Sans marque connue, la question ne change pas.
    """
    question_simplifiee = simplifier(question)

    def completer(mot: re.Match[str]) -> str:
        """Renvoie le mot, suivi de sa molécule si c'est une marque."""
        marque = mot.group()
        molecule = dictionnaire.get(simplifier(marque))
        if molecule is None or simplifier(molecule) in question_simplifiee:
            return marque
        return f"{marque} ({molecule})"

    # sub appelle completer pour chaque mot et le remplace par son résultat
    return MOTIF_MOT.sub(completer, question)
