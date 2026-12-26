"""Conversion du HTML d'une section de RCP en texte lisible par un LLM."""

import copy
import re
from itertools import pairwise

from bs4 import BeautifulSoup, Tag

from rag_medicaments.rcp.tableaux import convertir_tableau, extraire_texte

# Les sous-titres gardent leur niveau, sous la forme utilisée en Markdown
SOUS_TITRES = {"h4": "## ", "h5": "### "}

LISTES = ("ul", "ol")

# Puce tapée à la main au début d'un texte. "§" est une puce abîmée, comme les
# "≥" des tableaux, mais seulement dans une liste : ailleurs, c'est une note
PUCE_PARAGRAPHE = re.compile(r"^[·•-]\s+")
PUCE_LISTE = re.compile(r"^[·•§-]\s*(?=\D)")


def _nombre_colonnes(ligne: Tag) -> int:
    """Compte les colonnes d'une ligne, cellules fusionnées comprises."""
    return sum(int(c.get("colspan") or 1) for c in ligne.find_all(["td", "th"]))


def _rattacher_entetes(page: BeautifulSoup) -> None:
    """Réunit un tableau réduit à son en-tête avec le tableau qui le suit.

    Dans le RCP de Forxiga, les fréquences (« Fréquent », « Rare »…) sont dans
    un tableau d'une ligne et les effets indésirables dans le suivant. Lus
    séparément, on ne saurait plus quel effet est fréquent. La page est
    modifiée sur place.
    """
    blocs = page.find_all(True, recursive=False)
    for bloc, suivant in pairwise(blocs):
        lignes = bloc.find_all("tr")
        lignes_suivantes = suivant.find_all("tr")
        if len(lignes) != 1 or not lignes_suivantes:
            continue
        # Une seule colonne : c'est un encadré, pas un en-tête
        largeur = _nombre_colonnes(lignes[0])
        if largeur > 1 and largeur == _nombre_colonnes(lignes_suivantes[0]):
            lignes_suivantes[0].insert_before(lignes[0].extract())
            bloc.decompose()


def _convertir_liste(liste: Tag, niveau: int = 0) -> list[str]:
    """Convertit une liste en lignes « - … », décalées selon leur niveau."""
    lignes = []
    for item in liste.find_all("li", recursive=False):
        # Texte de l'élément sans celui des listes qu'il contient
        seul = copy.copy(item)
        for sous_liste in seul.find_all(LISTES):
            sous_liste.decompose()
        texte = PUCE_LISTE.sub("", extraire_texte(seul))
        if re.search(r"\w", texte):  # ignorer une puce réduite à « . »
            lignes.append("  " * niveau + "- " + texte)

        for sous_liste in item.find_all(LISTES, recursive=False):
            lignes.extend(_convertir_liste(sous_liste, niveau + 1))
    return lignes


def _convertir_blocs(parent: Tag) -> list[str]:
    """Convertit les éléments d'un conteneur, un texte par élément."""
    blocs = []
    for element in parent.find_all(True, recursive=False):
        if element.name == "table":
            blocs.append(convertir_tableau(element))
        elif element.name in LISTES:
            blocs.append("\n".join(_convertir_liste(element)))
        elif element.name == "div":  # simple conteneur : lire ce qu'il contient
            blocs.extend(_convertir_blocs(element))
        else:
            texte = extraire_texte(element)
            if re.search(r"\w", texte):  # ignorer un paragraphe réduit à « . »
                texte = PUCE_PARAGRAPHE.sub("- ", texte)
                blocs.append(SOUS_TITRES.get(element.name, "") + texte)
    return [bloc for bloc in blocs if bloc]


def convertir_section(html: str) -> str:
    """Convertit le HTML d'une section en texte.

    Les sous-titres, les listes et les tableaux restent reconnaissables : ils
    disent à quoi se rapporte une phrase et serviront à découper le texte.

    Args:
        html: Contenu d'une Section renvoyée par decouper_sections.

    Returns:
        Le texte de la section, avec une ligne vide entre deux blocs.
    """
    page = BeautifulSoup(html, "html.parser")
    _rattacher_entetes(page)
    return "\n\n".join(_convertir_blocs(page))
