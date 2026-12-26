"""Conversion des tableaux HTML des RCP en texte lisible par un LLM."""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from bs4 import Tag
from bs4.element import PageElement

# Dans certains RCP, une ancienne police a transformé les signes de comparaison
# en d'autres symboles. On ne les corrige que devant un nombre et hors d'un mot :
# "³ 1/10" devient "≥ 1/10", mais "m³" ne change pas
SYMBOLES_ABIMES = [
    (re.compile(r"(?<!\w)³(?=\s*\d)"), "≥"),
    (re.compile(r"(?<!\w)£(?=\s*\d)"), "≤"),
    (re.compile("\uf0b3"), "≥"),
    (re.compile("\uf03c"), "<"),
]

# Une seule écriture pour l'apostrophe, le tiret et l'espace ; le tiret
# conditionnel, invisible, est supprimé
CARACTERES = str.maketrans(
    {"’": "'", "‘": "'", "‑": "-", "−": "-", "\xa0": " ", "\xad": None}
)

EXPOSANTS = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")

# Une première ligne qui commence ainsi contient déjà des données
DEBUT_CLASSE_ORGANE = re.compile(
    r"^(Affections|Infections|Investigations|Lésions|Troubles|Tumeurs)\b"
)

# Appels de note en lettres : "a", "b,c" ou "*,b"
MOTIF_NOTE = re.compile(r"^\s*[*†‡§#]*(?:,?\s*[a-z])(?:\s*,\s*[a-z*†‡§#])*\s*$")


# Balises qui commencent un nouveau bloc de texte dans une cellule
BLOCS_CELLULE = ("p", "li", "h4", "h5", "div", "td", "th")


@dataclass(eq=False)
class Cellule:
    """Cellule d'un tableau ; une cellule fusionnée occupe plusieurs cases.

    Attributes:
        texte: Contenu, paragraphes séparés par des virgules.
        nom: Même contenu sans ces virgules, pour servir de nom de colonne.
    """

    texte: str
    nom: str


def nettoyer_texte(texte: str) -> str:
    """Corrige les symboles abîmés et uniformise les espaces et apostrophes."""
    texte = " ".join(texte.translate(CARACTERES).split())
    for motif, symbole in SYMBOLES_ABIMES:
        texte = motif.sub(symbole, texte)
    return texte


def _assembler_texte(elements: Iterable[PageElement]) -> str:
    """Réunit des morceaux de texte, en traitant exposants et sauts de ligne."""
    morceaux = []
    for element in elements:
        if isinstance(element, Tag):
            if element.name == "br":
                morceaux.append(" ")
            continue
        texte = str(element)
        if element.find_parent("sup"):
            if re.fullmatch(r"\s*[-+−]?\d+\s*", texte):
                texte = texte.replace("−", "-").translate(EXPOSANTS)
            # Après un chiffre, une lettre est un ordinal : « 2e », pas une note
            elif MOTIF_NOTE.match(texte) and not re.search(
                r"\d\s*$", "".join(morceaux)
            ):
                texte = f" ({texte.strip()})"
        morceaux.append(texte)
    return nettoyer_texte("".join(morceaux))


def extraire_texte(element: Tag) -> str:
    """Renvoie le texte d'un élément sur une ligne, exposants compris.

    Sans traitement, « kg/m<sup>2</sup> » deviendrait « kg/m2 » et la note de
    « Céphalées<sup>a</sup> » se confondrait avec le mot. Un nombre reste donc
    en exposant (« kg/m² ») et une note passe entre parenthèses
    (« Céphalées (a) »).
    """
    return _assembler_texte(element.descendants)


def _lire_cellule(cellule: Tag) -> Cellule:
    """Lit une cellule HTML, qui peut contenir plusieurs blocs de texte.

    On part du texte, et non d'une liste de balises : ainsi, aucun mot ne peut
    être oublié, quelle que soit la balise qui le contient.
    """
    groupes: list[list[PageElement]] = []
    bloc_actuel = None
    for element in cellule.descendants:
        if isinstance(element, Tag) and element.name != "br":
            continue
        bloc = element.find_parent(BLOCS_CELLULE)
        if bloc is not bloc_actuel:  # on change de paragraphe
            groupes.append([])
            bloc_actuel = bloc
        groupes[-1].append(element)
    textes = [t for t in map(_assembler_texte, groupes) if t]

    texte = ""
    for bloc_texte in textes:
        # Pas de virgule après une ponctuation ni avant une parenthèse
        colle = texte.endswith((",", ".", ";", ":")) or bloc_texte.startswith("(")
        texte += ("" if not texte else " " if colle else ", ") + bloc_texte
    return Cellule(texte=texte, nom=" ".join(textes))


def _lire_grille(table: Tag) -> list[list[Cellule]]:
    """Lit un tableau case par case, en répétant les cellules fusionnées."""
    cases: dict[tuple[int, int], Cellule] = {}
    lignes = table.find_all("tr")
    for i, ligne in enumerate(lignes):
        j = 0
        for balise in ligne.find_all(["td", "th"]):
            while (i, j) in cases:  # case déjà prise par une cellule du dessus
                j += 1
            hauteur = int(balise.get("rowspan") or 1)
            largeur = int(balise.get("colspan") or 1)
            cellule = _lire_cellule(balise)
            for di in range(hauteur):
                for dj in range(largeur):
                    cases[i + di, j + dj] = cellule
            j += largeur

    nb_colonnes = max((j for _, j in cases), default=-1) + 1
    vide = Cellule("", "")
    return [
        [cases.get((i, j), vide) for j in range(nb_colonnes)]
        for i in range(len(lignes))
    ]


def _est_titre(ligne: list[Cellule]) -> bool:
    """Dit si une ligne est un titre : du texte au début, et rien d'autre."""
    textes = {id(c) for c in ligne if c.texte}
    return not textes or (len(textes) == 1 and bool(ligne[0].texte))


def _trouver_entete(grille: list[list[Cellule]]) -> tuple[int, int]:
    """Renvoie le début et la fin (exclue) des lignes d'en-tête.

    En cas de doute, on renvoie un en-tête vide : une ligne sans nom de
    colonne reste juste, alors qu'un mauvais nom rendrait l'information fausse.
    La balise <thead> n'est pas utilisée : dans certains RCP, elle contient
    aussi des lignes de données.
    """
    sans_entete = (0, 0)

    # Passer les titres placés au-dessus de l'en-tête
    debut = 0
    while debut < len(grille) and _est_titre(grille[debut]):
        if DEBUT_CLASSE_ORGANE.match(grille[debut][0].texte):
            return sans_entete
        debut += 1

    if debut >= len(grille) - 1:  # pas de données sous l'en-tête
        return sans_entete
    premiere = grille[debut][0].texte
    # « Très fréquent : » suivi d'une valeur est une légende, pas un en-tête
    if DEBUT_CLASSE_ORGANE.match(premiere) or premiere.endswith(":"):
        return sans_entete

    # Deux lignes d'en-tête si une cellule du haut (« Jours 1 à 7 ») est divisée
    # en dessous (« Dose », « Schéma ») ; il doit rester des données ensuite
    haut, bas = grille[debut], grille[debut + 1]
    divisee = any(
        haut[j].texte and haut[j] is haut[j + 1] and bas[j] is not bas[j + 1]
        for j in range(len(haut) - 1)
    )
    reste_des_donnees = debut + 2 < len(grille)
    return debut, debut + (2 if divisee and reste_des_donnees else 1)


def convertir_tableau(table: Tag) -> str:
    """Convertit un tableau en texte, une ligne de tableau par ligne de texte.

    Chaque valeur est précédée du nom de sa colonne, pour qu'une ligne reste
    compréhensible même séparée du reste du tableau :

        Clairance : 10-50 mL/min | Intervalle : 6 heures minimum

    Args:
        table: Balise <table> à convertir.

    Returns:
        Le texte du tableau. Les cases vides ne sont pas écrites.
    """
    grille = _lire_grille(table)
    debut, fin = _trouver_entete(grille)

    # Nom de chaque colonne ; un en-tête sur deux lignes donne "Jour 1 - Dose"
    noms = []
    for colonne in zip(*grille[debut:fin], strict=True):
        niveaux = dict.fromkeys(c.nom for c in colonne if c.nom)
        noms.append(" - ".join(niveaux))

    sortie = []
    for i, ligne in enumerate(grille):
        if debut <= i < fin:
            continue
        if _est_titre(ligne):
            if ligne[0].texte:
                sortie.append(ligne[0].texte)
            continue

        # Une cellule fusionnée n'est écrite qu'une fois, avec tous ses noms
        colonnes: dict[int, tuple[Cellule, list[str]]] = {}
        for j, cellule in enumerate(ligne):
            if cellule.texte:
                nom = noms[j] if noms else ""
                colonnes.setdefault(id(cellule), (cellule, []))[1].append(nom)
        valeurs = []
        for cellule, noms_cellule in colonnes.values():
            nom = " / ".join(dict.fromkeys(filter(None, noms_cellule)))
            valeurs.append(f"{nom} : {cellule.texte}" if nom else cellule.texte)
        sortie.append(" | ".join(valeurs))
    return "\n".join(sortie)
