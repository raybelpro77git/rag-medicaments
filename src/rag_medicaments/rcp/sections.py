"""Découpage du HTML d'un RCP en sections numérotées."""

import re
from dataclasses import dataclass

import pandas as pd
from bs4 import BeautifulSoup

# Les sections commencent par un titre h2 ("4. DONNEES CLINIQUES") ou h3
# ("4.3. Contre-indications") ; les h4 et h5 sont des sous-titres internes
TITRES_SECTION = ("h2", "h3")

# Groupe 1 : le numéro, sans son point final. Groupe 2 : le titre
MOTIF_TITRE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})?)\.?\s+(.+)$")

# Une section réduite à « . » est vide : il faut au moins une lettre ou un chiffre
MOTIF_MOT = re.compile(r"[^\W_]")

# Sections dont le projet a besoin, une par type de question : posologie,
# contre-indications, interactions, grossesse et effets indésirables
SECTIONS_REQUISES = frozenset({"4.2", "4.3", "4.5", "4.6", "4.8"})


@dataclass(frozen=True)
class Section:
    """Section d'un RCP, par exemple la 4.3 « Contre-indications ».

    Attributes:
        numero: Numéro de la section, sans point final ("4.3").
        titre: Titre de la section, sans son numéro.
        html: Contenu de la section, encore en HTML et sans son titre.
    """

    numero: str
    titre: str
    html: str


def decouper_sections(html: str) -> list[Section]:
    """Découpe le HTML d'un RCP en sections, dans l'ordre du document.

    Une section est reconnue au numéro de son titre, et non à l'identifiant
    HTML : cet identifiant manque dans certains RCP (celui du Doliprane n'en a
    pas pour les sections 4.5 et 4.8).

    Un titre sans numéro, comme « ANNEXE II », termine la section en cours :
    le texte qui le suit ne fait pas partie du RCP numéroté et est ignoré.

    Args:
        html: Contenu HTML complet d'un RCP.

    Returns:
        Les sections qui contiennent du texte. Un titre qui n'introduit que
        des sous-sections, comme « 4. DONNEES CLINIQUES », n'est pas renvoyé.
    """
    # Première passe : ranger chaque élément sous le dernier titre rencontré
    brutes: list[tuple[str, str, list]] = []
    contenu: list | None = None  # None : on est hors d'une section numérotée

    for element in BeautifulSoup(html, "html.parser").children:
        if element.name in TITRES_SECTION:
            titre = " ".join(element.get_text(" ").split())
            trouve = MOTIF_TITRE.match(titre)
            contenu = [] if trouve else None
            if trouve:
                brutes.append((trouve[1], trouve[2], contenu))
        elif contenu is not None:
            contenu.append(element)

    # Deuxième passe : écarter les sections sans texte
    return [
        Section(numero, titre, "".join(str(e) for e in elements).strip())
        for numero, titre, elements in brutes
        if any(MOTIF_MOT.search(e.get_text()) for e in elements)
    ]


def trouver_incomplets(rcp: pd.DataFrame) -> set[str]:
    """Trouve les RCP auxquels il manque le texte d'une section requise.

    Dans l'export de l'ANSM, certaines sections ont un titre mais pas de
    texte, alors que le document d'origine en contient. Le système répondrait
    alors à tort qu'il n'existe pas de contre-indication, par exemple.

    Args:
        rcp: DataFrame renvoyé par extraire_rcp.

    Returns:
        Les codes CIS des RCP incomplets.
    """
    incomplets = set()
    for code_cis, html in zip(rcp["code_cis"], rcp["html"], strict=True):
        numeros = {section.numero for section in decouper_sections(html)}
        if not SECTIONS_REQUISES <= numeros:  # <= : « est inclus dans »
            incomplets.add(code_cis)
    return incomplets
