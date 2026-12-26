"""Téléchargement et conversion des RCP d'origine, publiés par l'ANSM.

L'export des RCP a perdu une partie du texte, surtout la première puce des
contre-indications. Les fichiers d'origine, eux, sont complets.
"""

import logging
import re
import time
from collections.abc import Collection
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from bs4 import BeautifulSoup, Tag

from rag_medicaments.rcp.extraction import extraire_rcp

logger = logging.getLogger(__name__)

# Présent dans tout RCP d'origine : permet de refuser une page d'erreur
REPERE_RCP = b"RcpTitre"

DELAI_MAXIMAL = 30  # secondes d'attente pour un fichier
PAUSE = 0.2  # secondes entre deux fichiers, pour ne pas surcharger le serveur

# Les originaux mélangent deux encodages : "’" et "œ" y sont devenus des
# caractères invisibles, qu'on relit en cp1252
CARACTERES_CP1252 = {
    code: bytes([code]).decode("cp1252", errors="ignore") for code in range(0x80, 0xA0)
}

# Dans la police Symbol, une lettre s'affiche comme un autre signe : "³" est un
# "≥" et "m" est un "µ". Sans elle, "20 µg" serait lu "20 mg"
POLICE_SYMBOL = re.compile(r"font-family:\s*[\"']?Symbol", re.IGNORECASE)
CARACTERES_SYMBOL = str.maketrans("³£¥abgdklmtDW", "≥≤∞αβγδκλµτΔΩ")

# Classe d'un paragraphe d'origine → balise lue par decouper_sections
TITRES_ORIGINAUX = {
    "AmmAnnexeTitre": "h2",
    "AmmAnnexeTitre1": "h2",
    "AmmAnnexeTitre2": "h3",
    "AmmAnnexeTitre3": "h4",
    "AmmAnnexeTitre4": "h5",
}
CLASSE_PUCE = re.compile(r"^AmmListePuces(\d)$")
PUCES = {"·", "o", "§", "-"}

# Médicaments autorisés au niveau européen : l'export ne donne pas leur lien.
# Leurs 5 sections ont été comparées à ces documents le 26/12/2026 : rien n'y manque
ADRESSE_EMA = "https://www.ema.europa.eu/fr/documents/product-information/"
LIENS_EMA = {
    "61186021": ADRESSE_EMA + "rivaroxaban-viatris-epar-product-information_fr.pdf",
    "61902218": ADRESSE_EMA + "eliquis-epar-product-information_fr.pdf",
    "67456363": ADRESSE_EMA + "forxiga-epar-product-information_fr.pdf",
    "68378405": ADRESSE_EMA + "toujeo-epar-product-information_fr.pdf",
}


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


def _aplatir(parent: Tag) -> list[Tag]:
    """Renvoie les éléments d'une page, en ouvrant les <div> qui les entourent."""
    elements = []
    for element in parent.find_all(True, recursive=False):
        elements.extend(_aplatir(element) if element.name == "div" else [element])
    return elements


def _retirer_puce(paragraphe: Tag) -> None:
    """Retire la puce écrite comme du texte au début d'un paragraphe."""
    for texte in paragraphe.find_all(string=True):
        if texte.strip():
            if texte.strip() in PUCES:
                texte.extract()
            return  # seul le premier texte peut être une puce


def convertir_original(html: str) -> str:
    """Convertit un RCP d'origine dans le format HTML de l'export.

    Dans un original, tout est un paragraphe : seule sa classe dit s'il s'agit
    d'un titre ou d'une puce. On remet les balises correspondantes pour que
    decouper_sections et convertir_section lisent les deux sources :

        <p class="AmmAnnexeTitre2">4.3. …  devient  <h3>4.3. …
        <p class="AmmListePuces1">· …      devient  <ul><li>…

    Args:
        html: Contenu d'un fichier enregistré par telecharger_originaux.

    Returns:
        Le même RCP, avec des balises de titres et de listes.
    """
    page = BeautifulSoup(html.translate(CARACTERES_CP1252), "html.parser")

    for balise in page.find_all(style=POLICE_SYMBOL):
        for texte in balise.find_all(string=True):
            texte.replace_with(texte.translate(CARACTERES_SYMBOL))

    # Partout, y compris dans les cellules des tableaux
    for paragraphe in page.find_all("p", class_=CLASSE_PUCE):
        _retirer_puce(paragraphe)

    sortie = BeautifulSoup("", "html.parser")
    listes: list[tuple[int, Tag]] = []  # listes ouvertes, avec leur niveau

    for element in _aplatir(page.body):
        if not element.get_text(strip=True):
            continue
        classe = " ".join(element.get("class", []))
        puce = CLASSE_PUCE.match(classe)

        if not puce:
            listes = []  # la liste en cours est terminée
            element.name = TITRES_ORIGINAUX.get(classe, element.name)
            sortie.append(element.extract())
            continue

        # Fermer les listes plus profondes, puis en ouvrir une si besoin
        niveau = int(puce[1])
        while listes and listes[-1][0] > niveau:
            listes.pop()
        if not listes or listes[-1][0] < niveau:
            liste = page.new_tag("ul")
            # Une sous-liste se range dans le dernier élément de sa liste
            parent = listes[-1][1].contents[-1] if listes else sortie
            parent.append(liste)
            listes.append((niveau, liste))

        element.name = "li"
        listes[-1][1].append(element.extract())

    return str(sortie)


def charger_rcp(
    chemin_export: Path, codes_cis: Collection[str], dossier_originaux: Path
) -> pd.DataFrame:
    """Charge les RCP demandés, avec le texte d'origine quand il existe.

    L'export donne la date et le lien de chaque RCP. Son texte n'est gardé que
    pour les médicaments sans lien, puisqu'il peut être incomplet.

    Pour les médicaments de LIENS_EMA, le lien mène au document européen, un
    PDF qui sert de source à citer. Leur date est retirée : celle de l'export,
    quand elle existe, est la date d'autorisation et non celle du RCP.

    Args:
        chemin_export: Chemin vers l'export des RCP.
        codes_cis: Codes CIS des médicaments à charger.
        dossier_originaux: Dossier des RCP d'origine, complété si besoin.

    Returns:
        Le DataFrame d'extraire_rcp, avec le HTML d'origine converti.
    """
    rcp = extraire_rcp(chemin_export, codes_cis)
    chemins = telecharger_originaux(rcp, dossier_originaux)

    originaux = {
        code: convertir_original(chemin.read_text(encoding="utf-8"))
        for code, chemin in chemins.items()
    }
    # map donne une valeur vide sans original : fillna remet le HTML de l'export
    rcp["html"] = rcp["code_cis"].map(originaux).fillna(rcp["html"])

    # Après le téléchargement : ces PDF ne doivent pas être lus comme du HTML
    est_ema = rcp["code_cis"].isin(LIENS_EMA)
    rcp.loc[est_ema, "url_source"] = rcp["code_cis"].map(LIENS_EMA)
    rcp.loc[est_ema, "date_notification"] = None
    return rcp
