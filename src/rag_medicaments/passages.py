"""Découpage des sections de RCP en passages, pour la recherche."""

import re
from dataclasses import dataclass, field

# Niveau de chaque sorte de titre : un titre ferme ceux de même niveau et ceux
# des niveaux suivants. Une ligne « + Lithium » nomme un médicament associé
MARQUES_TITRE = {"## ": 1, "### ": 2, "+ ": 4}
NIVEAU_LIGNE_COURTE = 3

# Une ligne courte et sans ponctuation finale est presque toujours un titre que
# le RCP n'a pas signalé : « Insuffisance rénale »
LONGUEUR_MAX_TITRE = 120
MOTIF_LIGNE_COURTE = re.compile(r"[A-ZÀÂÇÉÈÊÎÔŒ0-9][^\n|]*[^\s.;,:!?…]")

# Les degrés de gravité d'une interaction s'excluent : « Associations à prendre
# en compte » n'est jamais une partie de « Associations contre-indiquées »
MOTIF_GRAVITE = re.compile(
    r"associations?\b.*(?:contre-indiqu|déconseill|précaution|prendre en compte)",
    re.IGNORECASE,
)

# Exceptions : « Rare (≥ 1/10 000) » ou « Fréquence indéterminée : colite »
MOTIF_FREQUENCE = re.compile(r"(?:(?:très|peu) )?(?:fréquen|rare)", re.IGNORECASE)

# Taille maximale d'un passage, en mots (environ 600 tokens) : une valeur de
# départ, à régler en mesurant la qualité de la recherche
TAILLE_MAX = 300

# Une phrase qui annonce la suite est répétée devant chaque morceau du bloc
# qu'elle annonce, sauf si elle est trop longue
MOTIF_ANNONCE = re.compile(r":$|ci-dessous|ci-après|\bsuivante?s?\b", re.IGNORECASE)
TAILLE_MAX_ANNONCE = 50


@dataclass
class Sujet:
    """Partie d'une section qui parle d'un seul sujet.

    Attributes:
        titres: Sous-titres qui mènent au sujet, du plus général au plus
            précis : ["Populations spéciales", "Insuffisance rénale"].
        blocs: Paragraphes, listes et tableaux du sujet, dans leur ordre.
    """

    titres: list[str]
    blocs: list[str] = field(default_factory=list)


def _lire_titre(bloc: str) -> tuple[int, str] | None:
    """Renvoie le niveau et le texte d'un titre, ou None si ce n'en est pas un.

    En cas de doute, on répond non : la ligne reste alors dans le texte, alors
    qu'un faux titre donnerait un mauvais contexte aux passages suivants. C'est
    pourquoi une ligne qui finit par « : » n'est pas un titre : elle peut
    annoncer une liste.
    """
    for marque, niveau in MARQUES_TITRE.items():
        if bloc.startswith(marque) and "\n" not in bloc:
            titre = bloc.removeprefix(marque).rstrip(" :")
            return (1 if MOTIF_GRAVITE.match(titre) else niveau), titre

    if (
        len(bloc) <= LONGUEUR_MAX_TITRE
        and MOTIF_LIGNE_COURTE.fullmatch(bloc)
        and " : " not in bloc
        and not MOTIF_FREQUENCE.match(bloc)
    ):
        return (1 if MOTIF_GRAVITE.match(bloc) else NIVEAU_LIGNE_COURTE), bloc
    return None


def decouper_sujets(texte: str) -> list[Sujet]:
    """Découpe le texte d'une section en sujets, à chaque sous-titre.

    Le texte n'est ni modifié ni réordonné. Un titre suivi d'aucun texte
    devient le texte de son propre sujet : aucun mot n'est perdu.

    Args:
        texte: Texte d'une section, écrit par convertir_section.

    Returns:
        Les sujets, dans l'ordre du texte. Une section sans sous-titre donne un
        seul sujet, sans titre.
    """
    sujets: list[Sujet] = []
    ouverts: list[tuple[int, str]] = []  # titres en cours, avec leur niveau
    en_attente = False  # vrai si le dernier titre n'a encore aucun texte

    def fermer_titre_vide() -> None:
        if en_attente:
            *parents, (_, dernier) = ouverts
            sujets.append(Sujet([t for _, t in parents], [dernier]))

    for bloc in texte.split("\n\n"):
        titre = _lire_titre(bloc)
        if titre is None:
            if en_attente or not sujets:
                sujets.append(Sujet([t for _, t in ouverts]))
                en_attente = False
            sujets[-1].blocs.append(bloc)
            continue

        niveau = titre[0]
        dernier_niveau = ouverts[-1][0] if ouverts else 0
        # Un titre juste après un titre plus général le précise : rien à fermer.
        # Deux lignes courtes de suite se précisent aussi : « Adultes », « Zona »
        precise = niveau > dernier_niveau or niveau == NIVEAU_LIGNE_COURTE
        if not (en_attente and precise and dernier_niveau <= niveau):
            fermer_titre_vide()
            ouverts = [t for t in ouverts if t[0] < niveau]
        ouverts.append(titre)
        en_attente = True

    fermer_titre_vide()
    return sujets


def _compter_mots(texte: str) -> int:
    """Compte les mots d'un texte."""
    return len(texte.split())


def _est_annonce(bloc: str) -> bool:
    """Dit si un paragraphe, ou la dernière ligne d'une liste, annonce la suite."""
    return " | " not in bloc and bool(MOTIF_ANNONCE.search(bloc.split("\n")[-1]))


def _trouver_rappel(lignes: list[str], i: int) -> list[str]:
    """Trouve les lignes à répéter si l'on coupe un bloc juste avant la ligne i.

    Dans un tableau, c'est le dernier titre intermédiaire (« Affections
    cardiaques »). Dans une liste, ce sont les éléments dont la ligne dépend.
    """
    if any(" | " in ligne for ligne in lignes):
        titres = [ligne for ligne in lignes[:i] if " | " not in ligne]
        return titres[-1:] if " | " in lignes[i] else []

    def decalage(ligne: str) -> int:
        return len(ligne) - len(ligne.lstrip())

    rappel: list[str] = []
    niveau = decalage(lignes[i])
    for ligne in reversed(lignes[:i]):
        if decalage(ligne) < niveau:
            rappel.insert(0, ligne)
            niveau = decalage(ligne)
    return rappel


def _couper_bloc(bloc: str, taille_max: int) -> list[str]:
    """Coupe une liste ou un tableau trop long, toujours entre deux lignes."""
    lignes = bloc.split("\n")
    morceaux: list[list[str]] = [[]]
    taille = 0
    for i, ligne in enumerate(lignes):
        if morceaux[-1] and taille + _compter_mots(ligne) > taille_max:
            morceaux.append(_trouver_rappel(lignes, i))
            taille = sum(map(_compter_mots, morceaux[-1]))
        morceaux[-1].append(ligne)
        taille += _compter_mots(ligne)
    return ["\n".join(morceau) for morceau in morceaux]


def couper_sujet(sujet: Sujet, taille_max: int = TAILLE_MAX) -> list[Sujet]:
    """Coupe un sujet trop long en plusieurs, avec les mêmes titres.

    On coupe entre deux blocs. Un bloc plus long que la taille maximale est
    coupé entre deux lignes. Une phrase qui annonce la suite (« contre-indiqué
    dans les cas suivants : ») n'est jamais séparée du bloc qu'elle annonce.

    Args:
        sujet: Sujet renvoyé par decouper_sujets.
        taille_max: Nombre de mots visé au maximum. Il peut être un peu dépassé
            par une phrase d'annonce ou par une très longue ligne.

    Returns:
        Le sujet seul s'il est assez court, sinon ses morceaux dans l'ordre.
    """
    if sum(map(_compter_mots, sujet.blocs)) <= taille_max:
        return [sujet]

    # 1. Former des groupes de blocs inséparables
    groupes: list[list[str]] = []
    annonces: list[str] = []
    for bloc in sujet.blocs:
        if _est_annonce(bloc) and _compter_mots(bloc) <= taille_max:
            annonces.append(bloc)
            continue
        for i, morceau in enumerate(_couper_bloc(bloc, taille_max)):
            courtes = [a for a in annonces if _compter_mots(a) <= TAILLE_MAX_ANNONCE]
            groupes.append([*(annonces if i == 0 else courtes), morceau])
        annonces = []
    if annonces:  # annonce en fin de sujet : il n'y a rien après elle
        groupes.append(annonces)

    # 2. Remplir chaque morceau avec le plus de groupes possible
    sujets: list[Sujet] = []
    taille = 0
    for groupe in groupes:
        taille_groupe = sum(map(_compter_mots, groupe))
        if not sujets or taille + taille_groupe > taille_max:
            sujets.append(Sujet(sujet.titres))
            taille = 0
        sujets[-1].blocs.extend(groupe)
        taille += taille_groupe
    return sujets
