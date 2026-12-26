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
