"""Tests des mesures de la recherche."""

from qdrant_client import models

from rag_medicaments.evaluation.mesures import trouver_rang

ATTENDUS = [{"id_section": "111-4.2", "extrait": "8 heures minimum"}]


def creer_resultat(
    id_section: str, texte: str, contexte: str = "4.2 Posologie"
) -> models.ScoredPoint:
    """Fabrique un résultat de recherche comme ceux de Qdrant."""
    fiche = {"id_section": id_section, "contexte": contexte, "texte": texte}
    return models.ScoredPoint(id=0, version=0, score=0.5, payload=fiche)


BON = creer_resultat("111-4.2", "Intervalle : 8 heures minimum.")
MAUVAIS = creer_resultat("111-4.2", "Dose chez l'enfant.")


def test_trouver_rang_commence_a_un():
    """Le premier résultat a le rang 1, pas 0."""
    assert trouver_rang([BON, MAUVAIS], ATTENDUS) == 1


def test_trouver_rang_donne_la_place_du_premier_bon_passage():
    """Les bons passages suivants ne changent pas le rang."""
    assert trouver_rang([MAUVAIS, MAUVAIS, BON, BON], ATTENDUS) == 3


def test_trouver_rang_renvoie_none_sans_bon_passage():
    """Aucun résultat ne correspond, ou la recherche n'a rien renvoyé."""
    assert trouver_rang([MAUVAIS], ATTENDUS) is None
    assert trouver_rang([], ATTENDUS) is None


def test_trouver_rang_refuse_l_extrait_dans_une_autre_section():
    """Le même texte chez un autre médicament ne compte pas."""
    autre = creer_resultat("222-4.2", "Intervalle : 8 heures minimum.")

    assert trouver_rang([autre], ATTENDUS) is None


def test_trouver_rang_cherche_aussi_dans_le_contexte():
    """L'extrait peut se trouver dans les titres du passage."""
    attendus = [{"id_section": "111-4.6", "extrait": "Allaitement"}]
    resultat = creer_resultat("111-4.6", "À éviter.", contexte="4.6 > Allaitement")

    assert trouver_rang([resultat], attendus) == 1


def test_trouver_rang_accepte_une_seule_des_reponses_attendues():
    """Le rang est celui du premier passage bon, quelle que soit la réponse."""
    attendus = [{"id_section": "333-4.3", "extrait": "nelfinavir"}, *ATTENDUS]

    assert trouver_rang([MAUVAIS, BON], attendus) == 2


def test_trouver_rang_ne_melange_pas_deux_reponses_attendues():
    """La section d'une réponse avec l'extrait d'une autre ne compte pas."""
    attendus = [{"id_section": "333-4.3", "extrait": "nelfinavir"}, *ATTENDUS]
    melange = creer_resultat("333-4.3", "8 heures minimum")

    assert trouver_rang([melange], attendus) is None
