"""Mesures de la qualité de la recherche."""

from qdrant_client import models


def trouver_rang(
    resultats: list[models.ScoredPoint], attendus: list[dict[str, str]]
) -> int | None:
    """Trouve la place du premier bon passage parmi les résultats.

    Un passage est bon s'il vient de la section attendue et contient l'extrait
    attendu, dans son contexte ou dans son texte.

    Args:
        resultats: Passages renvoyés par chercher_passages, du plus proche au
            moins proche.
        attendus: Réponses acceptées pour la question. Chacune a un
            « id_section » et un « extrait ». Une seule suffit.

    Returns:
        La place du premier bon passage, à partir de 1, ou None s'il n'y en a pas.
    """
    for place, resultat in enumerate(resultats, start=1):
        fiche = resultat.payload

        for attendu in attendus:
            bonne_section = attendu["id_section"] == fiche["id_section"]
            # L'extrait peut être dans les titres (contexte) ou dans le texte
            extrait_present = (
                attendu["extrait"] in fiche["contexte"]
                or attendu["extrait"] in fiche["texte"]
            )

            if bonne_section and extrait_present:
                return place

    return None


def calculer_scores(rangs: list[int | None]) -> dict[str, float]:
    """Résume les rangs de toutes les questions en deux scores.

    Args:
        rangs: Un rang par question, renvoyé par trouver_rang. None si aucun bon
            passage n'a été trouvé. Les questions pièges n'en font pas partie.

    Returns:
        « recall » : part des questions dont un bon passage a été trouvé.
        « mrr » : moyenne des 1 / rang, avec 0 pour les questions ratées.
    """
    nbr_questions = len(rangs)
    rangs_trouves = [rang for rang in rangs if rang is not None]

    recall = len(rangs_trouves) / nbr_questions

    # Une question ratée compte 0 : on divise par toutes les questions
    mrr = sum(1 / rang for rang in rangs_trouves) / nbr_questions

    return {
        "recall": recall,
        "mrr": mrr,
    }
