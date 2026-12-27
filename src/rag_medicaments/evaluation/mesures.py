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

        


