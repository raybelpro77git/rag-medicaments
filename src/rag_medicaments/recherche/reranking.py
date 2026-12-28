"""Reclassement des passages trouvés, avec le reranker bge."""

from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer

from rag_medicaments.recherche.marques import ajouter_molecules
from rag_medicaments.recherche.semantique import NOMBRE_PASSAGES, chercher_passages

MODELE_RERANKER = "BAAI/bge-reranker-v2-m3"
# Version exacte du modèle, pour obtenir toujours les mêmes scores
VERSION_RERANKER = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"

# Passages demandés à harrier avant le tri : assez pour ne pas rater le bon,
# assez peu pour rester rapide
NOMBRE_CANDIDATS = 20

# Paires traitées en même temps par la carte graphique (8 Go)
BATCH_SIZE = 8


def charger_reranker() -> CrossEncoder:
    """Charge bge, sur la carte graphique s'il y en a une.

    Le modèle (2,3 Go) est téléchargé au premier appel, puis relu sur le disque.

    Returns:
        Le reranker, qui donne un score à chaque paire (question, passage).
    """
    # float16 prend deux fois moins de mémoire que le format d'origine (float32)
    return CrossEncoder(
        MODELE_RERANKER,
        revision=VERSION_RERANKER,
        model_kwargs={"dtype": "float16"},
    )


def reclasser_passages(
    reranker: CrossEncoder,
    question: str,
    passages: list[models.ScoredPoint],
    limite: int = NOMBRE_PASSAGES,
) -> list[models.ScoredPoint]:
    """Garde les passages qui répondent le mieux à la question, selon bge.

    bge lit la question avec chaque passage, alors que harrier compare des
    vecteurs calculés séparément : c'est plus lent, mais plus précis.

    Args:
        reranker: Modèle renvoyé par charger_reranker.
        question: Question posée par l'utilisateur.
        passages: Passages renvoyés par chercher_passages.
        limite: Nombre de passages à garder.

    Returns:
        Les meilleurs passages, du plus utile au moins utile. Leur score est
        celui de bge, entre 0 et 1, et non plus celui de harrier.
    """
    # La question toujours en premier : bge a été entraîné dans cet ordre, et
    # l'inverser donnerait de mauvais scores sans erreur
    paires: list[tuple[str, str]] = [
        (question, f"{passage.payload['contexte']}\n{passage.payload['texte']}")
        for passage in passages
    ]

    scores = reranker.predict(paires, batch_size=BATCH_SIZE)

    # On trie sur le score seul : à égalité, Python essaierait de comparer les
    # passages, ce qu'il ne sait pas faire
    classement = sorted(
        zip(scores, passages, strict=True),
        key=lambda couple: couple[0],
        reverse=True,
    )

    # Des copies avec le score de bge, pour ne pas modifier les passages reçus
    return [
        passage.model_copy(update={"score": float(score)})
        for score, passage in classement[:limite]
    ]


def trouver_passages(
    client: QdrantClient,
    modele: SentenceTransformer,
    reranker: CrossEncoder,
    marques: dict[str, str],
    question: str,
) -> list[models.ScoredPoint]:
    """Trouve les passages à donner au LLM : harrier cherche, puis bge trie.

    Le RAG et l'évaluation passent tous les deux par cette fonction : on mesure
    ainsi exactement la recherche qui est utilisée.

    La question est d'abord complétée avec la molécule de chaque marque : la base
    contient « clopidogrel », mais pas toujours « Plavix ».

    Args:
        client: Connexion à Qdrant, avec la collection déjà remplie.
        modele: Modèle d'embeddings renvoyé par charger_modele.
        reranker: Modèle renvoyé par charger_reranker.
        marques: Dictionnaire renvoyé par charger_marques.
        question: Question posée par l'utilisateur.

    Returns:
        Les meilleurs passages, du plus utile au moins utile.
    """
    # harrier et bge lisent la même question complétée
    completee = ajouter_molecules(question, marques)
    candidats = chercher_passages(client, modele, completee, limite=NOMBRE_CANDIDATS)
    return reclasser_passages(reranker, completee, candidats)
