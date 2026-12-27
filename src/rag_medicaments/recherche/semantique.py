"""Recherche des passages les plus proches d'une question par le sens."""

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from rag_medicaments.vecteurs.preparer_index import COLLECTION

# Consigne fournie avec harrier, à ajouter devant les questions seulement
CONSIGNE_QUESTION = "web_search_query"

NOMBRE_PASSAGES = 5


def chercher_passages(
    client: QdrantClient,
    modele: SentenceTransformer,
    question: str,
    limite: int = NOMBRE_PASSAGES,
) -> list[models.ScoredPoint]:
    """Trouve les passages les plus proches d'une question.

    Args:
        client: Connexion à Qdrant, avec la collection déjà remplie.
        modele: Modèle renvoyé par charger_modele, le même que pour les passages.
        question: Question posée par l'utilisateur.
        limite: Nombre de passages à renvoyer.

    Returns:
        Les passages du plus proche au moins proche. Chacun contient son score
        et sa fiche (payload).
    """
    vecteur = modele.encode(
        question, prompt_name=CONSIGNE_QUESTION
    )

    resultats = client.query_points(COLLECTION, query=vecteur, limit=limite).points

    return resultats
