"""Le RAG complet : d'une question à une réponse, avec ses passages."""

from dataclasses import dataclass

from ollama import Client
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from rag_medicaments.generation.reponse import generer_reponse
from rag_medicaments.recherche.semantique import chercher_passages


@dataclass
class Reponse:
    """Réponse du RAG, avec de quoi la vérifier.

    Attributes:
        texte: Réponse rédigée par le LLM.
        passages: Passages donnés au LLM, du plus proche au moins proche.
    """

    texte: str
    passages: list[models.ScoredPoint]


def repondre(
    client_qdrant: QdrantClient,
    modele: SentenceTransformer,
    client_ollama: Client,
    question: str,
) -> Reponse:
    """Cherche les passages utiles, puis fait rédiger la réponse par le LLM.

    Args:
        client_qdrant: Connexion à Qdrant, avec la collection déjà remplie.
        modele: Modèle d'embeddings renvoyé par charger_modele.
        client_ollama: Connexion à Ollama, qui doit être lancé sur l'ordinateur.
        question: Question posée par l'utilisateur.

    Returns:
        La réponse et les passages qui ont servi à l'écrire.
    """
    passages = chercher_passages(client_qdrant, modele, question)
    texte = generer_reponse(client_ollama, question, passages)

    return Reponse(texte=texte, passages=passages)
