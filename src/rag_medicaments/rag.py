"""Le RAG complet : d'une question à une réponse, avec ses passages."""

from dataclasses import dataclass

from ollama import Client
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer

from rag_medicaments.generation.mistral import ClientMistral
from rag_medicaments.generation.reponse import MODELE_LLM, generer_reponse
from rag_medicaments.recherche.marques import ajouter_molecules
from rag_medicaments.recherche.reranking import trouver_passages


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
    reranker: CrossEncoder,
    marques: dict[str, str],
    client_llm: Client | ClientMistral,
    question: str,
    modele_llm: str = MODELE_LLM,
) -> Reponse:
    """Cherche les passages utiles, puis fait rédiger la réponse par le LLM.

    Le LLM lit la question complétée avec les molécules : sans elles, il ne sait
    pas toujours qu'un passage sur le clopidogrel répond à une question sur Plavix.

    Args:
        client_qdrant: Connexion à Qdrant, avec la collection déjà remplie.
        modele: Modèle d'embeddings renvoyé par charger_modele.
        reranker: Modèle renvoyé par charger_reranker.
        marques: Dictionnaire renvoyé par charger_marques.
        client_llm: Connexion à Ollama ou à Mistral.
        question: Question posée par l'utilisateur.
        modele_llm: Nom du modèle, chez Ollama ou chez Mistral.

    Returns:
        La réponse et les passages qui ont servi à l'écrire.
    """
    passages = trouver_passages(client_qdrant, modele, reranker, marques, question)
    completee = ajouter_molecules(question, marques)
    texte = generer_reponse(client_llm, completee, passages, modele_llm)

    return Reponse(texte=texte, passages=passages)
