"""Rédaction de la réponse par Ministral, avec Ollama."""

from ollama import Client
from qdrant_client import models

from rag_medicaments.generation.prompt import CONSIGNE_REPONSE, construire_prompt

MODELE_LLM = "ministral-3:3b"

# 0 : toujours le token le plus probable, donc la même réponse à chaque fois
TEMPERATURE = 0

# Nombre maximal de tokens lus et écrits. Sans ce réglage, Ollama se limite à
# 4 096 sur une carte de 8 Go
LONGUEUR_CONTEXTE = 8192


def generer_reponse(
    client: Client,
    question: str,
    passages: list[models.ScoredPoint],
    modele_llm: str = MODELE_LLM,
) -> str:
    """Fait rédiger la réponse par le LLM, à partir des passages trouvés.

    Args:
        client: Connexion à Ollama, qui doit être lancé sur l'ordinateur.
        question: Question posée par l'utilisateur.
        passages: Passages renvoyés par trouver_passages.
        modele_llm: Nom du modèle dans Ollama, à changer pour comparer des LLM.

    Returns:
        Le texte de la réponse.
    """
    prompt = construire_prompt(question, passages)

    # La consigne d'abord : c'est le format appris par Ministral
    messages: list[dict[str, str]] = [
        {"role": "system", "content": CONSIGNE_REPONSE},
        {"role": "user", "content": prompt},
    ]

    options: dict[str, float] = {
        "temperature": TEMPERATURE,
        "num_ctx": LONGUEUR_CONTEXTE,
    }

    resultat = client.chat(
        model=modele_llm,
        messages=messages,
        options=options,
    )

    return resultat.message.content
