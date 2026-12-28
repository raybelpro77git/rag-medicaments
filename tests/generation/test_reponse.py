"""Tests de la rédaction de la réponse, sans lancer Ollama."""

from ollama import ChatResponse, Message
from qdrant_client import models

from rag_medicaments.generation.prompt import CONSIGNE_REPONSE, construire_prompt
from rag_medicaments.generation.reponse import (
    LONGUEUR_CONTEXTE,
    MODELE_LLM,
    TEMPERATURE,
    generer_reponse,
)

QUESTION = "Quel délai entre deux prises ?"
PASSAGES = [
    models.ScoredPoint(
        id=0,
        version=0,
        score=0.5,
        payload={"contexte": "DOLIPRANE > 4.2", "texte": "8 heures minimum."},
    )
]


class FauxClient:
    """Remplace Ollama : note ce qu'il reçoit et renvoie une réponse fixe."""

    def chat(self, model: str, messages: list[dict], options: dict) -> ChatResponse:
        """Garde le modèle, les messages et les réglages reçus."""
        self.modele = model
        self.messages = messages
        self.options = options
        return ChatResponse(message=Message(role="assistant", content="8 heures [1]."))


def test_generer_reponse_renvoie_seulement_le_texte():
    """La réponse est un texte simple, pas l'objet complet d'Ollama."""
    assert generer_reponse(FauxClient(), QUESTION, PASSAGES) == "8 heures [1]."


def test_generer_reponse_envoie_la_consigne_puis_le_prompt():
    """La consigne a le rôle « system », le reste le rôle « user »."""
    client = FauxClient()

    generer_reponse(client, QUESTION, PASSAGES)

    assert client.messages == [
        {"role": "system", "content": CONSIGNE_REPONSE},
        {"role": "user", "content": construire_prompt(QUESTION, PASSAGES)},
    ]


def test_generer_reponse_utilise_nos_reglages():
    """Le modèle, la température et la longueur de contexte sont fixés par nous."""
    client = FauxClient()

    generer_reponse(client, QUESTION, PASSAGES)

    assert client.modele == MODELE_LLM
    assert client.options == {
        "temperature": TEMPERATURE,
        "num_ctx": LONGUEUR_CONTEXTE,
    }


def test_generer_reponse_accepte_un_autre_modele():
    """Les expériences comparent plusieurs LLM avec le même prompt."""
    client = FauxClient()

    generer_reponse(client, QUESTION, PASSAGES, modele_llm="ministral-3:8b")

    assert client.modele == "ministral-3:8b"
