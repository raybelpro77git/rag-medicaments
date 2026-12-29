"""Client pour l'API de Mistral, qui s'utilise comme celui d'Ollama."""

import logging
import os
import time

import httpx
from ollama import ChatResponse, Message

logger = logging.getLogger(__name__)

ADRESSE = "https://api.mistral.ai/v1/chat/completions"

# Le même modèle que « ministral-3:8b » dans Ollama
MODELE_MISTRAL = "ministral-8b-2512"

# Temps maximal pour une réponse, en secondes
DELAI_MAX = 60

# Nos réponses font environ 70 tokens. Cette limite évite qu'une réponse sans fin
# coûte cher
MAX_TOKENS = 1000

# Secondes d'attente avant chaque nouvel essai, si on envoie trop de demandes
ATTENTES = (2, 5, 10)

TROP_DE_DEMANDES = 429


class ClientMistral:
    """Parle à Mistral avec la même méthode « chat » que le client d'Ollama.

    Le reste du RAG peut ainsi changer de LLM sans changer de code.
    """

    def __init__(self, cle: str, http: httpx.Client | None = None) -> None:
        """Prépare la connexion.

        Args:
            cle: Clé d'API de Mistral, à garder secrète.
            http: Connexion à utiliser. Les tests en donnent une fausse, pour ne
                rien envoyer sur internet.
        """
        self._http = http or httpx.Client(timeout=DELAI_MAX)
        self._entetes = {"Authorization": f"Bearer {cle}"}

    def chat(
        self, model: str, messages: list[dict[str, str]], options: dict[str, float]
    ) -> ChatResponse:
        """Fait répondre le LLM.

        Args:
            model: Nom du modèle chez Mistral.
            messages: La consigne, puis les passages et la question.
            options: Réglages d'Ollama. Seule la température sert ici : la longueur
                du contexte est gérée par Mistral.

        Returns:
            La réponse, au même format que celle d'Ollama.

        Raises:
            ConnectionError: Si Mistral ne répond pas ou refuse la demande.
        """
        demande = {
            "model": model,
            "messages": messages,
            "temperature": options["temperature"],
            "max_tokens": MAX_TOKENS,
        }

        reponse = self._envoyer(demande)

        # Trop de demandes à la fois : on patiente, puis on réessaie
        for attente in ATTENTES:
            if reponse.status_code != TROP_DE_DEMANDES:
                break
            logger.info("Trop de demandes, nouvel essai dans %d s", attente)
            time.sleep(attente)
            reponse = self._envoyer(demande)

        if reponse.is_error:
            raise ConnectionError(
                f"Mistral a refusé la demande (code {reponse.status_code}) : "
                f"{reponse.text[:300]}"
            )

        texte = reponse.json()["choices"][0]["message"]["content"]
        return ChatResponse(message=Message(role="assistant", content=texte))

    def _envoyer(self, demande: dict) -> httpx.Response:
        """Envoie une demande à Mistral.

        Args:
            demande: Modèle, messages et réglages.

        Returns:
            La réponse, même si c'est un refus.

        Raises:
            ConnectionError: Si le réseau est coupé ou si l'attente est trop longue.
        """
        try:
            return self._http.post(ADRESSE, headers=self._entetes, json=demande)
        except httpx.TransportError as erreur:
            raise ConnectionError(
                f"Mistral ne répond pas ({type(erreur).__name__})"
            ) from erreur


def creer_client_mistral() -> ClientMistral:
    """Crée le client avec la clé rangée dans la variable MISTRAL_API_KEY.

    La clé est dans le fichier .env, que « uv run --env-file .env » lit au
    lancement. Elle n'est donc jamais écrite dans le code.

    Returns:
        Le client, prêt à répondre.

    Raises:
        RuntimeError: Si la clé manque.
    """
    cle = os.environ.get("MISTRAL_API_KEY")

    if not cle:
        raise RuntimeError(
            "MISTRAL_API_KEY manque : lance la commande avec « uv run --env-file .env »"
        )

    return ClientMistral(cle)
