"""Tests du client de Mistral, sans rien envoyer sur internet."""

import json
from collections.abc import Callable

import httpx
import pytest

from rag_medicaments.generation.mistral import (
    ATTENTES,
    MAX_TOKENS,
    ClientMistral,
    creer_client_mistral,
)

MESSAGES = [
    {"role": "system", "content": "Consigne"},
    {"role": "user", "content": "Quel délai ?"},
]
OPTIONS = {"temperature": 0, "num_ctx": 8192}
CLE = "cle-secrete"


def creer_client(repondre: Callable[[httpx.Request], httpx.Response]) -> ClientMistral:
    """Crée un client dont les demandes arrivent à une fausse API."""
    return ClientMistral(CLE, httpx.Client(transport=httpx.MockTransport(repondre)))


def reussir(texte: str) -> httpx.Response:
    """Fabrique une réponse comme celles de Mistral."""
    message = {"role": "assistant", "content": texte}
    return httpx.Response(200, json={"choices": [{"message": message}]})


@pytest.fixture
def attentes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Note les attentes au lieu d'attendre vraiment."""
    notees = []
    monkeypatch.setattr("time.sleep", notees.append)
    return notees


def test_chat_envoie_la_demande_et_renvoie_le_texte():
    """Le résultat se lit comme celui d'Ollama."""
    recues = []

    def repondre(demande: httpx.Request) -> httpx.Response:
        recues.append(demande)
        return reussir("8 heures [1].")

    reponse = creer_client(repondre).chat("ministral-8b-2512", MESSAGES, OPTIONS)

    assert reponse.message.content == "8 heures [1]."
    assert recues[0].headers["Authorization"] == f"Bearer {CLE}"
    assert json.loads(recues[0].content) == {
        "model": "ministral-8b-2512",
        "messages": MESSAGES,
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
    }


def test_chat_reessaie_si_les_demandes_sont_trop_rapides(attentes: list[int]):
    """Deux refus, puis une réponse."""
    reponses = iter([httpx.Response(429), httpx.Response(429), reussir("8 heures.")])

    reponse = creer_client(lambda _: next(reponses)).chat("m", MESSAGES, OPTIONS)

    assert reponse.message.content == "8 heures."
    assert attentes == list(ATTENTES[:2])


def test_chat_abandonne_apres_le_dernier_essai(attentes: list[int]):
    client = creer_client(lambda _: httpx.Response(429))

    with pytest.raises(ConnectionError, match="429"):
        client.chat("m", MESSAGES, OPTIONS)

    assert attentes == list(ATTENTES)


@pytest.mark.parametrize("code", [401, 402, 500])
def test_chat_signale_un_refus_sans_montrer_la_cle(code: int):
    """Une clé dans un journal pourrait être volée."""
    client = creer_client(lambda _: httpx.Response(code, text="refusé"))

    with pytest.raises(ConnectionError, match=f"code {code}") as erreur:
        client.chat("m", MESSAGES, OPTIONS)

    assert CLE not in str(erreur.value)


def test_chat_signale_une_panne_de_reseau():
    """L'API du RAG attend une ConnectionError, comme avec Ollama."""

    def couper(demande: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("trop long", request=demande)

    with pytest.raises(ConnectionError, match="ne répond pas"):
        creer_client(couper).chat("m", MESSAGES, OPTIONS)


@pytest.mark.parametrize("cle", [None, ""])
def test_creer_client_mistral_refuse_une_cle_absente(
    monkeypatch: pytest.MonkeyPatch, cle: str | None
):
    """L'erreur dit quoi faire, au lieu d'un refus de Mistral plus tard."""
    if cle is None:
        monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    else:
        monkeypatch.setenv("MISTRAL_API_KEY", cle)

    with pytest.raises(RuntimeError, match="--env-file"):
        creer_client_mistral()
