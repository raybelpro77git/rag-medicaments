"""Tests de la mesure de vitesse, sans lancer Ollama."""

import pytest
from ollama import ChatResponse, Message, ProcessResponse

from rag_medicaments.evaluation.mesurer_vitesse import (
    lire_part_gpu,
    mesurer_reponse,
    mesurer_vitesse,
    resumer_mesures,
)
from rag_medicaments.generation.reponse import OPTIONS

PASSAGES = {"p1": {"id": "p1", "contexte": "DOLIPRANE > 4.2", "texte": "8 h."}}
FICHES = [
    {"id": "q001", "question": "Quel délai ?", "passages": ["p1"]},
    {"id": "q002", "question": "Quelle dose ?", "passages": ["p1"]},
    {"id": "q003", "question": "Et le foie ?", "passages": ["p1"]},
]


class FauxOllama:
    """Remplace Ollama : répond en deux morceaux, puis donne ses compteurs."""

    def __init__(self):
        """Commence sans aucun appel."""
        self.options = []
        self.liberes = []

    def chat(self, model: str, messages: list[dict], options: dict, stream: bool):
        """Écrit 50 tokens en 2 secondes, selon ses compteurs."""
        self.options.append(options)
        yield ChatResponse(message=Message(role="assistant", content=""))
        yield ChatResponse(message=Message(role="assistant", content="8 heures"))
        yield ChatResponse(
            message=Message(role="assistant", content=""),
            eval_count=50,
            eval_duration=2_000_000_000,
        )

    def ps(self) -> ProcessResponse:
        """Dit que les trois quarts du modèle sont sur la carte graphique."""
        charge = ProcessResponse.Model(model="petit", size=8000, size_vram=6000)
        return ProcessResponse(models=[charge])

    def generate(self, model: str, keep_alive: int) -> None:
        """Note quel modèle est libéré."""
        self.liberes.append((model, keep_alive))


def test_mesurer_reponse_lit_les_compteurs_d_ollama():
    """50 tokens en 2 secondes font 25 tokens par seconde."""
    ollama = FauxOllama()

    mesure = mesurer_reponse(ollama, "petit", "Quel délai ?", [])

    assert mesure["tokens"] == 50
    assert mesure["tokens_par_seconde"] == 25
    assert 0 <= mesure["premier_mot"] <= mesure["total"]
    # Les mêmes réglages que dans le RAG
    assert ollama.options == [OPTIONS]


def test_mesurer_reponse_attend_un_vrai_mot(monkeypatch: pytest.MonkeyPatch):
    """Un premier morceau vide n'est pas un mot affiché."""
    # L'heure lue au début, au premier vrai mot, puis à la fin
    heures = iter([10.0, 11.0, 14.0])
    monkeypatch.setattr("time.perf_counter", lambda: next(heures))

    mesure = mesurer_reponse(FauxOllama(), "petit", "Quel délai ?", [])

    assert mesure["premier_mot"] == 1
    assert mesure["total"] == 4


def test_mesurer_vitesse_ne_compte_pas_la_premiere_question():
    """Elle sert à charger le modèle, ce qui fausserait la mesure."""
    ollama = FauxOllama()

    resultat = mesurer_vitesse(ollama, "petit", FICHES, PASSAGES, {})

    assert [mesure["id"] for mesure in resultat["mesures"]] == ["q002", "q003"]
    assert len(ollama.options) == 3


def test_mesurer_vitesse_libere_la_carte_graphique():
    """Sinon le modèle suivant aurait moins de place et serait ralenti."""
    ollama = FauxOllama()

    mesurer_vitesse(ollama, "petit", FICHES, PASSAGES, {})

    assert ollama.liberes == [("petit", 0)]


def test_lire_part_gpu():
    """6 000 octets sur 8 000 sont sur la carte graphique."""
    assert lire_part_gpu(FauxOllama(), "petit") == 0.75


def test_lire_part_gpu_refuse_un_modele_absent():
    """Mieux vaut une erreur claire qu'une part inventée."""
    with pytest.raises(ValueError, match="pas chargé"):
        lire_part_gpu(FauxOllama(), "autre")


def test_resumer_mesures_prend_la_mediane_et_la_plus_longue_attente():
    """Une réponse de 30 secondes ne change pas la médiane."""
    mesures = [
        {"premier_mot": 1, "total": 4, "tokens": 90, "tokens_par_seconde": 30},
        {"premier_mot": 1, "total": 5, "tokens": 100, "tokens_par_seconde": 30},
        {"premier_mot": 2, "total": 30, "tokens": 800, "tokens_par_seconde": 28},
    ]

    resume = resumer_mesures(mesures)

    assert resume == {
        "premier_mot": 1,
        "total": 5,
        "tokens": 100,
        "tokens_par_seconde": 30,
        "total_max": 30,
    }
