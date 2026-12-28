"""Tests du rejeu des réponses, sans lancer Ollama."""

import json
from pathlib import Path

from ollama import ChatResponse, Message

from rag_medicaments.evaluation.rejouer_reponses import lire_passages, rejouer_reponses

PASSAGES = {
    "111-4.2-1": {"id": "111-4.2-1", "contexte": "DOLIPRANE > 4.2", "texte": "8 h."},
    "111-4.3-1": {"id": "111-4.3-1", "contexte": "DOLIPRANE > 4.3", "texte": "Foie."},
}


class FauxOllama:
    """Remplace Ollama : garde ce qu'il reçoit et numérote ses réponses."""

    def __init__(self):
        """Commence sans aucun appel."""
        self.modeles = []
        self.prompts = []

    def chat(self, model: str, messages: list[dict], options: dict) -> ChatResponse:
        """Note le modèle et le prompt, puis renvoie une nouvelle réponse."""
        self.modeles.append(model)
        self.prompts.append(messages[-1]["content"])
        texte = f"nouvelle {len(self.prompts)}"
        return ChatResponse(message=Message(role="assistant", content=texte))


def creer_reponses() -> list[dict]:
    """Crée deux fiches, comme celles de collecter_reponses."""
    return [
        {
            "id": "q001",
            "question": "Et le foie ?",
            "reponse": "ancienne",
            "passages": ["111-4.3-1", "111-4.2-1"],
            "rang": 1,
        },
        {
            "id": "q002",
            "question": "Quel délai ?",
            "reponse": "ancienne",
            "passages": ["111-4.2-1"],
            "rang": 1,
        },
    ]


def test_rejouer_reponses_change_seulement_la_reponse():
    """L'identifiant, la question, les passages et le rang restent les mêmes."""
    nouvelles = rejouer_reponses(FauxOllama(), "autre", creer_reponses(), PASSAGES, {})

    attendues = creer_reponses()
    attendues[0]["reponse"] = "nouvelle 1"
    attendues[1]["reponse"] = "nouvelle 2"
    assert nouvelles == attendues


def test_rejouer_reponses_donne_les_passages_dans_le_meme_ordre():
    """Le numéro [1] doit désigner le même passage que dans la référence."""
    ollama = FauxOllama()

    rejouer_reponses(ollama, "autre", creer_reponses(), PASSAGES, {})

    assert "[1] DOLIPRANE > 4.3\nFoie." in ollama.prompts[0]
    assert "[2] DOLIPRANE > 4.2\n8 h." in ollama.prompts[0]
    assert ollama.prompts[0].endswith("Question : Et le foie ?")


def test_rejouer_reponses_ajoute_la_molecule_pour_le_llm_seulement():
    """Le LLM lit la même question que dans le RAG, la fiche garde l'originale."""
    ollama = FauxOllama()
    fiche = {**creer_reponses()[0], "question": "Garder le Plavix ?"}

    nouvelles = rejouer_reponses(
        ollama, "autre", [fiche], PASSAGES, {"plavix": "clopidogrel"}
    )

    assert ollama.prompts[0].endswith("Question : Garder le Plavix (clopidogrel) ?")
    assert nouvelles[0]["question"] == "Garder le Plavix ?"


def test_rejouer_reponses_utilise_le_modele_demande():
    """Sinon on comparerait Ministral 3B avec lui-même."""
    ollama = FauxOllama()

    rejouer_reponses(ollama, "ministral-3:8b", creer_reponses(), PASSAGES, {})

    assert ollama.modeles == ["ministral-3:8b", "ministral-3:8b"]


def test_rejouer_reponses_ne_modifie_pas_les_fiches_recues():
    """Les réponses de référence doivent rester intactes."""
    reponses = creer_reponses()

    rejouer_reponses(FauxOllama(), "autre", reponses, PASSAGES, {})

    assert reponses == creer_reponses()


def test_rejouer_reponses_retire_l_ancien_jugement():
    """Le verdict d'un LLM ne doit pas être attribué à un autre."""
    reponses = creer_reponses()
    reponses[0]["verdict"] = "juste"
    reponses[0]["hors_passages"] = False

    nouvelles = rejouer_reponses(FauxOllama(), "autre", reponses, PASSAGES, {})

    assert "verdict" not in nouvelles[0]
    assert "hors_passages" not in nouvelles[0]
    assert reponses[0]["verdict"] == "juste"


def test_lire_passages_range_les_fiches_par_identifiant(tmp_path: Path):
    """On retrouve un passage directement avec son identifiant."""
    chemin = tmp_path / "passages.jsonl"
    lignes = [json.dumps(fiche) for fiche in PASSAGES.values()]
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")

    assert lire_passages(chemin) == PASSAGES
