"""Mesure le temps de réponse de plusieurs LLM, sur les mêmes questions.

Seul le LLM est chronométré : les passages sont déjà trouvés, donc la recherche
et le reranker ne comptent pas et ne prennent pas de place sur la carte graphique.

Usage, depuis la racine du projet, avec Ollama lancé :
    uv run python -m rag_medicaments.evaluation.mesurer_vitesse
        ministral-3:8b ministral-3:3b
"""

import argparse
import json
import logging
import random
import statistics
import time
from pathlib import Path

from ollama import Client
from qdrant_client import models

from rag_medicaments.evaluation.collecter_reponses import FICHIER_REPONSES
from rag_medicaments.evaluation.evaluer_recherche import lire_questions
from rag_medicaments.evaluation.rejouer_reponses import (
    lire_passages,
    retrouver_passages,
)
from rag_medicaments.generation.reponse import OPTIONS, construire_messages
from rag_medicaments.passages.preparer_passages import FICHIER_PASSAGES
from rag_medicaments.recherche.marques import ajouter_molecules, charger_marques
from rag_medicaments.recherche.preparer_marques import FICHIER_MARQUES

logger = logging.getLogger(__name__)

FICHIER_VITESSE = Path("data/evaluation/vitesse.json")

NOMBRE_QUESTIONS = 20

# Toujours les mêmes questions, tirées au hasard une fois pour toutes
GRAINE = 42

# Ollama donne ses durées en milliardièmes de seconde
NANOSECONDES = 1_000_000_000


def mesurer_reponse(
    client: Client,
    modele_llm: str,
    question: str,
    passages: list[models.ScoredPoint],
) -> dict[str, float]:
    """Chronomètre une réponse du LLM.

    Args:
        client: Connexion à Ollama.
        modele_llm: Nom du modèle dans Ollama.
        question: Question, déjà complétée avec les molécules.
        passages: Passages donnés au LLM.

    Returns:
        « premier_mot » et « total » en secondes, « tokens » écrits et
        « tokens_par_seconde ».
    """
    messages = construire_messages(question, passages)
    premier_mot = None
    debut = time.perf_counter()

    # stream : la réponse arrive morceau par morceau, comme elle s'afficherait
    # à l'écran. On voit donc quand le premier mot apparaît
    for morceau in client.chat(
        model=modele_llm, messages=messages, options=OPTIONS, stream=True
    ):
        if premier_mot is None and morceau.message.content:
            premier_mot = time.perf_counter() - debut

    total = time.perf_counter() - debut

    # Le dernier morceau contient les compteurs d'Ollama
    return {
        "premier_mot": premier_mot,
        "total": total,
        "tokens": morceau.eval_count,
        "tokens_par_seconde": morceau.eval_count
        / (morceau.eval_duration / NANOSECONDES),
    }


def lire_part_gpu(client: Client, modele_llm: str) -> float:
    """Donne la part du modèle qui tient sur la carte graphique.

    Args:
        client: Connexion à Ollama.
        modele_llm: Nom d'un modèle déjà chargé.

    Returns:
        1.0 si tout tient sur la carte, moins si une partie déborde sur le
        processeur, bien plus lent.

    Raises:
        ValueError: Si le modèle n'est pas chargé.
    """
    for charge in client.ps().models:
        if charge.model == modele_llm:
            return charge.size_vram / charge.size

    raise ValueError(f"{modele_llm} n'est pas chargé dans Ollama")


def mesurer_vitesse(
    client: Client,
    modele_llm: str,
    fiches: list[dict],
    passages_par_id: dict[str, dict],
    marques: dict[str, str],
) -> dict:
    """Mesure un LLM sur toutes les questions, sauf la première.

    La première question sert à charger le modèle : elle n'est pas comptée.

    Args:
        client: Connexion à Ollama, qui doit être lancé sur l'ordinateur.
        modele_llm: Nom du modèle dans Ollama.
        fiches: Questions et identifiants de leurs passages.
        passages_par_id: Dictionnaire renvoyé par lire_passages.
        marques: Dictionnaire renvoyé par charger_marques.

    Returns:
        Le « modele », sa « part_gpu » et ses « mesures », une par question.
    """
    mesures = []

    for numero, fiche in enumerate(fiches):
        passages = retrouver_passages(fiche["passages"], passages_par_id)
        question = ajouter_molecules(fiche["question"], marques)
        mesure = mesurer_reponse(client, modele_llm, question, passages)

        if numero == 0:
            logger.info("%s est chargé", modele_llm)
            continue

        mesures.append({"id": fiche["id"], **mesure})
        logger.info("%d / %d : %.1f s", numero, len(fiches) - 1, mesure["total"])

    part_gpu = lire_part_gpu(client, modele_llm)

    # Le modèle libère la carte graphique, pour ne pas ralentir le suivant
    client.generate(model=modele_llm, keep_alive=0)

    return {"modele": modele_llm, "part_gpu": part_gpu, "mesures": mesures}


def resumer_mesures(mesures: list[dict]) -> dict[str, float]:
    """Résume les mesures d'un LLM.

    La médiane est la valeur du milieu : une seule réponse très longue ne la
    change presque pas, contrairement à la moyenne.

    Args:
        mesures: Mesures renvoyées par mesurer_vitesse.

    Returns:
        La médiane de chaque mesure, et « total_max », la plus longue attente.
    """
    cles = ("premier_mot", "total", "tokens", "tokens_par_seconde")
    resume = {cle: statistics.median(mesure[cle] for mesure in mesures) for cle in cles}
    resume["total_max"] = max(mesure["total"] for mesure in mesures)
    return resume


def main(modeles: list[str]) -> None:
    """Mesure chaque LLM, affiche son résumé et écrit toutes les mesures.

    Args:
        modeles: Noms des modèles dans Ollama.
    """
    fiches = lire_questions(FICHIER_REPONSES)
    # Une question de plus, pour charger le modèle
    choisies = random.Random(GRAINE).sample(fiches, NOMBRE_QUESTIONS + 1)
    passages_par_id = lire_passages(FICHIER_PASSAGES)
    marques = charger_marques(FICHIER_MARQUES)
    client = Client()

    resultats = []
    for modele_llm in modeles:
        resultat = mesurer_vitesse(
            client, modele_llm, choisies, passages_par_id, marques
        )
        resultat["resume"] = resumer_mesures(resultat["mesures"])
        resultats.append(resultat)

    texte = json.dumps(resultats, ensure_ascii=False, indent=2)
    FICHIER_VITESSE.write_text(texte + "\n", encoding="utf-8")

    for resultat in resultats:
        resume = resultat["resume"]
        logger.info(
            "%s : premier mot %.1f s, réponse %.1f s (max %.1f s), "
            "%.0f tokens, %.0f tokens/s, %.0f %% sur la carte graphique",
            resultat["modele"],
            resume["premier_mot"],
            resume["total"],
            resume["total_max"],
            resume["tokens"],
            resume["tokens_par_seconde"],
            resultat["part_gpu"] * 100,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    # On garde seulement les alertes des bibliothèques, pas chaque requête
    for bibliotheque in ("httpx", "httpx2"):
        logging.getLogger(bibliotheque).setLevel(logging.WARNING)

    analyseur = argparse.ArgumentParser(description="Mesure la vitesse des LLM.")
    analyseur.add_argument("modeles", nargs="+", help="noms des modèles dans Ollama")
    main(analyseur.parse_args().modeles)
