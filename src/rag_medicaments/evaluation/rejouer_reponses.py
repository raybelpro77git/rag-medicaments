"""Repose les questions avec les passages déjà trouvés, pour comparer des LLM.

La recherche n'est pas relancée : seul le LLM ou la consigne change, et la carte
graphique est libre pour un modèle plus gros.

Usage, depuis la racine du projet, avec Ollama lancé :
    uv run python -m rag_medicaments.evaluation.rejouer_reponses ministral-3:8b llm_8b
"""

import argparse
import json
import logging
from pathlib import Path

from ollama import Client
from qdrant_client import models

from rag_medicaments.evaluation.collecter_reponses import FICHIER_REPONSES
from rag_medicaments.evaluation.evaluer_recherche import lire_questions
from rag_medicaments.generation.reponse import generer_reponse
from rag_medicaments.passages.preparer_passages import FICHIER_PASSAGES

logger = logging.getLogger(__name__)

DOSSIER_EXPERIENCES = Path("data/evaluation/experiences")


def lire_passages(chemin: Path) -> dict[str, dict]:
    """Lit tous les passages et les range par identifiant.

    Args:
        chemin: Fichier JSONL écrit par preparer_passages.

    Returns:
        Un dictionnaire : identifiant du passage → sa fiche complète.
    """
    lignes = chemin.read_text(encoding="utf-8").splitlines()
    fiches = [json.loads(ligne) for ligne in lignes]
    return {fiche["id"]: fiche for fiche in fiches}


def rejouer_reponses(
    client: Client,
    modele_llm: str,
    reponses: list[dict],
    passages_par_id: dict[str, dict],
) -> list[dict]:
    """Fait répondre un autre LLM aux mêmes questions, avec les mêmes passages.

    Args:
        client: Connexion à Ollama, qui doit être lancé sur l'ordinateur.
        modele_llm: Nom du modèle dans Ollama, par exemple « ministral-3:8b ».
        reponses: Fiches écrites par collecter_reponses. « passages » contient
            les identifiants, dans l'ordre donné au premier LLM.
        passages_par_id: Dictionnaire renvoyé par lire_passages.

    Returns:
        Les mêmes fiches, avec la « reponse » du nouveau LLM. Les fiches reçues
        ne sont pas modifiées.
    """
    nouvelles = []

    for numero, fiche in enumerate(reponses, start=1):
        passages = []

        for identifiant in fiche["passages"]:
            # Le prompt lit seulement le payload. Les zéros sont là parce que
            # Qdrant exige ces champs
            passage = models.ScoredPoint(
                id=0, version=0, score=0, payload=passages_par_id[identifiant]
            )
            passages.append(passage)

        reponse = generer_reponse(client, fiche["question"], passages, modele_llm)

        # Une nouvelle fiche, pour garder intactes les réponses de référence
        nouvelle_fiche = {**fiche, "reponse": reponse}
        nouvelles.append(nouvelle_fiche)

        logger.info("%d / %d", numero, len(reponses))

    return nouvelles


def main(modele_llm: str, nom: str) -> None:
    """Relit les réponses de référence, les rejoue et écrit le résultat.

    Args:
        modele_llm: Nom du modèle dans Ollama.
        nom: Nom de l'expérience, utilisé pour le fichier à écrire.
    """
    reponses = lire_questions(FICHIER_REPONSES)
    passages_par_id = lire_passages(FICHIER_PASSAGES)

    nouvelles = rejouer_reponses(Client(), modele_llm, reponses, passages_par_id)

    DOSSIER_EXPERIENCES.mkdir(parents=True, exist_ok=True)
    chemin = DOSSIER_EXPERIENCES / f"{nom}.jsonl"
    lignes = [json.dumps(fiche, ensure_ascii=False) for fiche in nouvelles]
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    logger.info("%d réponses écrites dans %s", len(nouvelles), chemin)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    # On garde seulement les alertes des bibliothèques, pas chaque requête
    for bibliotheque in ("httpx", "httpx2"):
        logging.getLogger(bibliotheque).setLevel(logging.WARNING)

    analyseur = argparse.ArgumentParser(description="Rejoue les réponses.")
    analyseur.add_argument("modele_llm", help="nom du modèle dans Ollama")
    analyseur.add_argument("nom", help="nom de l'expérience")
    arguments = analyseur.parse_args()
    main(arguments.modele_llm, arguments.nom)
