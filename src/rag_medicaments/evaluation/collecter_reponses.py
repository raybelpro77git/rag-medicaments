"""Pose toutes les questions du jeu d'évaluation au RAG et garde les réponses.

Usage, depuis la racine du projet, avec Ollama lancé :
    uv run python -m rag_medicaments.evaluation.collecter_reponses

Pour un autre jeu de questions, donner les deux fichiers : sinon, les réponses
de référence seraient remplacées.
    uv run python -m rag_medicaments.evaluation.collecter_reponses
        --questions data/evaluation/questions_test.jsonl
        --reponses data/evaluation/test/llm_8b.jsonl
"""

import argparse
import json
import logging
from contextlib import closing
from pathlib import Path

from ollama import Client
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder, SentenceTransformer

from rag_medicaments.evaluation.evaluer_recherche import (
    FICHIER_QUESTIONS,
    lire_questions,
)
from rag_medicaments.evaluation.mesures import trouver_rang
from rag_medicaments.rag import repondre
from rag_medicaments.recherche.marques import charger_marques
from rag_medicaments.recherche.preparer_marques import FICHIER_MARQUES
from rag_medicaments.recherche.reranking import charger_reranker
from rag_medicaments.vecteurs.embeddings import charger_modele
from rag_medicaments.vecteurs.preparer_index import DOSSIER_QDRANT

logger = logging.getLogger(__name__)

FICHIER_REPONSES = Path("data/evaluation/reponses.jsonl")


def collecter_reponses(
    client_qdrant: QdrantClient,
    modele: SentenceTransformer,
    reranker: CrossEncoder,
    marques: dict[str, str],
    client_ollama: Client,
    questions: list[dict],
) -> list[dict]:
    """Pose chaque question au RAG et garde de quoi juger la réponse.

    Les questions pièges sont posées aussi : on veut savoir si le LLM reconnaît
    que la réponse n'est pas dans les passages.

    Args:
        client_qdrant: Connexion à Qdrant, avec la collection déjà remplie.
        modele: Modèle d'embeddings renvoyé par charger_modele.
        reranker: Modèle renvoyé par charger_reranker.
        marques: Dictionnaire renvoyé par charger_marques.
        client_ollama: Connexion à Ollama, qui doit être lancé sur l'ordinateur.
        questions: Questions renvoyées par lire_questions.

    Returns:
        Une fiche par question : « id », « type », « question », « attendus »,
        « reponse » (le texte du LLM), « passages » (leurs identifiants, dans
        l'ordre) et « rang » (place du premier bon passage, ou None).
    """
    fiches: list[dict] = []

    for numero, question in enumerate(questions, start=1):
        reponse = repondre(
            client_qdrant=client_qdrant,
            modele=modele,
            reranker=reranker,
            marques=marques,
            client_ollama=client_ollama,
            question=question["question"],
        )
        rang = trouver_rang(reponse.passages, question["attendus"])

        fiche = {
            "id": question["id"],
            "type": question["type"],
            "question": question["question"],
            "attendus": question["attendus"],
            "reponse": reponse.texte,
            # Identifiants seulement : le texte des RCP ne doit pas être publié
            "passages": [passage.payload["id"] for passage in reponse.passages],
            "rang": rang,
        }

        fiches.append(fiche)

        logger.info("%d / %d", numero, len(questions))

    return fiches


def main(
    chemin_questions: Path,
    dossier_qdrant: Path,
    chemin_marques: Path,
    chemin_reponses: Path,
) -> None:
    """Lit les questions, interroge le RAG et écrit les réponses.

    Args:
        chemin_questions: Fichier JSONL du jeu d'évaluation.
        dossier_qdrant: Dossier rempli par preparer_index.
        chemin_marques: Fichier JSON écrit par preparer_marques.
        chemin_reponses: Fichier JSONL à écrire, une réponse par ligne.
    """
    questions = lire_questions(chemin_questions)

    # Créé avant de poser les questions : sans lui, l'écriture échouerait à la fin
    chemin_reponses.parent.mkdir(parents=True, exist_ok=True)

    modele = charger_modele()
    reranker = charger_reranker()
    marques = charger_marques(chemin_marques)
    with closing(QdrantClient(path=str(dossier_qdrant))) as client_qdrant:
        reponses = collecter_reponses(
            client_qdrant, modele, reranker, marques, Client(), questions
        )

    lignes = [json.dumps(reponse, ensure_ascii=False) for reponse in reponses]
    chemin_reponses.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    logger.info("%d réponses écrites dans %s", len(reponses), chemin_reponses)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    # On garde seulement les alertes des bibliothèques, pas chaque requête
    for nom in ("httpx", "httpx2", "sentence_transformers"):
        logging.getLogger(nom).setLevel(logging.WARNING)

    analyseur = argparse.ArgumentParser(description="Collecte les réponses du RAG.")
    analyseur.add_argument(
        "--questions",
        type=Path,
        default=FICHIER_QUESTIONS,
        help="fichier de questions à poser (par défaut : %(default)s)",
    )
    analyseur.add_argument(
        "--reponses",
        type=Path,
        default=FICHIER_REPONSES,
        help="fichier de réponses à écrire (par défaut : %(default)s)",
    )
    arguments = analyseur.parse_args()

    # Un autre jeu de questions ne doit jamais remplacer la référence
    if (
        arguments.questions != FICHIER_QUESTIONS
        and arguments.reponses == FICHIER_REPONSES
    ):
        analyseur.error("avec --questions, donne aussi --reponses")

    main(arguments.questions, DOSSIER_QDRANT, FICHIER_MARQUES, arguments.reponses)
