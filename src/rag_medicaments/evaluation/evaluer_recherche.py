"""Mesure si la recherche trouve les bons passages pour le jeu de questions.

Usage, depuis la racine du projet, après preparer_index :
    uv run python -m rag_medicaments.evaluation.evaluer_recherche
"""

import json
import logging
from contextlib import closing
from pathlib import Path

from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder, SentenceTransformer

from rag_medicaments.evaluation.mesures import calculer_scores, trouver_rang
from rag_medicaments.recherche.reranking import charger_reranker, trouver_passages
from rag_medicaments.vecteurs.embeddings import charger_modele
from rag_medicaments.vecteurs.preparer_index import DOSSIER_QDRANT

logger = logging.getLogger(__name__)

FICHIER_QUESTIONS = Path("data/evaluation/questions.jsonl")


def lire_questions(chemin: Path) -> list[dict]:
    """Lit le jeu d'évaluation, une question par ligne.

    Args:
        chemin: Fichier JSONL du jeu d'évaluation.

    Returns:
        Les questions, dans l'ordre du fichier.
    """
    lignes = chemin.read_text(encoding="utf-8").splitlines()
    return [json.loads(ligne) for ligne in lignes]


def evaluer_recherche(
    client: QdrantClient,
    modele: SentenceTransformer,
    reranker: CrossEncoder,
    questions: list[dict],
) -> list[dict]:
    """Cherche le rang du premier bon passage pour chaque question.

    Les questions pièges, sans réponse attendue, sont ignorées : aucun passage
    ne peut être bon pour elles.

    Args:
        client: Connexion à Qdrant, avec la collection déjà remplie.
        modele: Modèle renvoyé par charger_modele.
        reranker: Modèle renvoyé par charger_reranker.
        questions: Questions du jeu d'évaluation. Chacune a un « id », un
            « type », une « question » et ses réponses « attendus ».

    Returns:
        Une fiche par question normale : « id », « type », « question » et
        « rang » (None si aucun bon passage n'a été trouvé).
    """
    resultats: list[dict] = []

    for question in questions:
        attendus = question["attendus"]
        # Une question piège n'a pas de réponse attendue
        if not attendus:
            continue

        texte = question["question"]
        passages = trouver_passages(client, modele, reranker, question=texte)
        rang = trouver_rang(passages, attendus)

        resultats.append(
            {
                "id": question["id"],
                "type": question["type"],
                "question": question["question"],
                "rang": rang,
            }
        )

    return resultats


def afficher_bilan(resultats: list[dict]) -> None:
    """Affiche les scores, au total puis par type, et les questions ratées.

    Args:
        resultats: Fiches renvoyées par evaluer_recherche.
    """
    # dict.fromkeys enlève les doublons en gardant l'ordre du fichier
    types = dict.fromkeys(resultat["type"] for resultat in resultats)
    groupes = {"TOTAL": resultats} | {
        nom: [resultat for resultat in resultats if resultat["type"] == nom]
        for nom in types
    }
    for nom, groupe in groupes.items():
        scores = calculer_scores([resultat["rang"] for resultat in groupe])
        logger.info(
            "%-18s %2d questions | Recall@5 : %3.0f %% | MRR : %.2f",
            nom,
            len(groupe),
            100 * scores["recall"],
            scores["mrr"],
        )

    for resultat in resultats:
        if resultat["rang"] is None:
            logger.info("Ratée : %s %s", resultat["id"], resultat["question"])


def main(chemin_questions: Path, dossier_qdrant: Path) -> None:
    """Lit les questions, interroge la recherche et affiche le bilan.

    Args:
        chemin_questions: Fichier JSONL du jeu d'évaluation.
        dossier_qdrant: Dossier rempli par preparer_index.
    """
    questions = lire_questions(chemin_questions)

    modele = charger_modele()
    reranker = charger_reranker()
    with closing(QdrantClient(path=str(dossier_qdrant))) as client:
        resultats = evaluer_recherche(client, modele, reranker, questions)
    afficher_bilan(resultats)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    # On garde seulement les alertes des bibliothèques : sans cela, chaque requête
    # vers Hugging Face et une barre de progression par question seraient affichées
    for nom in ("httpx", "httpx2", "sentence_transformers"):
        logging.getLogger(nom).setLevel(logging.WARNING)
    main(FICHIER_QUESTIONS, DOSSIER_QDRANT)
