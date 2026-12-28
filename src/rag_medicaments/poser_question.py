"""Pose une question au RAG et affiche la réponse avec ses passages.

Usage, depuis la racine du projet, avec Ollama lancé :
    uv run python -m rag_medicaments.poser_question "Ta question ?"
"""

import argparse
import logging
from contextlib import closing
from pathlib import Path

from ollama import Client
from qdrant_client import QdrantClient

from rag_medicaments.rag import Reponse, repondre
from rag_medicaments.recherche.marques import charger_marques
from rag_medicaments.recherche.preparer_marques import FICHIER_MARQUES
from rag_medicaments.recherche.reranking import charger_reranker
from rag_medicaments.vecteurs.embeddings import charger_modele
from rag_medicaments.vecteurs.preparer_index import DOSSIER_QDRANT


def afficher_reponse(reponse: Reponse) -> None:
    """Affiche la réponse, puis les passages donnés au LLM.

    Args:
        reponse: Réponse renvoyée par repondre.
    """
    print(f"\n{reponse.texte}\n\nPassages :")

    # Mêmes numéros que dans le prompt : [2] dans la réponse est le passage [2] ici
    for numero, passage in enumerate(reponse.passages, start=1):
        fiche = passage.payload
        print(f"[{numero}] {fiche['contexte']}\n    {fiche['url_source']}")


def main(question: str, dossier_qdrant: Path, chemin_marques: Path) -> None:
    """Charge les modèles, pose la question et affiche la réponse.

    Args:
        question: Question posée par l'utilisateur.
        dossier_qdrant: Dossier rempli par preparer_index.
        chemin_marques: Fichier JSON écrit par preparer_marques.
    """
    modele = charger_modele()
    reranker = charger_reranker()
    marques = charger_marques(chemin_marques)
    with closing(QdrantClient(path=str(dossier_qdrant))) as client_qdrant:
        reponse = repondre(client_qdrant, modele, reranker, marques, Client(), question)

    afficher_reponse(reponse)


if __name__ == "__main__":
    # On garde seulement les alertes : l'affichage doit rester lisible
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s - %(message)s")

    analyseur = argparse.ArgumentParser(description="Pose une question au RAG.")
    analyseur.add_argument("question", help="la question, entre guillemets")
    main(analyseur.parse_args().question, DOSSIER_QDRANT, FICHIER_MARQUES)
