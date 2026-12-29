"""Repose les questions avec les passages déjà trouvés, pour comparer des LLM.

La recherche n'est pas relancée : seul le LLM ou la consigne change, et la carte
graphique est libre pour un modèle plus gros.

Usage, depuis la racine du projet, avec Ollama lancé :
    uv run python -m rag_medicaments.evaluation.rejouer_reponses ministral-3:8b llm_8b

Pour un autre jeu de questions, donner le fichier de départ et le dossier :
    uv run python -m rag_medicaments.evaluation.rejouer_reponses ministral-3:3b llm_3b
        --reponses data/evaluation/test/llm_8b.jsonl
        --dossier data/evaluation/test

Pour des passages qui ne sont pas ceux du RAG, donner aussi leur fichier :
    uv run python -m rag_medicaments.evaluation.rejouer_reponses
        ministral-3:8b sans_lora
        --reponses data/lecture/questions_mesure.jsonl
        --passages data/processed/passages_lecture.jsonl
        --dossier data/lecture/reponses

Pour un LLM de l'API de Mistral, avec la clé du fichier .env :
    uv run --env-file .env python -m rag_medicaments.evaluation.rejouer_reponses
        ministral-8b-2512 api_8b --mistral
"""

import argparse
import json
import logging
from pathlib import Path

from ollama import Client
from qdrant_client import models

from rag_medicaments.evaluation.collecter_reponses import FICHIER_REPONSES
from rag_medicaments.evaluation.evaluer_recherche import lire_questions
from rag_medicaments.generation.mistral import ClientMistral, creer_client_mistral
from rag_medicaments.generation.reponse import generer_reponse
from rag_medicaments.passages.preparer_passages import FICHIER_PASSAGES
from rag_medicaments.recherche.marques import ajouter_molecules, charger_marques
from rag_medicaments.recherche.preparer_marques import FICHIER_MARQUES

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


def retrouver_passages(
    identifiants: list[str], passages_par_id: dict[str, dict]
) -> list[models.ScoredPoint]:
    """Remet des passages déjà trouvés sous la forme renvoyée par Qdrant.

    Args:
        identifiants: Identifiants des passages, dans l'ordre donné au LLM.
        passages_par_id: Dictionnaire renvoyé par lire_passages.

    Returns:
        Les passages, dans le même ordre.
    """
    passages = []

    for identifiant in identifiants:
        # Le prompt lit seulement le payload. Les zéros sont là parce que
        # Qdrant exige ces champs
        passage = models.ScoredPoint(
            id=0, version=0, score=0, payload=passages_par_id[identifiant]
        )
        passages.append(passage)

    return passages


def rejouer_reponses(
    client: Client | ClientMistral,
    modele_llm: str,
    reponses: list[dict],
    passages_par_id: dict[str, dict],
    marques: dict[str, str],
) -> list[dict]:
    """Fait répondre un autre LLM aux mêmes questions, avec les mêmes passages.

    Comme dans repondre, le LLM lit la question complétée avec les molécules.

    Args:
        client: Connexion à Ollama ou à Mistral.
        modele_llm: Nom du modèle, par exemple « ministral-3:8b » dans Ollama.
        reponses: Fiches écrites par collecter_reponses. « passages » contient
            les identifiants, dans l'ordre donné au premier LLM.
        passages_par_id: Dictionnaire renvoyé par lire_passages.
        marques: Dictionnaire renvoyé par charger_marques.

    Returns:
        Les mêmes fiches, avec la « reponse » du nouveau LLM et sans l'ancien
        jugement. Les fiches reçues ne sont pas modifiées.
    """
    nouvelles = []

    for numero, fiche in enumerate(reponses, start=1):
        passages = retrouver_passages(fiche["passages"], passages_par_id)
        completee = ajouter_molecules(fiche["question"], marques)
        reponse = generer_reponse(client, completee, passages, modele_llm)

        # Une nouvelle fiche, pour garder intactes les réponses de référence
        nouvelle_fiche = {**fiche, "reponse": reponse}
        # Un ancien jugement ne vaut pas pour une nouvelle réponse
        for cle in ("verdict", "hors_passages"):
            nouvelle_fiche.pop(cle, None)
        nouvelles.append(nouvelle_fiche)

        logger.info("%d / %d", numero, len(reponses))

    return nouvelles


def main(
    modele_llm: str,
    nom: str,
    chemin_reponses: Path,
    chemin_passages: Path,
    dossier: Path,
    mistral: bool = False,
) -> None:
    """Relit des réponses déjà collectées, les rejoue et écrit le résultat.

    Args:
        modele_llm: Nom du modèle, dans Ollama ou chez Mistral.
        nom: Nom de l'expérience, utilisé pour le fichier à écrire.
        chemin_reponses: Fichier JSONL d'où viennent les questions et les passages.
        chemin_passages: Fichier JSONL qui contient le texte de ces passages.
        dossier: Dossier où ranger le résultat.
        mistral: Vrai pour l'API de Mistral, faux pour Ollama.
    """
    client = creer_client_mistral() if mistral else Client()
    reponses = lire_questions(chemin_reponses)
    passages_par_id = lire_passages(chemin_passages)
    marques = charger_marques(FICHIER_MARQUES)

    nouvelles = rejouer_reponses(client, modele_llm, reponses, passages_par_id, marques)

    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / f"{nom}.jsonl"
    lignes = [json.dumps(fiche, ensure_ascii=False) for fiche in nouvelles]
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    logger.info("%d réponses écrites dans %s", len(nouvelles), chemin)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    # On garde seulement les alertes des bibliothèques, pas chaque requête
    for bibliotheque in ("httpx", "httpx2"):
        logging.getLogger(bibliotheque).setLevel(logging.WARNING)

    analyseur = argparse.ArgumentParser(description="Rejoue les réponses.")
    analyseur.add_argument("modele_llm", help="nom du modèle")
    analyseur.add_argument("nom", help="nom de l'expérience")
    analyseur.add_argument(
        "--reponses",
        type=Path,
        default=FICHIER_REPONSES,
        help="réponses à rejouer (par défaut : %(default)s)",
    )
    analyseur.add_argument(
        "--passages",
        type=Path,
        default=FICHIER_PASSAGES,
        help="texte des passages (par défaut : %(default)s)",
    )
    analyseur.add_argument(
        "--dossier",
        type=Path,
        default=DOSSIER_EXPERIENCES,
        help="dossier où ranger le résultat (par défaut : %(default)s)",
    )
    analyseur.add_argument(
        "--mistral",
        action="store_true",
        help="utiliser l'API de Mistral au lieu d'Ollama",
    )
    arguments = analyseur.parse_args()

    # Les résultats de deux jeux de questions ne doivent pas se mélanger
    if (
        arguments.reponses != FICHIER_REPONSES
        and arguments.dossier == DOSSIER_EXPERIENCES
    ):
        analyseur.error("avec --reponses, donne aussi --dossier")

    # Le fichier de départ contient les passages : il ne doit pas être remplacé
    if arguments.dossier / f"{arguments.nom}.jsonl" == arguments.reponses:
        analyseur.error("ce nom remplacerait le fichier de départ, choisis-en un autre")

    main(
        arguments.modele_llm,
        arguments.nom,
        arguments.reponses,
        arguments.passages,
        arguments.dossier,
        arguments.mistral,
    )
