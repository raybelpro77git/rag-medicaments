"""API REST du RAG, qui montre aussi l'interface web.

Usage, depuis la racine du projet, avec Ollama lancé :
    uv run uvicorn --factory rag_medicaments.api.application:creer_application

Avec l'API de Mistral à la place d'Ollama, mettre FOURNISSEUR_LLM=mistral et la clé
MISTRAL_API_KEY dans le fichier .env, puis ajouter « --env-file .env » après « uv run ».

L'interface est sur http://127.0.0.1:8000, si elle a été construite une fois avec
« npm run build » dans le dossier interface. La page /docs permet d'essayer l'API.
"""

import logging
import mimetypes
import os
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import (
    AbstractContextManager,
    asynccontextmanager,
    closing,
    contextmanager,
)
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from ollama import Client
from pydantic import BaseModel, StringConstraints
from qdrant_client import QdrantClient

from rag_medicaments.api.limites import (
    DemoEnPause,
    LimiteAtteinte,
    Limites,
    lire_limites,
)
from rag_medicaments.generation.mistral import (
    MODELE_MISTRAL,
    ClientMistral,
    creer_client_mistral,
)
from rag_medicaments.generation.reponse import MODELE_LLM
from rag_medicaments.rag import Reponse, repondre
from rag_medicaments.recherche.marques import charger_marques
from rag_medicaments.recherche.preparer_marques import FICHIER_MARQUES
from rag_medicaments.recherche.reranking import charger_reranker
from rag_medicaments.vecteurs.embeddings import charger_modele
from rag_medicaments.vecteurs.preparer_index import DOSSIER_QDRANT

logger = logging.getLogger(__name__)

# Une vraie question est courte. Sans limite, un texte énorme ralentirait le
# système et coûterait plus cher
LONGUEUR_MAX_QUESTION = 500

# Dossier créé par « npm run build »
DOSSIER_INTERFACE = Path("interface/dist")

# Une fonction qui reçoit une question et renvoie la réponse du RAG
Rag = Callable[[str], Reponse]


class DemandeQuestion(BaseModel):
    """Ce que l'interface envoie."""

    # Les espaces autour sont retirés avant de compter les caractères
    question: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=LONGUEUR_MAX_QUESTION
        ),
    ]


class PassageCite(BaseModel):
    """Un passage donné au LLM, pour que l'utilisateur puisse vérifier.

    Attributes:
        numero: Numéro utilisé dans la réponse, comme [1].
        contexte: Médicament et titres au-dessus du passage.
        texte: Texte du passage.
        date_notification: Date de la version du RCP, ou None si elle manque.
        url_source: Lien vers le RCP complet.
    """

    numero: int
    contexte: str
    texte: str
    date_notification: str | None
    url_source: str


class ReponseQuestion(BaseModel):
    """Ce que l'interface reçoit.

    Attributes:
        reponse: Texte rédigé par le LLM.
        passages: Passages donnés au LLM.
        questions_restantes: Questions que le visiteur peut encore poser aujourd'hui.
    """

    reponse: str
    passages: list[PassageCite]
    questions_restantes: int


def choisir_llm() -> tuple[Client | ClientMistral, str]:
    """Choisit où tourne le LLM, selon la variable FOURNISSEUR_LLM.

    Returns:
        La connexion au LLM, et le nom du modèle à lui demander.

    Raises:
        ValueError: Si le fournisseur n'est pas connu.
    """
    fournisseur = os.environ.get("FOURNISSEUR_LLM", "ollama")

    if fournisseur == "ollama":
        return Client(), MODELE_LLM
    if fournisseur == "mistral":
        return creer_client_mistral(), MODELE_MISTRAL

    raise ValueError(f"FOURNISSEUR_LLM inconnu : {fournisseur}")


@contextmanager
def ouvrir_rag() -> Iterator[Rag]:
    """Charge les modèles et les données, puis les libère à la fin.

    Yields:
        Une fonction qui répond à une question.
    """
    # En premier : une clé absente se voit tout de suite, sans attendre les modèles
    client_llm, modele_llm = choisir_llm()
    modele = charger_modele()
    reranker = charger_reranker()
    marques = charger_marques(FICHIER_MARQUES)

    with closing(QdrantClient(path=str(DOSSIER_QDRANT))) as client_qdrant:

        def poser(question: str) -> Reponse:
            """Répond avec les modèles déjà chargés."""
            return repondre(
                client_qdrant,
                modele,
                reranker,
                marques,
                client_llm,
                question,
                modele_llm,
            )

        yield poser


def preparer_reponse(reponse: Reponse, questions_restantes: int) -> ReponseQuestion:
    """Met la réponse du RAG au format envoyé à l'interface.

    Args:
        reponse: Réponse renvoyée par repondre.
        questions_restantes: Nombre renvoyé par Limites.compter.

    Returns:
        Le texte et ses passages, numérotés comme dans le prompt.
    """
    passages = []

    for numero, passage in enumerate(reponse.passages, start=1):
        fiche = passage.payload
        # Quelques RCP n'ont pas de date : pandas a rangé NaN à la place, que le
        # format JSON ne connaît pas
        date = fiche["date_notification"]
        passages.append(
            PassageCite(
                numero=numero,
                contexte=fiche["contexte"],
                texte=fiche["texte"],
                date_notification=date if isinstance(date, str) else None,
                url_source=fiche["url_source"],
            )
        )

    return ReponseQuestion(
        reponse=reponse.texte,
        passages=passages,
        questions_restantes=questions_restantes,
    )


def creer_application(
    ouvrir: Callable[[], AbstractContextManager[Rag]] = ouvrir_rag,
    limites: Limites | None = None,
    dossier_interface: Path = DOSSIER_INTERFACE,
) -> FastAPI:
    """Crée l'API, avec ses adresses /sante et /questions, et l'interface sur /.

    Args:
        ouvrir: Fonction qui charge le RAG. Les tests en donnent une autre, pour
            ne pas charger les vrais modèles.
        limites: Limites à appliquer. Par défaut, celles des variables
            d'environnement.
        dossier_interface: Dossier de l'interface construite. S'il n'existe pas,
            l'API fonctionne sans elle.

    Returns:
        L'application, à lancer avec uvicorn.
    """
    if limites is None:
        limites = lire_limites()

    # La carte graphique traite une seule question à la fois : les autres attendent
    verrou = Lock()

    @asynccontextmanager
    async def duree_de_vie(application: FastAPI) -> AsyncIterator[None]:
        """Charge le RAG une seule fois au démarrage, et le ferme à l'arrêt."""
        with ouvrir() as rag:
            application.state.rag = rag
            logger.info("Le RAG est prêt")
            yield

    application = FastAPI(title="RAG médicaments", lifespan=duree_de_vie)

    @application.get("/sante")
    def verifier_sante() -> dict[str, str]:
        """Dit que l'API est prête : elle ne répond qu'une fois le RAG chargé."""
        return {"etat": "ok"}

    # def et non async def : FastAPI lance alors la fonction à part, et /sante
    # continue de répondre pendant que le LLM écrit
    @application.post("/questions")
    def poser_question(demande: DemandeQuestion, requete: Request) -> ReponseQuestion:
        """Répond à une question, avec les passages utilisés."""
        # Avant tout calcul : une question refusée ne coûte rien
        try:
            restantes = limites.compter(requete.client.host)
        except DemoEnPause as erreur:
            raise HTTPException(status_code=503, detail=str(erreur)) from erreur
        except LimiteAtteinte as erreur:
            raise HTTPException(status_code=429, detail=str(erreur)) from erreur

        try:
            with verrou:
                reponse = application.state.rag(demande.question)
        except ConnectionError as erreur:
            logger.exception("Le LLM ne répond pas")
            raise HTTPException(
                status_code=503, detail="Le modèle de langue n'est pas disponible."
            ) from erreur

        return preparer_reponse(reponse, restantes)

    if dossier_interface.is_dir():
        # Certains Windows annoncent les fichiers .js comme du texte, et le
        # navigateur refuse alors de les lancer : la page resterait blanche
        mimetypes.add_type("text/javascript", ".js")
        # En dernier : « / » attrape toutes les adresses qui ne sont pas au-dessus
        application.mount("/", StaticFiles(directory=dossier_interface, html=True))

    return application
