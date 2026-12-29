"""Tests de l'API, sans charger les modèles."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from ollama import Client
from qdrant_client import models

from rag_medicaments.api.application import (
    LONGUEUR_MAX_QUESTION,
    Rag,
    choisir_llm,
    creer_application,
    preparer_reponse,
)
from rag_medicaments.api.limites import Limites
from rag_medicaments.generation.mistral import MODELE_MISTRAL, ClientMistral
from rag_medicaments.generation.reponse import MODELE_LLM
from rag_medicaments.rag import Reponse


def creer_passage(contexte: str) -> models.ScoredPoint:
    """Fabrique un passage comme ceux de Qdrant."""
    fiche = {
        "contexte": contexte,
        "texte": "8 heures minimum.",
        "date_notification": "2026-02-06",
        "url_source": "https://exemple.fr/rcp",
        "molecule": "PARACÉTAMOL",
    }
    return models.ScoredPoint(id=0, version=0, score=0.5, payload=fiche)


class FauxRag:
    """Remplace le RAG : note les questions, les ouvertures et les fermetures."""

    def __init__(self, erreur: Exception | None = None):
        """Prépare le faux RAG, avec une erreur à lever si besoin."""
        self.erreur = erreur
        self.questions = []
        self.evenements = []

    def repondre(self, question: str) -> Reponse:
        """Renvoie toujours la même réponse, avec deux passages."""
        self.questions.append(question)
        if self.erreur:
            raise self.erreur
        passages = [creer_passage("DOLIPRANE > 4.2"), creer_passage("SPIFEN > 4.2")]
        return Reponse(texte="8 heures [1].", passages=passages)

    @contextmanager
    def ouvrir(self) -> Iterator[Rag]:
        """Remplace ouvrir_rag."""
        self.evenements.append("ouvert")
        yield self.repondre
        self.evenements.append("fermé")


def test_sante_repond_ok():
    with TestClient(creer_application(FauxRag().ouvrir)) as client:
        reponse = client.get("/sante")

    assert reponse.status_code == 200
    assert reponse.json() == {"etat": "ok"}


def test_poser_question_renvoie_la_reponse_et_ses_passages():
    """Les passages ont les mêmes numéros que dans la réponse."""
    with TestClient(creer_application(FauxRag().ouvrir)) as client:
        reponse = client.post("/questions", json={"question": "Quel délai ?"})

    assert reponse.status_code == 200
    contenu = reponse.json()
    assert contenu["reponse"] == "8 heures [1]."
    assert [passage["numero"] for passage in contenu["passages"]] == [1, 2]
    # Seuls les champs utiles à l'interface sont envoyés
    assert contenu["passages"][0] == {
        "numero": 1,
        "contexte": "DOLIPRANE > 4.2",
        "texte": "8 heures minimum.",
        "date_notification": "2026-02-06",
        "url_source": "https://exemple.fr/rcp",
    }


def test_poser_question_retire_les_espaces_autour():
    rag = FauxRag()

    with TestClient(creer_application(rag.ouvrir)) as client:
        client.post("/questions", json={"question": "  Quel délai ?\n"})

    assert rag.questions == ["Quel délai ?"]


@pytest.mark.parametrize("question", ["", "   ", "a" * (LONGUEUR_MAX_QUESTION + 1)])
def test_poser_question_refuse_une_question_vide_ou_trop_longue(question: str):
    """Le RAG n'est pas appelé : une demande refusée ne coûte rien."""
    rag = FauxRag()

    with TestClient(creer_application(rag.ouvrir)) as client:
        reponse = client.post("/questions", json={"question": question})

    assert reponse.status_code == 422
    assert rag.questions == []


def test_poser_question_previent_si_le_llm_est_arrete():
    """L'interface reçoit une erreur claire, sans détail technique."""
    rag = FauxRag(erreur=ConnectionError("adresse interne"))

    with TestClient(creer_application(rag.ouvrir)) as client:
        reponse = client.post("/questions", json={"question": "Quel délai ?"})

    assert reponse.status_code == 503
    assert reponse.json() == {"detail": "Le modèle de langue n'est pas disponible."}


def test_creer_application_charge_le_rag_une_seule_fois():
    """Charger les modèles à chaque question prendrait trop de temps."""
    rag = FauxRag()

    with TestClient(creer_application(rag.ouvrir)) as client:
        client.post("/questions", json={"question": "Quel délai ?"})
        client.post("/questions", json={"question": "Quelle dose ?"})

    assert rag.evenements == ["ouvert", "fermé"]


def test_preparer_reponse_accepte_un_rcp_sans_date():
    """Pandas a rangé NaN dans l'index quand la date manque."""
    passage = creer_passage("DOLIPRANE > 4.2")
    passage.payload["date_notification"] = float("nan")

    contenu = preparer_reponse(Reponse(texte="8 heures [1].", passages=[passage]), 9)

    assert contenu.passages[0].date_notification is None


def test_choisir_llm_utilise_ollama_par_defaut(monkeypatch: pytest.MonkeyPatch):
    """Sans réglage, tout reste en local et gratuit."""
    monkeypatch.delenv("FOURNISSEUR_LLM", raising=False)

    client, modele_llm = choisir_llm()

    assert isinstance(client, Client)
    assert modele_llm == MODELE_LLM


def test_choisir_llm_peut_utiliser_mistral(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FOURNISSEUR_LLM", "mistral")
    monkeypatch.setenv("MISTRAL_API_KEY", "cle")

    client, modele_llm = choisir_llm()

    assert isinstance(client, ClientMistral)
    assert modele_llm == MODELE_MISTRAL


def test_choisir_llm_refuse_un_nom_inconnu(monkeypatch: pytest.MonkeyPatch):
    """Une faute de frappe ne doit pas lancer le mauvais LLM en silence."""
    monkeypatch.setenv("FOURNISSEUR_LLM", "mistrall")

    with pytest.raises(ValueError, match="mistrall"):
        choisir_llm()


def test_poser_question_dit_combien_il_en_reste():
    """L'interface peut prévenir le visiteur avant qu'il soit bloqué."""
    application = creer_application(FauxRag().ouvrir, Limites(par_visiteur=3))

    with TestClient(application) as client:
        reponse = client.post("/questions", json={"question": "Quel délai ?"})

    assert reponse.json()["questions_restantes"] == 2


def test_poser_question_refuse_au_dela_de_la_limite():
    """Le RAG n'est pas appelé, donc la question refusée ne coûte rien."""
    rag = FauxRag()

    with TestClient(creer_application(rag.ouvrir, Limites(par_visiteur=1))) as client:
        client.post("/questions", json={"question": "Quel délai ?"})
        reponse = client.post("/questions", json={"question": "Quelle dose ?"})

    assert reponse.status_code == 429
    assert "limite de 1" in reponse.json()["detail"]
    assert rag.questions == ["Quel délai ?"]


def test_poser_question_ne_compte_pas_une_question_mal_formee():
    application = creer_application(FauxRag().ouvrir, Limites(par_visiteur=1))

    with TestClient(application) as client:
        client.post("/questions", json={"question": ""})
        reponse = client.post("/questions", json={"question": "Quel délai ?"})

    assert reponse.status_code == 200


def test_poser_question_refuse_si_la_demo_est_en_pause():
    """Le site reste visible : /sante répond toujours."""
    rag = FauxRag()

    with TestClient(creer_application(rag.ouvrir, Limites(active=False))) as client:
        reponse = client.post("/questions", json={"question": "Quel délai ?"})
        sante = client.get("/sante")

    assert reponse.status_code == 503
    assert reponse.json() == {"detail": "La démo est en pause."}
    assert sante.status_code == 200
    assert rag.questions == []


def test_creer_application_montre_l_interface_sans_cacher_l_api(tmp_path: Path):
    """Une seule adresse suffit pour la page et pour les questions."""
    (tmp_path / "index.html").write_text("<h1>RAG</h1>", encoding="utf-8")
    (tmp_path / "page.js").write_text("", encoding="utf-8")
    application = creer_application(FauxRag().ouvrir, dossier_interface=tmp_path)

    with TestClient(application) as client:
        page = client.get("/")
        script = client.get("/page.js")
        reponse = client.post("/questions", json={"question": "Quel délai ?"})

    assert page.text == "<h1>RAG</h1>"
    # Sans ce type, le navigateur refuserait de lancer la page
    assert script.headers["content-type"].startswith("text/javascript")
    assert reponse.status_code == 200


def test_creer_application_marche_sans_interface(tmp_path: Path):
    """L'API reste utilisable si « npm run build » n'a pas été lancé."""
    application = creer_application(
        FauxRag().ouvrir, dossier_interface=tmp_path / "absent"
    )

    with TestClient(application) as client:
        assert client.get("/").status_code == 404
        assert client.get("/sante").status_code == 200
