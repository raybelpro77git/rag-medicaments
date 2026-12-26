"""Tests du téléchargement des RCP d'origine, sans connexion à Internet."""

from pathlib import Path

import pandas as pd
import pytest

from rag_medicaments.originaux import telecharger_originaux


def creer_rcp(url: str | None) -> pd.DataFrame:
    """Crée un tableau d'un seul RCP, comme celui d'extraire_rcp."""
    return pd.DataFrame({"code_cis": ["00000001"], "url_source": [url]})


def test_telecharger_originaux_une_seule_fois(tmp_path: Path) -> None:
    """Vérifie le fichier enregistré, puis qu'il n'est pas téléchargé deux fois."""
    # Une adresse file:// se lit comme une page web : pas besoin d'Internet
    page = tmp_path / "page.html"
    page.write_text('<a name="RcpTitre">RÉSUMÉ</a>', encoding="utf-8")
    rcp = creer_rcp(page.as_uri())
    dossier = tmp_path / "originaux"

    chemins = telecharger_originaux(rcp, dossier)

    assert chemins == {"00000001": dossier / "00000001.html"}
    assert chemins["00000001"].read_bytes() == page.read_bytes()

    page.unlink()  # la source n'existe plus : un second téléchargement échouerait
    assert telecharger_originaux(rcp, dossier) == chemins


def test_telecharger_originaux_ignore_un_medicament_sans_lien(tmp_path: Path) -> None:
    """Vérifie qu'un lien absent n'arrête pas le programme."""
    assert telecharger_originaux(creer_rcp(None), tmp_path) == {}


def test_telecharger_originaux_refuse_une_page_d_erreur(tmp_path: Path) -> None:
    """Vérifie qu'une page d'erreur n'est pas enregistrée comme un RCP."""
    page = tmp_path / "erreur.html"
    page.write_text("Page introuvable", encoding="utf-8")
    dossier = tmp_path / "originaux"

    with pytest.raises(ValueError, match="pas un RCP"):
        telecharger_originaux(creer_rcp(page.as_uri()), dossier)

    assert list(dossier.iterdir()) == []
