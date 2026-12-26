"""Tests des RCP d'origine, sans connexion à Internet."""

from pathlib import Path

import pandas as pd
import pytest

from rag_medicaments.originaux import convertir_original, telecharger_originaux
from rag_medicaments.sections import decouper_sections
from rag_medicaments.texte import convertir_section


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


def convertir(corps: str) -> str:
    """Convertit le corps d'un RCP d'origine, jusqu'au texte de sa section."""
    titre = '<p class="AmmAnnexeTitre2">4.3. Contre-indications</p>'
    html = convertir_original(f"<html><body>{titre}{corps}</body></html>")
    [section] = decouper_sections(html)
    return convertir_section(section.html)


def test_convertir_original_garde_toutes_les_puces() -> None:
    """Vérifie la première puce, perdue par l'export, et les sous-listes."""
    symbole = '<span style="font-family:Symbol">·<span>   </span></span>'
    texte = convertir(
        f'<p class="AmmListePuces1">{symbole}Hypersensibilité</p><p>&nbsp;</p>'
        '<p class="AmmListePuces2"><span>o  </span>au paracétamol</p>'
        f'<p class="AmmListePuces1">{symbole}Insuffisance hépatique</p>'
    )

    assert texte == ("- Hypersensibilité\n  - au paracétamol\n- Insuffisance hépatique")


def test_convertir_original_titres_et_conteneurs() -> None:
    """Vérifie les sous-titres et un tableau dans un <div>, avec une puce."""
    texte = convertir(
        '<p class="AmmAnnexeTitre3">Adulte</p><p class="AmmCorpsTexte">1 g</p>'
        "<div><table><tr><td>Poids</td><td>Dose</td></tr>"
        '<tr><td><p class="AmmListePuces1"><span>·</span>50 kg</p></td>'
        "<td>1 g</td></tr></table></div>"
    )

    assert texte == "## Adulte\n\n1 g\n\nPoids : 50 kg | Dose : 1 g"


def test_convertir_original_repare_les_caracteres() -> None:
    """Vérifie les signes de la police Symbol, l'apostrophe et la lettre œ."""
    symbole = '<span style="font-family:Symbol">{}</span>'
    texte = convertir(
        f"<p>l\x92\x9cdème ({symbole.format('³')} 1/10), "
        f"20 {symbole.format('m')}g, 5 mg/m³</p>"
    )

    assert texte == "l'œdème (≥ 1/10), 20 µg, 5 mg/m³"
