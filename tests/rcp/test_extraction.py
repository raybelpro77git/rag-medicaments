"""Tests de l'extraction des RCP."""

import logging
from pathlib import Path

import pandas as pd
import pytest

from rag_medicaments.rcp import extraction
from rag_medicaments.rcp.extraction import extraire_rcp


@pytest.fixture
def export_rcp(tmp_path: Path) -> Path:
    """Crée un mini-export compressé de trois RCP."""
    chemin = tmp_path / "rcps.csv.gz"
    pd.DataFrame(
        {
            "cis": ["00000001", "00000002", "00000003"],
            "denomination": ["EXEMPLOL", "FICTIVINE", "ANCIENOL"],
            # Des virgules, des guillemets et un retour à la ligne, comme en vrai
            "rcp_html": [
                '<h2 id="A">1. NOM</h2>\n<p>Dose : 0,5 mg</p>',
                "<p>B</p>",
                "<p>C</p>",
            ],
            "rcp_date_notif": ["2026-01-01", None, "2026-03-03"],
            "rcp_catalog_url": ["https://exemple.fr/1", None, "https://exemple.fr/3"],
        }
    ).to_csv(chemin, index=False)
    return chemin


def test_extraire_rcp_garde_les_codes_demandes(
    export_rcp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Vérifie le filtre, même quand les RCP sont dans des morceaux différents."""
    # Un RCP par morceau : le premier et le troisième ne sont pas lus ensemble
    monkeypatch.setattr(extraction, "TAILLE_MORCEAU", 1)

    resultat = extraire_rcp(export_rcp, ["00000001", "00000003"])

    assert resultat["code_cis"].tolist() == ["00000001", "00000003"]
    assert resultat.loc[0, "html"] == '<h2 id="A">1. NOM</h2>\n<p>Dose : 0,5 mg</p>'


def test_extraire_rcp_signale_un_code_absent(
    export_rcp: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Vérifie qu'un RCP introuvable est signalé, sans arrêter le programme."""
    with caplog.at_level(logging.WARNING):
        resultat = extraire_rcp(export_rcp, ["00000002", "99999999"])

    assert resultat["code_cis"].tolist() == ["00000002"]
    assert "99999999" in caplog.text
