"""Tests de l'enregistrement des sections en texte."""

import json
from pathlib import Path

import pandas as pd
import pytest

from rag_medicaments.medicaments.preparer_medicaments import FICHIER_RCP
from rag_medicaments.rcp.preparer_sections import construire_sections, preparer_sections

NUMEROS = ("4.2", "4.3", "4.5", "4.6", "4.8")
HTML = "<h3>4.1. Indications</h3><p>Hors projet</p>" + "".join(
    f"<h3>{numero}. Titre</h3><h4>Adulte</h4><p>Texte é {numero}</p>"
    for numero in NUMEROS
)


def test_preparer_sections_ecrit_une_section_par_ligne(tmp_path: Path) -> None:
    """Vérifie le fichier écrit : texte, accents, zéros et source absente."""
    medicaments = tmp_path / "medicaments.csv"
    medicaments.write_text(
        'code_cis,molecule,denomination\n00000001,EXEMPLOL,"EXEMPLOL 5 mg, comprimé"\n',
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "cis": ["00000001"],
            "rcp_html": [HTML],
            "rcp_date_notif": ["2026-01-15"],
            "rcp_catalog_url": [None],
        }
    ).to_csv(tmp_path / FICHIER_RCP, index=False)
    sortie = tmp_path / "processed" / "sections.jsonl"

    preparer_sections(medicaments, tmp_path, sortie)

    lignes = [json.loads(x) for x in sortie.read_text(encoding="utf-8").splitlines()]
    assert [ligne["numero"] for ligne in lignes] == list(NUMEROS)  # sans la 4.1
    assert lignes[0] == {
        "id": "00000001-4.2",
        "code_cis": "00000001",
        "molecule": "EXEMPLOL",
        "denomination": "EXEMPLOL 5 mg, comprimé",
        "numero": "4.2",
        "titre": "Titre",
        "texte": "## Adulte\n\nTexte é 4.2",
        "date_notification": "2026-01-15",
        "url_source": None,
    }


@pytest.mark.parametrize(
    "codes_rcp",
    [["00000001"], []],
    ids=["section absente", "RCP absent"],
)
def test_construire_sections_refuse_un_rcp_incomplet(codes_rcp: list[str]) -> None:
    """Vérifie qu'un RCP incomplet arrête le programme, en nommant le médicament."""
    medicaments = pd.DataFrame(
        {
            "code_cis": ["00000001"],
            "molecule": ["EXEMPLOL"],
            "denomination": ["EXEMPLOL 5 mg"],
        }
    )
    rcp = pd.DataFrame(
        {
            "code_cis": codes_rcp,
            "html": [HTML.replace("4.3.", "9.")] * len(codes_rcp),
            "date_notification": ["2026-01-15"] * len(codes_rcp),
            "url_source": ["https://exemple.fr"] * len(codes_rcp),
        },
        dtype=str,
    )

    with pytest.raises(ValueError, match="EXEMPLOL 5 mg"):
        construire_sections(medicaments, rcp)
