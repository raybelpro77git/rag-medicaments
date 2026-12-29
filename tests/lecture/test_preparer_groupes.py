"""Tests du choix des médicaments dont le RCP d'origine est utilisable."""

from pathlib import Path
from urllib.error import HTTPError

import pandas as pd
import pytest

from rag_medicaments.lecture import preparer_groupes
from rag_medicaments.rcp import originaux

COMPLET = "".join(
    f'<p class="AmmAnnexeTitre2">{numero}. Titre</p><p>Texte</p>'
    for numero in ("4.2", "4.3", "4.5", "4.6", "4.8")
)
INCOMPLET = COMPLET.replace("4.3. Titre", "4.4. Titre")


def ecrire_export(dossier: Path, pages: dict[str, str | None]) -> Path:
    """Écrit un mini-export ; une page None n'a pas de lien."""
    lignes = []
    for code, html in pages.items():
        lien = None
        if html is not None:
            page = dossier / f"page_{code}.html"
            page.write_text(
                f'<html><body><a name="RcpTitre"></a>{html}</body></html>',
                encoding="utf-8",
            )
            lien = page.as_uri()
        lignes.append(
            {
                "cis": code,
                "rcp_html": "",
                "rcp_date_notif": "2026-01-01",
                "rcp_catalog_url": lien,
            }
        )
    chemin = dossier / "export.csv"
    pd.DataFrame(lignes).to_csv(chemin, index=False)
    return chemin


def test_lister_codes_avec_lien(tmp_path: Path) -> None:
    """Vérifie qu'un médicament sans lien n'est pas proposé."""
    export = ecrire_export(tmp_path, {"1": COMPLET, "2": None})
    assert preparer_groupes.lister_codes_avec_lien(export) == {"1"}


def test_choisir_avec_original_remplace_les_rcp_inutilisables(tmp_path: Path) -> None:
    """Vérifie les deux remplacements possibles.

    DIGOXINE a un second médicament, qui est complet. WARFARINE n'en a pas :
    elle est remplacée par la molécule suivante, le LITHIUM.
    """
    export = ecrire_export(
        tmp_path, {"1": INCOMPLET, "2": COMPLET, "3": INCOMPLET, "4": COMPLET}
    )
    boites = pd.DataFrame(
        {
            "code_cis": ["1", "2", "3", "4"],
            "denomination": ["A", "B", "C", "D"],
            "voies_administration": ["orale"] * 4,
            "molecule": ["DIGOXINE", "DIGOXINE", "WARFARINE", "LITHIUM"],
            "nb_boites": [100, 50, 80, 10],
        }
    )
    medicaments, rcp = preparer_groupes.choisir_avec_original(
        boites, [], 2, export, tmp_path / "originaux"
    )
    assert medicaments["code_cis"].tolist() == ["2", "4"]
    assert set(rcp["code_cis"]) == {"2", "4"}


@pytest.mark.parametrize(("code_erreur", "est_ecarte"), [(404, True), (503, False)])
def test_charger_originaux_distingue_absence_et_panne(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code_erreur: int, est_ecarte: bool
) -> None:
    """Vérifie qu'une panne arrête tout, au lieu de changer le choix."""

    def echouer(url: str, timeout: int) -> None:
        raise HTTPError(url, code_erreur, "erreur", {}, None)

    monkeypatch.setattr(originaux, "urlopen", echouer)
    export = ecrire_export(tmp_path, {"1": COMPLET})

    if est_ecarte:
        rcp = preparer_groupes.charger_originaux(export, {"1"}, tmp_path / "o")
        assert rcp.empty
    else:
        with pytest.raises(HTTPError):
            preparer_groupes.charger_originaux(export, {"1"}, tmp_path / "o")


def test_trouver_inutilisables() -> None:
    """Vérifie qu'une section absente ou en double est signalée."""
    pages = [
        "".join(f"<h3>{n}. Titre</h3><p>Texte</p>" for n in numeros)
        for numeros in (
            ("4.2", "4.3", "4.5", "4.6", "4.8"),
            ("4.2", "4.3", "4.5", "4.6"),
            ("4.2", "4.2", "4.3", "4.5", "4.6", "4.8"),
        )
    ]
    rcp = pd.DataFrame({"code_cis": ["1", "2", "3"], "html": pages})
    assert preparer_groupes.trouver_inutilisables(rcp) == {"2", "3"}
