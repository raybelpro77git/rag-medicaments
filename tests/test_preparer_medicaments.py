"""Test de l'enchaînement complet, des fichiers bruts à la liste finale."""

import gzip
from pathlib import Path

import pandas as pd

from rag_medicaments.preparer_medicaments import FICHIER_RCP, preparer_medicaments


def test_preparer_medicaments_de_bout_en_bout(tmp_path: Path) -> None:
    """Vérifie la liste obtenue à partir de cinq mini-fichiers bruts.

    La molécule EXEMPLOL a deux médicaments. Le premier est le plus délivré,
    mais son RCP est incomplet : le second doit prendre sa place.
    """
    (tmp_path / "NB_2025_cip13.CSV.gz").write_bytes(
        gzip.compress(
            b"CIP13;l_cip13;nbc;REM;BSE;BOITES\n"
            b"3400900000011;EXEMPLOL A 5MG CPR 30;10;1.234,56;2.000,00;25\n"
            b"3400900000028;EXEMPLOL B 5MG CPR 30;10;1.234,56;2.000,00;15\n"
        )
    )
    (tmp_path / "CIS_CIP_bdpm.txt").write_text(
        "".join(
            f"{cis}\t0000011\tplaquette de 30 comprimés\tPrésentation active\t"
            f"Déclaration de commercialisation\t01/01/2020\t{cip13}\toui\t65%\t"
            "2,00\t3,02\t1,02\t\n"
            for cis, cip13 in [
                ("00000001", "3400900000011"),
                ("00000002", "3400900000028"),
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "CIS_bdpm.txt").write_text(
        "".join(
            f"{cis}\t{nom} 5 mg, comprimé\tcomprimé\torale\tAutorisation active\t"
            "Procédure nationale\tCommercialisée\t01/01/2020\t\t\t LABO TEST\tNon\n"
            for cis, nom in [("00000001", "EXEMPLOL A"), ("00000002", "EXEMPLOL B")]
        ),
        encoding="cp1252",
    )
    (tmp_path / "CIS_COMPO_bdpm.txt").write_text(
        "".join(
            f"{cis}\tcomprimé\t00011\tCHLORHYDRATE D'EXEMPLOL\t5 mg\t"
            "un comprimé\tSA\t1\n"
            for cis in ("00000001", "00000002")
        ),
        encoding="cp1252",
    )
    complet = "".join(
        f"<h3>{numero}. Titre</h3><p>Texte</p>"
        for numero in ("4.2", "4.3", "4.5", "4.6", "4.8")
    )
    pd.DataFrame(
        {
            "cis": ["00000001", "00000002"],
            "rcp_html": ["<h3>4.2. Titre</h3><p>Texte</p>", complet],
            "rcp_date_notif": ["2026-01-01", "2026-01-01"],
            "rcp_catalog_url": ["https://exemple.fr/1", "https://exemple.fr/2"],
        }
    ).to_csv(tmp_path / FICHIER_RCP, index=False)
    sortie = tmp_path / "processed" / "medicaments.csv"

    preparer_medicaments(tmp_path, sortie)

    # On relit le fichier écrit : c'est lui que la suite du projet utilisera
    relu = pd.read_csv(sortie, dtype={"code_cis": str})
    assert relu["code_cis"].tolist() == ["00000002"]
    assert relu["molecule"].tolist() == ["EXEMPLOL"]
    # Le total reste celui de la molécule : les deux médicaments réunis
    assert relu["nb_boites"].tolist() == [40]
