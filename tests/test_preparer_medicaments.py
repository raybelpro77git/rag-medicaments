"""Test de l'enchaînement complet, des fichiers bruts à la liste finale."""

import gzip
from pathlib import Path

import pandas as pd

from rag_medicaments.preparer_medicaments import preparer_medicaments


def test_preparer_medicaments_de_bout_en_bout(tmp_path: Path) -> None:
    """Vérifie la liste obtenue à partir de quatre mini-fichiers bruts."""
    # Un seul médicament, présent dans les quatre fichiers
    (tmp_path / "NB_2025_cip13.CSV.gz").write_bytes(
        gzip.compress(
            b"CIP13;l_cip13;nbc;REM;BSE;BOITES\n"
            b"3400900000011;EXEMPLOL 5MG CPR 30;10;1.234,56;2.000,00;25\n"
        )
    )
    (tmp_path / "CIS_CIP_bdpm.txt").write_text(
        "00000001\t0000011\tplaquette de 30 comprimés\tPrésentation active\t"
        "Déclaration de commercialisation\t01/01/2020\t3400900000011\toui\t65%\t"
        "2,00\t3,02\t1,02\t\n",
        encoding="utf-8",
    )
    (tmp_path / "CIS_bdpm.txt").write_text(
        "00000001\tEXEMPLOL 5 mg, comprimé\tcomprimé\torale\tAutorisation active\t"
        "Procédure nationale\tCommercialisée\t01/01/2020\t\t\t LABO TEST\tNon\n",
        encoding="cp1252",
    )
    (tmp_path / "CIS_COMPO_bdpm.txt").write_text(
        "00000001\tcomprimé\t00011\tCHLORHYDRATE D'EXEMPLOL\t5 mg\tun comprimé\tSA\t1\n",
        encoding="cp1252",
    )
    sortie = tmp_path / "processed" / "medicaments.csv"

    preparer_medicaments(tmp_path, sortie)

    # On relit le fichier écrit : c'est lui que la suite du projet utilisera
    relu = pd.read_csv(sortie, dtype={"code_cis": str})
    assert relu["code_cis"].tolist() == ["00000001"]
    assert relu["molecule"].tolist() == ["EXEMPLOL"]
    assert relu["nb_boites"].tolist() == [25]
