"""Test de la préparation du dictionnaire, des fichiers bruts au fichier JSON."""

from pathlib import Path

from rag_medicaments.recherche.marques import charger_marques
from rag_medicaments.recherche.preparer_marques import preparer_marques


def test_preparer_marques_de_bout_en_bout(tmp_path: Path):
    """Le fichier relu contient les marques, sans les mots des passages."""
    medicaments = [
        ("00000001", "TEGRETOL 200 mg, comprimé", "CARBAMAZÉPINE"),
        ("00000002", "PLAVIX 75 mg, comprimé", "CLOPIDOGREL"),
        ("00000003", "UN ALFA 1 microgramme, capsule", "ALFACALCIDOL"),
    ]
    (tmp_path / "CIS_bdpm.txt").write_text(
        "".join(
            f"{cis}\t{nom}\tcomprimé\torale\tAutorisation active\t"
            "Procédure nationale\tCommercialisée\t01/01/2020\t\t\t LABO TEST\tNon\n"
            for cis, nom, _ in medicaments
        ),
        encoding="cp1252",
    )
    (tmp_path / "CIS_COMPO_bdpm.txt").write_text(
        "".join(
            f"{cis}\tcomprimé\t00011\t{molecule}\t5 mg\tun comprimé\tSA\t1\n"
            for cis, _, molecule in medicaments
        ),
        encoding="cp1252",
    )
    passages = tmp_path / "passages.jsonl"
    passages.write_text('{"texte": "Prendre un comprimé."}\n', encoding="utf-8")
    sortie = tmp_path / "processed" / "marques.json"

    preparer_marques(tmp_path, passages, sortie)

    # On relit le fichier écrit : c'est lui que la recherche utilisera
    relu = charger_marques(sortie)
    assert relu == {"plavix": "clopidogrel", "tegretol": "carbamazépine"}
    # Les accents restent lisibles, et les marques sont dans l'ordre alphabétique
    assert "carbamazépine" in sortie.read_text(encoding="utf-8")
    assert list(relu) == ["plavix", "tegretol"]
