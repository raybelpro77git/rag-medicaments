"""Test de l'enregistrement des passages, avec leur contexte."""

import json
from pathlib import Path

from rag_medicaments.passages.preparer_passages import preparer_passages


def test_preparer_passages_ecrit_une_fiche_par_passage(tmp_path: Path) -> None:
    """Vérifie le contexte, la numérotation et les informations recopiées."""
    section = {
        "id": "00000001-4.6",
        "code_cis": "00000001",
        "molecule": "EXEMPLOL",
        "denomination": "EXEMPLOL 5 mg, comprimé",
        "numero": "4.6",
        "titre": "Fertilité, grossesse et allaitement",
        "texte": "Avis général.\n\n## Allaitement\n\nÀ éviter.\n\n- Sauf urgence.",
        "date_notification": "2026-01-15",
        "url_source": None,
    }
    entree = tmp_path / "sections.jsonl"
    entree.write_text(json.dumps(section) + "\n", encoding="utf-8")
    sortie = tmp_path / "processed" / "passages.jsonl"

    preparer_passages(entree, sortie)

    lignes = [json.loads(x) for x in sortie.read_text(encoding="utf-8").splitlines()]
    debut = (
        "EXEMPLOL – EXEMPLOL 5 mg, comprimé > 4.6 Fertilité, grossesse et allaitement"
    )
    assert [ligne["contexte"] for ligne in lignes] == [debut, f"{debut} > Allaitement"]
    assert lignes[1] == {
        "id": "00000001-4.6-2",
        "id_section": "00000001-4.6",
        "code_cis": "00000001",
        "molecule": "EXEMPLOL",
        "denomination": "EXEMPLOL 5 mg, comprimé",
        "numero": "4.6",
        "contexte": f"{debut} > Allaitement",
        "texte": "À éviter.\n\n- Sauf urgence.",
        "date_notification": "2026-01-15",
        "url_source": None,
    }
