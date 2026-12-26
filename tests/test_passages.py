"""Tests du découpage des sections en passages."""

import pytest

from rag_medicaments.passages import Sujet, decouper_sujets


def test_decouper_sujets_un_sujet_par_sous_titre() -> None:
    """Vérifie les titres de chaque sujet, du plus général au plus précis."""
    texte = (
        "Phrase d'introduction.\n\n## Populations spéciales\n\nPrudence.\n\n"
        "### Enfant\n\nContre-indiqué.\n\n## Durée\n\n5 jours.\n\n- Fièvre : 3 jours"
    )

    assert decouper_sujets(texte) == [
        Sujet([], ["Phrase d'introduction."]),
        Sujet(["Populations spéciales"], ["Prudence."]),
        Sujet(["Populations spéciales", "Enfant"], ["Contre-indiqué."]),
        Sujet(["Durée"], ["5 jours.", "- Fièvre : 3 jours"]),
    ]


def test_decouper_sujets_reconnait_un_titre_non_signale() -> None:
    """Vérifie une ligne courte, puis une interaction introduite par « + »."""
    texte = (
        "## Associations déconseillées\n\n+ Lithium\n\nRisque accru.\n\n"
        "Examens paracliniques\n\nGlycémie faussée."
    )

    assert decouper_sujets(texte) == [
        Sujet(["Associations déconseillées", "Lithium"], ["Risque accru."]),
        Sujet(
            ["Associations déconseillées", "Examens paracliniques"],
            ["Glycémie faussée."],
        ),
    ]


@pytest.mark.parametrize(
    "ligne",
    [
        "La posologie habituelle est :",  # annonce une liste
        "Rare (≥ 1/10 000 à < 1/1 000)",  # fréquence, pas un sujet
        "Fréquence indéterminée : colite",
        "Voie orale.",
    ],
)
def test_decouper_sujets_ne_prend_pas_tout_pour_un_titre(ligne: str) -> None:
    """Vérifie que ces lignes restent dans le texte."""
    assert decouper_sujets(f"{ligne}\n\nSuite.") == [Sujet([], [ligne, "Suite."])]


def test_decouper_sujets_garde_un_titre_sans_texte() -> None:
    """Vérifie qu'un titre sans texte n'est pas perdu."""
    assert decouper_sujets("## Grossesse\n\n## Allaitement\n\nÀ éviter.") == [
        Sujet([], ["Grossesse"]),
        Sujet(["Allaitement"], ["À éviter."]),
    ]


def test_decouper_sujets_ne_melange_pas_les_degres_de_gravite() -> None:
    """Vérifie qu'un degré de gravité ferme le précédent, même non signalé."""
    texte = (
        "## Associations contre-indiquées\n\n+ Colchicine\n\nRisque fatal.\n\n"
        "Associations à prendre en compte\n\n+ Lithium\n\nSurveiller."
    )

    assert [sujet.titres for sujet in decouper_sujets(texte)] == [
        ["Associations contre-indiquées", "Colchicine"],
        ["Associations à prendre en compte", "Lithium"],
    ]
