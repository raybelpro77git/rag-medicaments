"""Tests du découpage des sections en passages."""

import pytest

from rag_medicaments.passages.decoupage import Sujet, couper_sujet, decouper_sujets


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
        "2,5 mg",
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


@pytest.mark.parametrize(
    ("texte", "attendu"),
    [
        (  # ramipril : la maladie est une ligne courte, ses doses des « ### »
            (
                "## Adultes\n\n### Sous diurétique\n\nPrudence.\n\n"
                "Hypertension\n\nSeul ou associé.\n\n### Dose initiale\n\n2,5 mg\n\n"
                "### Titration\n\n5 mg\n\nInsuffisance cardiaque\n\n"
                "### Dose initiale\n\n1,25 mg\n\nMode d'administration\n\nVoie orale."
            ),
            [
                "Adultes > Sous diurétique",
                "Adultes > Hypertension",
                "Adultes > Hypertension > Dose initiale",
                "Adultes > Hypertension > Titration",
                "Adultes > Insuffisance cardiaque > Dose initiale",
                "Mode d'administration",
            ],
        ),
        (  # vitamine D : « Adulte » suit « Enfant », malgré la ligne courte
            "### Enfant\n\nProphylaxie\n\nA.\n\n### Adulte\n\nProphylaxie\n\nB.",
            ["Enfant > Prophylaxie", "Adulte > Prophylaxie"],
        ),
        (  # association : chaque molécule a ses propres interactions
            (
                "## LIEES AU PARACETAMOL\n\n## Associations déconseillées\n\nA\n\n"
                "## LIEES A L'OPIUM\n\n## Associations contre-indiquées\n\nB\n\n"
                "## Associations déconseillées\n\nC"
            ),
            [
                "LIEES AU PARACETAMOL > Associations déconseillées",
                "LIEES A L'OPIUM > Associations contre-indiquées",
                "LIEES A L'OPIUM > Associations déconseillées",
            ],
        ),
    ],
    ids=["ramipril", "vitamine D", "association"],
)
def test_decouper_sujets_retrouve_le_titre_qui_contient_les_autres(
    texte: str, attendu: list[str]
) -> None:
    """Vérifie qu'une dose garde sa maladie, et une interaction sa molécule."""
    assert [" > ".join(sujet.titres) for sujet in decouper_sujets(texte)] == attendu


def test_couper_sujet_laisse_un_sujet_court_entier() -> None:
    """Vérifie qu'un sujet assez court n'est pas modifié."""
    sujet = Sujet(["Allaitement"], ["À éviter.", "Pas de données."])

    assert couper_sujet(sujet, taille_max=5) == [sujet]


def test_couper_sujet_coupe_entre_deux_blocs() -> None:
    """Vérifie la coupe entre paragraphes, avec les titres gardés."""
    sujet = Sujet(["Posologie"], ["un deux trois", "quatre cinq", "six sept huit"])

    assert couper_sujet(sujet, taille_max=5) == [
        Sujet(["Posologie"], ["un deux trois", "quatre cinq"]),
        Sujet(["Posologie"], ["six sept huit"]),
    ]


@pytest.mark.parametrize(
    "annonce", ["Contre-indiqué en cas de :", "Interdit dans les cas suivants."]
)
def test_couper_sujet_repete_l_annonce_d_une_liste(annonce: str) -> None:
    """Vérifie qu'une liste coupée garde la phrase qui lui donne son sens."""
    sujet = Sujet([], [annonce, "- asthme sévère\n- ulcère actif"])

    assert [morceau.blocs for morceau in couper_sujet(sujet, taille_max=5)] == [
        [annonce, "- asthme sévère"],
        [annonce, "- ulcère actif"],
    ]


@pytest.mark.parametrize(
    ("bloc", "attendu"),
    [
        (
            "Affections cardiaques\nRare | Tachycardie\nRare | Palpitations",
            [
                "Affections cardiaques\nRare | Tachycardie",
                "Affections cardiaques\nRare | Palpitations",
            ],
        ),
        (
            "- Reflux :\n  - adulte 20 mg\n  - enfant 10 mg",
            ["- Reflux :\n  - adulte 20 mg", "- Reflux :\n  - enfant 10 mg"],
        ),
    ],
    ids=["tableau", "liste imbriquée"],
)
def test_couper_sujet_repete_le_titre_des_lignes(bloc: str, attendu: list[str]) -> None:
    """Vérifie que les lignes coupées gardent la ligne dont elles dépendent."""
    morceaux = couper_sujet(Sujet([], [bloc]), taille_max=7)

    assert [morceau.blocs for morceau in morceaux] == [[texte] for texte in attendu]
