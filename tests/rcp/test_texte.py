"""Tests de la conversion d'une section en texte."""

from rag_medicaments.rcp.texte import convertir_section


def test_sous_titres_et_paragraphes():
    html = (
        "<h4>Posologie</h4><p><strong>Adulte</strong> : 1 g.</p><p> </p><p>.</p>"
        "<h5>Sujet âgé</h5><p>Réduire la dose.</p>"
    )

    assert convertir_section(html) == (
        "## Posologie\n\nAdulte : 1 g.\n\n### Sujet âgé\n\nRéduire la dose."
    )


def test_liste_imbriquee():
    html = (
        "<ul><li>Reflux :<ul><li>Adulte</li><li>Enfant</li></ul></li>"
        "<li>Ulcère</li></ul>"
    )

    assert convertir_section(html) == ("- Reflux :\n  - Adulte\n  - Enfant\n- Ulcère")


def test_puces_tapees_a_la_main():
    html = (
        "<ul><li>§ Nausées</li><li>· Vertiges</li><li>.</li></ul>"
        "<p>- Toux</p><p>§ Note</p>"
    )

    assert convertir_section(html) == "- Nausées\n- Vertiges\n\n- Toux\n\n§ Note"


def test_tableau_dans_un_conteneur():
    html = (
        "<div><div><table><tr><td>Poids</td><td>Dose</td></tr>"
        "<tr><td>50 kg</td><td>1 g</td></tr></table></div></div><p>Fin.</p>"
    )

    assert convertir_section(html) == "Poids : 50 kg | Dose : 1 g\n\nFin."


def test_entete_dans_un_tableau_separe():
    # Cas de Forxiga : sans rattachement, les fréquences seraient perdues
    html = (
        "<div><table><tr><td>Organe</td><td>Fréquent</td><td>Rare</td></tr></table>"
        "</div><div><table>"
        "<tr><td>Affections cutanées</td><td>Prurit</td><td>Œdème</td></tr>"
        "</table></div>"
    )

    assert convertir_section(html) == (
        "Organe : Affections cutanées | Fréquent : Prurit | Rare : Œdème"
    )


def test_encadre_reste_separe_du_tableau_suivant():
    html = (
        "<table><tr><td>Déconseillé au 1er trimestre</td></tr></table>"
        "<table><tr><td>Dose</td></tr><tr><td>1 g</td></tr></table>"
    )

    assert convertir_section(html).startswith("Déconseillé au 1er trimestre\n\n")
