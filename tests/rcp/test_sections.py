"""Tests du découpage des RCP en sections."""

import pandas as pd

from rag_medicaments.rcp.sections import Section, decouper_sections, trouver_incomplets

# Mini-RCP avec les particularités vues dans les vrais fichiers
HTML = (
    '<h2 id="RcpTitre">RÉSUMÉ DES CARACTÉRISTIQUES DU PRODUIT</h2>'
    "<p>Texte avant la première section</p>"
    '<h2 id="RcpDonneesCliniques">4. DONNEES CLINIQUES</h2>'
    '<h3 id="RcpContreindications">4.3. <span>Contre-indications</span></h3>'
    "<p>Insuffisance hépatique.</p><h4>Enfant</h4><ul><li>Moins de 6 ans</li></ul>"
    # Pas d'identifiant et pas de point après le numéro
    "<h3>4.5 Interactions</h3><p>Aucune connue.</p>"
    '<h2 id="RcpDateRevision">10. DATE DE MISE A JOUR DU TEXTE</h2><p>2026</p>'
    "<h2>ANNEXE II</h2><p>Fabricant</p>"
)


def test_decouper_sections_numero_titre_et_contenu() -> None:
    """Vérifie le découpage, avec ou sans identifiant HTML."""
    sections = decouper_sections(HTML)

    assert sections == [
        Section(
            "4.3",
            "Contre-indications",
            "<p>Insuffisance hépatique.</p><h4>Enfant</h4>"
            "<ul><li>Moins de 6 ans</li></ul>",
        ),
        Section("4.5", "Interactions", "<p>Aucune connue.</p>"),
        Section("10", "DATE DE MISE A JOUR DU TEXTE", "<p>2026</p>"),
    ]


def test_decouper_sections_ignore_le_texte_hors_section() -> None:
    """Vérifie que le début du document et les annexes sont écartés."""
    texte = "".join(section.html for section in decouper_sections(HTML))

    assert "avant la première section" not in texte
    assert "Fabricant" not in texte


def test_trouver_incomplets_repere_une_section_vide() -> None:
    """Vérifie qu'un titre sans texte compte comme une section manquante."""
    complet = "".join(
        f"<h3>{numero}. Titre</h3><p>Texte</p>"
        for numero in ("4.2", "4.3", "4.5", "4.6", "4.8")
    )
    # Le titre 4.3 est présent, mais son texte a disparu ou se réduit à un point
    section = "<h3>4.3. Titre</h3><p>Texte</p>"
    vide = complet.replace(section, "<h3>4.3. Titre</h3>")
    point = complet.replace(section, "<h3>4.3. Titre</h3><ul><li>.</li></ul>")
    rcp = pd.DataFrame(
        {
            "code_cis": ["00000001", "00000002", "00000003"],
            "html": [complet, vide, point],
        }
    )

    assert trouver_incomplets(rcp) == {"00000002", "00000003"}
