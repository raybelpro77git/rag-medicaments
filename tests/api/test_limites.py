"""Tests des limites de la démo."""

from datetime import date

import pytest

from rag_medicaments.api.limites import (
    DemoEnPause,
    LimiteAtteinte,
    Limites,
    lire_limites,
)


def test_compter_refuse_apres_la_derniere_question_permise():
    limites = Limites(par_visiteur=2)

    assert limites.compter("alice") == 1
    assert limites.compter("alice") == 0
    with pytest.raises(LimiteAtteinte, match="limite de 2"):
        limites.compter("alice")


def test_compter_separe_les_visiteurs():
    """La limite d'Alice ne bloque pas Bob."""
    limites = Limites(par_visiteur=1)

    limites.compter("alice")

    assert limites.compter("bob") == 0


def test_compter_limite_toute_la_demo():
    """Changer d'adresse internet ne suffit pas pour poser plus de questions."""
    limites = Limites(par_visiteur=10, par_jour=2)

    # Bob a encore 9 questions, mais la démo n'en accepte plus
    assert limites.compter("alice") == 1
    assert limites.compter("bob") == 0
    with pytest.raises(LimiteAtteinte, match="limite du jour"):
        limites.compter("carole")


def test_compter_ne_compte_pas_une_question_refusee():
    """Insister ne doit pas user la limite des autres visiteurs."""
    limites = Limites(par_visiteur=1, par_jour=2)
    limites.compter("alice")
    for _ in range(5):
        with pytest.raises(LimiteAtteinte):
            limites.compter("alice")

    assert limites.compter("bob") == 0


def test_compter_repart_a_zero_le_lendemain():
    jours = [date(2026, 12, 29)]
    limites = Limites(par_visiteur=1, jour_actuel=lambda: jours[-1])
    limites.compter("alice")

    jours.append(date(2026, 12, 30))

    assert limites.compter("alice") == 0


def test_compter_refuse_tout_si_la_demo_est_en_pause():
    with pytest.raises(DemoEnPause):
        Limites(active=False).compter("alice")


def test_lire_limites_utilise_les_variables(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QUESTIONS_PAR_VISITEUR", "5")
    monkeypatch.setenv("QUESTIONS_PAR_JOUR", "3")

    assert lire_limites().compter("alice") == 2


def test_lire_limites_peut_couper_la_demo(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEMO_ACTIVE", "non")

    with pytest.raises(DemoEnPause):
        lire_limites().compter("alice")


def test_lire_limites_refuse_une_valeur_inconnue(monkeypatch: pytest.MonkeyPatch):
    """« Non » avec une majuscule ne doit pas laisser la démo allumée."""
    monkeypatch.setenv("DEMO_ACTIVE", "Non")

    with pytest.raises(ValueError, match="DEMO_ACTIVE"):
        lire_limites()
