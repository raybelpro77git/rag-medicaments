"""Limites de la démo en ligne, pour que son coût reste maîtrisé."""

import os
from collections import Counter
from collections.abc import Callable
from datetime import UTC, date, datetime
from threading import Lock

QUESTIONS_PAR_VISITEUR = 10

# Tous visiteurs confondus : une personne qui change d'adresse internet passe la
# première limite, mais pas celle-ci
QUESTIONS_PAR_JOUR = 200


class DemoEnPause(Exception):
    """L'interrupteur de la démo est coupé."""


class LimiteAtteinte(Exception):
    """Trop de questions ont été posées aujourd'hui."""


def lire_jour() -> date:
    """Donne la date du jour, à la même heure partout : celle de Greenwich."""
    return datetime.now(UTC).date()


class Limites:
    """Compte les questions du jour et refuse celles qui dépassent.

    Les compteurs sont en mémoire : ils repartent à zéro si l'API redémarre. Le
    plafond de dépenses fixé chez Mistral reste la dernière protection.
    """

    def __init__(
        self,
        par_visiteur: int = QUESTIONS_PAR_VISITEUR,
        par_jour: int = QUESTIONS_PAR_JOUR,
        active: bool = True,
        jour_actuel: Callable[[], date] = lire_jour,
    ) -> None:
        """Prépare des compteurs vides.

        Args:
            par_visiteur: Questions permises par jour à un même visiteur.
            par_jour: Questions permises par jour à toute la démo.
            active: L'interrupteur. Faux : toutes les questions sont refusées.
            jour_actuel: Fonction qui donne la date. Les tests en donnent une
                autre, pour changer de jour sans attendre.
        """
        self._par_visiteur = par_visiteur
        self._par_jour = par_jour
        self._active = active
        self._jour_actuel = jour_actuel
        self._jour = jour_actuel()
        self._questions: Counter[str] = Counter()
        # Deux questions qui arrivent ensemble ne doivent pas être comptées une fois
        self._verrou = Lock()

    def compter(self, visiteur: str) -> int:
        """Accepte une question et la compte, ou la refuse.

        Args:
            visiteur: Adresse internet du visiteur.

        Returns:
            Le nombre de questions qu'il peut encore poser aujourd'hui.

        Raises:
            DemoEnPause: Si l'interrupteur est coupé.
            LimiteAtteinte: Si le visiteur ou la démo a atteint sa limite.
        """
        if not self._active:
            raise DemoEnPause("La démo est en pause.")

        with self._verrou:
            jour = self._jour_actuel()
            if jour != self._jour:
                self._jour = jour
                self._questions.clear()

            if self._questions[visiteur] >= self._par_visiteur:
                raise LimiteAtteinte(
                    f"Vous avez atteint la limite de {self._par_visiteur} questions "
                    "par jour."
                )
            if self._questions.total() >= self._par_jour:
                raise LimiteAtteinte("La démo a atteint sa limite du jour.")

            self._questions[visiteur] += 1
            restantes_visiteur = self._par_visiteur - self._questions[visiteur]
            restantes_demo = self._par_jour - self._questions.total()

        return min(restantes_visiteur, restantes_demo)


def lire_limites() -> Limites:
    """Crée les limites à partir des variables d'environnement.

    - DEMO_ACTIVE : « oui » ou « non »
    - QUESTIONS_PAR_VISITEUR et QUESTIONS_PAR_JOUR : des nombres

    Returns:
        Les limites, avec les valeurs par défaut pour ce qui n'est pas réglé.

    Raises:
        ValueError: Si une valeur n'est pas comprise.
    """
    active = os.environ.get("DEMO_ACTIVE", "oui")

    # Une faute de frappe ne doit pas laisser la démo allumée sans prévenir
    if active not in ("oui", "non"):
        raise ValueError(f"DEMO_ACTIVE doit être « oui » ou « non », pas « {active} »")

    return Limites(
        par_visiteur=int(
            os.environ.get("QUESTIONS_PAR_VISITEUR", QUESTIONS_PAR_VISITEUR)
        ),
        par_jour=int(os.environ.get("QUESTIONS_PAR_JOUR", QUESTIONS_PAR_JOUR)),
        active=active == "oui",
    )
