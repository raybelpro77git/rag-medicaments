"""Texte envoyé au LLM : la consigne, puis les passages et la question."""

from qdrant_client import models

# Consigne envoyée à part, avant le message de l'utilisateur (rôle « system »).
# Une barre oblique inverse en fin de ligne continue la même règle
CONSIGNE_REPONSE = """\
Tu aides un professionnel de santé à trouver une information dans les RCP.
- Réponds seulement à partir des passages fournis, jamais de mémoire.
- Vérifie que le passage parle bien du médicament de la question.
- Si la marque de la question n'est pas dans les passages, mais que sa molécule y est, \
dis-le d'abord, puis réponds en nommant le médicament du passage.
- Si la réponse n'est pas dans les passages, dis-le et ne propose rien d'autre.
- Réponds en une à trois phrases, avec le numéro du passage utilisé, comme [2]."""


def construire_prompt(question: str, passages: list[models.ScoredPoint]) -> str:
    """Assemble les passages et la question en un seul texte pour le LLM.

    Les passages sont numérotés à partir de 1, pour que le LLM puisse citer ceux
    qu'il utilise. La question vient à la fin.

    Args:
        question: Question posée par l'utilisateur.
        passages: Passages renvoyés par trouver_passages, dans le même ordre.

    Returns:
        Le texte complet, par exemple :

        Passages :

        [1] DOLIPRANE > 4.2 Posologie
        8 heures minimum.

        [2] DOLIPRANE > 4.3 Contre-indications
        Insuffisance hépatique sévère.

        Question : Quel délai entre deux prises ?
    """
    blocs: list[str] = []

    blocs.append("Passages :")
    for numero, passage in enumerate(passages, start=1):
        fiche = passage.payload
        contexte = fiche["contexte"]
        texte = fiche["texte"]
        # Le contexte donne le médicament et la section : le LLM peut vérifier la source
        bloc = f"[{numero}] {contexte}\n{texte}"
        blocs.append(bloc)

    blocs.append(f"Question : {question}")

    return "\n\n".join(blocs)
