/** Un passage de RCP lu par le système. Mêmes champs que PassageCite, côté Python. */
export interface Passage {
  numero: number
  contexte: string
  texte: string
  /** Date au format AAAA-MM-JJ, ou null si elle manque. */
  date_notification: string | null
  url_source: string
}

/** Une réponse du système, avec les passages qui permettent de la vérifier. */
export interface Resultat {
  reponse: string
  passages: Passage[]
}

/** Ce que l'API renvoie. Mêmes champs que ReponseQuestion, côté Python. */
export interface ReponseApi extends Resultat {
  questions_restantes: number
}

const ERREUR_INCONNUE = 'Une erreur est survenue. Réessayez dans un instant.'

/**
 * Envoie une question à l'API.
 *
 * @throws Error avec un message à montrer tel quel au visiteur.
 */
export async function poserQuestion(question: string): Promise<ReponseApi> {
  let reponse: Response

  try {
    reponse = await fetch('/questions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    })
  } catch {
    throw new Error('Le serveur ne répond pas. Vérifiez votre connexion.')
  }

  if (!reponse.ok) {
    throw new Error(await lireErreur(reponse))
  }

  return reponse.json()
}

/** Récupère le message de l'API, par exemple « La démo est en pause. ». */
async function lireErreur(reponse: Response): Promise<string> {
  try {
    const { detail } = await reponse.json()
    // Pour une question mal formée, FastAPI renvoie une liste technique et non
    // une phrase
    return typeof detail === 'string' ? detail : ERREUR_INCONNUE
  } catch {
    // Une panne du serveur renvoie parfois autre chose que du JSON
    return ERREUR_INCONNUE
  }
}
