/** Un morceau de la réponse du LLM : du texte simple, du gras ou un renvoi [1]. */
export type Morceau =
  | { type: 'texte' | 'gras' | 'italique'; contenu: string }
  | { type: 'renvoi'; numero: number }

// Dans l'ordre : **gras**, *italique*, puis [1], [1, 3] ou [1-5]
const MOTIF = /\*\*(.+?)\*\*|\*([^*\n]+?)\*|\[(\d+(?:\s*[,-]\s*\d+)*)\]/g

/**
 * Découpe une ligne écrite par le LLM, qui utilise quelques signes de Markdown.
 *
 * On fabrique des morceaux de texte, jamais du HTML : une réponse piégée ne peut
 * donc pas exécuter de code dans la page.
 */
export function decouperLigne(ligne: string): Morceau[] {
  const morceaux: Morceau[] = []
  let position = 0

  const ajouterTexte = (contenu: string) => {
    if (contenu) morceaux.push({ type: 'texte', contenu })
  }

  for (const trouve of ligne.matchAll(MOTIF)) {
    ajouterTexte(ligne.slice(position, trouve.index))
    const [entier, gras, italique, numeros] = trouve

    if (gras !== undefined) {
      morceaux.push(...marquer(gras, 'gras'))
    } else if (italique !== undefined) {
      morceaux.push(...marquer(italique, 'italique'))
    } else {
      for (const numero of lireNumeros(numeros)) {
        morceaux.push({ type: 'renvoi', numero })
      }
    }
    position = trouve.index + entier.length
  }

  ajouterTexte(ligne.slice(position))
  return morceaux
}

/** Met en gras ou en italique, sauf les renvois : « **[1]** » reste cliquable. */
function marquer(contenu: string, type: 'gras' | 'italique'): Morceau[] {
  return decouperLigne(contenu).map((morceau) =>
    morceau.type === 'texte' ? { type, contenu: morceau.contenu } : morceau,
  )
}

/** Transforme « 1, 3 » en [1, 3] et « 1-3 » en [1, 2, 3]. */
function lireNumeros(texte: string): number[] {
  return texte.split(',').flatMap((partie) => {
    const [debut, fin = debut] = partie.split('-').map(Number)
    // Une plage absurde, comme [1-9999], ne doit pas bloquer la page
    if (fin < debut || fin - debut > 10) return [debut, fin]
    return Array.from({ length: fin - debut + 1 }, (_, i) => debut + i)
  })
}

/** Donne les numéros des passages cités dans toute la réponse. */
export function trouverRenvois(reponse: string): Set<number> {
  const numeros = reponse
    .split('\n')
    .flatMap(decouperLigne)
    .flatMap((morceau) => (morceau.type === 'renvoi' ? [morceau.numero] : []))
  return new Set(numeros)
}
