import { Box, Link, Typography } from '@mui/material'
import { decouperLigne, type Morceau } from '../texte.ts'

interface Props {
  reponse: string
  /** Numéros des passages affichés à côté. */
  numeros: number[]
  /** Appelé quand le visiteur clique sur un renvoi, comme [1]. */
  ouvrirPassage: (numero: number) => void
}

/** Texte rédigé par le LLM, avec le gras et des renvois cliquables. */
export function Reponse({ reponse, numeros, ouvrirPassage }: Props) {
  const afficher = (morceau: Morceau, index: number) => {
    if (morceau.type !== 'renvoi') {
      if (morceau.type === 'gras') return <strong key={index}>{morceau.contenu}</strong>
      if (morceau.type === 'italique') return <em key={index}>{morceau.contenu}</em>
      return morceau.contenu
    }

    const { numero } = morceau
    // Le LLM peut citer un passage qui n'existe pas : pas de lien dans ce cas
    if (!numeros.includes(numero)) return `[${numero}]`
    return (
      <Link
        key={index}
        component="button"
        type="button"
        onClick={() => ouvrirPassage(numero)}
        aria-label={`Voir le passage ${numero}`}
        sx={{ font: 'inherit', fontWeight: 700, verticalAlign: 'baseline' }}
      >
        [{numero}]
      </Link>
    )
  }

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5 }}>
      {reponse
        .split('\n')
        .filter((ligne) => ligne.trim())
        .map((ligne, index) => (
          <Typography key={index} sx={{ fontSize: '1.3rem', lineHeight: 1.5 }}>
            {/* Une liste du LLM commence par un tiret : on montre une puce */}
            {decouperLigne(ligne.replace(/^\s*[-*]\s+/, '• ')).map(afficher)}
          </Typography>
        ))}
    </Box>
  )
}
