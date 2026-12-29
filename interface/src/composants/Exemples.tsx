import { Box, ButtonBase, Typography } from '@mui/material'
import type { Resultat } from '../api.ts'
import exemples from '../exemples.json'

/** Une question dont la réponse est déjà enregistrée. */
export interface Exemple extends Resultat {
  theme: string
  question: string
}

interface Props {
  choisir: (exemple: Exemple) => void
}

/** Questions déjà préparées : elles s'affichent sans appeler le LLM. */
export function Exemples({ choisir }: Props) {
  return (
    <Box component="section">
      <Typography component="h2" sx={{ fontWeight: 700, mb: 1.75 }}>
        Exemples déjà préparés
      </Typography>
      <Box
        sx={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(300px, 100%), 1fr))',
          gap: 1.5,
        }}
      >
        {exemples.map((exemple) => (
          <ButtonBase
            key={exemple.question}
            onClick={() => choisir(exemple)}
            sx={{
              flexDirection: 'column',
              alignItems: 'flex-start',
              textAlign: 'left',
              px: 2.25,
              py: 1.75,
              border: 1,
              borderColor: 'divider',
              borderRadius: 1,
              bgcolor: 'background.paper',
              '&:hover, &:focus-visible': { borderColor: 'primary.main' },
            }}
          >
            <Typography sx={{ color: 'primary.main', fontWeight: 600, fontSize: '0.95rem' }}>
              {exemple.theme}
            </Typography>
            <Typography>{exemple.question}</Typography>
          </ButtonBase>
        ))}
      </Box>
    </Box>
  )
}
