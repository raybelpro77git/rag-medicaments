import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Box,
  Link,
  Typography,
} from '@mui/material'
import type { Passage } from '../api.ts'

interface Props {
  passages: Passage[]
  /** Numéros des passages cités dans la réponse. */
  cites: Set<number>
  /** Numéros des passages dépliés. */
  ouverts: Set<number>
  basculer: (numero: number) => void
}

/** Écrit « 2026-09-21 » en « 21 septembre 2026 ». */
function ecrireDate(date: string): string {
  // Midi évite de changer de jour selon le fuseau horaire du visiteur
  return new Date(`${date}T12:00:00`).toLocaleDateString('fr-FR', { dateStyle: 'long' })
}

/** Les passages lus par le LLM, pour comparer sa réponse au texte officiel. */
export function Passages({ passages, cites, ouverts, basculer }: Props) {
  return (
    <Box component="section">
      <Typography variant="h2" sx={{ mb: 2 }}>
        Les {passages.length} passages lus
      </Typography>

      {passages.map((passage) => {
        // « molécule – médicament > section > titres » : le nom, puis le reste
        const [medicament, ...titres] = passage.contexte.split(' > ')
        const nom = medicament.split(' – ').at(-1)
        const cite = cites.has(passage.numero)

        return (
          <Accordion
            key={passage.numero}
            id={`passage-${passage.numero}`}
            expanded={ouverts.has(passage.numero)}
            onChange={() => basculer(passage.numero)}
            disableGutters
            elevation={0}
            sx={{
              mb: 1.5,
              border: 1,
              borderColor: cite ? 'primary.main' : 'divider',
              borderRadius: 1,
              bgcolor: cite ? 'primary.light' : 'background.paper',
              // Le bandeau du haut ne doit pas cacher le passage qu'on ouvre
              scrollMarginTop: 100,
              '&::before': { display: 'none' },
            }}
          >
            <AccordionSummary
              expandIcon={<Fleche />}
              aria-controls={`texte-${passage.numero}`}
              sx={{ px: 2.5 }}
            >
              <Box>
                {cite && (
                  <Typography
                    sx={{ color: 'primary.main', fontWeight: 600, fontSize: '0.95rem' }}
                  >
                    Cité dans la réponse
                  </Typography>
                )}
                <Typography sx={{ fontWeight: 700 }}>
                  [{passage.numero}] {nom}
                </Typography>
                <Typography sx={{ color: 'text.secondary', fontSize: '1rem' }}>
                  {titres.join(' › ')}
                </Typography>
              </Box>
            </AccordionSummary>

            <AccordionDetails id={`texte-${passage.numero}`} sx={{ px: 2.5, pb: 2.5 }}>
              {/* pre-line garde les retours à la ligne du RCP */}
              <Typography sx={{ whiteSpace: 'pre-line', mb: 1.5 }}>
                {passage.texte}
              </Typography>
              <Box sx={{ display: 'flex', flexWrap: 'wrap', columnGap: 2.5 }}>
                <Link href={passage.url_source} target="_blank" rel="noreferrer">
                  Ouvrir le RCP complet
                </Link>
                {passage.date_notification && (
                  <Typography sx={{ color: 'text.secondary' }}>
                    Version du {ecrireDate(passage.date_notification)}
                  </Typography>
                )}
              </Box>
            </AccordionDetails>
          </Accordion>
        )
      })}
    </Box>
  )
}

/** Flèche qui montre qu'un passage peut s'ouvrir. */
function Fleche() {
  return (
    <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true">
      <path d="m5 7.5 5 5 5-5" fill="none" stroke="currentColor" strokeWidth="2" />
    </svg>
  )
}
