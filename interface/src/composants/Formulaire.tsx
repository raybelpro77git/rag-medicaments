import { Box, Button, InputLabel, OutlinedInput, Typography } from '@mui/material'
import type { SubmitEvent } from 'react'

// Même limite que LONGUEUR_MAX_QUESTION, côté Python
const LONGUEUR_MAX = 500

interface Props {
  question: string
  /** Vrai pendant que le système prépare une réponse. */
  enAttente: boolean
  /** Inconnu tant que le visiteur n'a rien demandé. */
  questionsRestantes: number | null
  changer: (question: string) => void
  envoyer: () => void
}

/** Champ de question et bouton « Chercher ». */
export function Formulaire({
  question,
  enAttente,
  questionsRestantes,
  changer,
  envoyer,
}: Props) {
  const soumettre = (evenement: SubmitEvent) => {
    // Sans cette ligne, le navigateur rechargerait la page
    evenement.preventDefault()
    envoyer()
  }

  return (
    <Box
      component="form"
      onSubmit={soumettre}
      sx={{ display: 'flex', flexDirection: 'column', gap: 1.25 }}
    >
      <InputLabel htmlFor="question" sx={{ fontWeight: 600, color: 'text.primary' }}>
        Votre question
      </InputLabel>
      <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1.5 }}>
        <OutlinedInput
          id="question"
          value={question}
          onChange={(evenement) => changer(evenement.target.value)}
          placeholder="Exemple : Quel délai entre deux prises de Doliprane ?"
          inputProps={{ maxLength: LONGUEUR_MAX }}
          sx={{
            flex: '1 1 260px',
            bgcolor: 'background.paper',
            // Gris assez foncé pour rester lisible
            '& input::placeholder': { color: 'text.secondary', opacity: 0.9 },
          }}
        />
        <Button
          type="submit"
          variant="contained"
          disableElevation
          disabled={enAttente || !question.trim()}
          sx={{ px: 3.5, minHeight: 56, fontSize: '1.125rem' }}
        >
          {enAttente ? 'Recherche…' : 'Chercher'}
        </Button>
      </Box>
      {questionsRestantes !== null && (
        <Typography sx={{ color: 'text.secondary' }}>
          {questionsRestantes > 1
            ? `Il vous reste ${questionsRestantes} questions aujourd'hui.`
            : questionsRestantes === 1
              ? "Il vous reste 1 question aujourd'hui."
              : "Vous n'avez plus de question pour aujourd'hui."}
        </Typography>
      )}
    </Box>
  )
}
