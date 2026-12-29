import { Box } from '@mui/material'

/** Bandeau toujours visible : la démo ne remplace pas un professionnel. */
export function Avertissement() {
  return (
    <Box
      role="note"
      sx={{
        position: 'sticky',
        top: 0,
        zIndex: 1,
        px: 3,
        py: 1.5,
        textAlign: 'center',
        bgcolor: 'warning.main',
        color: 'warning.contrastText',
        fontSize: '1rem',
      }}
    >
      <strong>Outil de démonstration.</strong> Les réponses peuvent être fausses.
      Vérifiez toujours dans le RCP avant toute décision médicale.
    </Box>
  )
}
