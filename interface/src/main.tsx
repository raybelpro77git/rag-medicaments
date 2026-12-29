import '@fontsource-variable/atkinson-hyperlegible-next'
import { CssBaseline, ThemeProvider } from '@mui/material'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App.tsx'
import { theme } from './theme.ts'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ThemeProvider theme={theme}>
      {/* Efface les styles par défaut du navigateur */}
      <CssBaseline />
      <App />
    </ThemeProvider>
  </StrictMode>,
)
