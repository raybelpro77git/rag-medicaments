import { createTheme } from '@mui/material'

/** Couleurs et police de toute l'interface. */
export const theme = createTheme({
  palette: {
    primary: { main: '#0B5C7A', dark: '#073F54', light: '#E3F0F5' },
    warning: { main: '#FFE9B8', contrastText: '#4A2F00' },
    background: { default: '#F3F6F7', paper: '#FFFFFF' },
    text: { primary: '#14242E', secondary: '#3B4D57' },
    divider: '#C3CFD5',
  },
  shape: { borderRadius: 10 },
  typography: {
    // Police dessinée pour être lisible par tous, même avec une mauvaise vue
    fontFamily: "'Atkinson Hyperlegible Next Variable', system-ui, sans-serif",
    body1: { fontSize: '1.0625rem' },
    h1: { fontSize: 'clamp(2rem, 6vw, 2.875rem)', fontWeight: 700, lineHeight: 1.12 },
    h2: { fontSize: '1.5rem', fontWeight: 700 },
    button: { fontWeight: 700, textTransform: 'none' },
  },
})
