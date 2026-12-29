import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // Pendant le développement, la page et l'API sont sur deux ports différents.
    // Vite transmet les questions à l'API, comme si tout était au même endroit
    proxy: { '/questions': 'http://127.0.0.1:8000' },
  },
})
