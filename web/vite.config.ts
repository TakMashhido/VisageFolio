import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: '../src/visagefolio/ui', emptyOutDir: true, target: 'es2023',
    // The oldest browsers with light-dark(). Aiming lower rewrites it to follow the system only, which breaks the theme switch.
    cssTarget: ['chrome123', 'firefox120', 'safari17.5'],
  },
  server: { proxy: { '/api': 'http://127.0.0.1:8765' } },
})
