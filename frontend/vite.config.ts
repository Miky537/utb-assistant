import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import path from 'node:path'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    port: 5173,
    strictPort: false,
    open: false,
    // Proxy backend paths to production VM during dev — avoids CORS, lets you iterate
    // on UI against the real /chat NDJSON stream. Override with VITE_API_BASE if needed.
    proxy: {
      '/chat':    { target: process.env.VITE_API_BASE || 'https://146-148-4-170.nip.io', changeOrigin: true, secure: false },
      '/healthz': { target: process.env.VITE_API_BASE || 'https://146-148-4-170.nip.io', changeOrigin: true, secure: false },
      '/readyz':  { target: process.env.VITE_API_BASE || 'https://146-148-4-170.nip.io', changeOrigin: true, secure: false },
    },
  },
})
