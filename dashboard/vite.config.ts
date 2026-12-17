import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const apiTarget = 'http://127.0.0.1:8000';
const apiPaths = [
  '/dashboard',
  '/health',
  '/model',
  '/score',
  '/ecl',
  '/policy',
  '/governance',
  '/benchmark',
  '/monitoring',
];

export default defineConfig({
  base: '/app/',
  plugins: [react()],
  server: {
    proxy: Object.fromEntries(apiPaths.map((path) => [path, { target: apiTarget, changeOrigin: true }])),
  },
  build: {
    outDir: 'dist',
    chunkSizeWarningLimit: 4000,
  },
});
