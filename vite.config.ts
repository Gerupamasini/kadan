import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  build: {
    target: 'es2020',
    chunkSizeWarningLimit: 800,
    assetsInlineLimit: 0,
  },
  server: { host: true },
});
