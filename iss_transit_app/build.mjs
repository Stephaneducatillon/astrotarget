// Construit www/app.js à partir de src/ et copie les fichiers de Leaflet.
import { build } from 'esbuild';
import { cpSync, mkdirSync } from 'node:fs';

await build({
  entryPoints: ['src/main.js'],
  bundle: true,
  minify: true,
  format: 'iife',
  target: ['chrome80'],
  outfile: 'www/app.js',
  legalComments: 'none',
  logLevel: 'info',
});
mkdirSync('www/leaflet', { recursive: true });
cpSync('node_modules/leaflet/dist/leaflet.css', 'www/leaflet/leaflet.css');
cpSync('node_modules/leaflet/dist/images', 'www/leaflet/images', { recursive: true });
