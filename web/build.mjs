import { build } from 'esbuild';
import { copyFileSync, mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, '..');
const docsDir = join(repoRoot, 'docs');
const ortDest = join(docsDir, 'ort');
const tn93Dest = join(docsDir, 'tn93');
const ortSrc = join(__dirname, 'node_modules', 'onnxruntime-web', 'dist');

mkdirSync(ortDest, { recursive: true });
mkdirSync(join(docsDir, 'assets'), { recursive: true });

// 1. Copy ORT WASM runtime assets (self-hosted, zero CDN dependency)
for (const fname of ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) {
  const src = join(ortSrc, fname);
  if (!existsSync(src)) {
    throw new Error(`Missing ORT asset: ${src}`);
  }
  copyFileSync(src, join(ortDest, fname));
}

// 2. Wrap vendored veg/tn93 CommonJS glue as an ES module (docs/tn93/tn93.mjs)
const tn93CjsPath = join(tn93Dest, 'tn93.cjs');
if (!existsSync(tn93CjsPath)) {
  throw new Error(`Missing vendored tn93.cjs at ${tn93CjsPath}`);
}
const tn93Cjs = readFileSync(tn93CjsPath, 'utf8');
const tn93Mjs = `// Auto-generated ES module wrapper around vendored veg/tn93 Emscripten build.\n` +
  `const module = { exports: {} };\n` +
  `const exports = module.exports;\n` +
  `${tn93Cjs}\n` +
  `export default module.exports;\n`;
writeFileSync(join(tn93Dest, 'tn93.mjs'), tn93Mjs, 'utf8');

// 3. Bundle Web Worker (worker.js) with @veg/hyphaeon-js + onnxruntime-web/wasm
await build({
  entryPoints: [join(__dirname, 'src', 'worker.js')],
  outfile: join(docsDir, 'worker.js'),
  bundle: true,
  format: 'esm',
  platform: 'browser',
  target: ['es2022'],
  minify: true,
  sourcemap: false,
  define: {
    'process.env.NODE_ENV': '"production"'
  }
});

// 4. Bundle main UI app (assets/app.js)
await build({
  entryPoints: [join(__dirname, 'src', 'app.js')],
  outfile: join(docsDir, 'assets', 'app.js'),
  bundle: true,
  format: 'esm',
  platform: 'browser',
  target: ['es2022'],
  minify: true,
  sourcemap: false
});

console.log('[build] Bundled docs/worker.js, docs/assets/app.js, docs/ort/*, docs/tn93/tn93.mjs');
