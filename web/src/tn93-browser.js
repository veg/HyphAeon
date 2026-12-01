/**
 * Browser Web Worker loader for the vendored veg/tn93 WebAssembly build.
 * Provides the exact `pairwiseDistances` hook required by @veg/hyphaeon-js
 * (tn93DistanceMatrix and tn93CrossDistanceMatrix) with SHA-256 verification.
 */

const TOOL_ALPHABET = /[^ACGTUacgtu?\-RYSWKMBDHVNryswkmbdhvn]/g;
const TN93_ARGV = ['-t', '1.0', '-l', '1', '-q'];

let modulePromise = null;
let verifiedRelease = null;

async function sha256Hex(bytes) {
  if (!globalThis.crypto?.subtle) return null;
  const buf = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');
}

async function fetchJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  return res.json();
}

async function fetchBytes(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  return new Uint8Array(await res.arrayBuffer());
}

export async function loadTn93Browser(baseUrl = './tn93/') {
  if (modulePromise) return modulePromise;
  modulePromise = (async () => {
    const manifestUrl = new URL('MANIFEST.json', baseUrl).href;
    const wasmUrl = new URL('tn93.wasm', baseUrl).href;
    const glueUrl = new URL('tn93.mjs', baseUrl).href;

    const [manifest, wasmBytes] = await Promise.all([
      fetchJson(manifestUrl),
      fetchBytes(wasmUrl)
    ]);

    const expectedSha = manifest?.files?.['tn93.wasm']?.sha256;
    if (expectedSha && globalThis.crypto?.subtle) {
      const actualSha = await sha256Hex(wasmBytes);
      if (actualSha && actualSha !== expectedSha) {
        throw new Error(`tn93.wasm SHA-256 mismatch: expected ${expectedSha}, got ${actualSha}`);
      }
    }

    verifiedRelease = `${manifest?.tool || 'tn93'} ${manifest?.version || 'v1.0.17'}`;
    const glueMod = await import(/* @vite-ignore */ glueUrl);
    const factory = glueMod.default || glueMod;

    const instance = await factory({
      noInitialRun: true,
      print: () => {},
      printErr: () => {},
      instantiateWasm: (imports, done) =>
        WebAssembly.instantiate(wasmBytes, imports).then((out) => done(out.instance, out.module))
    });
    return { instance, release: verifiedRelease };
  })();

  try {
    return await modulePromise;
  } catch (err) {
    modulePromise = null;
    throw err;
  }
}

function longestOf(...lists) {
  let longest = 0;
  for (const list of lists) {
    for (const s of list) {
      if (s.length > longest) longest = s.length;
    }
  }
  return longest;
}

function toolFasta(seqs, prefix, longest) {
  let out = '';
  for (let i = 0; i < seqs.length; i++) {
    out += `>${prefix}${i}\n${seqs[i].replace(TOOL_ALPHABET, '?').padEnd(longest, '-')}\n`;
  }
  return out;
}

function runTool(mod, inputs, argv, outPath) {
  for (const [path, contents] of inputs) mod.FS.writeFile(path, contents);
  try {
    const rc = mod.callMain([...TN93_ARGV, '-o', outPath, ...argv]);
    if (rc !== 0 && rc !== undefined) throw new Error(`tn93 exited with code ${rc}`);
    return mod.FS.readFile(outPath, { encoding: 'utf8' });
  } finally {
    for (const p of [...inputs.map(([path]) => path), outPath]) {
      try {
        mod.FS.unlink(p);
      } catch {
        // ignore cleanup misses
      }
    }
  }
}

function* csvPairs(csv) {
  const lines = csv.split('\n');
  for (let r = 1; r < lines.length; r++) {
    const line = lines[r];
    if (!line) continue;
    const parts = line.split(',');
    if (parts.length < 3) continue;
    const i = Number(parts[0].slice(1));
    const j = Number(parts[1].slice(1));
    const d = Number(parts[2]);
    if (Number.isInteger(i) && Number.isInteger(j) && Number.isFinite(d)) {
      yield [i, j, d];
    }
  }
}

export async function createTn93Options(baseUrl) {
  const { instance, release } = await loadTn93Browser(baseUrl);
  let seqId = 0;

  function pairwiseDistances(...args) {
    // Detect square (seqs, taxa, threshold) vs cross (allSeqs, landmarkSeqs, taxaAll, taxaLandmarks, threshold)
    const isCross = args.length >= 4 && Array.isArray(args[1]) && Array.isArray(args[2]);
    const tag = `t${++seqId}`;

    if (!isCross) {
      const seqs = args[0];
      const n = seqs.length;
      const out = new Float64Array(n * n);
      out.fill(NaN);
      for (let i = 0; i < n; i++) out[i * n + i] = 0;
      if (n <= 1) return out;
      const longest = longestOf(seqs);
      const inPath = `/${tag}_in.fa`;
      const outPath = `/${tag}_out.csv`;
      const csv = runTool(instance, [[inPath, toolFasta(seqs, 's', longest)]], [inPath], outPath);
      for (const [i, j, d] of csvPairs(csv)) {
        if (i >= 0 && i < n && j >= 0 && j < n) {
          out[i * n + j] = d;
          out[j * n + i] = d;
        }
      }
      return out;
    } else {
      const allSeqs = args[0];
      const landmarkSeqs = args[1];
      const n = allSeqs.length;
      const m = landmarkSeqs.length;
      const out = new Float64Array(n * m);
      out.fill(NaN);
      if (n === 0 || m === 0) return out;
      const longest = longestOf(allSeqs, landmarkSeqs);
      const inA = `/${tag}_a.fa`;
      const inB = `/${tag}_b.fa`;
      const outPath = `/${tag}_cross.csv`;
      const csv = runTool(
        instance,
        [
          [inA, toolFasta(allSeqs, 'a', longest)],
          [inB, toolFasta(landmarkSeqs, 'b', longest)]
        ],
        ['-s', inB, inA],
        outPath
      );
      for (const [i, j, d] of csvPairs(csv)) {
        if (i >= 0 && i < n && j >= 0 && j < m) {
          out[i * m + j] = d;
        }
      }
      return out;
    }
  }

  return { pairwiseDistances, release };
}
