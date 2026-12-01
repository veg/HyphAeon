/**
 * HyphAeon Workbench — Dedicated Web Worker Compute Engine
 *
 * Runs 100% client-side inside a Web Worker over:
 *   - @veg/hyphaeon-js (parity-tested reference algorithms from veg/HyphAeon phase-5g)
 *   - onnxruntime-web/wasm (self-hosted ./ort/ single-threaded SIMD WASM)
 *   - veg/tn93 compiled WebAssembly (self-hosted ./tn93/ for tree-free alignments)
 *
 * Architecture:
 *   1. ONE cached ONNX forward pass yields lrt [L], mean_root_attns [L, N], root_repr [L, 384].
 *   2. Parameter tuning (`recompute`) re-evaluates MEME/QC gates, Epistasis/Sectors,
 *      Phenotype/PhyloWAS, and Temporal Wave Dynamics in-memory (<50 ms) with exact
 *      per-site delta tracking vs. pack defaults.
 *   3. On-demand Digital DMS (ESSM) and Counterfactual Attribution run targeted
 *      perturbations through the live cached ONNX session.
 */

import * as ort from 'onnxruntime-web/wasm';
import {
  AA_LIST,
  AA_VALID_BELOW,
  CODON_LIST,
  CODON_VALID_BELOW,
  GENETIC_CODE,
  MDS_COMPONENTS,
  PRESETS,
  attributeSelection,
  auditPatch,
  batchSizeFor,
  benjaminiHochberg,
  bustedHeadFields,
  bustedStatistics,
  classifyTemporalSites,
  computeBranchCoselectionNetwork,
  computeTransformerAttributions,
  confirmSweeps,
  consensusCodons,
  diagnose,
  directionalAttribution,
  extractDate,
  extractEpistaticSectorsTse,
  extractTree,
  fpcaShapeGate,
  inferRootSequence,
  loadAlignmentAndTree,
  nadarayaWatsonWeights,
  parseAlignmentSequences,
  parseHeaderDate,
  pvalsFromLrtMeme,
  pvalsFromLrtSelfLiang,
  resolveEnergyFloors,
  resolvePhenotypeVector,
  resolveTemporalBandwidth,
  resolveTemporalRegime,
  runInsilicoSelectionDms,
  runPhenotypeAssociation,
  scanHypergeometricPatches,
  smoothTrajectories,
  stageOneMask,
  sweepMetric,
  taxonMajorWeights,
  temporalMutationLabels,
  temporalNullDraws,
  temporalPermPValues,
  temporalPermStat,
  temporalTimeGrid,
  temporalTrajectoryStatistics,
  temporalWaveDecomposition
} from '../vendor/hyphaeon-js/src/index.js';
import { createTn93Options } from './tn93-browser.js';

const BASE_URL = new URL('./', self.location.href).href;
const MODELS_BASE = new URL('./models/', BASE_URL).href;
const ORT_BASE = new URL('./ort/', BASE_URL).href;
const TN93_BASE = new URL('./tn93/', BASE_URL).href;

ort.env.wasm.wasmPaths = ORT_BASE;
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

let manifestCache = null;
const sessionCache = new Map();
let tn93Cache = null;

/** Cached active dataset state inside Worker for zero-reload recompute */
let state = {
  packId: null,
  alignmentName: null,
  treeName: null,
  modelVariant: 'general',
  maxSpecies: 256,
  rawTaxaCount: 0,
  downsampled: false,
  duplicatesCollapsed: 0,
  modelSha256: null,
  modelVerified: false,
  tn93Used: false,
  tn93Release: null,
  alignmentText: null,
  treeText: null,
  loaded: null,
  treeObj: null,
  diagnostics: [],
  lrt: null,            // Float32Array [L]
  meanAttns: null,      // Float32Array [L * N]
  rootRepr: null,       // Float32Array [L * 384]
  bustedHead: null,     // decoded bustedHeadFields or null
  attributions: null,   // computeTransformerAttributions result
  siteSummary: null,    // static per-site AA diversity / consensus / top taxa
  datesMeta: null,      // parsed taxon dates if present
  defaultParams: null,
  defaultVerdicts: null, // Array<string> of length L for delta tracking
  dmsCache: new Map(),  // site (1-based) -> PlasticityRecord
  cfCache: new Map(),   // site (1-based) -> counterfactual attribution
  inferElapsedMs: 0
};

export const DEFAULT_PARAMS = Object.freeze({
  alphaMeme: 0.05,
  qFdr: 0.10,
  lrtMin: 3.0,
  patchPThresh: 0.01,
  patchMinK: 3,
  patchMaxSpan: 35,
  minSim: 0.30,
  minShared: 2,
  minCesi: 2.0,
  maxEdgeFdr: 0.05,
  minCliqueSize: 3,
  minCoherence: 0.50,
  nPermutations: 1000,
  phenoPreset: '',
  phenoForeground: '',
  phenoAlpha: 0.05,
  phenoPermulations: 0,
  temporalSweepMode: 'auto',
  temporalBandwidth: 0, // 0 => auto
  temporalPermAlpha: 0.05,
  temporalMinR2: 0.35,
  temporalPerms: 200
});

function postProgress(reqId, stage, done, total, message) {
  self.postMessage({ type: 'progress', reqId, stage, done, total, message });
}

async function sha256Hex(bytes) {
  if (!globalThis.crypto?.subtle) return null;
  const buf = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');
}

async function getManifest() {
  if (manifestCache) return manifestCache;
  const res = await fetch(new URL('manifest.json', MODELS_BASE).href);
  if (!res.ok) throw new Error(`Failed to fetch models/manifest.json (HTTP ${res.status})`);
  manifestCache = await res.json();
  return manifestCache;
}

async function getOnnxSession(kind, variant, reqId) {
  const key = kind === 'busted_head' ? 'busted_head' : `backbone:${variant}`;
  if (sessionCache.has(key)) return sessionCache.get(key);

  const manifest = await getManifest();
  const vInfo = manifest.variants?.[variant] || manifest.variants?.general;
  const fileName = kind === 'busted_head' ? 'busted_head.onnx' : `${variant}.onnx`;
  const expectedSha = kind === 'busted_head' ? vInfo?.busted_head_onnx_sha256 : vInfo?.onnx_sha256;
  const url = new URL(fileName, MODELS_BASE).href;

  postProgress(reqId, 'model', 0, 1, `Loading ${fileName} (client-side ONNX WASM)...`);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${fileName} (HTTP ${res.status})`);
  const bytes = new Uint8Array(await res.arrayBuffer());

  let actualSha = null;
  let verified = false;
  if (expectedSha && globalThis.crypto?.subtle) {
    actualSha = await sha256Hex(bytes);
    if (actualSha && actualSha !== expectedSha) {
      throw new Error(`SHA-256 verification failed for ${fileName}: expected ${expectedSha}, got ${actualSha}`);
    }
    verified = Boolean(actualSha);
  }

  postProgress(reqId, 'model', 0.6, 1, `Initializing ONNX WASM session for ${fileName}...`);
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all'
  });

  const handle = { session, fileName, sha256: actualSha || expectedSha || null, verified, bytes: bytes.byteLength };
  sessionCache.set(key, handle);
  postProgress(reqId, 'model', 1, 1, `${fileName} ready (${(bytes.byteLength / 1e6).toFixed(1)} MB)`);
  return handle;
}

async function getTn93(reqId) {
  if (tn93Cache) return tn93Cache;
  postProgress(reqId, 'tn93', 0, 1, 'Loading veg/tn93 WebAssembly distance engine...');
  tn93Cache = await createTn93Options(TN93_BASE);
  postProgress(reqId, 'tn93', 1, 1, `${tn93Cache.release} WASM ready`);
  return tn93Cache;
}

/**
 * Build ONNX feeds for an arbitrary list of site indices (or custom c/a batches).
 */
/**
 * Arena-safe batch size for 32-bit browser ONNX WASM (~930 B/pair per site in ORT arena).
 * Keeps peak transient working set safely under ~320 MB even at N = 512–768.
 */
function safeBrowserBatchSize(N, maxBatch = 24) {
  const nSafe = Math.max(1, N);
  const byArena = Math.max(1, Math.floor(320e6 / (930 * nSafe * nSafe)));
  const byTensor = batchSizeFor(nSafe, 32 * 1024 * 1024);
  return Math.max(1, Math.min(maxBatch, byArena, byTensor));
}

function buildFeedsForIndices(loaded, indices) {
  const { c, a, d, z, N } = loaded;
  const b = indices.length;
  const codons = new BigInt64Array(b * N);
  const aas = new BigInt64Array(b * N);
  const distData = new Float32Array(b * N * N);
  const mdsData = new Float32Array(b * N * MDS_COMPONENTS);
  for (let i = 0; i < b; i++) {
    const s = indices[i];
    const srcOff = s * N;
    const dstOff = i * N;
    for (let j = 0; j < N; j++) {
      codons[dstOff + j] = BigInt(c[srcOff + j]);
      aas[dstOff + j] = BigInt(a[srcOff + j]);
    }
    distData.set(d, i * N * N);
    mdsData.set(z, i * N * MDS_COMPONENTS);
  }
  return {
    msa_codons: new ort.Tensor('int64', codons, [b, N, 1]),
    msa_aas: new ort.Tensor('int64', aas, [b, N, 1]),
    dist_matrix: new ort.Tensor('float32', distData, [b, N, N]),
    mds_coords: new ort.Tensor('float32', mdsData, [b, N, MDS_COMPONENTS])
  };
}

function buildFeedsFromRawBatch(cArr, aArr, d, z, b, N) {
  const codons = new BigInt64Array(b * N);
  const aas = new BigInt64Array(b * N);
  for (let k = 0; k < b * N; k++) {
    codons[k] = BigInt(cArr[k]);
    aas[k] = BigInt(aArr[k]);
  }
  const distData = new Float32Array(b * N * N);
  const mdsData = new Float32Array(b * N * MDS_COMPONENTS);
  for (let i = 0; i < b; i++) {
    distData.set(d, i * N * N);
    mdsData.set(z, i * N * MDS_COMPONENTS);
  }
  return {
    msa_codons: new ort.Tensor('int64', codons, [b, N, 1]),
    msa_aas: new ort.Tensor('int64', aas, [b, N, 1]),
    dist_matrix: new ort.Tensor('float32', distData, [b, N, N]),
    mds_coords: new ort.Tensor('float32', mdsData, [b, N, MDS_COMPONENTS])
  };
}

/**
 * Precompute per-site static amino-acid summary, Shannon entropy, consensus AA,
 * top driving taxa (by root attention weight), and non-consensus taxa counts.
 */
function buildSiteStaticSummary(loaded, meanAttns) {
  const { c, a, L, N, taxa, invariable } = loaded;
  const out = new Array(L);
  const aaCounts = new Int32Array(21);

  for (let s = 0; s < L; s++) {
    aaCounts.fill(0);
    const base = s * N;
    let validN = 0;
    let gapN = 0;
    for (let i = 0; i < N; i++) {
      const tok = a[base + i];
      if (tok >= 0 && tok < AA_VALID_BELOW) {
        aaCounts[tok]++;
        validN++;
      } else {
        gapN++;
      }
    }
    let consensusIdx = -1;
    let consensusCount = 0;
    let distinctAas = 0;
    let entropy = 0;
    const aaDist = [];
    for (let k = 0; k < AA_VALID_BELOW; k++) {
      const cnt = aaCounts[k];
      if (cnt > 0) {
        distinctAas++;
        const p = cnt / validN;
        entropy -= p * Math.log2(p);
        aaDist.push({ aa: AA_LIST[k], count: cnt, frac: p });
        if (cnt > consensusCount) {
          consensusCount = cnt;
          consensusIdx = k;
        }
      }
    }
    aaDist.sort((x, y) => y.count - x.count || x.aa.localeCompare(y.aa));
    const consensusAa = consensusIdx >= 0 ? AA_LIST[consensusIdx] : '-';
    const nonConsCount = Math.max(0, validN - consensusCount);
    const altAas = aaDist.slice(1, 4).map((x) => x.aa);

    // Attention profile over taxa for this site
    let maxAttn = 0;
    let attnEntropy = 0;
    let sumAttn = 0;
    const taxonScores = [];
    for (let i = 0; i < N; i++) {
      const w = meanAttns[base + i] || 0;
      sumAttn += w;
      if (w > maxAttn) maxAttn = w;
      const tok = a[base + i];
      const aa = tok >= 0 && tok < AA_VALID_BELOW ? AA_LIST[tok] : '-';
      const ctok = c[base + i];
      const codon = ctok >= 0 && ctok < CODON_VALID_BELOW ? CODON_LIST[ctok] : '---';
      taxonScores.push({
        idx: i,
        taxon: taxa[i],
        aa,
        codon,
        attn: w,
        isNonCons: tok >= 0 && tok < AA_VALID_BELOW && tok !== consensusIdx
      });
    }
    let attnConcentration = 0;
    if (!invariable[s] && sumAttn > 1e-12) {
      for (let i = 0; i < N; i++) {
        const p = (meanAttns[base + i] || 0) / sumAttn;
        if (p > 1e-12) attnEntropy -= p * Math.log2(p);
      }
      const maxPossibleEnt = N > 1 ? Math.log2(N) : 1;
      attnConcentration = maxPossibleEnt > 0 ? Math.max(0, 1 - attnEntropy / maxPossibleEnt) : 0;
    }

    taxonScores.sort((x, y) => y.attn - x.attn);
    const topTaxa = taxonScores.slice(0, 8);

    const formula = invariable[s]
      ? `c.${s + 1} ${consensusAa} [inv]`
      : altAas.length > 0
        ? `c.${s + 1} ${consensusAa}→${altAas.join('/')} [${distinctAas} AA]`
        : `c.${s + 1} ${consensusAa} [1 AA]`;

    out[s] = {
      site: s + 1,
      invariable: Boolean(invariable[s]),
      consensusAa,
      distinctAas,
      validN,
      gapN,
      nonConsCount,
      entropy: Number(entropy.toFixed(3)),
      maxAttn: Number(maxAttn.toFixed(5)),
      attnConcentration: Number(attnConcentration.toFixed(4)),
      formula,
      aaDist: aaDist.slice(0, 6),
      topTaxa
    };
  }
  return out;
}

/**
 * Parse sampling dates automatically from taxon headers (or supplied CSV map).
 */
function unwrapDate(res) {
  if (typeof res === 'number') return res;
  if (res && typeof res === 'object' && typeof res.value === 'number') return res.value;
  return NaN;
}

function parseAlignmentDates(taxa, customDatesText = null) {
  const customMap = new Map();
  if (customDatesText && customDatesText.trim()) {
    for (const line of customDatesText.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith('#')) continue;
      const parts = trimmed.split(/[,\t]/).map((s) => s.trim());
      if (parts.length >= 2) {
        const parsed = unwrapDate(parseHeaderDate(parts[1])) || unwrapDate(extractDate(parts[1]));
        if (Number.isFinite(parsed)) customMap.set(parts[0], parsed);
      }
    }
  }

  const vector = new Float32Array(taxa.length);
  let datedCount = 0;
  let tMin = Infinity;
  let tMax = -Infinity;

  for (let i = 0; i < taxa.length; i++) {
    let val = customMap.has(taxa[i]) ? customMap.get(taxa[i]) : NaN;
    if (!Number.isFinite(val)) {
      const h = unwrapDate(parseHeaderDate(taxa[i]));
      if (Number.isFinite(h)) val = h;
      else {
        const e = unwrapDate(extractDate(taxa[i]));
        if (Number.isFinite(e)) val = e;
      }
    }
    if (Number.isFinite(val)) {
      vector[i] = val;
      datedCount++;
      if (val < tMin) tMin = val;
      if (val > tMax) tMax = val;
    } else {
      vector[i] = NaN;
    }
  }

  const timespan = datedCount >= 2 ? tMax - tMin : 0;
  return {
    vector,
    datedCount,
    totalTaxa: taxa.length,
    tMin: Number.isFinite(tMin) ? tMin : null,
    tMax: Number.isFinite(tMax) ? tMax : null,
    timespan,
    eligible: datedCount >= 10 && timespan > 0
  };
}

/**
 * Evaluate all statistical gates, epistasis, phenotype, and temporal modules
 * purely in memory over cached ONNX outputs (fast: < 30-150 ms).
 */
async function evaluateCohort(params, recordAsDefault = false) {
  const t0 = performance.now();
  const { loaded, lrt, meanAttns, bustedHead, attributions, siteSummary, datesMeta, treeObj } = state;
  const { L, N, taxa, invariable } = loaded;

  // 1. MEME mixture p-values & BH FDR q-values (BH over variable codons so invariable sites don't dilute FDR)
  const pvals = pvalsFromLrtMeme(lrt);
  const qvals = new Float64Array(L).fill(1.0);
  const varIndicesAll = [];
  for (let s = 0; s < L; s++) if (!invariable[s]) varIndicesAll.push(s);
  if (varIndicesAll.length > 0) {
    const varP = Float64Array.from(varIndicesAll, (s) => pvals[s]);
    const varQ = benjaminiHochberg(varP);
    for (let i = 0; i < varIndicesAll.length; i++) qvals[varIndicesAll[i]] = varQ[i];
  }

  // 2. Two-stage Hypergeometric QC patch scan + OCI single-taxon artifact audit (filter.js)
  const rawPatches = scanHypergeometricPatches(pvals, {
    alphaSite: params.alphaMeme,
    minK: params.patchMinK,
    maxSpan: params.patchMaxSpan,
    pLocalThresh: params.patchPThresh
  });

  let rawSeqsMap = null;
  let consCodons = null;
  if (rawPatches.length > 0 && state.alignmentText) {
    try {
      rawSeqsMap = parseAlignmentSequences(state.alignmentText);
      consCodons = consensusCodons(rawSeqsMap, taxa, L);
    } catch {
      rawSeqsMap = null;
      consCodons = null;
    }
  }

  // Map each codon to its enclosing CONFIRMED OCI artifact patch (if any)
  const auditedPatches = [];
  const sitePatch = new Array(L).fill(null);
  for (let pi = 0; pi < rawPatches.length; pi++) {
    const p = rawPatches[pi];
    const start = p.start ?? p.start_site ?? p[0] ?? 0;
    const end = p.end ?? p.end_site ?? p[1] ?? start;
    const pLocal = p.p_local ?? p.pLocal ?? p.pval ?? p.p ?? 0;
    const kCount = p.k ?? p.n_sig ?? p.count ?? (end - start + 1);

    let audit = { isArtifact: false, oci: 0, topRun: 0, topTaxon: null };
    if (rawSeqsMap && consCodons) {
      try {
        audit = auditPatch(rawSeqsMap, taxa, consCodons, start, end, { minOci: 0.25, minRunLength: 3 });
      } catch {
        audit = { isArtifact: false, oci: 0, topRun: 0, topTaxon: null };
      }
    }

    // Only flag as an alignment artifact when Stage 2 OCI confirms a single outlier sequence
    // (real multi-lineage hypervariable loops like Camelid CDRs have low OCI across many taxa).
    const patchObj = {
      id: pi + 1,
      start: start + 1,
      end: end + 1,
      span: end - start + 1,
      k: kCount,
      pLocal,
      isArtifact: Boolean(audit.isArtifact),
      oci: Number((audit.oci || 0).toFixed(3)),
      topRun: audit.topRun || 0,
      topTaxon: audit.topTaxon || null
    };
    auditedPatches.push(patchObj);
    if (patchObj.isArtifact) {
      for (let s = Math.max(0, start); s <= Math.min(L - 1, end); s++) {
        if (!sitePatch[s] || patchObj.pLocal < sitePatch[s].pLocal) {
          sitePatch[s] = patchObj;
        }
      }
    }
  }
  const patches = auditedPatches.filter((p) => p.isArtifact);

  // 3. BUSTED omnibus statistics
  const bustedStats = bustedStatistics(lrt, invariable);
  const busted = {
    pAcat: bustedStats.p_value_acat ?? bustedStats.pAcat ?? null,
    pSimes: bustedStats.p_value_simes ?? bustedStats.pSimes ?? null,
    omnibusLrt: bustedStats.omnibus_lrt ?? bustedStats.omnibusLrt ?? null,
    totalEnergy: bustedStats.total_selection_energy ?? bustedStats.totalEnergy ?? null,
    sigSites05: bustedStats.sig_sites_05 ?? null,
    sigSites01: bustedStats.sig_sites_01 ?? null,
    head: bustedHead
  };

  // 4. Epistasis & Co-Selection Sectors (CESI)
  let epistasis = {
    edges: [],
    totalEdges: 0,
    sectors: [],
    activeSites: 0,
    siteSectorMap: new Map(),
    siteDegree: new Int32Array(L),
    siteTopPartner: new Array(L).fill(null)
  };
  try {
    const { sigPairs, graph } = computeBranchCoselectionNetwork(
      attributions.leafAttributions,
      lrt,
      taxa,
      attributions.consensusAas,
      {
        N,
        minSim: params.minSim,
        minShared: params.minShared,
        maxFdr: params.maxEdgeFdr,
        minLrt: Math.min(1.0, params.lrtMin),
        minCesi: params.minCesi
      }
    );
    const rawEdges = (sigPairs || []).map((e) => ({
      source: Number(e.site_u),
      target: Number(e.site_v),
      refU: e.ref_u || '-',
      refV: e.ref_v || '-',
      lrtU: Number(e.lrt_u ?? 0),
      lrtV: Number(e.lrt_v ?? 0),
      similarity: Number(e.similarity ?? 0),
      cesi: Number(e.cesi ?? 0),
      pHyper: Number(e.p_val ?? e.hyper_p ?? 1),
      qFdr: Number(e.fdr_q ?? 1),
      sharedTaxa: Number(e.shared_taxa ?? e.shared_branches ?? 0)
    }));

    for (const e of rawEdges) {
      const i = e.source - 1;
      const j = e.target - 1;
      if (i >= 0 && i < L) {
        epistasis.siteDegree[i]++;
        if (!epistasis.siteTopPartner[i] || e.cesi > epistasis.siteTopPartner[i].cesi) {
          epistasis.siteTopPartner[i] = { partner: e.target, cesi: e.cesi, sim: e.similarity, qFdr: e.qFdr };
        }
      }
      if (j >= 0 && j < L) {
        epistasis.siteDegree[j]++;
        if (!epistasis.siteTopPartner[j] || e.cesi > epistasis.siteTopPartner[j].cesi) {
          epistasis.siteTopPartner[j] = { partner: e.source, cesi: e.cesi, sim: e.similarity, qFdr: e.qFdr };
        }
      }
    }

    const rawSectors = extractEpistaticSectorsTse(
      graph,
      attributions.leafAttributions,
      lrt,
      attributions.consensusAas,
      {
        N,
        taxa,
        aNp: loaded.a,
        minCliqueSize: params.minCliqueSize,
        minCoherence: params.minCoherence,
        nPermutations: Math.max(0, Math.min(5000, Math.floor(params.nPermutations))),
        seed: 42
      }
    );

    const sectors = (rawSectors || []).map((sec, idx) => {
      const normSites = (sec.sites || []).map((x) => Number(x));
      for (const s1 of normSites) {
        if (!epistasis.siteSectorMap.has(s1)) epistasis.siteSectorMap.set(s1, idx + 1);
      }
      return {
        id: idx + 1,
        name: `S${idx + 1}`,
        size: Number(sec.size ?? normSites.length),
        sites: normSites,
        coherence: Number(sec.spectral_coherence ?? 0),
        pPerm: sec.p_perm != null ? Number(sec.p_perm) : null,
        nullMean: sec.null_coherence_mean != null ? Number(sec.null_coherence_mean) : null,
        c95: sec.null_coherence_95 != null ? Number(sec.null_coherence_95) : null,
        isotropic: sec.isotropic_baseline != null ? Number(sec.isotropic_baseline) : null,
        sharedTaxa: Number(sec.shared_taxa ?? sec.shared_branches ?? 0),
        meanLrt: Number(sec.mean_lrt ?? 0),
        parsSignature: sec.pars_signature || ''
      };
    });

    const nodeSet = new Set();
    for (const e of rawEdges) {
      nodeSet.add(e.source);
      nodeSet.add(e.target);
    }
    epistasis.edges = rawEdges.slice(0, 600);
    epistasis.totalEdges = rawEdges.length;
    epistasis.sectors = sectors;
    epistasis.activeSites = nodeSet.size;
  } catch (err) {
    epistasis.error = err.message || String(err);
  }

  // 5. Phenotype Association (PhyloWAS / PARS) — runs in-memory on cached attributions!
  let phenotype = null;
  const fgSpec = (params.phenoForeground || '').trim();
  const presetKey = (params.phenoPreset || '').trim();
  if (fgSpec || presetKey) {
    try {
      const phenoInput = {
        loaded,
        taxa,
        tree: treeObj,
        attributions,
        phenotype: fgSpec
          ? { foreground: fgSpec }
          : { preset: presetKey }
      };
      const res = await runPhenotypeAssociation(phenoInput, null, {
        alpha: params.phenoAlpha,
        permulations: Math.max(0, Math.min(500, Math.floor(params.phenoPermulations || 0))),
        nPermutations: Math.min(500, Math.floor(params.nPermutations || 500)),
        seed: 42
      });
      const siteHits = (res.sites || []).map((r) => ({
        site: Number(r.site),
        wtAa: r.ref_aa ?? '-',
        derivedAa: r.derived_aa ?? '-',
        rho: Number(r.association_rho ?? 0),
        score: Number(r.score ?? 0),
        lrt: Number(r.hyphaeon_lrt ?? lrt[(Number(r.site) || 1) - 1] ?? 0),
        pValue: Number(r.p_value ?? 1),
        qValue: Number(r.q_value ?? 1),
        fgFreqPct: Number(r.foreground_freq_pct ?? 0),
        bgFreqPct: Number(r.background_freq_pct ?? 0),
        direction: Number(r.association_rho ?? 0) >= 0 ? 'FG+' : 'BG+'
      }));
      const rhoBySite = new Float32Array(L);
      for (const h of siteHits) {
        if (h.site >= 1 && h.site <= L) rhoBySite[h.site - 1] = h.rho;
      }
      phenotype = {
        mode: res.phenotype_meta?.mode ?? (presetKey || 'custom'),
        description: res.phenotype_meta?.description ?? (presetKey ? `Preset: ${presetKey}` : 'Custom foreground'),
        fgCount: res.phenotype_meta?.foreground_count ?? 0,
        bgCount: res.phenotype_meta?.background_count ?? 0,
        spectralEnergy: Number(res.spectral_energy ?? 0),
        normSpectralRatio: Number(res.norm_spectral_ratio ?? 0),
        maxAssoc: Number(res.max_assoc ?? 0),
        pEvd: Number(res.p_evd_length_adjusted ?? 1),
        geneP: res.gene_p_value_perm ?? null,
        parsSignature: res.compact_pars_signature || '[]',
        sigCount: Number(res.significant_sites_count ?? siteHits.filter((h) => h.qValue <= params.phenoAlpha).length),
        sites: siteHits,
        rhoProfile: Array.from(rhoBySite),
        sectors: res.trait_sectors ?? []
      };
    } catch (err) {
      phenotype = { error: err.message || String(err), sites: [], rhoProfile: new Array(L).fill(0) };
    }
  }

  // 6. Temporal / Longitudinal Surveillance Dynamics (when dated taxa are present!)
  let temporal = null;
  if (datesMeta && datesMeta.eligible) {
    try {
      const T = 120;
      const validIdx = [];
      for (let i = 0; i < N; i++) if (Number.isFinite(datesMeta.vector[i])) validIdx.push(i);
      const validTaxaIndices = Int32Array.from(validIdx);
      const nDated = validTaxaIndices.length;
      const taxaDates = Float32Array.from(validTaxaIndices, (i) => datesMeta.vector[i]);
      let tMin = Infinity, tMax = -Infinity;
      for (const v of taxaDates) {
        if (v < tMin) tMin = v;
        if (v > tMax) tMax = v;
      }
      const timespan = tMax - tMin;
      const regime = resolveTemporalRegime({ timeUnits: 'years', sweepMode: params.temporalSweepMode || 'auto' });
      const bwArg = params.temporalBandwidth > 0 ? params.temporalBandwidth : null;
      const bandwidth = resolveTemporalBandwidth(timespan, { timeUnits: regime.timeUnits, bandwidth: bwArg, numTimePoints: T });
      const { denseT, normDenseT, gradT } = temporalTimeGrid(tMin, tMax, T, regime.nonCalendar);

      const aValid = new Int32Array(L * nDated);
      const attnValid = new Float32Array(L * nDated);
      for (let s = 0; s < L; s++) {
        for (let j = 0; j < nDated; j++) {
          const ti = validTaxaIndices[j];
          aValid[s * nDated + j] = loaded.a[s * N + ti];
          attnValid[s * nDated + j] = meanAttns[s * N + ti];
        }
      }

      const root = inferRootSequence({ aValid, L, N: nDated, taxa, validTaxaIndices, taxaDates });
      const attrDir = directionalAttribution(attnValid, aValid, root.rootIndices, L, nDated);
      const W = nadarayaWatsonWeights(denseT, taxaDates, bandwidth);
      const WT = taxonMajorWeights(W, T, nDated);
      const curves = smoothTrajectories(attrDir, L, nDated, WT, T);
      const metric = sweepMetric(curves, L, T, { sweepMode: regime.sweepMode, gradT });
      const tStats = temporalTrajectoryStatistics({
        curves, metric, L, T, denseT, normDenseT, gradT, sweepMode: regime.sweepMode, meanAttns: attnValid, N: nDated
      });
      const floors = resolveEnergyFloors({ timespan, nonCalendar: regime.nonCalendar });
      const { mask: stage1Mask, candIndices } = stageOneMask(invariable, tStats.peakIntensities, tStats.aucs, floors.tauPeak, floors.tauAuc);
      const C = candIndices.length;

      const r2 = new Float32Array(L);
      const candMetric = new Float64Array(C * T);
      const candCurves = new Float64Array(C * T);
      const candAttrs = new Float32Array(C * nDated);
      for (let i = 0; i < C; i++) {
        const s = candIndices[i];
        candMetric.set(tStats.velocity.subarray(s * T, s * T + T), i * T);
        candCurves.set(curves.subarray(s * T, s * T + T), i * T);
        candAttrs.set(attrDir.subarray(s * nDated, s * nDated + nDated), i * nDated);
      }

      if (C >= 2) {
        const gate = fpcaShapeGate(candMetric, C, T, { kMax: 3, waveSign: 'canonical' });
        for (let i = 0; i < C; i++) r2[candIndices[i]] = gate.r2[i];
      } else if (C === 1) {
        r2[candIndices[0]] = 1;
      }

      const pPerm = new Float32Array(L).fill(1);
      const nDraws = Math.max(0, Math.min(500, Math.floor(params.temporalPerms || 200)));
      if (C > 0 && nDraws > 0) {
        const vObs = temporalPermStat(candCurves, C, T, { sweepMode: regime.sweepMode, gradT, normDenseT });
        const nullRes = temporalNullDraws({
          candAttrs, C, N: nDated, T, WT, vObs,
          sweepMode: regime.sweepMode, gradT, normDenseT,
          seed: 42, fromDraw: 0, toDraw: nDraws
        });
        const exceedArr = nullRes?.exceed ?? nullRes;
        const permOut = temporalPermPValues(exceedArr, nDraws);
        const pCand = permOut?.p ?? permOut;
        for (let i = 0; i < C; i++) pPerm[candIndices[i]] = pCand[i];
      }

      const pStatic = pvalsFromLrtSelfLiang(lrt);
      const qStatic = new Float32Array(L).fill(1);
      const varIdx = [];
      for (let s = 0; s < L; s++) if (!invariable[s]) varIdx.push(s);
      if (varIdx.length > 0) {
        const qv = benjaminiHochberg(Float64Array.from(varIdx, (s) => pStatic[s]));
        for (let i = 0; i < varIdx.length; i++) qStatic[varIdx[i]] = qv[i];
      }

      const confirm = confirmSweeps({
        stage1Mask, pPerm, r2Fpca: r2, lrts: lrt, L, nStage1: C,
        nonCalendar: regime.nonCalendar,
        permAlpha: params.temporalPermAlpha,
        minR2Fpca: params.temporalMinR2
      });
      const cls = classifyTemporalSites({ inv: invariable, stage1Mask, isConfirmedSweep: confirm.isConfirmedSweep, qStatic, L });
      const labels = temporalMutationLabels({ aValid, L, N: nDated, rootIndices: root.rootIndices, rootAas: root.rootAas });
      const waves = temporalWaveDecomposition({
        velocity: tStats.velocity, L, T,
        isConfirmedSweep: confirm.isConfirmedSweep,
        peakIntensities: tStats.peakIntensities,
        candIndices, K: 3, waveSign: 'canonical'
      });

      const siteRows = [];
      const topCurves = {};
      for (let s = 0; s < L; s++) {
        const label = cls.classification?.[s] ?? (confirm.isConfirmedSweep[s] ? 'CONFIRMED_SWEEP' : stage1Mask[s] ? 'CANDIDATE' : qStatic[s] <= 0.1 ? 'STATIC_ONLY' : 'NEUTRAL');
        const crossLabel = cls.crossClassification?.[s] ?? null;
        const isConfirmed = Boolean(confirm.isConfirmedSweep[s]);
        const isCandidate = Boolean(stage1Mask[s]);
        const peakTime = Number(tStats.peakTimes?.[s] ?? denseT[0]);
        const peakVal = Number(tStats.peakIntensities?.[s] ?? 0);
        const aucVal = Number(tStats.aucs?.[s] ?? 0);
        if (isConfirmed || isCandidate || qStatic[s] <= 0.10) {
          siteRows.push({
            site: s + 1,
            mutation: labels.mutationLabels?.[s] ?? `c.${s + 1}`,
            classification: label,
            crossClassification: crossLabel,
            isConfirmed,
            isCandidate,
            peakTime: Number(peakTime.toFixed(3)),
            peakIntensity: Number(peakVal.toFixed(5)),
            auc: Number(aucVal.toFixed(5)),
            pPerm: Number(pPerm[s].toFixed(4)),
            r2Fpca: Number(r2[s].toFixed(3)),
            lrt: Number(lrt[s].toFixed(3)),
            qStatic: Number(qStatic[s])
          });
          // Store compact smoothed trajectory for inspector chart
          topCurves[s + 1] = Array.from(tStats.velocity.subarray(s * T, s * T + T), (v) => Number(v.toFixed(5)));
        }
      }
      siteRows.sort((a, b) => (b.isConfirmed - a.isConfirmed) || (b.peakIntensity - a.peakIntensity));

      // Also expose dense mean wave trajectories
      const waveList = [];
      const nWaves = waves?.nWaves ?? 0;
      if (waves && waves.waves && nWaves > 0) {
        for (let k = 0; k < nWaves; k++) {
          const comp = waves.waves.subarray(k * T, (k + 1) * T);
          waveList.push({
            id: k + 1,
            varianceExplained: Number((waves.varExplained?.[k] ?? 0).toFixed(4)),
            curve: Array.from(comp, (v) => Number(v.toFixed(5)))
          });
        }
      }

      temporal = {
        datedCount: nDated,
        tMin: Number(tMin.toFixed(3)),
        tMax: Number(tMax.toFixed(3)),
        timespan: Number(timespan.toFixed(3)),
        bandwidth: Number(bandwidth.toFixed(4)),
        sweepMode: regime.sweepMode,
        nCandidates: C,
        nConfirmed: siteRows.filter((r) => r.isConfirmed).length,
        nDraws,
        denseT: Array.from(denseT, (v) => Number(v.toFixed(3))),
        sites: siteRows,
        curves: topCurves,
        waves: waveList
      };
    } catch (err) {
      temporal = { error: err.message || String(err), datedCount: datesMeta.datedCount, sites: [] };
    }
  }

  // 7. Assemble unified Cohort Matrix (1 row per codon 1..L) with 4 Quantitative Gates & Delta Tracking
  const phenoBySite = new Map();
  if (phenotype && Array.isArray(phenotype.sites)) {
    for (const h of phenotype.sites) phenoBySite.set(h.site, h);
  }
  const tempBySite = new Map();
  if (temporal && Array.isArray(temporal.sites)) {
    for (const t of temporal.sites) tempBySite.set(t.site, t);
  }

  const verdicts = new Array(L);
  const rows = new Array(L);
  let nSelected = 0;
  let nSuggestive = 0;
  let nArtifact = 0;
  let nNeutral = 0;
  let nInvariable = 0;
  let deltaChanged = 0;

  for (let s = 0; s < L; s++) {
    const meta = siteSummary[s];
    const lrtVal = Number(lrt[s]);
    const pVal = Number(pvals[s]);
    const qVal = Number(qvals[s]);
    const patch = sitePatch[s];
    const sectorId = epistasis.siteSectorMap.get(s + 1) || null;
    const deg = epistasis.siteDegree[s] || 0;
    const topPartner = epistasis.siteTopPartner[s];
    const phenoHit = phenoBySite.get(s + 1) || null;
    const tempHit = tempBySite.get(s + 1) || null;

    // 4 Quantitative Statistical Gates:
    // G1: Non-synonymous variability (not invariable)
    // G2: Episodic MEME LRT >= lrtMin & mixture p <= alphaMeme (primary HyPhy MEME / HyphAeon site call)
    // G3: Multiple-testing BH FDR q <= qFdr (over variable sites; flags FDR-certified hits)
    // G4: Alignment QC clean (not inside an OCI-confirmed single-taxon artifact patch)
    const g1 = !meta.invariable;
    const g2 = g1 && pVal <= params.alphaMeme && lrtVal >= params.lrtMin;
    const g3 = g2 && qVal <= params.qFdr;
    const g4 = !patch;
    const suggestiveAlpha = Math.min(0.20, Math.max(0.10, params.alphaMeme * 2));
    const isSuggestive = g1 && !g2 && pVal <= suggestiveAlpha && lrtVal >= Math.max(1.5, params.lrtMin * 0.65);

    let verdict;
    if (!g1) {
      verdict = 'INVARIABLE';
      nInvariable++;
    } else if (g2 && !g4) {
      verdict = 'ARTIFACT';
      nArtifact++;
    } else if (g2 && g4) {
      verdict = 'SELECTED';
      nSelected++;
    } else if (isSuggestive && g4) {
      verdict = 'SUGGESTIVE';
      nSuggestive++;
    } else {
      verdict = 'NEUTRAL';
      nNeutral++;
    }

    verdicts[s] = verdict;
    const defaultVerdict = recordAsDefault ? verdict : (state.defaultVerdicts?.[s] ?? verdict);
    const changed = !recordAsDefault && verdict !== defaultVerdict;
    if (changed) deltaChanged++;

    rows[s] = {
      site: s + 1,
      verdict,
      defaultVerdict,
      changed,
      formula: meta.formula,
      consensusAa: meta.consensusAa,
      distinctAas: meta.distinctAas,
      nonConsCount: meta.nonConsCount,
      entropy: meta.entropy,
      lrt: Number(lrtVal.toFixed(4)),
      pVal,
      qVal,
      maxAttn: meta.maxAttn,
      attnConcentration: meta.attnConcentration,
      gates: {
        g1,
        g2,
        g3,
        g4
      },
      patch,
      sectorId,
      epistasisDegree: deg,
      topPartner,
      phenoRho: phenoHit ? Number(phenoHit.rho.toFixed(4)) : null,
      phenoQ: phenoHit ? phenoHit.qValue : null,
      tempClass: tempHit ? tempHit.classification : null,
      tempPeakTime: tempHit ? tempHit.peakTime : null,
      tempPeakIntensity: tempHit ? tempHit.peakIntensity : null,
      hasDms: state.dmsCache.has(s + 1),
      hasCf: state.cfCache.has(s + 1),
      aaDist: meta.aaDist,
      topTaxa: meta.topTaxa
    };
  }

  if (recordAsDefault) {
    state.defaultParams = { ...params };
    state.defaultVerdicts = verdicts;
  }

  const evalMs = performance.now() - t0;

  return {
    meta: {
      packId: state.packId,
      alignmentName: state.alignmentName,
      treeName: state.treeName,
      modelVariant: state.modelVariant,
      modelSha256: state.modelSha256,
      modelVerified: state.modelVerified,
      tn93Used: state.tn93Used,
      tn93Release: state.tn93Release,
      maxSpecies: state.maxSpecies,
      rawTaxaCount: state.rawTaxaCount,
      downsampled: state.downsampled,
      duplicatesCollapsed: state.duplicatesCollapsed,
      L,
      N,
      variableSites: L - nInvariable,
      taxa: taxa.slice(0, 600),
      inferElapsedMs: Math.round(state.inferElapsedMs),
      evalElapsedMs: Math.round(evalMs),
      codonsPerSec: state.inferElapsedMs > 0 ? Math.round((L * 1000) / state.inferElapsedMs) : 0,
      hasDates: Boolean(datesMeta?.eligible),
      datedCount: datesMeta?.datedCount ?? 0,
      diagnostics: state.diagnostics
    },
    summary: {
      nSelected,
      nSuggestive,
      nArtifact,
      nNeutral,
      nInvariable,
      nPatches: patches.length,
      nEdges: epistasis.totalEdges ?? epistasis.edges.length,
      nSectors: epistasis.sectors.length,
      deltaChanged
    },
    params: { ...params },
    defaultParams: { ...state.defaultParams },
    busted,
    patches: patches.map((p) => ({
      id: p.id,
      start: p.start,
      end: p.end,
      k: p.k,
      pLocal: p.pLocal,
      oci: p.oci,
      topRun: p.topRun,
      topTaxon: p.topTaxon
    })),
    rows,
    epistasis: {
      edges: epistasis.edges,
      totalEdges: epistasis.totalEdges ?? epistasis.edges.length,
      sectors: epistasis.sectors,
      activeSites: epistasis.activeSites,
      error: epistasis.error || null
    },
    phenotype,
    temporal,
    dmsRecords: Array.from(state.dmsCache.values()),
    cfRecords: Object.fromEntries(state.cfCache.entries())
  };
}

/**
 * Full pipeline: parse alignment + tree (or TN93 WASM), run single ONNX forward pass,
 * cache tensors in Worker memory, and evaluate cohort!
 */
async function runAnalyze(payload, reqId) {
  const {
    packId = 'custom',
    alignmentName = 'alignment.fasta',
    treeName = null,
    alignmentText,
    treeText = null,
    datesText = null,
    modelVariant = 'general',
    maxSpecies = 256,
    params: userParams = {}
  } = payload;

  if (!alignmentText || !alignmentText.trim()) {
    throw new Error('Empty alignment FASTA provided.');
  }

  const t0 = performance.now();
  const params = { ...DEFAULT_PARAMS, ...userParams };

  // Always instantiate and pass the compiled veg/tn93 WASM engine (cached after first ~30 ms load),
  // because topology-only trees without branch lengths (e.g. camelid.nwk, HIV1_RT.nwk) are discovered
  // inside loadAlignmentAndTree() and automatically fall back to TN93 distances.
  const tn = await getTn93(reqId);
  const tn93Options = { pairwiseDistances: tn.pairwiseDistances };
  const hasExplicitTree = Boolean(treeText && treeText.trim());

  const cappedMaxSpecies = Math.min(768, Math.max(4, Number(maxSpecies) || 256));
  let rawTaxaCount = 0;
  try {
    rawTaxaCount = parseAlignmentSequences(alignmentText).size;
  } catch {
    rawTaxaCount = 0;
  }

  postProgress(reqId, 'parse', 0, 1, `Tokenizing codon alignment (N_max=${cappedMaxSpecies}) & computing phylogenetic MDS geometry...`);
  const loaded = loadAlignmentAndTree(alignmentText, hasExplicitTree ? treeText : null, {
    useTn93: false,
    tn93Options,
    maxSpecies: cappedMaxSpecies,
    pruneDuplicates: true
  });

  const treeObj = loaded.tree || null;
  const actuallyUsedTn93 = Boolean(loaded.notices?.treeFree);
  const tn93Reason = loaded.notices?.treeFree?.reason || null;
  const downsampled = Boolean(loaded.notices?.pdSubsampled || loaded.notices?.stridePreselected);
  const duplicatesCollapsed = Number(loaded.notices?.duplicatesCollapsed ?? 0);
  const tn93Release = actuallyUsedTn93
    ? `${tn.release}${tn93Reason === 'no_branch_lengths' ? ' (topology-only tree)' : ''}`
    : null;

  // Preflight diagnostics (best-effort)
  let diagList = [];
  try {
    const dRes = diagnose(alignmentText, hasExplicitTree ? treeText : null, { useTn93: false, tn93Options });
    if (Array.isArray(dRes?.warnings)) diagList = dRes.warnings;
    else if (Array.isArray(dRes)) diagList = dRes;
  } catch {
    diagList = [];
  }

  const { L, N, invariable } = loaded;
  const varIndices = [];
  for (let s = 0; s < L; s++) if (!invariable[s]) varIndices.push(s);

  // Load verified ONNX backbone session
  const backbone = await getOnnxSession('backbone', modelVariant, reqId);
  const declaredOutputs = backbone.session.outputNames || ['lrt'];
  const fetchOutputs = ['lrt', 'mean_root_attns', 'root_repr'].filter((n) => declaredOutputs.includes(n));

  const lrt = new Float32Array(L);
  const meanAttns = new Float32Array(L * N);
  const embedDim = 384;
  const rootRepr = new Float32Array(L * embedDim);

  // Arena-safe batch sizing keeps 32-bit browser WASM RAM bounded even at N=512-768
  const batchSize = safeBrowserBatchSize(N, 24);
  const totalVar = varIndices.length;

  for (let offset = 0; offset < totalVar; offset += batchSize) {
    const slice = varIndices.slice(offset, Math.min(offset + batchSize, totalVar));
    postProgress(
      reqId,
      'infer',
      offset,
      totalVar,
      `ONNX WASM forward pass: ${offset}/${totalVar} variable codons (${N} taxa)...`
    );
    const feeds = buildFeedsForIndices(loaded, slice);
    const out = await backbone.session.run(feeds, fetchOutputs);
    const lrtOut = out.lrt.data;
    const attnOut = out.mean_root_attns?.data || null;
    const reprOut = out.root_repr?.data || null;
    const attnW = out.mean_root_attns?.dims?.[1] ?? N;

    for (let k = 0; k < slice.length; k++) {
      const s = slice[k];
      lrt[s] = Math.fround(Math.max(0, Number(lrtOut[k])));
      if (attnOut) {
        const srcOff = k * attnW;
        const dstOff = s * N;
        for (let j = 0; j < N; j++) meanAttns[dstOff + j] = attnOut[srcOff + j];
      }
      if (reprOut) {
        rootRepr.set(reprOut.subarray(k * embedDim, (k + 1) * embedDim), s * embedDim);
      }
    }
  }
  postProgress(reqId, 'infer', totalVar, totalVar, `Scored ${totalVar} variable codons (${L} total)`);

  // Optional BUSTED neural head (for general model where busted_head.onnx applies)
  let bustedHead = null;
  if (modelVariant === 'general' && fetchOutputs.includes('root_repr')) {
    try {
      const headHandle = await getOnnxSession('busted_head', modelVariant, reqId);
      const mask = new Uint8Array(L); // all false
      const headOut = await headHandle.session.run({
        root_repr: new ort.Tensor('float32', rootRepr, [1, L, embedDim]),
        mask: new ort.Tensor('bool', mask, [1, L])
      });
      const flat = {};
      for (const [k, t] of Object.entries(headOut)) {
        if (t?.data !== undefined) flat[k] = t.data;
      }
      bustedHead = bustedHeadFields(flat);
    } catch {
      bustedHead = null;
    }
  }

  // Compute transformer attributions & static site summary once
  const attributions = computeTransformerAttributions({
    attention: meanAttns,
    lrts: lrt,
    aaTokens: loaded.a,
    L,
    N
  });
  const siteSummary = buildSiteStaticSummary(loaded, meanAttns);
  const datesMeta = parseAlignmentDates(loaded.taxa, datesText);
  const inferElapsedMs = performance.now() - t0;

  state = {
    packId,
    alignmentName,
    treeName: actuallyUsedTn93 ? null : treeName,
    modelVariant,
    maxSpecies: cappedMaxSpecies,
    rawTaxaCount: rawTaxaCount || N,
    downsampled,
    duplicatesCollapsed,
    modelSha256: backbone.sha256,
    modelVerified: backbone.verified,
    tn93Used: actuallyUsedTn93,
    tn93Release,
    alignmentText,
    treeText,
    loaded,
    treeObj,
    diagnostics: diagList,
    lrt,
    meanAttns,
    rootRepr,
    bustedHead,
    attributions,
    siteSummary,
    datesMeta,
    defaultParams: null,
    defaultVerdicts: null,
    dmsCache: new Map(),
    cfCache: new Map(),
    inferElapsedMs
  };

  postProgress(reqId, 'eval', 0, 1, 'Evaluating statistical gates, epistasis sectors & cohort summary...');
  const result = await evaluateCohort(params, true);
  postProgress(reqId, 'eval', 1, 1, 'Analysis complete');
  return result;
}

/**
 * On-demand Digital DMS (ESSM) over selected sites using the cached ONNX session.
 */
async function runDmsSites(payload, reqId) {
  if (!state.loaded) throw new Error('No alignment loaded.');
  const { sites = [], focalTaxon = null } = payload;
  const targetSites0 = sites
    .map((s) => Math.floor(Number(s)) - 1)
    .filter((s) => s >= 0 && s < state.loaded.L && !state.dmsCache.has(s + 1));

  if (targetSites0.length > 0) {
    const backbone = await getOnnxSession('backbone', state.modelVariant, reqId);
    const { d, z, N } = state.loaded;

    const predict = async (cBatch, aBatch, meta) => {
      // Serve baseline LRTs directly from cached forward pass (zero redundant ONNX!)
      if (meta?.phase === 'dms-baseline' && meta?.siteIndices) {
        const out = new Float32Array(meta.siteIndices.length);
        for (let i = 0; i < meta.siteIndices.length; i++) out[i] = state.lrt[meta.siteIndices[i]];
        return out;
      }
      const b = Math.floor(cBatch.length / N);
      const feeds = buildFeedsFromRawBatch(cBatch, aBatch, d, z, b, N);
      const res = await backbone.session.run(feeds, ['lrt']);
      return res.lrt.data;
    };

    const records = await runInsilicoSelectionDms(state.loaded, predict, {
      siteSubset: targetSites0,
      focalTaxon,
      batchSize: Math.max(1, Math.min(38, safeBrowserBatchSize(N, 38))),
      progress: (p) => {
        postProgress(reqId, 'dms', p.mutantsDone ?? p.done ?? 0, p.totalMutants ?? p.total ?? 1, `Digital DMS (ESSM): ${p.mutantsDone ?? 0}/${p.totalMutants ?? 0} mutants...`);
      }
    });

    for (const rec of records) {
      state.dmsCache.set(rec.site, rec);
    }
  }

  return {
    dmsRecords: Array.from(state.dmsCache.values()).sort((a, b) => a.site - b.site)
  };
}

/**
 * On-demand Counterfactual Taxon Attribution for a specific codon site.
 */
async function runCounterfactualSite(payload, reqId) {
  if (!state.loaded) throw new Error('No alignment loaded.');
  const site1 = Math.floor(Number(payload.site));
  if (site1 < 1 || site1 > state.loaded.L) throw new Error(`Invalid site ${site1}`);
  if (state.cfCache.has(site1)) {
    return { site: site1, record: state.cfCache.get(site1) };
  }

  const backbone = await getOnnxSession('backbone', state.modelVariant, reqId);
  const { d, z, N } = state.loaded;
  const predict = async (cBatch, aBatch) => {
    const b = Math.floor(cBatch.length / N);
    const feeds = buildFeedsFromRawBatch(cBatch, aBatch, d, z, b, N);
    const res = await backbone.session.run(feeds, ['lrt']);
    return res.lrt.data;
  };

  postProgress(reqId, 'cf', 0, 1, `Running leave-one-out counterfactual attribution for codon ${site1}...`);
  const attrRes = await attributeSelection(state.loaded, predict, {
    targetSites: [site1 - 1],
    baselineLrts: state.lrt,
    batchSize: safeBrowserBatchSize(N, 24)
  });
  const rec = attrRes instanceof Map ? attrRes.get(site1 - 1) : (attrRes?.[site1 - 1] ?? attrRes);
  state.cfCache.set(site1, rec);
  postProgress(reqId, 'cf', 1, 1, `Counterfactual attribution complete for codon ${site1}`);
  return { site: site1, record: rec };
}

self.onmessage = async (ev) => {
  const { reqId, type, payload = {} } = ev.data || {};
  try {
    if (type === 'init') {
      const manifest = await getManifest();
      self.postMessage({
        reqId,
        ok: true,
        type: 'init',
        manifest,
        presets: Object.keys(PRESETS),
        defaultParams: DEFAULT_PARAMS
      });
      return;
    }

    if (type === 'analyze') {
      const result = await runAnalyze(payload, reqId);
      self.postMessage({ reqId, ok: true, type: 'analyze', result });
      return;
    }

    if (type === 'recompute') {
      if (!state.loaded) throw new Error('No alignment loaded in worker.');
      const params = { ...DEFAULT_PARAMS, ...(payload.params || {}) };
      const result = await evaluateCohort(params, false);
      self.postMessage({ reqId, ok: true, type: 'recompute', result });
      return;
    }

    if (type === 'run_dms') {
      const res = await runDmsSites(payload, reqId);
      self.postMessage({ reqId, ok: true, type: 'run_dms', ...res });
      return;
    }

    if (type === 'audit_site') {
      const res = await runCounterfactualSite(payload, reqId);
      self.postMessage({ reqId, ok: true, type: 'audit_site', ...res });
      return;
    }

    throw new Error(`Unknown worker request: ${type}`);
  } catch (err) {
    self.postMessage({
      reqId,
      ok: false,
      type,
      error: err?.message || String(err),
      stack: err?.stack || ''
    });
  }
};
