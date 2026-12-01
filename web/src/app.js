/**
 * HyphAeon Dual-Density Scientific & Informatics Workbench — Main UI Controller
 * Single reactive state over one dedicated Web Worker (ONNX Runtime WASM + veg/tn93 WASM + @veg/hyphaeon-js).
 */

import { PACKS, SEMANTIC_PRESETS, buildCliCommand } from './packs.js';
import { renderMultiTrackSvg, renderRowSparkSvg, sectorColor } from './tracks.js';

const STORAGE_MODE_KEY = 'hyphaeon_density_mode';

// ============================================================================
// REACTIVE APPLICATION STATE
// ============================================================================
const app = {
  mode: 'guided',             // 'guided' | 'pro'
  module: 'selection',        // 'selection' | 'epistasis' | 'dms' | 'phenotype' | 'temporal'
  packId: PACKS[0].id,
  busy: false,
  advancedOpen: false,
  manifest: null,
  phenoPresets: [],
  params: { ...PACKS[0].defaultParams },
  defaultParams: { ...PACKS[0].defaultParams },
  activePreset: 'balanced',
  modelVariant: PACKS[0].modelVariant,
  maxSpecies: 256,
  cachedAlignmentText: null,
  cachedTreeText: null,
  cachedAlignmentName: PACKS[0].alignmentFile,
  cachedTreeName: PACKS[0].treeFile,
  result: null,
  activeSite: 1,
  filterFacet: 'all',         // 'all' | 'SELECTED' | 'SUGGESTIVE' | 'ARTIFACT' | 'SECTOR' | 'CHANGED' | 'S:<id>'
  searchQuery: '',
  sortCol: 'lrt',
  sortDir: 'desc',
  trackLayout: null,
  hoverSite: null
};

// ============================================================================
// DEDICATED WEB WORKER RPC BRIDGE
// ============================================================================
const worker = new Worker('./worker.js', { type: 'module' });
let nextReqId = 1;
const pending = new Map();

worker.onmessage = (ev) => {
  const msg = ev.data || {};
  if (msg.type === 'progress') {
    updateProgress(msg.stage, msg.done, msg.total, msg.message);
    return;
  }
  const entry = pending.get(msg.reqId);
  if (!entry) return;
  pending.delete(msg.reqId);
  if (msg.ok) entry.resolve(msg);
  else entry.reject(new Error(msg.error || 'Worker computation failed'));
};

worker.onerror = (ev) => {
  showToast(`Worker error: ${ev.message || 'Unexpected failure'}`);
  setBusy(false);
};

function callWorker(type, payload = {}) {
  return new Promise((resolve, reject) => {
    const reqId = nextReqId++;
    pending.set(reqId, { resolve, reject });
    worker.postMessage({ reqId, type, payload });
  });
}

// ============================================================================
// DOM HELPERS & FORMATTING
// ============================================================================
const $ = (id) => document.getElementById(id);

function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fmtP(val) {
  if (val == null || !Number.isFinite(val)) return '—';
  if (val === 0) return '<1e-16';
  if (val < 0.001) return val.toExponential(2);
  return val.toFixed(4);
}

function fmtNum(val, digits = 2) {
  if (val == null || !Number.isFinite(val)) return '—';
  return Number(val).toFixed(digits);
}

function verdictBadge(verdict) {
  switch (verdict) {
    case 'SELECTED':
      return `<span class="badge badge-pass">✓ SELECTED</span>`;
    case 'SUGGESTIVE':
      return `<span class="badge badge-warn">~ SUGGESTIVE</span>`;
    case 'ARTIFACT':
      return `<span class="badge badge-fail">✗ ARTIFACT</span>`;
    case 'INVARIABLE':
      return `<span class="badge badge-basal">· INVARIABLE</span>`;
    default:
      return `<span class="badge badge-basal">· NEUTRAL</span>`;
  }
}

function gateStripHtml(g) {
  return `<span class="gate-strip" title="G1: Variability · G2: MEME p≤α & LRT≥min · G3: BH FDR q≤cut · G4: Clean QC Patch">
    <span class="gate-chip ${g.g1 ? 'pass' : 'muted'}">G1${g.g1 ? '✓' : '·'}</span>
    <span class="gate-chip ${g.g2 ? 'pass' : 'muted'}">G2${g.g2 ? '✓' : '·'}</span>
    <span class="gate-chip ${g.g3 ? 'pass' : 'muted'}">G3${g.g3 ? '✓' : '·'}</span>
    <span class="gate-chip ${g.g4 ? 'pass' : 'fail'}">G4${g.g4 ? '✓' : '✗'}</span>
  </span>`;
}

let toastTimer = null;
function showToast(msg) {
  const el = $('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add('hidden'), 2600);
}

function setBusy(busy, message = '') {
  app.busy = busy;
  const dot = $('status-dot');
  const banner = $('progress-banner');
  if (busy) {
    dot.classList.add('busy');
    banner.classList.remove('hidden');
    if (message) $('progress-text').textContent = message;
  } else {
    dot.classList.remove('busy');
    banner.classList.add('hidden');
  }
}

function updateProgress(stage, done, total, message) {
  $('progress-banner').classList.remove('hidden');
  const pct = total > 0 ? Math.max(4, Math.min(100, Math.round((done / total) * 100))) : 50;
  $('progress-fill').style.width = `${pct}%`;
  $('progress-text').textContent = message || `${stage}: ${pct}%`;
}

// ============================================================================
// DUAL-DENSITY MODE MANAGEMENT (URL ?mode=guided|pro + localStorage + `m`)
// ============================================================================
function resolveInitialMode() {
  const url = new URL(window.location.href);
  const qm = url.searchParams.get('mode');
  if (qm === 'pro' || qm === 'workbench') return 'pro';
  if (qm === 'guided') return 'guided';
  const stored = localStorage.getItem(STORAGE_MODE_KEY);
  return stored === 'pro' ? 'pro' : 'guided';
}

function setMode(mode, syncUrl = true) {
  app.mode = mode === 'pro' ? 'pro' : 'guided';
  document.body.classList.toggle('mode-pro', app.mode === 'pro');
  document.body.classList.toggle('mode-guided', app.mode === 'guided');
  $('btn-mode-guided').classList.toggle('active', app.mode === 'guided');
  $('btn-mode-pro').classList.toggle('active', app.mode === 'pro');
  localStorage.setItem(STORAGE_MODE_KEY, app.mode);

  if (syncUrl) {
    const url = new URL(window.location.href);
    url.searchParams.set('mode', app.mode);
    window.history.replaceState({}, '', url.toString());
  }

  // Re-render inspector into active mode slot with zero data loss
  renderAll();
}

function setModule(mod) {
  app.module = mod;
  document.querySelectorAll('.module-tab').forEach((btn) => {
    const active = btn.dataset.module === mod;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  renderAll();
}

// ============================================================================
// PARAMETER RIBBON & INSTANT IN-MEMORY RECOMPUTE
// ============================================================================
const PARAM_BINDINGS = [
  { id: 'param-alpha', key: 'alphaMeme', parse: Number },
  { id: 'param-qfdr', key: 'qFdr', parse: Number },
  { id: 'param-lrtmin', key: 'lrtMin', parse: Number },
  { id: 'param-patchp', key: 'patchPThresh', parse: Number },
  { id: 'param-minsim', key: 'minSim', parse: Number },
  { id: 'param-mincesi', key: 'minCesi', parse: Number },
  { id: 'param-mincoh', key: 'minCoherence', parse: Number }
];

function syncParamInputs() {
  $('param-model').value = app.modelVariant;
  const maxSpEl = $('param-maxspecies');
  if (maxSpEl) {
    maxSpEl.value = String(app.maxSpecies);
    maxSpEl.closest('.param-group')?.classList.toggle('modified', app.maxSpecies !== 256);
  }
  const upMaxSpEl = $('upload-maxspecies');
  if (upMaxSpEl) upMaxSpEl.value = String(app.maxSpecies);
  for (const b of PARAM_BINDINGS) {
    const el = $(b.id);
    if (el && app.params[b.key] !== undefined) {
      el.value = String(app.params[b.key]);
    }
    const group = el?.closest('.param-group');
    if (group) {
      const defVal = app.defaultParams[b.key];
      const curVal = app.params[b.key];
      const mod = defVal !== undefined && Math.abs(Number(curVal) - Number(defVal)) > 1e-9;
      group.classList.toggle('modified', mod);
    }
  }
  renderPresetPills();
}

function renderPresetPills() {
  const ribbonEl = $('ribbon-presets');
  const guidedEl = $('guided-presets');
  ribbonEl.innerHTML = SEMANTIC_PRESETS.map(
    (p) => `<button class="preset-pill ${app.activePreset === p.id ? 'active' : ''}" data-preset="${p.id}" title="${esc(p.hint)}" type="button">${esc(p.name.split(' ')[0])}</button>`
  ).join('');
  guidedEl.innerHTML = SEMANTIC_PRESETS.map(
    (p) => `<button class="guided-preset-btn ${app.activePreset === p.id ? 'active' : ''}" data-preset="${p.id}" title="${esc(p.hint)}" type="button">${esc(p.name)}</button>`
  ).join('');
}

let recomputeTimer = null;
function scheduleRecompute() {
  clearTimeout(recomputeTimer);
  recomputeTimer = setTimeout(async () => {
    if (!app.result) return;
    try {
      const res = await callWorker('recompute', { params: app.params });
      app.result = res.result;
      renderAll();
    } catch (err) {
      showToast(`Recompute error: ${err.message}`);
    }
  }, 40);
}

function applyPreset(presetId) {
  const preset = SEMANTIC_PRESETS.find((p) => p.id === presetId);
  if (!preset) return;
  app.activePreset = presetId;
  app.params = { ...app.params, ...preset.params };
  syncParamInputs();
  scheduleRecompute();
}

function resetParameters() {
  app.params = { ...app.defaultParams };
  app.activePreset = 'balanced';
  if (app.filterFacet === 'CHANGED') app.filterFacet = 'all';
  if (app.maxSpecies !== 256 && app.cachedAlignmentText) {
    app.maxSpecies = 256;
    syncParamInputs();
    runLiveInference({
      packId: app.packId,
      alignmentName: app.cachedAlignmentName,
      treeName: app.cachedTreeName,
      alignmentText: app.cachedAlignmentText,
      treeText: app.cachedTreeText,
      modelVariant: app.modelVariant,
      maxSpecies: app.maxSpecies,
      params: app.params
    });
    showToast('Parameters and N_max reset to pack defaults');
    return;
  }
  syncParamInputs();
  scheduleRecompute();
  showToast('Parameters reset to loaded pack defaults');
}

// ============================================================================
// LOAD SPECIFICATION PACK OR CUSTOM ALIGNMENT
// ============================================================================
async function loadPack(packId) {
  const pack = PACKS.find((p) => p.id === packId) || PACKS[0];
  app.packId = pack.id;
  $('pack-select').value = pack.id;
  app.modelVariant = pack.modelVariant;
  app.params = { ...pack.defaultParams };
  app.defaultParams = { ...pack.defaultParams };
  app.activePreset = 'balanced';
  app.filterFacet = 'all';
  app.searchQuery = '';
  $('pro-search').value = '';
  syncParamInputs();

  setBusy(true, `Fetching ${pack.name} alignment...`);
  try {
    const fastaRes = await fetch(pack.fastaUrl);
    if (!fastaRes.ok) throw new Error(`Failed to fetch ${pack.fastaUrl}`);
    const alignmentText = await fastaRes.text();

    let treeText = null;
    if (pack.treeUrl) {
      const treeRes = await fetch(pack.treeUrl);
      if (treeRes.ok) treeText = await treeRes.text();
    }

    app.cachedAlignmentText = alignmentText;
    app.cachedTreeText = treeText;
    app.cachedAlignmentName = pack.alignmentFile;
    app.cachedTreeName = pack.treeFile;

    await runLiveInference({
      packId: pack.id,
      alignmentName: pack.alignmentFile,
      treeName: pack.treeFile,
      alignmentText,
      treeText,
      modelVariant: pack.modelVariant,
      maxSpecies: app.maxSpecies,
      params: app.params,
      targetModule: pack.defaultModule
    });
  } catch (err) {
    setBusy(false);
    showToast(`Pack load error: ${err.message}`);
  }
}

async function runLiveInference({
  packId,
  alignmentName,
  treeName,
  alignmentText,
  treeText,
  modelVariant,
  maxSpecies = app.maxSpecies,
  params,
  targetModule = null
}) {
  setBusy(true, `Running local ONNX WASM inference (${modelVariant}.onnx, N_max=${maxSpecies})...`);
  try {
    const res = await callWorker('analyze', {
      packId,
      alignmentName,
      treeName,
      alignmentText,
      treeText,
      modelVariant,
      maxSpecies,
      params
    });
    app.result = res.result;
    app.defaultParams = { ...res.result.defaultParams };
    app.params = { ...res.result.params };
    syncParamInputs();

    // Auto-select the top selected / highest-LRT site so Inspector immediately shows rich evidence
    const sorted = [...app.result.rows].sort((a, b) => b.lrt - a.lrt);
    const firstInteresting =
      app.result.rows.find((r) => r.verdict === 'SELECTED') ||
      app.result.rows.find((r) => r.verdict === 'ARTIFACT') ||
      sorted[0];
    app.activeSite = firstInteresting ? firstInteresting.site : 1;

    if (targetModule) {
      app.module = targetModule;
      document.querySelectorAll('.module-tab').forEach((btn) => {
        const active = btn.dataset.module === targetModule;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-selected', String(active));
      });
    }

    setBusy(false);
    renderAll();
  } catch (err) {
    setBusy(false);
    showToast(`Inference error: ${err.message}`);
  }
}

// ============================================================================
// FILTERING & SORTING FOR COHORT MATRIX
// ============================================================================
function getFilteredRows() {
  if (!app.result) return [];
  let list = app.result.rows;

  // Faceted filter
  if (app.filterFacet === 'SELECTED') list = list.filter((r) => r.verdict === 'SELECTED');
  else if (app.filterFacet === 'SUGGESTIVE') list = list.filter((r) => r.verdict === 'SUGGESTIVE');
  else if (app.filterFacet === 'ARTIFACT') list = list.filter((r) => r.verdict === 'ARTIFACT');
  else if (app.filterFacet === 'SECTOR') list = list.filter((r) => Boolean(r.sectorId));
  else if (app.filterFacet === 'CHANGED') list = list.filter((r) => r.changed);
  else if (app.filterFacet.startsWith('S:')) {
    const sid = Number(app.filterFacet.slice(2));
    list = list.filter((r) => r.sectorId === sid);
  }

  // Regex / substring search
  const q = app.searchQuery.trim();
  if (q) {
    let re = null;
    try {
      re = new RegExp(q, 'i');
    } catch {
      re = null;
    }
    const ql = q.toLowerCase();
    list = list.filter((r) => {
      const hay = `c.${r.site} ${r.site} ${r.formula} ${r.verdict} ${r.consensusAa} ${r.sectorId ? 'S' + r.sectorId : ''} ${r.tempClass || ''}`;
      return re ? re.test(hay) : hay.toLowerCase().includes(ql);
    });
  }

  // Sort
  const dir = app.sortDir === 'asc' ? 1 : -1;
  return [...list].sort((a, b) => {
    const col = app.sortCol;
    if (col === 'site') return (a.site - b.site) * dir;
    if (col === 'verdict') return a.verdict.localeCompare(b.verdict) * dir;
    if (col === 'pVal') return (a.pVal - b.pVal) * dir;
    if (col === 'qVal') return (a.qVal - b.qVal) * dir;
    if (col === 'attn') return (a.attnConcentration - b.attnConcentration) * dir;
    return (a.lrt - b.lrt) * dir;
  });
}

// ============================================================================
// MAIN RENDER ORCHESTRATOR
// ============================================================================
function renderAll() {
  if (!app.result) return;
  renderTopBadgesAndDelta();
  renderTelemetryFooter();
  if (app.mode === 'guided') {
    $('pro-inspector-slot').innerHTML = '';
    renderGuidedView();
    renderInspector($('guided-inspector-slot'));
  } else {
    $('guided-inspector-slot').innerHTML = '';
    renderWorkbenchMatrix();
    renderInspector($('pro-inspector-slot'));
  }
}

function renderTopBadgesAndDelta() {
  const { summary, epistasis, phenotype, temporal, dmsRecords } = app.result;
  $('tab-count-selection').textContent = `${summary.nSelected}/${summary.nArtifact}qc`;
  $('tab-count-epistasis').textContent = `${epistasis.sectors.length}S·${epistasis.totalEdges}E`;
  $('tab-count-dms').textContent = `${dmsRecords.length}`;
  $('tab-count-phenotype').textContent = phenotype && !phenotype.error ? `${phenotype.sigCount}` : '—';
  $('tab-count-temporal').textContent = temporal && !temporal.error ? `${temporal.nConfirmed}` : '—';

  const pill = $('delta-pill');
  const ch = summary.deltaChanged || 0;
  if (ch > 0) {
    pill.classList.remove('clean');
    pill.textContent = `Δ ${ch} call${ch === 1 ? '' : 's'} changed vs. default`;
  } else {
    pill.classList.add('clean');
    pill.textContent = '0 calls changed';
  }
}

function renderTelemetryFooter() {
  const { meta, summary } = app.result;
  const distEngine = meta.tn93Used ? `${meta.tn93Release || 'veg/tn93'} WASM` : 'Patristic Tree';
  const verifyTag = meta.modelVerified ? 'SHA-256 ✓' : 'local';
  const taxaTag = meta.downsampled && meta.rawTaxaCount > meta.N
    ? `${meta.N}/${meta.rawTaxaCount} taxa (Faith's PD)`
    : `${meta.N} taxa`;
  $('telemetry-readout').textContent =
    `Zero server upload · ${meta.codonsPerSec.toLocaleString()} codons/s · ${meta.L} codons × ${taxaTag} in ${meta.inferElapsedMs} ms (re-eval ${meta.evalElapsedMs} ms) · ${meta.modelVariant}.onnx (${verifyTag}) · ${distEngine} · ${summary.nSelected} selected`;
}

// ============================================================================
// MODE A: GUIDED VIEW RENDERER
// ============================================================================
function renderGuidedView() {
  const { meta, summary, busted, epistasis, phenotype, temporal } = app.result;
  const pack = PACKS.find((p) => p.id === meta.packId);
  const taxaBadge = meta.downsampled && meta.rawTaxaCount > meta.N
    ? `${meta.N}/${meta.rawTaxaCount} taxa (Faith's PD)`
    : `${meta.N} taxa`;

  $('guided-pack-name').textContent = pack ? pack.name : meta.alignmentName;
  $('guided-pack-badge').textContent = `${meta.modelVariant}.onnx · ${meta.tn93Used ? 'TN93 WASM' : 'Tree'} · ${taxaBadge} × ${meta.L} codons`;
  $('guided-pack-desc').textContent = pack
    ? pack.description
    : `Custom local alignment (${meta.alignmentName}) scored entirely in-browser via ONNX Runtime WebAssembly.`;

  // Gene Omnibus & Cohort KPI Strip
  const bustedP = busted?.pAcat != null ? fmtP(busted.pAcat) : '—';
  const bustedProb = busted?.head?.selection_probability != null
    ? `Neural P = ${(busted.head.selection_probability * 100).toFixed(1)}%`
    : `Simes p = ${fmtP(busted?.pSimes)}`;

  $('guided-kpi-strip').innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">BUSTED Omnibus</div>
      <div class="kpi-value" style="color:${(busted?.pAcat ?? 1) <= 0.05 ? 'var(--pass-ink)' : 'var(--text-primary)'};">${bustedP}</div>
      <div class="kpi-sub">${esc(bustedProb)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Selected Codons</div>
      <div class="kpi-value" style="color:var(--pass-ink);">${summary.nSelected}</div>
      <div class="kpi-sub">+${summary.nSuggestive} suggestive (p≤${app.params.alphaMeme})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">QC Artifact Flags</div>
      <div class="kpi-value" style="color:${summary.nArtifact > 0 ? 'var(--fail-ink)' : 'var(--text-primary)'};">${summary.nArtifact}</div>
      <div class="kpi-sub">${summary.nPatches} hypergeometric patch${summary.nPatches === 1 ? '' : 'es'}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Epistatic Sectors</div>
      <div class="kpi-value">${epistasis.sectors.length}</div>
      <div class="kpi-sub">${epistasis.totalEdges} CESI edges (${epistasis.activeSites} sites)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">PhyloWAS Hits</div>
      <div class="kpi-value">${phenotype && !phenotype.error ? phenotype.sigCount : '—'}</div>
      <div class="kpi-sub">${phenotype && !phenotype.error ? `PARS ${phenotype.parsSignature}` : 'Select foreground in PhyloWAS'}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Temporal Sweeps</div>
      <div class="kpi-value">${temporal && !temporal.error ? temporal.nConfirmed : '—'}</div>
      <div class="kpi-sub">${temporal && !temporal.error ? `${temporal.datedCount} dated (${temporal.tMin}–${temporal.tMax})` : 'No dated headers detected'}</div>
    </div>
  `;

  // Faceted filter strip for Guided cards
  renderFacetPillsInto($('guided-filter-strip'));

  // Build plain-language summary cards depending on active module & active facet filter.
  // When a specific codon facet (Selected, Suggestive, Artifact, In Sector, S1..S3, Changed)
  // is selected, always project that filtered codon subset so every pill has immediate effect.
  const cardsEl = $('guided-cards-list');
  const isUnfiltered = app.filterFacet === 'all' && !app.searchQuery.trim();

  if (isUnfiltered && app.module === 'epistasis' && epistasis.sectors.length > 0) {
    $('guided-list-heading').textContent = 'Discovered 3D Epistatic Sectors (CESI)';
    $('guided-list-count').textContent = `${epistasis.sectors.length} sectors · ${epistasis.totalEdges} edges`;
    cardsEl.innerHTML = epistasis.sectors.map((sec) => {
      const leadSite = sec.sites[0] || 1;
      const isAct = sec.sites.includes(app.activeSite);
      return `<article class="guided-card ${isAct ? 'active' : ''}" data-select-site="${leadSite}">
        <div class="guided-card-head">
          <div class="guided-card-title">
            <span style="width:10px;height:10px;border-radius:99px;background:${sectorColor(sec.id)};display:inline-block;"></span>
            Sector ${sec.name} · ${sec.size} coupled residues
          </div>
          <span class="badge ${(sec.pPerm ?? 1) <= 0.05 ? 'badge-pass' : 'badge-warn'}">
            C = ${fmtNum(sec.coherence, 3)} ${sec.pPerm != null ? `(p=${fmtP(sec.pPerm)})` : ''}
          </span>
        </div>
        <div class="guided-card-narrative">
          Co-selected macromolecular cluster sharing branch attention across <strong>${sec.sharedTaxa}</strong> lineages (mean LRT = <span class="mono">${fmtNum(sec.meanLrt, 2)}</span>; null baseline <span class="mono">${fmtNum(sec.nullMean, 3)}</span>). Signature: <span class="mono">${esc(sec.parsSignature || sec.sites.map((s) => 'c.' + s).join(', '))}</span>.
        </div>
        <div class="guided-card-meta">
          <span class="mono">Sites: ${sec.sites.slice(0, 10).join(', ')}${sec.sites.length > 10 ? '…' : ''}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Visual Proof →</span>
        </div>
      </article>`;
    }).join('');
    return;
  }

  if (isUnfiltered && app.module === 'phenotype' && phenotype && !phenotype.error && phenotype.sites.length > 0) {
    $('guided-list-heading').textContent = `PhyloWAS Convergent Sites (${phenotype.description})`;
    $('guided-list-count').textContent = `${phenotype.sigCount} FDR-sig · ${phenotype.fgCount} fg / ${phenotype.bgCount} bg`;
    cardsEl.innerHTML = phenotype.sites.slice(0, 24).map((h) => {
      const isAct = h.site === app.activeSite;
      const sig = h.qValue <= app.params.phenoAlpha;
      return `<article class="guided-card ${isAct ? 'active' : ''}" data-select-site="${h.site}">
        <div class="guided-card-head">
          <div class="guided-card-title">Codon ${h.site} · ${esc(h.wtAa)}→${esc(h.derivedAa)}</div>
          <span class="badge ${sig ? 'badge-pass' : 'badge-basal'}">${sig ? '✓' : '·'} ρ = ${fmtNum(h.rho, 3)} (q=${fmtP(h.qValue)})</span>
        </div>
        <div class="guided-card-narrative">
          Derived residue <strong>${esc(h.derivedAa)}</strong> occurs in <strong>${fmtNum(h.fgFreqPct, 1)}%</strong> of foreground taxa vs. <strong>${fmtNum(h.bgFreqPct, 1)}%</strong> of background lineages, with directional selection projection <span class="mono">ρ = ${fmtNum(h.rho, 3)}</span> and neural LRT = <span class="mono">${fmtNum(h.lrt, 2)}</span>.
        </div>
        <div class="guided-card-meta">
          <span class="mono">Direction: ${h.direction} · Score: ${fmtNum(h.score, 2)}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Proof →</span>
        </div>
      </article>`;
    }).join('');
    return;
  }

  if (isUnfiltered && app.module === 'temporal' && temporal && !temporal.error && temporal.sites.length > 0) {
    $('guided-list-heading').textContent = `Temporal Selection Waves (${temporal.tMin}–${temporal.tMax})`;
    $('guided-list-count').textContent = `${temporal.nConfirmed} confirmed sweeps · ${temporal.nCandidates} candidates`;
    cardsEl.innerHTML = temporal.sites.slice(0, 24).map((t) => {
      const isAct = t.site === app.activeSite;
      const bCls = t.isConfirmed ? 'badge-pass' : t.isCandidate ? 'badge-warn' : 'badge-basal';
      return `<article class="guided-card ${isAct ? 'active' : ''}" data-select-site="${t.site}">
        <div class="guided-card-head">
          <div class="guided-card-title">Codon ${t.site} · ${esc(t.mutation)}</div>
          <span class="badge ${bCls}">${t.isConfirmed ? '✓' : '~'} ${esc(t.classification)}</span>
        </div>
        <div class="guided-card-narrative">
          Selection velocity peaks at calendar year <strong>${t.peakTime}</strong> (fPCA shape gate <span class="mono">R² = ${fmtNum(t.r2Fpca, 2)}</span>, date-shuffle <span class="mono">p_perm = ${fmtP(t.pPerm)}</span>, static LRT = <span class="mono">${fmtNum(t.lrt, 2)}</span>).
        </div>
        <div class="guided-card-meta">
          <span class="mono">Peak v_sel: ${t.peakIntensity.toExponential(2)} · AUC: ${t.auc.toExponential(2)}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Wave Curve →</span>
        </div>
      </article>`;
    }).join('');
    return;
  }

  // Default Guided cards: top flagged/selected/suggestive/artifact codons with plain-language explanations
  const filtered = getFilteredRows();
  const displayRows = app.filterFacet === 'all' && !app.searchQuery
    ? filtered.filter((r) => r.verdict !== 'INVARIABLE').slice(0, 30)
    : filtered.slice(0, 30);

  $('guided-list-heading').textContent = 'Codon Selection & QC Verdicts (Top Ranked)';
  $('guided-list-count').textContent = `Showing ${displayRows.length} of ${filtered.length} codons`;

  if (displayRows.length === 0) {
    cardsEl.innerHTML = `<div class="guided-card"><div class="guided-card-narrative">No codons match the active filter. Try resetting filters or switching preset to <strong>High-Sensitivity Screening</strong>.</div></div>`;
    return;
  }

  cardsEl.innerHTML = displayRows.map((r) => {
    const isAct = r.site === app.activeSite;
    const topTax = r.topTaxa?.[0];
    let explanation = '';
    if (r.verdict === 'SELECTED') {
      explanation = `Passed all 4 HyphAeon gates: neural LRT = <strong>${fmtNum(r.lrt, 2)}</strong> (mixture p = ${fmtP(r.pVal)}, BH FDR q = ${fmtP(r.qVal)}) with clean QC spacing. Dominant signal driven by <strong>${esc(topTax?.taxon || 'multiple lineages')}</strong> (${esc(topTax?.aa || r.consensusAa)}).`;
    } else if (r.verdict === 'ARTIFACT') {
      explanation = `Elevated neural LRT (${fmtNum(r.lrt, 2)}, p = ${fmtP(r.pVal)}) but <strong>flagged by Gate 4 Alignment QC</strong>: sits inside hypergeometric patch QC#${r.patch?.id} (codons ${r.patch?.start}–${r.patch?.end}, p_local = ${fmtP(r.patch?.pLocal)}), indicative of a local frame/indel assembly artifact.`;
    } else if (r.verdict === 'SUGGESTIVE') {
      explanation = `Nominally significant episodic selection (LRT = ${fmtNum(r.lrt, 2)}, p = ${fmtP(r.pVal)} ≤ ${app.params.alphaMeme}) with clean QC, but BH FDR q = ${fmtP(r.qVal)} exceeds the strict ${app.params.qFdr} cutoff.`;
    } else {
      explanation = `Background neutral or purifying evolution (LRT = ${fmtNum(r.lrt, 2)}, p = ${fmtP(r.pVal)}) across ${r.distinctAas} observed amino acid states (H = ${fmtNum(r.entropy, 2)} bits).`;
    }
    return `<article class="guided-card ${isAct ? 'active' : ''}" data-select-site="${r.site}">
      <div class="guided-card-head">
        <div class="guided-card-title">
          <span>${esc(r.formula)}</span>
          ${r.sectorId ? `<span class="badge badge-info">Sector S${r.sectorId}</span>` : ''}
          ${r.changed ? `<span class="badge badge-warn">Δ tuned</span>` : ''}
        </div>
        ${verdictBadge(r.verdict)}
      </div>
      <div class="guided-card-narrative">${explanation}</div>
      <div class="guided-card-meta">
        ${gateStripHtml(r.gates)}
        <span style="color:var(--accent-primary);font-weight:600;">Inspect Visual Proof →</span>
      </div>
    </article>`;
  }).join('');
}

// ============================================================================
// MODE B: PRO WORKBENCH COHORT MATRIX RENDERER
// ============================================================================
function renderFacetPillsInto(container) {
  const { summary, epistasis } = app.result;
  const pills = [
    { id: 'all', label: 'All', n: app.result.rows.length },
    { id: 'SELECTED', label: 'Selected ✓', n: summary.nSelected },
    { id: 'SUGGESTIVE', label: 'Suggestive ~', n: summary.nSuggestive },
    { id: 'ARTIFACT', label: 'Artifact ✗', n: summary.nArtifact },
    { id: 'SECTOR', label: 'In Sector', n: app.result.rows.filter((r) => r.sectorId).length }
  ];
  if (summary.deltaChanged > 0) {
    pills.push({ id: 'CHANGED', label: 'Changed Δ', n: summary.deltaChanged });
  }
  for (const sec of epistasis.sectors.slice(0, 3)) {
    pills.push({ id: `S:${sec.id}`, label: sec.name, n: sec.size });
  }

  container.innerHTML = pills
    .map(
      (p) =>
        `<button class="filter-pill ${app.filterFacet === p.id ? 'active' : ''}" data-facet="${esc(p.id)}" type="button">${esc(p.label)} <span class="pill-n">${p.n}</span></button>`
    )
    .join('');
}

function renderWorkbenchMatrix() {
  const { epistasis, phenotype, temporal, dmsRecords } = app.result;
  renderFacetPillsInto($('pro-filter-pills'));

  // Module-specific contextual control banner above the matrix
  const banner = $('module-context-banner');
  if (app.module === 'epistasis') {
    banner.classList.remove('hidden');
    banner.innerHTML = `
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <strong>Epistatic Sectors (CESI):</strong>
        ${
          epistasis.sectors.length > 0
            ? epistasis.sectors
                .map(
                  (s) =>
                    `<button class="filter-pill ${app.filterFacet === 'S:' + s.id ? 'active' : ''}" data-facet="S:${s.id}" type="button">
                      <span style="width:7px;height:7px;border-radius:99px;background:${sectorColor(s.id)};display:inline-block;"></span>
                      ${s.name} (${s.size} sites · C=${fmtNum(s.coherence, 2)}${s.pPerm != null ? ' · p=' + fmtP(s.pPerm) : ''})
                    </button>`
                )
                .join('')
            : `<span class="mono" style="color:var(--text-muted);">No sectors ≥ ${app.params.minCliqueSize} sites at C≥${app.params.minCoherence} (lower cos_min or CESI_min in ribbon)</span>`
        }
      </div>
      <span class="mono" style="color:var(--text-secondary);">${epistasis.totalEdges} co-selection edges</span>
    `;
  } else if (app.module === 'dms') {
    banner.classList.remove('hidden');
    banner.innerHTML = `
      <div><strong>In Silico Digital DMS (ESSM):</strong> ${dmsRecords.length} site${dmsRecords.length === 1 ? '' : 's'} swept (19 AA substitutions/site via live ONNX WASM)</div>
      <div style="display:flex;gap:6px;">
        <button id="btn-dms-active" class="btn btn-sm" type="button">Sweep Active Codon c.${app.activeSite}</button>
        <button id="btn-dms-top8" class="btn btn-sm btn-primary" type="button">Sweep Top 8 Selected Codons</button>
      </div>
    `;
  } else if (app.module === 'phenotype') {
    banner.classList.remove('hidden');
    const presetOpts = ['<option value="">— Preset —</option>']
      .concat(
        app.phenoPresets.map(
          (p) => `<option value="${esc(p)}" ${app.params.phenoPreset === p ? 'selected' : ''}>${esc(p)}</option>`
        )
      )
      .join('');
    banner.innerHTML = `
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
        <strong>PhyloWAS / PARS:</strong>
        <select id="pheno-preset-sel" class="param-select">${presetOpts}</select>
        <input id="pheno-fg-input" class="param-input wide" type="text" placeholder="Foreground taxa (comma/regex)" value="${esc(app.params.phenoForeground || '')}" />
        <button id="btn-run-pheno" class="btn btn-sm btn-primary" type="button">Compute PhyloWAS</button>
      </div>
      <span class="mono" style="color:var(--text-secondary);">
        ${
          phenotype && !phenotype.error
            ? `${phenotype.fgCount} fg / ${phenotype.bgCount} bg · Ψ=${fmtNum(phenotype.spectralEnergy, 2)} · PARS ${esc(phenotype.parsSignature)}`
            : phenotype?.error
              ? `Note: ${esc(phenotype.error)}`
              : 'Pick a preset or enter foreground taxa'
        }
      </span>
    `;
  } else if (app.module === 'temporal') {
    banner.classList.remove('hidden');
    banner.innerHTML = `
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <strong>Temporal Surveillance:</strong>
        <select id="temp-mode-sel" class="param-select">
          <option value="auto" ${app.params.temporalSweepMode === 'auto' ? 'selected' : ''}>mode: auto</option>
          <option value="episodic" ${app.params.temporalSweepMode === 'episodic' ? 'selected' : ''}>mode: episodic</option>
          <option value="fixation" ${app.params.temporalSweepMode === 'fixation' ? 'selected' : ''}>mode: fixation</option>
        </select>
        <label class="param-label">bw <input id="temp-bw-in" class="param-input" type="number" step="0.1" min="0" value="${app.params.temporalBandwidth || 0}" title="0 = automatic Silverman/timespan bandwidth" /></label>
        <button id="btn-run-temp" class="btn btn-sm btn-primary" type="button">Update Waves</button>
      </div>
      <span class="mono" style="color:var(--text-secondary);">
        ${
          temporal && !temporal.error
            ? `${temporal.datedCount} dated (${temporal.tMin}–${temporal.tMax}) · bw=${temporal.bandwidth} · ${temporal.nConfirmed} confirmed / ${temporal.nCandidates} cand`
            : 'Load H5N1 HA Temporal pack or a FASTA with sampling dates in headers'
        }
      </span>
    `;
  } else {
    banner.classList.add('hidden');
  }

  // Render specialized table view for Epistasis Edges or DMS or PhyloWAS or Temporal when appropriate,
  // while keeping EVERY row linked to `activeSite` for synchronized Inspector triage!
  const thead = $('cohort-thead');
  const tbody = $('cohort-tbody');
  const allowedSiteSet = app.filterFacet !== 'all' || app.searchQuery.trim()
    ? new Set(getFilteredRows().map((r) => r.site))
    : null;

  if (app.module === 'epistasis' && epistasis.edges.length > 0 && app.filterFacet === 'all') {
    thead.innerHTML = `<tr>
      <th>Pair (Source ↔ Target)</th>
      <th>Sector</th>
      <th class="num">CESI</th>
      <th class="num">Cosine</th>
      <th class="num">Shared</th>
      <th class="num">LRT_u / LRT_v</th>
      <th class="num">FDR q</th>
    </tr>`;
    const q = app.searchQuery.trim().toLowerCase();
    const edges = q
      ? epistasis.edges.filter((e) => `${e.source} ${e.target} ${e.refU}${e.source} ${e.refV}${e.target}`.toLowerCase().includes(q))
      : epistasis.edges;
    tbody.innerHTML = edges.slice(0, 250).map((e) => {
      const sel = e.source === app.activeSite || e.target === app.activeSite;
      const su = app.result.rows[e.source - 1]?.sectorId;
      return `<tr class="${sel ? 'selected' : ''}" data-site="${e.source}">
        <td class="mono"><strong>${esc(e.refU)}${e.source}</strong> ↔ <strong>${esc(e.refV)}${e.target}</strong></td>
        <td>${su ? `<span class="badge badge-info">S${su}</span>` : '<span class="mono" style="color:var(--text-muted)">—</span>'}</td>
        <td class="num"><strong>${fmtNum(e.cesi, 2)}</strong></td>
        <td class="num">${fmtNum(e.similarity, 3)}</td>
        <td class="num">${e.sharedTaxa}</td>
        <td class="num">${fmtNum(e.lrtU, 1)} / ${fmtNum(e.lrtV, 1)}</td>
        <td class="num">${fmtP(e.qFdr)}</td>
      </tr>`;
    }).join('');
    return;
  }

  if (app.module === 'dms' && dmsRecords.length > 0) {
    thead.innerHTML = `<tr>
      <th>Codon</th>
      <th>WT AA</th>
      <th class="num">Base LRT</th>
      <th class="num">Plasticity Φ</th>
      <th class="num">Mean ΔLRT</th>
      <th class="num">Max ΔLRT</th>
      <th class="num">Min ΔLRT</th>
    </tr>`;
    const list = allowedSiteSet ? dmsRecords.filter((d) => allowedSiteSet.has(d.site)) : dmsRecords;
    tbody.innerHTML = list.map((d) => {
      const sel = d.site === app.activeSite;
      return `<tr class="${sel ? 'selected' : ''}" data-site="${d.site}">
        <td class="mono"><strong>c.${d.site}</strong></td>
        <td class="mono">${esc(d.wt_aa)}</td>
        <td class="num">${fmtNum(d.baseline_lrt, 2)}</td>
        <td class="num"><strong>${fmtNum(d.intrinsic_plasticity, 3)}</strong></td>
        <td class="num">${fmtNum(d.mean_delta_lrt, 3)}</td>
        <td class="num" style="color:var(--pass-ink)">+${fmtNum(d.max_delta_lrt, 2)}</td>
        <td class="num" style="color:var(--fail-ink)">${fmtNum(d.min_delta_lrt, 2)}</td>
      </tr>`;
    }).join('');
    return;
  }

  if (app.module === 'phenotype' && phenotype && !phenotype.error && phenotype.sites.length > 0) {
    thead.innerHTML = `<tr>
      <th>Codon</th>
      <th>Shift</th>
      <th>Verdict</th>
      <th class="num"><span style="text-transform:none;">ρ</span> Assoc</th>
      <th class="num">FG %</th>
      <th class="num">BG %</th>
      <th class="num">LRT</th>
      <th class="num">FDR q</th>
    </tr>`;
    const list = allowedSiteSet ? phenotype.sites.filter((h) => allowedSiteSet.has(h.site)) : phenotype.sites;
    tbody.innerHTML = list.slice(0, 250).map((h) => {
      const sel = h.site === app.activeSite;
      const sig = h.qValue <= app.params.phenoAlpha;
      return `<tr class="${sel ? 'selected' : ''}" data-site="${h.site}">
        <td class="mono"><strong>c.${h.site}</strong></td>
        <td class="mono">${esc(h.wtAa)}→${esc(h.derivedAa)}</td>
        <td><span class="badge ${sig ? 'badge-pass' : 'badge-basal'}">${sig ? '✓ PHENO' : '· BG'}</span></td>
        <td class="num" style="color:${h.rho >= 0 ? 'var(--pass-ink)' : 'var(--accent-primary)'}">${fmtNum(h.rho, 3)}</td>
        <td class="num">${fmtNum(h.fgFreqPct, 1)}%</td>
        <td class="num">${fmtNum(h.bgFreqPct, 1)}%</td>
        <td class="num">${fmtNum(h.lrt, 2)}</td>
        <td class="num">${fmtP(h.qValue)}</td>
      </tr>`;
    }).join('');
    return;
  }

  if (app.module === 'temporal' && temporal && !temporal.error && temporal.sites.length > 0) {
    thead.innerHTML = `<tr>
      <th>Codon</th>
      <th>Mutation</th>
      <th>Temporal Class</th>
      <th class="num">Peak Yr</th>
      <th class="num">R² fPCA</th>
      <th class="num">p_perm</th>
      <th class="num">Static LRT</th>
    </tr>`;
    const list = allowedSiteSet ? temporal.sites.filter((t) => allowedSiteSet.has(t.site)) : temporal.sites;
    tbody.innerHTML = list.slice(0, 250).map((t) => {
      const sel = t.site === app.activeSite;
      const bCls = t.isConfirmed ? 'badge-pass' : t.isCandidate ? 'badge-warn' : 'badge-basal';
      return `<tr class="${sel ? 'selected' : ''}" data-site="${t.site}">
        <td class="mono"><strong>c.${t.site}</strong></td>
        <td class="mono">${esc(t.mutation)}</td>
        <td><span class="badge ${bCls}">${t.isConfirmed ? '✓' : '~'} ${esc(t.classification)}</span></td>
        <td class="num"><strong>${t.peakTime}</strong></td>
        <td class="num">${fmtNum(t.r2Fpca, 2)}</td>
        <td class="num">${fmtP(t.pPerm)}</td>
        <td class="num">${fmtNum(t.lrt, 2)}</td>
      </tr>`;
    }).join('');
    return;
  }

  // Primary High-Density Cohort Matrix (all codons 1..L)
  const arrow = (col) => (app.sortCol === col ? (app.sortDir === 'asc' ? ' ▲' : ' ▼') : '');
  thead.innerHTML = `<tr>
    <th data-sort="site">Codon${arrow('site')}</th>
    <th data-sort="verdict">Verdict${arrow('verdict')}</th>
    <th>Canonical Call</th>
    <th>Evidence</th>
    <th>4-Gate Strip</th>
    <th class="num" data-sort="lrt">LRT${arrow('lrt')}</th>
    <th class="num" data-sort="pVal">p-val${arrow('pVal')}</th>
    <th class="num" data-sort="qVal">FDR q${arrow('qVal')}</th>
    <th class="num" data-sort="attn">Conc${arrow('attn')}</th>
  </tr>`;

  const rows = getFilteredRows();
  let maxLrt = 10;
  for (const r of app.result.rows) if (r.lrt > maxLrt) maxLrt = r.lrt;

  tbody.innerHTML = rows
    .map((r) => {
      const isSel = r.site === app.activeSite;
      const cls = `${isSel ? 'selected' : ''} ${r.changed ? 'changed-row' : ''}`.trim();
      return `<tr class="${cls}" data-site="${r.site}">
        <td class="mono"><strong>c.${r.site}</strong>${r.sectorId ? ` <span style="color:${sectorColor(r.sectorId)};font-weight:700;">S${r.sectorId}</span>` : ''}</td>
        <td>${verdictBadge(r.verdict)}</td>
        <td><span class="copy-formula" data-copy="${esc(r.formula)}" title="Click to copy canonical formula">${esc(r.formula)}</span></td>
        <td>${renderRowSparkSvg(r, maxLrt)}</td>
        <td>${gateStripHtml(r.gates)}</td>
        <td class="num"><strong>${fmtNum(r.lrt, 2)}</strong></td>
        <td class="num">${fmtP(r.pVal)}</td>
        <td class="num">${fmtP(r.qVal)}</td>
        <td class="num">${fmtNum(r.attnConcentration, 2)}</td>
      </tr>`;
    })
    .join('');
}

// ============================================================================
// PILLAR 3: SYNCHRONIZED MULTI-TRACK EVIDENCE INSPECTOR
// ============================================================================
function renderInspector(slotEl) {
  if (!slotEl || !app.result) return;
  const rows = app.result.rows;
  const row = rows[Math.max(0, Math.min(rows.length - 1, app.activeSite - 1))];
  if (!row) return;

  const { params, dmsRecords, cfRecords } = app.result;
  const dmsRec = dmsRecords.find((d) => d.site === row.site) || null;
  const cfRec = cfRecords[String(row.site)] || cfRecords[row.site] || null;
  const { svgHtml, layout } = renderMultiTrackSvg({
    result: app.result,
    activeSite: row.site,
    module: app.module
  });
  app.trackLayout = layout;

  // Quantitative 4-Gate Falsification Scorecard (exact observed vs threshold)
  const g1Text = `${row.distinctAas} AA state${row.distinctAas === 1 ? '' : 's'}, ${row.nonConsCount} non-consensus taxa (req ≥ 2 AA states)`;
  const g2Text = `LRT = ${fmtNum(row.lrt, 3)} (req ≥ ${params.lrtMin}), MEME mixture p = ${fmtP(row.pVal)} (req ≤ ${params.alphaMeme})`;
  const g3Text = `BH FDR q = ${fmtP(row.qVal)} (cutoff ≤ ${params.qFdr}) across ${app.result.meta.variableSites} variable codons`;
  const g4Text = row.patch
    ? `Confirmed OCI artifact QC#${row.patch.id} (codons ${row.patch.start}–${row.patch.end}, OCI=${row.patch.oci}, run=${row.patch.topRun}, taxon=${row.patch.topTaxon || 'outlier'}, p_local=${fmtP(row.patch.pLocal)})`
    : `Clean of single-taxon OCI artifact patches (p_local > ${params.patchPThresh} or low OCI)`;

  // Top Co-Selection Partners for active codon
  const partners = (app.result.epistasis?.edges || [])
    .filter((e) => e.source === row.site || e.target === row.site)
    .slice(0, 5);

  // Digital DMS 19-AA grid if computed for this codon
  let dmsHtml = '';
  if (dmsRec && dmsRec.mutant_deltas) {
    const entries = Object.entries(dmsRec.mutant_deltas).sort((a, b) => b[1] - a[1]);
    dmsHtml = `
      <div class="inspector-section-title">
        <span>In Silico Digital DMS (ESSM · 19 AA Substitutions at c.${row.site} ${esc(dmsRec.wt_aa)})</span>
        <span class="mono">Φ=${fmtNum(dmsRec.intrinsic_plasticity, 3)} · mean Δ=${fmtNum(dmsRec.mean_delta_lrt, 2)}</span>
      </div>
      <div class="dms-grid">
        ${entries
          .map(([aa, delta]) => {
            const pos = delta >= 0.5;
            const neg = delta <= -0.5;
            const bg = pos ? 'var(--pass-bg)' : neg ? 'var(--fail-bg)' : 'var(--bg-canvas)';
            const bd = pos ? 'var(--pass-border)' : neg ? 'var(--fail-border)' : 'var(--border-hairline)';
            const ink = pos ? 'var(--pass-ink)' : neg ? 'var(--fail-ink)' : 'var(--text-secondary)';
            return `<div class="dms-cell" style="background:${bg};border-color:${bd};color:${ink};" title="${esc(dmsRec.wt_aa)}${row.site}${esc(aa)}: ΔLRT = ${fmtNum(delta, 3)}">
              <div class="dms-cell-aa">${esc(aa)}</div>
              <div class="dms-cell-val">${delta >= 0 ? '+' : ''}${fmtNum(delta, 1)}</div>
            </div>`;
          })
          .join('')}
      </div>
    `;
  }

  // Counterfactual Attribution leave-one-out drivers if computed
  let cfHtml = '';
  if (cfRec && Array.isArray(cfRec.driving_species)) {
    const epoch = cfRec.when_selection_occurred?.evolutionary_epoch || '—';
    const mode = cfRec.when_selection_occurred?.mode_of_adaptation || '—';
    cfHtml = `
      <div class="inspector-section-title">
        <span>Counterfactual Leave-One-Out Attribution (c.${row.site})</span>
        <span class="mono">${esc(epoch)}</span>
      </div>
      <div style="padding:6px 12px;font-size:11.5px;color:var(--text-secondary);border-bottom:1px solid var(--border-hairline);">
        Adaptive regime: <strong>${esc(mode)}</strong> · Weighted patristic depth ratio = <span class="mono">${fmtNum(cfRec.when_selection_occurred?.tree_depth_ratio, 3)}</span>
      </div>
      <table class="mini-table">
        <thead><tr><th>Taxon</th><th>AA</th><th class="num">ΔLRT (Masked)</th><th class="num">% Signal</th></tr></thead>
        <tbody>
          ${cfRec.driving_species
            .slice(0, 6)
            .map(
              (d) => `<tr>
                <td class="mono">${esc(d.taxon || d.species)}</td>
                <td class="mono">${esc(d.aa || d.derived_aa || '-')}</td>
                <td class="num" style="color:${d.delta_lrt > 0 ? 'var(--pass-ink)' : 'var(--text-muted)'}">${d.delta_lrt > 0 ? '+' : ''}${fmtNum(d.delta_lrt, 3)}</td>
                <td class="num">${fmtNum(d.pct_signal_explained, 1)}%</td>
              </tr>`
            )
            .join('')}
        </tbody>
      </table>
    `;
  }

  slotEl.innerHTML = `
    <div class="inspector-card">
      <div class="inspector-head">
        <div class="inspector-title">
          <span class="mono">${esc(row.formula)}</span>
          ${verdictBadge(row.verdict)}
          ${row.sectorId ? `<span class="badge badge-info">Sector S${row.sectorId}</span>` : ''}
          ${row.changed ? `<span class="badge badge-warn">Δ tuned (was ${row.defaultVerdict})</span>` : ''}
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button id="btn-inspect-dms" class="btn btn-sm" type="button" title="Run 19-mutant in silico Deep Mutational Scanning via ONNX WASM">
            ${dmsRec ? '✓ DMS Cached' : 'Run Digital DMS'}
          </button>
          <button id="btn-inspect-cf" class="btn btn-sm" type="button" title="Run taxon-masking counterfactual leave-one-out attribution via ONNX WASM">
            ${cfRec ? '✓ Counterfactual Cached' : 'Audit Taxa (CF)'}
          </button>
          <button id="btn-inspect-copy" class="btn btn-sm" type="button" title="Copy JSON record (Shortcut: c)">
            Copy <kbd>c</kbd>
          </button>
        </div>
      </div>

      <!-- 1. Quantitative 4-Gate Falsification Scorecard -->
      <div class="inspector-section-title">
        <span>Quantitative 4-Gate Falsification Scorecard</span>
        <span class="mono">Observed vs. Required Threshold</span>
      </div>
      <div class="scorecard-list">
        <div class="scorecard-row">
          <span class="scorecard-name">G1 · Site Variability</span>
          <span class="scorecard-math">${g1Text}</span>
          <span class="badge ${row.gates.g1 ? 'badge-pass' : 'badge-basal'}">${row.gates.g1 ? 'PASS ✓' : 'INV ·'}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G2 · Episodic Selection</span>
          <span class="scorecard-math">${g2Text}</span>
          <span class="badge ${row.gates.g2 ? 'badge-pass' : 'badge-basal'}">${row.gates.g2 ? 'PASS ✓' : 'FAIL ·'}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G3 · Multiple Testing</span>
          <span class="scorecard-math">${g3Text}</span>
          <span class="badge ${row.gates.g3 ? 'badge-pass' : row.gates.g2 ? 'badge-warn' : 'badge-basal'}">${row.gates.g3 ? 'PASS ✓' : row.gates.g2 ? 'WARN ~' : 'FAIL ·'}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G4 · Artifact Patch QC</span>
          <span class="scorecard-math">${g4Text}</span>
          <span class="badge ${row.gates.g4 ? 'badge-pass' : 'badge-fail'}">${row.gates.g4 ? 'PASS ✓' : 'FAIL ✗'}</span>
        </div>
      </div>
    </div>

    <!-- 2. Coordinate-Aligned 4-Track Visual Evidence Canvas -->
    <div class="inspector-card">
      <div class="coord-readout" id="coord-readout">
        <span>Coord: <strong>c.${row.site}</strong></span>
        <span>AA: <strong>${esc(row.consensusAa)}</strong> (${row.distinctAas} states)</span>
        <span>LRT: <strong>${fmtNum(row.lrt, 2)}</strong></span>
        <span>p: <strong>${fmtP(row.pVal)}</strong></span>
        <span>q: <strong>${fmtP(row.qVal)}</strong></span>
        <span>Sector: <strong>${row.sectorId ? 'S' + row.sectorId : '—'}</strong></span>
        <span>Attn Conc: <strong>${fmtNum(row.attnConcentration, 3)}</strong></span>
      </div>
      <div class="tracks-wrap">${svgHtml}</div>
    </div>

    <!-- 3. Driving Lineages, Co-Selection Partners, Digital DMS & Counterfactual Proof -->
    <div class="inspector-card">
      ${dmsHtml}
      ${cfHtml}
      <div class="inspector-section-title">
        <span>Top Attention-Attributed Taxa at Codon ${row.site}</span>
        <span class="mono">Root Attention Weight · State</span>
      </div>
      <table class="mini-table">
        <thead>
          <tr><th>Taxon</th><th>Codon / AA</th><th>State</th><th class="num">Root Attention</th></tr>
        </thead>
        <tbody>
          ${(row.topTaxa || [])
            .slice(0, 6)
            .map(
              (t) => `<tr>
                <td class="mono" style="max-width:190px;overflow:hidden;text-overflow:ellipsis;" title="${esc(t.taxon)}">${esc(t.taxon)}</td>
                <td class="mono">${esc(t.codon)} / <strong>${esc(t.aa)}</strong></td>
                <td><span class="badge ${t.isNonCons ? 'badge-warn' : 'badge-basal'}">${t.isNonCons ? 'DERIVED' : 'CONSENSUS'}</span></td>
                <td class="num">${fmtNum(t.attn, 5)}</td>
              </tr>`
            )
            .join('')}
        </tbody>
      </table>

      ${
        partners.length > 0
          ? `<div class="inspector-section-title">
              <span>Co-Selected Epistatic Partners (Click to Jump)</span>
              <span class="mono">${partners.length} shown</span>
            </div>
            <table class="mini-table">
              <thead><tr><th>Partner</th><th class="num">CESI</th><th class="num">Cosine</th><th class="num">Shared</th><th class="num">FDR q</th></tr></thead>
              <tbody>
                ${partners
                  .map((e) => {
                    const pSite = e.source === row.site ? e.target : e.source;
                    const pAa = e.source === row.site ? e.refV : e.refU;
                    return `<tr style="cursor:pointer;" data-jump-site="${pSite}">
                      <td class="mono" style="color:var(--accent-primary);font-weight:600;">c.${pSite} (${esc(pAa)}) →</td>
                      <td class="num"><strong>${fmtNum(e.cesi, 2)}</strong></td>
                      <td class="num">${fmtNum(e.similarity, 3)}</td>
                      <td class="num">${e.sharedTaxa}</td>
                      <td class="num">${fmtP(e.qFdr)}</td>
                    </tr>`;
                  })
                  .join('')}
              </tbody>
            </table>`
          : ''
      }
    </div>
  `;

  attachCrosshairListeners(slotEl);
}

// ============================================================================
// LINKED 4-TRACK CROSSHAIR SCRUBBING
// ============================================================================
function attachCrosshairListeners(slotEl) {
  const svg = slotEl.querySelector('#inspector-tracks-svg');
  const hairline = slotEl.querySelector('#track-crosshair');
  const readout = slotEl.querySelector('#coord-readout');
  if (!svg || !hairline || !readout || !app.trackLayout || !app.result) return;

  const { W, padL, plotW, L } = app.trackLayout;

  function siteFromClientX(clientX) {
    const rect = svg.getBoundingClientRect();
    const svgX = ((clientX - rect.left) / Math.max(1, rect.width)) * W;
    const rel = Math.max(0, Math.min(1, (svgX - padL) / plotW));
    const site1 = Math.max(1, Math.min(L, Math.round(rel * (L - 1) + 1)));
    const snappedX = padL + ((site1 - 0.5) / Math.max(1, L)) * plotW;
    return { site1, snappedX };
  }

  function updateReadoutFor(site1) {
    const r = app.result.rows[site1 - 1];
    if (!r) return;
    readout.innerHTML = `
      <span>Coord: <strong>c.${r.site}</strong></span>
      <span>AA: <strong>${esc(r.consensusAa)}</strong> (${r.distinctAas} states)</span>
      <span>LRT: <strong>${fmtNum(r.lrt, 2)}</strong></span>
      <span>p: <strong>${fmtP(r.pVal)}</strong></span>
      <span>q: <strong>${fmtP(r.qVal)}</strong></span>
      <span>Sector: <strong>${r.sectorId ? 'S' + r.sectorId : '—'}</strong></span>
      <span>Attn Conc: <strong>${fmtNum(r.attnConcentration, 3)}</strong></span>
    `;
  }

  svg.addEventListener('mousemove', (ev) => {
    const { site1, snappedX } = siteFromClientX(ev.clientX);
    hairline.setAttribute('x1', snappedX.toFixed(1));
    hairline.setAttribute('x2', snappedX.toFixed(1));
    hairline.setAttribute('opacity', '0.85');
    updateReadoutFor(site1);
  });

  svg.addEventListener('mouseleave', () => {
    hairline.setAttribute('opacity', '0');
    updateReadoutFor(app.activeSite);
  });

  svg.addEventListener('click', (ev) => {
    const { site1 } = siteFromClientX(ev.clientX);
    selectSite(site1, true);
  });
}

// ============================================================================
// SITE SELECTION & KEYBOARD TRIAGE
// ============================================================================
function selectSite(site1, scrollRow = false) {
  if (!app.result) return;
  const clamped = Math.max(1, Math.min(app.result.rows.length, Number(site1) || 1));
  app.activeSite = clamped;

  if (app.mode === 'pro') {
    document.querySelectorAll('#cohort-tbody tr').forEach((tr) => {
      const match = Number(tr.dataset.site) === clamped;
      tr.classList.toggle('selected', match);
      if (match && scrollRow) tr.scrollIntoView({ block: 'nearest' });
    });
    renderInspector($('pro-inspector-slot'));
  } else {
    document.querySelectorAll('.guided-card[data-select-site]').forEach((card) => {
      card.classList.toggle('active', Number(card.dataset.selectSite) === clamped);
    });
    renderInspector($('guided-inspector-slot'));
  }
}

function stepMatrix(delta) {
  if (!app.result) return;
  const visibleRows = Array.from(document.querySelectorAll('#cohort-tbody tr[data-site]'));
  if (app.mode === 'pro' && visibleRows.length > 0) {
    const sites = visibleRows.map((tr) => Number(tr.dataset.site));
    let idx = sites.indexOf(app.activeSite);
    if (idx === -1) idx = 0;
    else idx = Math.max(0, Math.min(sites.length - 1, idx + delta));
    selectSite(sites[idx], true);
  } else {
    const rows = getFilteredRows();
    if (rows.length === 0) return;
    let idx = rows.findIndex((r) => r.site === app.activeSite);
    if (idx === -1) idx = 0;
    else idx = Math.max(0, Math.min(rows.length - 1, idx + delta));
    selectSite(rows[idx].site, true);
  }
}

// ============================================================================
// ON-DEMAND DIGITAL DMS & COUNTERFACTUAL TRIGGERS
// ============================================================================
async function triggerDms(sites) {
  if (!app.result || app.busy) return;
  setBusy(true, `Running Digital DMS (19 AA mutants × ${sites.length} site${sites.length === 1 ? '' : 's'})...`);
  try {
    const res = await callWorker('run_dms', { sites });
    app.result.dmsRecords = res.dmsRecords;
    for (const d of res.dmsRecords) {
      const row = app.result.rows[d.site - 1];
      if (row) row.hasDms = true;
    }
    setBusy(false);
    renderAll();
    showToast(`Digital DMS complete for ${sites.length} codon${sites.length === 1 ? '' : 's'}`);
  } catch (err) {
    setBusy(false);
    showToast(`DMS error: ${err.message}`);
  }
}

async function triggerCounterfactual(site1) {
  if (!app.result || app.busy) return;
  setBusy(true, `Running taxon counterfactual attribution at codon ${site1}...`);
  try {
    const res = await callWorker('audit_site', { site: site1 });
    app.result.cfRecords[String(site1)] = res.record;
    const row = app.result.rows[site1 - 1];
    if (row) row.hasCf = true;
    setBusy(false);
    renderAll();
    showToast(`Counterfactual attribution complete for c.${site1}`);
  } catch (err) {
    setBusy(false);
    showToast(`Counterfactual error: ${err.message}`);
  }
}

// ============================================================================
// REPRODUCIBLE EXPORTS (TSV, CSV, JSON, SVG, CLI COMMAND)
// ============================================================================
function downloadBlob(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportTable(sep, ext) {
  if (!app.result) return;
  const rows = getFilteredRows();
  const header = ['site', 'verdict', 'changed_vs_default', 'consensus_aa', 'distinct_aas', 'lrt', 'p_value', 'q_value', 'attn_concentration', 'sector_id', 'qc_patch', 'formula'];
  const lines = [header.join(sep)];
  for (const r of rows) {
    lines.push([
      r.site, r.verdict, r.changed ? 1 : 0, r.consensusAa, r.distinctAas,
      r.lrt, r.pVal, r.qVal, r.attnConcentration,
      r.sectorId ?? '', r.patch ? `QC#${r.patch.id}` : '', `"${r.formula}"`
    ].join(sep));
  }
  const stem = (app.result.meta.alignmentName || 'hyphaeon').replace(/\.[^.]+$/, '');
  downloadBlob(`${stem}_hyphaeon_cohort.${ext}`, lines.join('\n') + '\n', sep === '\t' ? 'text/tab-separated-values' : 'text/csv');
  showToast(`Exported ${rows.length} rows as .${ext}`);
}

function handleExport(kind) {
  if (!app.result) return;
  const stem = (app.result.meta.alignmentName || 'hyphaeon').replace(/\.[^.]+$/, '');
  if (kind === 'tsv') return exportTable('\t', 'tsv');
  if (kind === 'csv') return exportTable(',', 'csv');
  if (kind === 'json') {
    downloadBlob(`${stem}_hyphaeon_session.json`, JSON.stringify(app.result, null, 2), 'application/json');
    showToast('Exported complete JSON session record');
    return;
  }
  if (kind === 'svg') {
    const svg = document.querySelector('#inspector-tracks-svg');
    if (!svg) return showToast('No Inspector SVG active');
    const xml = `<?xml version="1.0" encoding="UTF-8"?>\n${svg.outerHTML}`;
    downloadBlob(`${stem}_codon${app.activeSite}_tracks.svg`, xml, 'image/svg+xml');
    showToast(`Exported vector SVG for codon c.${app.activeSite}`);
    return;
  }
  if (kind === 'cli') {
    const cmd = buildCliCommand({ module: app.module, meta: app.result.meta, params: app.params });
    navigator.clipboard?.writeText(cmd).then(
      () => showToast('Copied reproducible hyphaeon CLI command'),
      () => showToast(cmd)
    );
  }
}

function copyActiveRecord() {
  if (!app.result) return;
  const r = app.result.rows[app.activeSite - 1];
  if (!r) return;
  const payload = JSON.stringify({
    site: r.site,
    formula: r.formula,
    verdict: r.verdict,
    lrt: r.lrt,
    p_value: r.pVal,
    q_value: r.qVal,
    gates: r.gates,
    sector: r.sectorId ? `S${r.sectorId}` : null
  });
  navigator.clipboard?.writeText(payload).then(
    () => showToast(`Copied ${r.formula} (${r.verdict})`),
    () => showToast(`Active: ${r.formula}`)
  );
}

// ============================================================================
// EVENT WIRING
// ============================================================================
function wireEvents() {
  // Pack switcher
  const sel = $('pack-select');
  sel.innerHTML = PACKS.map((p) => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join('');
  sel.addEventListener('change', () => loadPack(sel.value));

  // Mode toggle buttons
  $('btn-mode-guided').addEventListener('click', () => setMode('guided'));
  $('btn-mode-pro').addEventListener('click', () => setMode('pro'));

  // Module tabs
  document.querySelectorAll('.module-tab').forEach((btn) => {
    btn.addEventListener('click', () => setModule(btn.dataset.module));
  });

  // Guided Advanced Parameters drawer toggle
  $('btn-toggle-advanced').addEventListener('click', () => {
    app.advancedOpen = !app.advancedOpen;
    document.body.classList.toggle('show-advanced', app.advancedOpen);
    $('btn-toggle-advanced').textContent = app.advancedOpen ? 'Advanced Parameters ▴' : 'Advanced Parameters ▾';
  });

  // Model variant switch (re-runs ONNX on cached alignment)
  $('param-model').addEventListener('change', () => {
    const nextModel = $('param-model').value;
    if (nextModel === app.modelVariant || !app.cachedAlignmentText) return;
    app.modelVariant = nextModel;
    runLiveInference({
      packId: app.packId,
      alignmentName: app.cachedAlignmentName,
      treeName: app.cachedTreeName,
      alignmentText: app.cachedAlignmentText,
      treeText: app.cachedTreeText,
      modelVariant: nextModel,
      maxSpecies: app.maxSpecies,
      params: app.params
    });
  });

  // Max taxa cap switch (re-runs Faith's PD downsampling + ONNX on cached alignment)
  $('param-maxspecies').addEventListener('change', () => {
    const nextMax = Number($('param-maxspecies').value) || 256;
    if (nextMax === app.maxSpecies || !app.cachedAlignmentText) return;
    app.maxSpecies = nextMax;
    syncParamInputs();
    runLiveInference({
      packId: app.packId,
      alignmentName: app.cachedAlignmentName,
      treeName: app.cachedTreeName,
      alignmentText: app.cachedAlignmentText,
      treeText: app.cachedTreeText,
      modelVariant: app.modelVariant,
      maxSpecies: nextMax,
      params: app.params
    });
  });

  // Live parameter ribbon inputs (zero-reload in-memory recompute)
  for (const b of PARAM_BINDINGS) {
    const el = $(b.id);
    if (!el) continue;
    el.addEventListener('input', () => {
      const val = b.parse(el.value);
      if (!Number.isFinite(val)) return;
      app.params[b.key] = val;
      app.activePreset = '';
      syncParamInputs();
      scheduleRecompute();
    });
  }

  // Preset pill clicks (delegated)
  document.addEventListener('click', (ev) => {
    const presetBtn = ev.target.closest('[data-preset]');
    if (presetBtn) {
      applyPreset(presetBtn.dataset.preset);
      return;
    }

    const facetBtn = ev.target.closest('[data-facet]');
    if (facetBtn) {
      app.filterFacet = facetBtn.dataset.facet;
      const filtered = getFilteredRows();
      if (filtered.length > 0 && !filtered.some((r) => r.site === app.activeSite)) {
        app.activeSite = filtered[0].site;
      }
      renderAll();
      return;
    }

    const sortTh = ev.target.closest('th[data-sort]');
    if (sortTh) {
      const col = sortTh.dataset.sort;
      if (app.sortCol === col) app.sortDir = app.sortDir === 'asc' ? 'desc' : 'asc';
      else {
        app.sortCol = col;
        app.sortDir = col === 'site' || col === 'pVal' || col === 'qVal' ? 'asc' : 'desc';
      }
      renderWorkbenchMatrix();
      return;
    }

    const copyEl = ev.target.closest('.copy-formula[data-copy]');
    if (copyEl) {
      ev.stopPropagation();
      navigator.clipboard?.writeText(copyEl.dataset.copy).catch(() => {});
      showToast(`Copied ${copyEl.dataset.copy}`);
      return;
    }

    const rowTr = ev.target.closest('#cohort-tbody tr[data-site]');
    if (rowTr) {
      selectSite(Number(rowTr.dataset.site), false);
      return;
    }

    const card = ev.target.closest('.guided-card[data-select-site]');
    if (card) {
      selectSite(Number(card.dataset.selectSite), false);
      return;
    }

    const jumpTr = ev.target.closest('tr[data-jump-site]');
    if (jumpTr) {
      selectSite(Number(jumpTr.dataset.jumpSite), true);
      return;
    }

    if (ev.target.closest('#btn-inspect-dms')) {
      triggerDms([app.activeSite]);
      return;
    }
    if (ev.target.closest('#btn-inspect-cf')) {
      triggerCounterfactual(app.activeSite);
      return;
    }
    if (ev.target.closest('#btn-inspect-copy')) {
      copyActiveRecord();
      return;
    }
    if (ev.target.closest('#btn-dms-active')) {
      triggerDms([app.activeSite]);
      return;
    }
    if (ev.target.closest('#btn-dms-top8')) {
      const top = [...app.result.rows]
        .filter((r) => !r.gates || r.gates.g1)
        .sort((a, b) => b.lrt - a.lrt)
        .slice(0, 8)
        .map((r) => r.site);
      triggerDms(top);
      return;
    }
    if (ev.target.closest('#btn-run-pheno')) {
      app.params.phenoPreset = $('pheno-preset-sel')?.value || '';
      app.params.phenoForeground = $('pheno-fg-input')?.value?.trim() || '';
      scheduleRecompute();
      return;
    }
    if (ev.target.closest('#btn-run-temp')) {
      app.params.temporalSweepMode = $('temp-mode-sel')?.value || 'auto';
      app.params.temporalBandwidth = Number($('temp-bw-in')?.value || 0);
      scheduleRecompute();
      return;
    }

    // Export menu close on outside click
    if (!ev.target.closest('.dropdown')) {
      $('export-dropdown').classList.add('hidden');
      $('btn-export-menu').setAttribute('aria-expanded', 'false');
    }
  });

  // Delta pill click -> filter changed rows
  $('delta-pill').addEventListener('click', () => {
    if (!app.result || !app.result.summary.deltaChanged) return;
    app.filterFacet = app.filterFacet === 'CHANGED' ? 'all' : 'CHANGED';
    renderAll();
  });

  $('btn-reset-params').addEventListener('click', resetParameters);

  // Instant search
  $('pro-search').addEventListener('input', (ev) => {
    app.searchQuery = ev.target.value;
    renderWorkbenchMatrix();
  });

  // Export dropdown
  $('btn-export-menu').addEventListener('click', () => {
    const dd = $('export-dropdown');
    const hidden = dd.classList.toggle('hidden');
    $('btn-export-menu').setAttribute('aria-expanded', String(!hidden));
  });
  document.querySelectorAll('[data-export]').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('export-dropdown').classList.add('hidden');
      handleExport(btn.dataset.export);
    });
  });

  // Upload modal (Local drop/paste OR remote URL fetch + CORS recovery helpers)
  const PUBLIC_CORS_PROXIES = [
    { name: 'corsproxy.io', build: (u) => `https://corsproxy.io/?url=${encodeURIComponent(u)}` },
    { name: 'allorigins.win', build: (u) => `https://api.allorigins.win/raw?url=${encodeURIComponent(u)}` },
    { name: 'codetabs.com', build: (u) => `https://api.codetabs.com/v1/proxy?quest=${encodeURIComponent(u)}` }
  ];

  const setUrlStatus = (text, kind = '') => {
    const el = $('upload-url-status');
    if (!el) return;
    if (!text) {
      el.classList.add('hidden');
      el.textContent = '';
      el.className = 'url-status hidden';
      return;
    }
    el.textContent = text;
    el.className = `url-status ${kind}`.trim();
  };

  const setCorsHelper = (blockedUrls = []) => {
    const el = $('upload-cors-helper');
    if (!el) return;
    if (!blockedUrls.length) {
      el.classList.add('hidden');
      el.innerHTML = '';
      return;
    }
    const primaryUrl = blockedUrls[0];
    const curlCmd = `curl -fsSL "${primaryUrl}" | pbcopy`;
    el.classList.remove('hidden');
    el.innerHTML = `
      <div><strong>Direct browser fetch was blocked by remote CORS policy.</strong> Choose how to proceed:</div>
      <div class="cors-helper-actions">
        <button id="btn-retry-cors-proxy" class="btn btn-sm btn-primary" type="button">
          Retry via Public CORS Proxy (public URLs only)
        </button>
        <button id="btn-copy-curl" class="btn btn-sm" type="button" data-curl="${esc(curlCmd)}">
          Copy curl → clipboard (private / zero proxy)
        </button>
      </div>
      <div class="cors-curl-code">${esc(curlCmd)}</div>
    `;
  };

  const normalizeRemoteUrl = (raw) => {
    const trimmed = (raw || '').trim();
    if (!trimmed) return null;
    const parsed = new URL(trimmed, window.location.href);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      throw new Error(`Unsupported URL protocol "${parsed.protocol}" (use http:// or https://)`);
    }
    // 1. GitHub blob -> raw.githubusercontent.com (CORS-enabled)
    if (parsed.hostname === 'github.com') {
      const m = parsed.pathname.match(/^\/([^/]+)\/([^/]+)\/blob\/(.+)$/);
      if (m) return `https://raw.githubusercontent.com/${m[1]}/${m[2]}/${m[3]}`;
    }
    // 2. GitHub Gist -> gist.githubusercontent.com/.../raw (CORS-enabled)
    if (parsed.hostname === 'gist.github.com') {
      const parts = parsed.pathname.split('/').filter(Boolean);
      if (parts.length >= 2 && !parts.includes('raw')) {
        return `https://gist.githubusercontent.com/${parts[0]}/${parts[1]}/raw`;
      }
    }
    // 3. Dropbox share link -> direct raw download host
    if (parsed.hostname === 'www.dropbox.com' || parsed.hostname === 'dropbox.com') {
      parsed.hostname = 'dl.dropboxusercontent.com';
      parsed.searchParams.delete('dl');
      parsed.searchParams.set('raw', '1');
      return parsed.href;
    }
    // 4. Zenodo record file -> ensure ?download=1 (CORS-enabled)
    if (parsed.hostname === 'zenodo.org' && /\/records\/\d+\/files\//.test(parsed.pathname)) {
      if (!parsed.searchParams.has('download')) parsed.searchParams.set('download', '1');
      return parsed.href;
    }
    // 5. Google Drive file view link -> direct download URL
    if (parsed.hostname === 'drive.google.com') {
      const m = parsed.pathname.match(/^\/file\/d\/([^/]+)/);
      if (m) return `https://drive.google.com/uc?export=download&id=${m[1]}`;
    }
    return parsed.href;
  };

  const basenameFromUrl = (urlStr, fallback) => {
    try {
      const u = new URL(urlStr);
      const seg = u.pathname.split('/').filter(Boolean).pop();
      return seg ? decodeURIComponent(seg) : fallback;
    } catch {
      return fallback;
    }
  };

  const fetchTextWithOptionalProxy = async (url, allowProxy) => {
    try {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status} (${res.statusText || 'failed'})`);
      return { text: await res.text(), via: null };
    } catch (directErr) {
      const isCorsOrNet = directErr?.name === 'TypeError';
      if (!isCorsOrNet || !allowProxy) {
        const err = directErr instanceof Error ? directErr : new Error(String(directErr));
        err.isCorsOrNet = isCorsOrNet;
        err.targetUrl = url;
        throw err;
      }
      // Explicit opt-in public CORS proxy fallback
      let lastErr = directErr;
      for (const proxy of PUBLIC_CORS_PROXIES) {
        try {
          const res = await fetch(proxy.build(url));
          if (!res.ok) {
            lastErr = new Error(`${proxy.name} HTTP ${res.status}`);
            continue;
          }
          const text = await res.text();
          if (text.trim()) return { text, via: proxy.name };
        } catch (e) {
          lastErr = e;
        }
      }
      const err = new Error(`All public CORS proxies failed (${lastErr?.message || 'network error'})`);
      err.isCorsOrNet = true;
      err.targetUrl = url;
      throw err;
    }
  };

  const fetchRemoteUrls = async ({ forceProxy = false } = {}) => {
    const rawFastaUrl = $('upload-fasta-url')?.value.trim() || '';
    const rawTreeUrl = $('upload-tree-url')?.value.trim() || '';
    if (!rawFastaUrl && !rawTreeUrl) {
      setCorsHelper([]);
      setUrlStatus('Enter an Alignment URL (and optional Tree URL) to fetch.', 'err');
      return false;
    }
    const allowProxy = forceProxy || Boolean($('upload-use-proxy')?.checked);
    const btn = $('btn-fetch-urls');
    if (btn) btn.disabled = true;
    setCorsHelper([]);
    setUrlStatus(allowProxy ? 'Fetching remote file(s) (with public CORS proxy fallback enabled)...' : 'Fetching remote file(s) directly...');
    try {
      const parts = [];
      const proxiesUsed = new Set();
      if (rawFastaUrl) {
        const url = normalizeRemoteUrl(rawFastaUrl);
        const { text, via } = await fetchTextWithOptionalProxy(url, allowProxy);
        if (!text.trim()) throw new Error('Fetched alignment file is empty');
        $('upload-fasta').value = text;
        const name = basenameFromUrl(url, 'remote.fasta');
        app.cachedAlignmentName = name;
        parts.push(`${name} (${(text.length / 1024).toFixed(1)} KB)`);
        if (via) proxiesUsed.add(via);
      }
      if (rawTreeUrl) {
        const url = normalizeRemoteUrl(rawTreeUrl);
        const { text, via } = await fetchTextWithOptionalProxy(url, allowProxy);
        $('upload-tree').value = text;
        const name = basenameFromUrl(url, 'remote.nwk');
        app.cachedTreeName = name;
        parts.push(`${name} (${(text.length / 1024).toFixed(1)} KB)`);
        if (via) proxiesUsed.add(via);
      }
      const viaNote = proxiesUsed.size > 0 ? ` via ${Array.from(proxiesUsed).join(', ')}` : '';
      setUrlStatus(`✓ Fetched ${parts.join(' + ')}${viaNote}`, 'ok');
      showToast(`Fetched ${parts.join(' + ')}${viaNote}`);
      return true;
    } catch (err) {
      if (err?.isCorsOrNet) {
        const blocked = [];
        try { if (rawFastaUrl) blocked.push(normalizeRemoteUrl(rawFastaUrl)); } catch {}
        try { if (rawTreeUrl) blocked.push(normalizeRemoteUrl(rawTreeUrl)); } catch {}
        setUrlStatus(`Blocked by remote CORS policy: ${err?.message || 'TypeError: Failed to fetch'}`, 'err');
        setCorsHelper(blocked.length ? blocked : [rawFastaUrl || rawTreeUrl]);
      } else {
        setCorsHelper([]);
        setUrlStatus(`Fetch failed: ${err?.message || String(err)}`, 'err');
      }
      showToast('Remote URL fetch blocked or failed — see options in dialog');
      return false;
    } finally {
      if (btn) btn.disabled = false;
    }
  };

  const openUpload = () => {
    setUrlStatus('');
    setCorsHelper([]);
    $('upload-modal').classList.remove('hidden');
  };
  const closeUpload = () => $('upload-modal').classList.add('hidden');
  $('btn-upload').addEventListener('click', openUpload);
  $('btn-close-upload').addEventListener('click', closeUpload);
  $('btn-cancel-upload').addEventListener('click', closeUpload);
  $('btn-fetch-urls')?.addEventListener('click', () => { fetchRemoteUrls(); });
  $('upload-cors-helper')?.addEventListener('click', (ev) => {
    if (ev.target.closest('#btn-retry-cors-proxy')) {
      const cb = $('upload-use-proxy');
      if (cb) cb.checked = true;
      fetchRemoteUrls({ forceProxy: true });
      return;
    }
    const copyBtn = ev.target.closest('#btn-copy-curl');
    if (copyBtn) {
      const cmd = copyBtn.dataset.curl || '';
      navigator.clipboard?.writeText(cmd).then(
        () => showToast('Copied curl command to clipboard'),
        () => showToast(cmd)
      );
    }
  });
  for (const id of ['upload-fasta-url', 'upload-tree-url']) {
    $(id)?.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter') {
        ev.preventDefault();
        fetchRemoteUrls();
      }
    });
  }

  const dz = $('dropzone');
  const fi = $('file-input');
  dz.addEventListener('click', () => fi.click());
  dz.addEventListener('dragover', (e) => {
    e.preventDefault();
    dz.classList.add('dragover');
  });
  dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
  dz.addEventListener('drop', (e) => {
    e.preventDefault();
    dz.classList.remove('dragover');
    handleDroppedFiles(e.dataTransfer.files);
  });
  fi.addEventListener('change', () => handleDroppedFiles(fi.files));

  $('btn-run-upload').addEventListener('click', async () => {
    let fasta = $('upload-fasta').value.trim();
    const hasFastaUrl = Boolean($('upload-fasta-url')?.value.trim());
    const hasTreeUrl = Boolean($('upload-tree-url')?.value.trim());
    if ((!fasta && hasFastaUrl) || (hasTreeUrl && !$('upload-tree').value.trim())) {
      const ok = await fetchRemoteUrls();
      if (!ok) return;
      fasta = $('upload-fasta').value.trim();
    }
    if (!fasta) return showToast('Please paste, drop, or fetch a codon FASTA alignment URL');
    const tree = $('upload-tree').value.trim() || null;
    const fg = $('upload-fg').value.trim();
    const modelVariant = $('upload-model').value;
    const maxSpecies = Number($('upload-maxspecies')?.value) || app.maxSpecies;
    closeUpload();

    app.packId = 'custom';
    app.modelVariant = modelVariant;
    app.maxSpecies = maxSpecies;
    syncParamInputs();
    app.cachedAlignmentText = fasta;
    app.cachedTreeText = tree;
    app.cachedAlignmentName = app.cachedAlignmentName || 'custom.fasta';
    app.cachedTreeName = tree ? (app.cachedTreeName || 'custom.nwk') : null;
    app.params = { ...app.params, phenoForeground: fg, phenoPreset: '' };
    runLiveInference({
      packId: 'custom',
      alignmentName: app.cachedAlignmentName,
      treeName: app.cachedTreeName,
      alignmentText: fasta,
      treeText: tree,
      modelVariant,
      maxSpecies,
      params: app.params
    });
  });

  // Shortcuts modal
  const toggleShortcuts = () => {
    const modal = $('shortcuts-modal');
    const opening = modal.classList.contains('hidden');
    if (opening && app.result) {
      $('modal-cli-preview').textContent = buildCliCommand({
        module: app.module,
        meta: app.result.meta,
        params: app.params
      });
    }
    modal.classList.toggle('hidden');
  };
  $('btn-shortcuts').addEventListener('click', toggleShortcuts);
  $('btn-close-shortcuts').addEventListener('click', () => $('shortcuts-modal').classList.add('hidden'));

  // Global Keyboard Shortcuts (m, j/k/↑/↓, /, Esc, r, c, ?)
  window.addEventListener('keydown', (ev) => {
    const tag = ev.target?.tagName;
    const typing = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';

    if (ev.key === 'Escape') {
      $('upload-modal').classList.add('hidden');
      $('shortcuts-modal').classList.add('hidden');
      $('export-dropdown').classList.add('hidden');
      if (typing) {
        if (ev.target === $('pro-search')) {
          $('pro-search').value = '';
          app.searchQuery = '';
          renderWorkbenchMatrix();
        }
        ev.target.blur();
      }
      return;
    }

    if (typing || ev.metaKey || ev.ctrlKey || ev.altKey) return;

    if (ev.key === 'm' || ev.key === 'M') {
      ev.preventDefault();
      setMode(app.mode === 'guided' ? 'pro' : 'guided');
    } else if (ev.key === 'j' || ev.key === 'ArrowDown') {
      ev.preventDefault();
      stepMatrix(1);
    } else if (ev.key === 'k' || ev.key === 'ArrowUp') {
      ev.preventDefault();
      stepMatrix(-1);
    } else if (ev.key === '/') {
      ev.preventDefault();
      if (app.mode !== 'pro') setMode('pro');
      $('pro-search').focus();
      $('pro-search').select();
    } else if (ev.key === 'r' || ev.key === 'R') {
      ev.preventDefault();
      resetParameters();
    } else if (ev.key === 'c' || ev.key === 'C') {
      ev.preventDefault();
      copyActiveRecord();
    } else if (ev.key === '?') {
      ev.preventDefault();
      toggleShortcuts();
    }
  });
}

async function handleDroppedFiles(files) {
  for (const f of Array.from(files || [])) {
    const text = await f.text();
    const lower = f.name.toLowerCase();
    if (lower.endsWith('.nwk') || lower.endsWith('.tree') || lower.endsWith('.tre')) {
      $('upload-tree').value = text;
      app.cachedTreeName = f.name;
      showToast(`Loaded tree: ${f.name}`);
    } else {
      $('upload-fasta').value = text;
      app.cachedAlignmentName = f.name;
      showToast(`Loaded alignment: ${f.name}`);
    }
  }
}

// ============================================================================
// BOOTSTRAP
// ============================================================================
async function boot() {
  wireEvents();
  setMode(resolveInitialMode(), false);

  try {
    const initRes = await callWorker('init');
    app.manifest = initRes.manifest;
    app.phenoPresets = initRes.presets || [];
    // Allow deep-linking to a specific pack via ?pack=hiv1_rt etc.
    const urlPack = new URL(window.location.href).searchParams.get('pack');
    const initialPack = PACKS.some((p) => p.id === urlPack) ? urlPack : PACKS[0].id;
    await loadPack(initialPack);
  } catch (err) {
    setBusy(false);
    showToast(`Init failed: ${err.message}`);
  }
}

boot();
