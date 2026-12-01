/**
 * Coordinate-Aligned 4-Track SVG Evidence Canvas & Inline Micro-Visualizations
 * Okabe-Ito colorblind-safe palette, Tufte data-to-ink discipline, linked crosshair scrubbing.
 */

const SECTOR_COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9'];

export function sectorColor(sectorId) {
  if (!sectorId) return '#94A3B8';
  return SECTOR_COLORS[(sectorId - 1) % SECTOR_COLORS.length];
}

/**
 * Compact inline SVG evidence barcode rendered inside every Cohort Matrix row (68x18px).
 * Encodes: (1) normalized LRT bar, (2) attention concentration pip, (3) sector dot, (4) QC flag.
 */
export function renderRowSparkSvg(row, maxLrt) {
  const w = 72;
  const h = 18;
  const normLrt = Math.min(1, Math.max(0, row.lrt / Math.max(8, maxLrt)));
  const barW = Math.max(1.5, normLrt * 48);
  const fill =
    row.verdict === 'SELECTED'
      ? '#059669'
      : row.verdict === 'ARTIFACT'
        ? '#E11D48'
        : row.verdict === 'SUGGESTIVE'
          ? '#D97706'
          : row.verdict === 'INVARIABLE'
            ? '#CBD5E1'
            : '#64748B';

  const concH = Math.max(2, Math.round((row.attnConcentration || 0) * 12));
  const secDot = row.sectorId
    ? `<circle cx="64" cy="9" r="3.5" fill="${sectorColor(row.sectorId)}" />`
    : `<circle cx="64" cy="9" r="2" fill="#E2E8F0" />`;

  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true" style="display:block;">
    <rect x="0" y="5" width="48" height="8" rx="1.5" fill="#F1F5F9" />
    <rect x="0" y="5" width="${barW.toFixed(1)}" height="8" rx="1.5" fill="${fill}" />
    <rect x="52" y="${(15 - concH).toFixed(1)}" width="5" height="${concH}" rx="1" fill="#1D4ED8" opacity="0.75" />
    ${secDot}
  </svg>`;
}

/**
 * Render the 4-Track Coordinate-Aligned Evidence Inspector SVG.
 * Returns { svgHtml, layout } where `layout` lets app.js map mouse X <-> codon 1..L with zero lag.
 */
export function renderMultiTrackSvg({ result, activeSite, module }) {
  const rows = result.rows || [];
  const L = rows.length;
  if (L === 0) return { svgHtml: '', layout: null };

  const W = 640;
  const padL = 44;
  const padR = 14;
  const plotW = W - padL - padR;

  // Vertical layout of 4 stacked tracks
  const t1Y = 18, t1H = 34;   // Track 1: Architecture, Variability, Sectors & QC Patches
  const t2Y = 66, t2H = 44;   // Track 2: Discrete Calls & Co-Selection Arcs
  const t3Y = 124, t3H = 74;  // Track 3: Continuous Neural LRT Profile
  const t4Y = 214, t4H = 68;  // Track 4: Context-Aware Residual / Phenotype / Temporal
  const H = 302;

  const xOf = (site1) => padL + ((site1 - 0.5) / Math.max(1, L)) * plotW;

  // Downsample helper for continuous polylines when L > 500 to keep SVG razor crisp
  const step = Math.max(1, Math.floor(L / 450));

  // Track 1: Variability + QC patches + Sector spans
  let t1Content = `<rect x="${padL}" y="${t1Y}" width="${plotW}" height="${t1H}" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1" />`;
  // Variability density ticks
  const binCount = Math.min(L, 120);
  const binW = plotW / binCount;
  for (let b = 0; b < binCount; b++) {
    const s0 = Math.floor((b / binCount) * L);
    const s1 = Math.max(s0 + 1, Math.floor(((b + 1) / binCount) * L));
    let sumEnt = 0;
    for (let s = s0; s < s1; s++) sumEnt += rows[s].entropy || 0;
    const meanEnt = sumEnt / (s1 - s0);
    const alpha = Math.min(0.65, meanEnt / 3.0);
    if (alpha > 0.03) {
      t1Content += `<rect x="${(padL + b * binW).toFixed(1)}" y="${t1Y + 20}" width="${Math.max(1, binW).toFixed(1)}" height="12" fill="#94A3B8" opacity="${alpha.toFixed(2)}" />`;
    }
  }
  // QC Artifact patches
  for (const p of result.patches || []) {
    const px1 = xOf(p.start);
    const px2 = Math.max(px1 + 3, xOf(p.end));
    t1Content += `<rect x="${px1.toFixed(1)}" y="${t1Y + 1}" width="${(px2 - px1).toFixed(1)}" height="${t1H - 2}" fill="#FFF1F2" stroke="#E11D48" stroke-width="1" opacity="0.9" />`;
    t1Content += `<text x="${(px1 + 2).toFixed(1)}" y="${t1Y + 12}" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="600" fill="#E11D48">QC#${p.id}</text>`;
  }
  // Epistatic sector member ticks on top rail of Track 1
  for (const sec of (result.epistasis?.sectors || []).slice(0, 6)) {
    const col = sectorColor(sec.id);
    for (const s1 of sec.sites) {
      const sx = xOf(s1);
      t1Content += `<rect x="${(sx - 1.5).toFixed(1)}" y="${t1Y + 3}" width="3" height="11" rx="1" fill="${col}" />`;
    }
  }

  // Track 2: Discrete site verdicts + Co-Selection Arcs anchored at activeSite
  let t2Content = `<rect x="${padL}" y="${t2Y}" width="${plotW}" height="${t2H}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;
  const baseLine2 = t2Y + t2H - 10;
  t2Content += `<line x1="${padL}" y1="${baseLine2}" x2="${padL + plotW}" y2="${baseLine2}" stroke="#CBD5E1" stroke-width="1" />`;

  // Draw top co-selection arcs for activeSite (or top 12 global edges if activeSite has none)
  const edges = result.epistasis?.edges || [];
  const activeEdges = edges.filter((e) => e.source === activeSite || e.target === activeSite).slice(0, 16);
  const drawEdges = activeEdges.length > 0 ? activeEdges : edges.slice(0, 10);
  const isFocalArc = activeEdges.length > 0;
  for (const e of drawEdges) {
    const x1 = xOf(e.source);
    const x2 = xOf(e.target);
    const midX = (x1 + x2) / 2;
    const span = Math.abs(x2 - x1);
    const arcH = Math.min(t2H - 14, Math.max(8, (span / plotW) * 44));
    const sw = isFocalArc ? Math.min(2.4, 0.9 + (e.cesi / 8)) : 0.9;
    const col = isFocalArc ? '#1D4ED8' : '#94A3B8';
    const op = isFocalArc ? 0.78 : 0.45;
    t2Content += `<path d="M ${x1.toFixed(1)} ${baseLine2} Q ${midX.toFixed(1)} ${(baseLine2 - arcH).toFixed(1)} ${x2.toFixed(1)} ${baseLine2}" fill="none" stroke="${col}" stroke-width="${sw.toFixed(1)}" opacity="${op}" />`;
  }

  // Discrete verdict markers along baseline
  for (const r of rows) {
    if (r.verdict === 'NEUTRAL' || r.verdict === 'INVARIABLE') continue;
    const rx = xOf(r.site);
    const col = r.verdict === 'SELECTED' ? '#059669' : r.verdict === 'ARTIFACT' ? '#E11D48' : '#D97706';
    t2Content += `<rect x="${(rx - 1.3).toFixed(1)}" y="${baseLine2 - 4}" width="2.6" height="9" rx="1" fill="${col}" />`;
  }

  // Track 3: Continuous Neural LRT Profile
  let maxLrt = 8;
  for (const r of rows) if (r.lrt > maxLrt) maxLrt = r.lrt;
  maxLrt = Math.ceil(maxLrt * 1.08);
  const y3Of = (v) => t3Y + t3H - 4 - (Math.max(0, v) / maxLrt) * (t3H - 10);

  let pts3 = [];
  for (let s = 0; s < L; s += step) {
    // Take local max within step window so sharp peaks are never missed!
    let peakV = rows[s].lrt;
    let peakIdx = s;
    for (let k = s + 1; k < Math.min(L, s + step); k++) {
      if (rows[k].lrt > peakV) {
        peakV = rows[k].lrt;
        peakIdx = k;
      }
    }
    pts3.push(`${xOf(peakIdx + 1).toFixed(1)},${y3Of(peakV).toFixed(1)}`);
  }
  const area3 = `${xOf(1).toFixed(1)},${(t3Y + t3H - 4).toFixed(1)} ${pts3.join(' ')} ${xOf(L).toFixed(1)},${(t3Y + t3H - 4).toFixed(1)}`;
  const thrY3 = y3Of(result.params?.lrtMin ?? 3.0);

  let t3Content = `<rect x="${padL}" y="${t3Y}" width="${plotW}" height="${t3H}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;
  // Y-axis ticks for Track 3
  t3Content += `<text x="${padL - 5}" y="${t3Y + 10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">${maxLrt}</text>`;
  t3Content += `<text x="${padL - 5}" y="${t3Y + t3H - 4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">0</text>`;
  t3Content += `<polygon points="${area3}" fill="#1D4ED8" opacity="0.10" />`;
  t3Content += `<polyline points="${pts3.join(' ')}" fill="none" stroke="#1D4ED8" stroke-width="1.3" />`;
  // Decision threshold dashed line
  if (thrY3 >= t3Y + 2 && thrY3 <= t3Y + t3H - 2) {
    t3Content += `<line x1="${padL}" y1="${thrY3.toFixed(1)}" x2="${padL + plotW}" y2="${thrY3.toFixed(1)}" stroke="#D97706" stroke-width="1" stroke-dasharray="4,3" />`;
    t3Content += `<text x="${padL + plotW - 3}" y="${(thrY3 - 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#D97706">LRT≥${result.params?.lrtMin ?? 3}</text>`;
  }

  // Highlight active site point on Track 3
  const actRow = rows[Math.max(0, Math.min(L - 1, activeSite - 1))];
  const actX = xOf(actRow.site);
  t3Content += `<circle cx="${actX.toFixed(1)}" cy="${y3Of(actRow.lrt).toFixed(1)}" r="3.6" fill="#FFFFFF" stroke="#1D4ED8" stroke-width="2" />`;

  // Track 4: Context-Aware Functional / Anomaly Track
  let t4Title = 'TRACK 4 · BRANCH ATTENTION CONCENTRATION (LINEAGE BURST EXCURSION)';
  let t4Content = `<rect x="${padL}" y="${t4Y}" width="${plotW}" height="${t4H}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;

  if (module === 'phenotype' && result.phenotype && Array.isArray(result.phenotype.rhoProfile) && result.phenotype.rhoProfile.length === L) {
    t4Title = 'TRACK 4 · PHYLOWAS DIRECTIONAL PROJECTION ρ (FG+ EMERALD / BG+ BLUE)';
    const rho = result.phenotype.rhoProfile;
    let maxRho = 0.25;
    for (const v of rho) if (Math.abs(v) > maxRho) maxRho = Math.abs(v);
    const midY = t4Y + t4H / 2;
    t4Content += `<line x1="${padL}" y1="${midY.toFixed(1)}" x2="${padL + plotW}" y2="${midY.toFixed(1)}" stroke="#CBD5E1" stroke-width="1" />`;
    t4Content += `<text x="${padL - 5}" y="${t4Y + 10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#059669">+${maxRho.toFixed(2)}</text>`;
    t4Content += `<text x="${padL - 5}" y="${t4Y + t4H - 3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#1D4ED8">-${maxRho.toFixed(2)}</text>`;
    for (let s = 0; s < L; s += step) {
      let best = rho[s];
      for (let k = s + 1; k < Math.min(L, s + step); k++) {
        if (Math.abs(rho[k]) > Math.abs(best)) best = rho[k];
      }
      if (Math.abs(best) < 1e-4) continue;
      const sx = xOf(s + 1);
      const barH = (Math.abs(best) / maxRho) * (t4H / 2 - 4);
      const yTop = best >= 0 ? midY - barH : midY;
      const col = best >= 0 ? '#059669' : '#1D4ED8';
      t4Content += `<line x1="${sx.toFixed(1)}" y1="${yTop.toFixed(1)}" x2="${sx.toFixed(1)}" y2="${(yTop + barH).toFixed(1)}" stroke="${col}" stroke-width="${Math.max(1.2, plotW / (L / step)).toFixed(1)}" />`;
    }
  } else if (module === 'temporal' && result.temporal && Array.isArray(result.temporal.denseT) && result.temporal.denseT.length > 2) {
    const td = result.temporal;
    const curve = td.curves?.[activeSite] || td.waves?.[0]?.curve || null;
    const isSiteCurve = Boolean(td.curves?.[activeSite]);
    t4Title = isSiteCurve
      ? `TRACK 4 · CODON ${activeSite} SELECTION VELOCITY v_sel(t) (${td.tMin}–${td.tMax})`
      : `TRACK 4 · PRINCIPAL SELECTION WAVE 1 (${td.tMin}–${td.tMax})`;
    if (curve && curve.length > 1) {
      let minV = Infinity, maxV = -Infinity;
      for (const v of curve) {
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      const spanV = Math.max(1e-6, maxV - minV);
      const ptsT = curve.map((v, idx) => {
        const tx = padL + (idx / (curve.length - 1)) * plotW;
        const ty = t4Y + t4H - 6 - ((v - minV) / spanV) * (t4H - 14);
        return `${tx.toFixed(1)},${ty.toFixed(1)}`;
      });
      t4Content += `<text x="${padL - 5}" y="${t4Y + 10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#64748B">${maxV.toExponential(1)}</text>`;
      t4Content += `<text x="${padL - 5}" y="${t4Y + t4H - 4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#64748B">${minV.toExponential(1)}</text>`;
      t4Content += `<polyline points="${ptsT.join(' ')}" fill="none" stroke="#0072B2" stroke-width="1.8" />`;
      t4Content += `<text x="${padL + 4}" y="${t4Y + t4H - 3}" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#475569">${td.tMin}</text>`;
      t4Content += `<text x="${padL + plotW - 4}" y="${t4Y + t4H - 3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#475569">${td.tMax}</text>`;
    }
  } else {
    // Default Track 4: Attention Concentration Excursion across variable codons
    let maxConc = 0.25;
    for (const r of rows) if ((r.attnConcentration || 0) > maxConc) maxConc = r.attnConcentration;
    maxConc = Math.min(1.0, Math.ceil(maxConc * 20) / 20);
    const y4Of = (v) => t4Y + t4H - 4 - Math.max(0, Math.min(1, v / maxConc)) * (t4H - 10);
    let pts4 = [];
    for (let s = 0; s < L; s += step) {
      let peakV = rows[s].attnConcentration || 0;
      let peakIdx = s;
      for (let k = s + 1; k < Math.min(L, s + step); k++) {
        if ((rows[k].attnConcentration || 0) > peakV) {
          peakV = rows[k].attnConcentration || 0;
          peakIdx = k;
        }
      }
      pts4.push(`${xOf(peakIdx + 1).toFixed(1)},${y4Of(peakV).toFixed(1)}`);
    }
    t4Content += `<text x="${padL - 5}" y="${t4Y + 10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">${maxConc.toFixed(2)}</text>`;
    t4Content += `<text x="${padL - 5}" y="${t4Y + t4H - 4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">0.00</text>`;
    t4Content += `<line x1="${padL}" y1="${y4Of(maxConc * 0.5).toFixed(1)}" x2="${padL + plotW}" y2="${y4Of(maxConc * 0.5).toFixed(1)}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="3,3" />`;
    t4Content += `<polyline points="${pts4.join(' ')}" fill="none" stroke="#059669" stroke-width="1.3" />`;
    t4Content += `<circle cx="${actX.toFixed(1)}" cy="${y4Of(actRow.attnConcentration || 0).toFixed(1)}" r="3.4" fill="#FFFFFF" stroke="#059669" stroke-width="2" />`;
  }

  // Shared horizontal codon axis ticks at bottom
  let axisHtml = '';
  const tickN = 6;
  for (let i = 0; i <= tickN; i++) {
    const sTick = Math.max(1, Math.round(1 + (i / tickN) * (L - 1)));
    const tx = xOf(sTick);
    axisHtml += `<line x1="${tx.toFixed(1)}" y1="${t4Y + t4H}" x2="${tx.toFixed(1)}" y2="${t4Y + t4H + 4}" stroke="#94A3B8" stroke-width="1" />`;
    axisHtml += `<text x="${tx.toFixed(1)}" y="${H - 4}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#64748B">${sTick}</text>`;
  }

  const svgHtml = `<svg id="inspector-tracks-svg" class="tracks-svg" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Coordinate-aligned 4-track evolutionary evidence canvas">
    <rect x="0" y="0" width="${W}" height="${H}" fill="#FFFFFF" />
    <text x="${padL}" y="12" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 1 · VARIABILITY, EPISTATIC SECTORS &amp; QC ARTIFACT PATCHES</text>
    ${t1Content}
    <text x="${padL}" y="60" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 2 · DISCRETE VERDICTS &amp; CO-SELECTION ARCS (ANCHORED AT CODON ${actRow.site})</text>
    ${t2Content}
    <text x="${padL}" y="118" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 3 · NEURAL SELECTION PROFILE (LRT_s)</text>
    ${t3Content}
    <text x="${padL}" y="208" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">${t4Title}</text>
    ${t4Content}
    ${axisHtml}
    <!-- Active selection pinned vertical hairline -->
    <line x1="${actX.toFixed(1)}" y1="${t1Y}" x2="${actX.toFixed(1)}" y2="${t4Y + t4H}" stroke="#1D4ED8" stroke-width="1.2" opacity="0.6" />
    <!-- Interactive hover scrubbing crosshair (updated at 60fps without re-rendering SVG) -->
    <line id="track-crosshair" x1="${actX.toFixed(1)}" y1="${t1Y}" x2="${actX.toFixed(1)}" y2="${t4Y + t4H}" stroke="#0F172A" stroke-width="1" stroke-dasharray="2,2" opacity="0" />
  </svg>`;

  return {
    svgHtml,
    layout: { W, H, padL, padR, plotW, L }
  };
}
