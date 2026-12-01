/**
 * Declarative Specification Packs for the HyphAeon Dual-Density Workbench.
 * Every pack points to authentic FASTA alignments & Newick trees bundled in ./examples/.
 */

export const PACKS = [
  {
    id: 'bat_oas1',
    name: 'Bat OAS1 (Innate Immunity)',
    shortName: 'Bat OAS1',
    category: 'Selection & Epistasis',
    organism: 'Chiroptera (12 taxa · 346 codons)',
    description:
      'Antiviral 2\'-5\'-oligoadenylate synthetase 1 across bat lineages. Rapid benchmark for episodic positive selection (MEME), omnibus gene testing (BUSTED), and branch co-selection.',
    fastaUrl: './examples/bat_oas1.fasta',
    treeUrl: './examples/bat_oas1.nwk',
    alignmentFile: 'bat_oas1.fasta',
    treeFile: 'bat_oas1.nwk',
    modelVariant: 'general',
    defaultModule: 'selection',
    defaultParams: {
      alphaMeme: 0.05,
      qFdr: 0.10,
      lrtMin: 3.0,
      patchPThresh: 0.01,
      minSim: 0.30,
      minCesi: 2.0,
      maxEdgeFdr: 0.05,
      minCoherence: 0.50,
      nPermutations: 1000
    }
  },
  {
    id: 'smc6',
    name: 'Mammalian Smc6 (Antiviral Restriction)',
    shortName: 'Smc6',
    category: 'Selection & Epistasis',
    organism: 'Primates / Mammals (21 taxa · 1,093 codons)',
    description:
      'Structural Maintenance of Chromosomes 6 targeted by hepatitis B virus HBx. Classic positive-selection arms-race benchmark across deep mammalian time.',
    fastaUrl: './examples/Smc6.fasta',
    treeUrl: './examples/Smc6.nwk',
    alignmentFile: 'Smc6.fasta',
    treeFile: 'Smc6.nwk',
    modelVariant: 'general',
    defaultModule: 'selection',
    defaultParams: {
      alphaMeme: 0.05,
      qFdr: 0.10,
      lrtMin: 3.0,
      patchPThresh: 0.01,
      minSim: 0.30,
      minCesi: 2.0,
      maxEdgeFdr: 0.05,
      minCoherence: 0.50,
      nPermutations: 1000
    }
  },
  {
    id: 'camelid',
    name: 'Camelid VHH (Nanobody Domain)',
    shortName: 'Camelid VHH',
    category: 'Selection & QC',
    organism: 'Camelidae (212 codons)',
    description:
      'Heavy-chain-only antibody variable domain exhibiting intense diversifying selection concentrated across complementarity-determining regions (CDRs).',
    fastaUrl: './examples/camelid.fasta',
    treeUrl: './examples/camelid.nwk',
    alignmentFile: 'camelid.fasta',
    treeFile: 'camelid.nwk',
    modelVariant: 'general',
    defaultModule: 'selection',
    defaultParams: {
      alphaMeme: 0.05,
      qFdr: 0.10,
      lrtMin: 3.0,
      patchPThresh: 0.01,
      minSim: 0.30,
      minCesi: 2.0,
      maxEdgeFdr: 0.05,
      minCoherence: 0.50,
      nPermutations: 1000
    }
  },
  {
    id: 'hiv1_rt',
    name: 'HIV-1 RT (Drug Resistance Epistasis)',
    shortName: 'HIV-1 RT',
    category: 'Epistasis & Digital DMS',
    organism: 'HIV-1 Subtype B (256 taxa · 335 codons)',
    description:
      'Antiretroviral-treated HIV-1 Reverse Transcriptase. Unsupervised isolation of the Q151M multi-drug resistance complex (F116↔Q151) and antagonistic TAM-1 vs. TAM-2 pathways.',
    fastaUrl: './examples/HIV1_RT.fasta',
    treeUrl: './examples/HIV1_RT.nwk',
    alignmentFile: 'HIV1_RT.fasta',
    treeFile: 'HIV1_RT.nwk',
    modelVariant: 'general',
    defaultModule: 'epistasis',
    defaultParams: {
      alphaMeme: 0.05,
      qFdr: 0.10,
      lrtMin: 3.0,
      patchPThresh: 0.01,
      minSim: 0.30,
      minCesi: 2.0,
      maxEdgeFdr: 0.05,
      minCoherence: 0.50,
      nPermutations: 1000
    }
  },
  {
    id: 'rho_marine',
    name: 'Rhodopsin (Marine Diving PhyloWAS)',
    shortName: 'Rhodopsin PhyloWAS',
    category: 'Phenotype (TN93 Tree-Free)',
    organism: 'Mammalia · Tree-Free veg/tn93 WASM',
    description:
      'Convergent spectral tuning in marine diving mammals (cetaceans & pinnipeds). Runs tree-free via compiled veg/tn93 WASM distances and PhyloWAS/PARS directional projection.',
    fastaUrl: './examples/RHO.fasta',
    treeUrl: null,
    alignmentFile: 'RHO.fasta',
    treeFile: null,
    modelVariant: 'general',
    defaultModule: 'phenotype',
    defaultParams: {
      alphaMeme: 0.05,
      qFdr: 0.10,
      lrtMin: 3.0,
      patchPThresh: 0.01,
      minSim: 0.30,
      minCesi: 2.0,
      maxEdgeFdr: 0.05,
      minCoherence: 0.50,
      nPermutations: 500,
      phenoForeground: 'turTru,balMus,balPhys,orcOrc,delDelp,phyCat,phoVit,halGryp,mirLeo,zalCali,odoRos',
      phenoAlpha: 0.05,
      phenoPermulations: 0
    }
  },
  {
    id: 'h5n1_ha',
    name: 'Avian Influenza H5N1 HA (Temporal Waves)',
    shortName: 'H5N1 HA Temporal',
    category: 'Temporal Surveillance',
    organism: 'Influenza A H5N1 (97 dated taxa · 566 codons)',
    description:
      'Longitudinal H5N1 hemagglutinin surveillance alignment with calendar-dated headers. Computes continuous directional selection velocity waves, fPCA shape gates, and date-shuffle nulls.',
    fastaUrl: './examples/H5N1_HA_geo.fasta',
    treeUrl: './examples/H5N1_HA.nwk',
    alignmentFile: 'H5N1_HA_geo.fasta',
    treeFile: 'H5N1_HA.nwk',
    modelVariant: 'general',
    defaultModule: 'temporal',
    defaultParams: {
      alphaMeme: 0.05,
      qFdr: 0.10,
      lrtMin: 3.0,
      patchPThresh: 0.01,
      minSim: 0.30,
      minCesi: 2.0,
      maxEdgeFdr: 0.05,
      minCoherence: 0.50,
      nPermutations: 500,
      temporalSweepMode: 'auto',
      temporalBandwidth: 0,
      temporalPermAlpha: 0.05,
      temporalMinR2: 0.35,
      temporalPerms: 200
    }
  }
];

export const SEMANTIC_PRESETS = [
  {
    id: 'balanced',
    name: 'Default Balanced',
    hint: 'Standard MEME α=0.05, FDR q≤0.10, CESI≥2.0, QC patch p≤0.01',
    params: {
      alphaMeme: 0.05,
      qFdr: 0.10,
      lrtMin: 3.0,
      patchPThresh: 0.01,
      minSim: 0.30,
      minCesi: 2.0,
      maxEdgeFdr: 0.05,
      minCoherence: 0.50
    }
  },
  {
    id: 'stringent',
    name: 'Stringent Curation',
    hint: 'High-specificity reference calls: α=0.01, q≤0.05, LRT≥6.0, CESI≥3.5',
    params: {
      alphaMeme: 0.01,
      qFdr: 0.05,
      lrtMin: 6.0,
      patchPThresh: 0.05,
      minSim: 0.40,
      minCesi: 3.5,
      maxEdgeFdr: 0.01,
      minCoherence: 0.60
    }
  },
  {
    id: 'sensitive',
    name: 'High-Sensitivity Screening',
    hint: 'Exploratory / low-divergence screen: α=0.10, q≤0.20, LRT≥1.5, CESI≥1.5',
    params: {
      alphaMeme: 0.10,
      qFdr: 0.20,
      lrtMin: 1.5,
      patchPThresh: 0.001,
      minSim: 0.25,
      minCesi: 1.5,
      maxEdgeFdr: 0.10,
      minCoherence: 0.40
    }
  }
];

/**
 * Generate an exact reproducible `hyphaeon` CLI command matching current UI state.
 */
export function buildCliCommand({ module, meta, params }) {
  const aln = meta?.alignmentName || 'alignment.fasta';
  const treeFlag = meta?.treeName ? ` -t ${meta.treeName}` : ' --use-tn93';
  const variantFlag = meta?.modelVariant === 'viral' ? ' --model-variant viral' : '';
  const maxSpFlag = meta?.maxSpecies && (meta.downsampled || meta.maxSpecies !== 256)
    ? ` --max-species ${meta.maxSpecies}`
    : '';

  if (module === 'epistasis') {
    return `hyphaeon epistasis -a ${aln}${treeFlag}${variantFlag}${maxSpFlag} --min-sim ${params.minSim} --max-fdr ${params.maxEdgeFdr} --min-coherence ${params.minCoherence} --n-permutations ${params.nPermutations} -o epistasis.json -c edges.csv`;
  }
  if (module === 'dms') {
    return `hyphaeon dms -a ${aln}${treeFlag}${variantFlag}${maxSpFlag} -o dms.json -c dms.csv`;
  }
  if (module === 'phenotype') {
    const fg = params.phenoForeground
      ? ` -fg "${params.phenoForeground}"`
      : params.phenoPreset
        ? ` --preset ${params.phenoPreset}`
        : ' --preset marine';
    return `hyphaeon phenotype -a ${aln}${treeFlag}${variantFlag}${maxSpFlag}${fg} --alpha ${params.phenoAlpha} --permulations ${params.phenoPermulations || 0} --n-permutations ${params.nPermutations} -o phenotype.json -c phenotype_sites.csv`;
  }
  if (module === 'temporal') {
    const bw = params.temporalBandwidth > 0 ? ` -bw ${params.temporalBandwidth}` : '';
    return `hyphaeon temporal -a ${aln}${treeFlag}${variantFlag}${maxSpFlag} --sweep-mode ${params.temporalSweepMode}${bw} -B ${params.temporalPerms} --perm-alpha ${params.temporalPermAlpha} -o temporal_summary.json`;
  }
  // Default: selection & QC
  return `hyphaeon meme -a ${aln}${treeFlag}${variantFlag}${maxSpFlag} --filter --filter-p-thresh ${params.patchPThresh} -o results.json -c results.csv`;
}
