var P=[{id:"bat_oas1",name:"Bat OAS1 (Innate Immunity)",shortName:"Bat OAS1",category:"Selection & Epistasis",organism:"Chiroptera (12 taxa \xB7 346 codons)",description:"Antiviral 2'-5'-oligoadenylate synthetase 1 across bat lineages. Rapid benchmark for episodic positive selection (MEME), omnibus gene testing (BUSTED), and branch co-selection.",fastaUrl:"./examples/bat_oas1.fasta",treeUrl:"./examples/bat_oas1.nwk",alignmentFile:"bat_oas1.fasta",treeFile:"bat_oas1.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"smc6",name:"Mammalian Smc6 (Antiviral Restriction)",shortName:"Smc6",category:"Selection & Epistasis",organism:"Primates / Mammals (21 taxa \xB7 1,093 codons)",description:"Structural Maintenance of Chromosomes 6 targeted by hepatitis B virus HBx. Classic positive-selection arms-race benchmark across deep mammalian time.",fastaUrl:"./examples/Smc6.fasta",treeUrl:"./examples/Smc6.nwk",alignmentFile:"Smc6.fasta",treeFile:"Smc6.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"camelid",name:"Camelid VHH (Nanobody Domain)",shortName:"Camelid VHH",category:"Selection & QC",organism:"Camelidae (212 codons)",description:"Heavy-chain-only antibody variable domain exhibiting intense diversifying selection concentrated across complementarity-determining regions (CDRs).",fastaUrl:"./examples/camelid.fasta",treeUrl:"./examples/camelid.nwk",alignmentFile:"camelid.fasta",treeFile:"camelid.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"hiv1_rt",name:"HIV-1 RT (Drug Resistance Epistasis)",shortName:"HIV-1 RT",category:"Epistasis & Digital DMS",organism:"HIV-1 Subtype B (256 taxa \xB7 335 codons)",description:"Antiretroviral-treated HIV-1 Reverse Transcriptase. Unsupervised isolation of the Q151M multi-drug resistance complex (F116\u2194Q151) and antagonistic TAM-1 vs. TAM-2 pathways.",fastaUrl:"./examples/HIV1_RT.fasta",treeUrl:"./examples/HIV1_RT.nwk",alignmentFile:"HIV1_RT.fasta",treeFile:"HIV1_RT.nwk",modelVariant:"general",defaultModule:"epistasis",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"rho_marine",name:"Rhodopsin (Marine Diving PhyloWAS)",shortName:"Rhodopsin PhyloWAS",category:"Phenotype (TN93 Tree-Free)",organism:"Mammalia \xB7 Tree-Free veg/tn93 WASM",description:"Convergent spectral tuning in marine diving mammals (cetaceans & pinnipeds). Runs tree-free via compiled veg/tn93 WASM distances and PhyloWAS/PARS directional projection.",fastaUrl:"./examples/RHO.fasta",treeUrl:null,alignmentFile:"RHO.fasta",treeFile:null,modelVariant:"general",defaultModule:"phenotype",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:500,phenoForeground:"turTru,balMus,balPhys,orcOrc,delDelp,phyCat,phoVit,halGryp,mirLeo,zalCali,odoRos",phenoAlpha:.05,phenoPermulations:0}},{id:"h5n1_ha",name:"Avian Influenza H5N1 HA (Temporal Waves)",shortName:"H5N1 HA Temporal",category:"Temporal Surveillance",organism:"Influenza A H5N1 (97 dated taxa \xB7 566 codons)",description:"Longitudinal H5N1 hemagglutinin surveillance alignment with calendar-dated headers. Computes continuous directional selection velocity waves, fPCA shape gates, and date-shuffle nulls.",fastaUrl:"./examples/H5N1_HA_geo.fasta",treeUrl:"./examples/H5N1_HA.nwk",alignmentFile:"H5N1_HA_geo.fasta",treeFile:"H5N1_HA.nwk",modelVariant:"general",defaultModule:"temporal",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:500,temporalSweepMode:"auto",temporalBandwidth:0,temporalPermAlpha:.05,temporalMinR2:.35,temporalPerms:200}}],ae=[{id:"balanced",name:"Default Balanced",hint:"Standard MEME \u03B1=0.05, FDR q\u22640.10, CESI\u22652.0, QC patch p\u22640.01",params:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5}},{id:"stringent",name:"Stringent Curation",hint:"High-specificity reference calls: \u03B1=0.01, q\u22640.05, LRT\u22656.0, CESI\u22653.5",params:{alphaMeme:.01,qFdr:.05,lrtMin:6,patchPThresh:.05,minSim:.4,minCesi:3.5,maxEdgeFdr:.01,minCoherence:.6}},{id:"sensitive",name:"High-Sensitivity Screening",hint:"Exploratory / low-divergence screen: \u03B1=0.10, q\u22640.20, LRT\u22651.5, CESI\u22651.5",params:{alphaMeme:.1,qFdr:.2,lrtMin:1.5,patchPThresh:.001,minSim:.25,minCesi:1.5,maxEdgeFdr:.1,minCoherence:.4}}];function ue({module:t,meta:n,params:a}){let i=n?.alignmentName||"alignment.fasta",r=n?.treeName?` -t ${n.treeName}`:" --use-tn93",d=n?.modelVariant==="viral"?" --model-variant viral":"",s=n?.maxSpecies&&(n.downsampled||n.maxSpecies!==256)?` --max-species ${n.maxSpecies}`:"";if(t==="epistasis")return`hyphaeon epistasis -a ${i}${r}${d}${s} --min-sim ${a.minSim} --max-fdr ${a.maxEdgeFdr} --min-coherence ${a.minCoherence} --n-permutations ${a.nPermutations} -o epistasis.json -c edges.csv`;if(t==="dms")return`hyphaeon dms -a ${i}${r}${d}${s} -o dms.json -c dms.csv`;if(t==="phenotype"){let u=a.phenoForeground?` -fg "${a.phenoForeground}"`:a.phenoPreset?` --preset ${a.phenoPreset}`:" --preset marine";return`hyphaeon phenotype -a ${i}${r}${d}${s}${u} --alpha ${a.phenoAlpha} --permulations ${a.phenoPermulations||0} --n-permutations ${a.nPermutations} -o phenotype.json -c phenotype_sites.csv`}if(t==="temporal"){let u=a.temporalBandwidth>0?` -bw ${a.temporalBandwidth}`:"";return`hyphaeon temporal -a ${i}${r}${d}${s} --sweep-mode ${a.temporalSweepMode}${u} -B ${a.temporalPerms} --perm-alpha ${a.temporalPermAlpha} -o temporal_summary.json`}return`hyphaeon meme -a ${i}${r}${d}${s} --filter --filter-p-thresh ${a.patchPThresh} -o results.json -c results.csv`}var be=["#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9"];function W(t){return t?be[(t-1)%be.length]:"#94A3B8"}function Se(t,n){let r=Math.min(1,Math.max(0,t.lrt/Math.max(8,n))),d=Math.max(1.5,r*48),s=t.verdict==="SELECTED"?"#059669":t.verdict==="ARTIFACT"?"#E11D48":t.verdict==="SUGGESTIVE"?"#D97706":t.verdict==="INVARIABLE"?"#CBD5E1":"#64748B",u=Math.max(2,Math.round((t.attnConcentration||0)*12)),$=t.sectorId?`<circle cx="64" cy="9" r="3.5" fill="${W(t.sectorId)}" />`:'<circle cx="64" cy="9" r="2" fill="#E2E8F0" />';return`<svg width="72" height="18" viewBox="0 0 72 18" aria-hidden="true" style="display:block;">
    <rect x="0" y="5" width="48" height="8" rx="1.5" fill="#F1F5F9" />
    <rect x="0" y="5" width="${d.toFixed(1)}" height="8" rx="1.5" fill="${s}" />
    <rect x="52" y="${(15-u).toFixed(1)}" width="5" height="${u}" rx="1" fill="#1D4ED8" opacity="0.75" />
    ${$}
  </svg>`}function Ce({result:t,activeSite:n,module:a}){let i=t.rows||[],r=i.length;if(r===0)return{svgHtml:"",layout:null};let d=640,s=44,u=14,$=d-s-u,C=18,l=34,f=66,m=44,o=124,b=74,y=214,T=68,S=302,F=p=>s+(p-.5)/Math.max(1,r)*$,w=Math.max(1,Math.floor(r/450)),V=`<rect x="${s}" y="${C}" width="${$}" height="${l}" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1" />`,H=Math.min(r,120),re=$/H;for(let p=0;p<H;p++){let v=Math.floor(p/H*r),A=Math.max(v+1,Math.floor((p+1)/H*r)),x=0;for(let L=v;L<A;L++)x+=i[L].entropy||0;let M=x/(A-v),N=Math.min(.65,M/3);N>.03&&(V+=`<rect x="${(s+p*re).toFixed(1)}" y="${C+20}" width="${Math.max(1,re).toFixed(1)}" height="12" fill="#94A3B8" opacity="${N.toFixed(2)}" />`)}for(let p of t.patches||[]){let v=F(p.start),A=Math.max(v+3,F(p.end));V+=`<rect x="${v.toFixed(1)}" y="${C+1}" width="${(A-v).toFixed(1)}" height="${l-2}" fill="#FFF1F2" stroke="#E11D48" stroke-width="1" opacity="0.9" />`,V+=`<text x="${(v+2).toFixed(1)}" y="${C+12}" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="600" fill="#E11D48">QC#${p.id}</text>`}for(let p of(t.epistasis?.sectors||[]).slice(0,6)){let v=W(p.id);for(let A of p.sites){let x=F(A);V+=`<rect x="${(x-1.5).toFixed(1)}" y="${C+3}" width="3" height="11" rx="1" fill="${v}" />`}}let Q=`<rect x="${s}" y="${f}" width="${$}" height="${m}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`,O=f+m-10;Q+=`<line x1="${s}" y1="${O}" x2="${s+$}" y2="${O}" stroke="#CBD5E1" stroke-width="1" />`;let xe=t.epistasis?.edges||[],oe=xe.filter(p=>p.source===n||p.target===n).slice(0,16),De=oe.length>0?oe:xe.slice(0,10),le=oe.length>0;for(let p of De){let v=F(p.source),A=F(p.target),x=(v+A)/2,M=Math.abs(A-v),N=Math.min(m-14,Math.max(8,M/$*44)),L=le?Math.min(2.4,.9+p.cesi/8):.9,D=le?"#1D4ED8":"#94A3B8",X=le?.78:.45;Q+=`<path d="M ${v.toFixed(1)} ${O} Q ${x.toFixed(1)} ${(O-N).toFixed(1)} ${A.toFixed(1)} ${O}" fill="none" stroke="${D}" stroke-width="${L.toFixed(1)}" opacity="${X}" />`}for(let p of i){if(p.verdict==="NEUTRAL"||p.verdict==="INVARIABLE")continue;let v=F(p.site),A=p.verdict==="SELECTED"?"#059669":p.verdict==="ARTIFACT"?"#E11D48":"#D97706";Q+=`<rect x="${(v-1.3).toFixed(1)}" y="${O-4}" width="2.6" height="9" rx="1" fill="${A}" />`}let U=8;for(let p of i)p.lrt>U&&(U=p.lrt);U=Math.ceil(U*1.08);let ce=p=>o+b-4-Math.max(0,p)/U*(b-10),de=[];for(let p=0;p<r;p+=w){let v=i[p].lrt,A=p;for(let x=p+1;x<Math.min(r,p+w);x++)i[x].lrt>v&&(v=i[x].lrt,A=x);de.push(`${F(A+1).toFixed(1)},${ce(v).toFixed(1)}`)}let Ve=`${F(1).toFixed(1)},${(o+b-4).toFixed(1)} ${de.join(" ")} ${F(r).toFixed(1)},${(o+b-4).toFixed(1)}`,J=ce(t.params?.lrtMin??3),_=`<rect x="${s}" y="${o}" width="${$}" height="${b}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;_+=`<text x="${s-5}" y="${o+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">${U}</text>`,_+=`<text x="${s-5}" y="${o+b-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">0</text>`,_+=`<polygon points="${Ve}" fill="#1D4ED8" opacity="0.10" />`,_+=`<polyline points="${de.join(" ")}" fill="none" stroke="#1D4ED8" stroke-width="1.3" />`,J>=o+2&&J<=o+b-2&&(_+=`<line x1="${s}" y1="${J.toFixed(1)}" x2="${s+$}" y2="${J.toFixed(1)}" stroke="#D97706" stroke-width="1" stroke-dasharray="4,3" />`,_+=`<text x="${s+$-3}" y="${(J-3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#D97706">LRT\u2265${t.params?.lrtMin??3}</text>`);let te=i[Math.max(0,Math.min(r-1,n-1))],j=F(te.site);_+=`<circle cx="${j.toFixed(1)}" cy="${ce(te.lrt).toFixed(1)}" r="3.6" fill="#FFFFFF" stroke="#1D4ED8" stroke-width="2" />`;let pe="TRACK 4 \xB7 BRANCH ATTENTION CONCENTRATION (LINEAGE BURST EXCURSION)",R=`<rect x="${s}" y="${y}" width="${$}" height="${T}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;if(a==="phenotype"&&t.phenotype&&Array.isArray(t.phenotype.rhoProfile)&&t.phenotype.rhoProfile.length===r){pe="TRACK 4 \xB7 PHYLOWAS DIRECTIONAL PROJECTION \u03C1 (FG+ EMERALD / BG+ BLUE)";let p=t.phenotype.rhoProfile,v=.25;for(let x of p)Math.abs(x)>v&&(v=Math.abs(x));let A=y+T/2;R+=`<line x1="${s}" y1="${A.toFixed(1)}" x2="${s+$}" y2="${A.toFixed(1)}" stroke="#CBD5E1" stroke-width="1" />`,R+=`<text x="${s-5}" y="${y+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#059669">+${v.toFixed(2)}</text>`,R+=`<text x="${s-5}" y="${y+T-3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#1D4ED8">-${v.toFixed(2)}</text>`;for(let x=0;x<r;x+=w){let M=p[x];for(let G=x+1;G<Math.min(r,x+w);G++)Math.abs(p[G])>Math.abs(M)&&(M=p[G]);if(Math.abs(M)<1e-4)continue;let N=F(x+1),L=Math.abs(M)/v*(T/2-4),D=M>=0?A-L:A,X=M>=0?"#059669":"#1D4ED8";R+=`<line x1="${N.toFixed(1)}" y1="${D.toFixed(1)}" x2="${N.toFixed(1)}" y2="${(D+L).toFixed(1)}" stroke="${X}" stroke-width="${Math.max(1.2,$/(r/w)).toFixed(1)}" />`}}else if(a==="temporal"&&t.temporal&&Array.isArray(t.temporal.denseT)&&t.temporal.denseT.length>2){let p=t.temporal,v=p.curves?.[n]||p.waves?.[0]?.curve||null;if(pe=!!p.curves?.[n]?`TRACK 4 \xB7 CODON ${n} SELECTION VELOCITY v_sel(t) (${p.tMin}\u2013${p.tMax})`:`TRACK 4 \xB7 PRINCIPAL SELECTION WAVE 1 (${p.tMin}\u2013${p.tMax})`,v&&v.length>1){let x=1/0,M=-1/0;for(let D of v)D<x&&(x=D),D>M&&(M=D);let N=Math.max(1e-6,M-x),L=v.map((D,X)=>{let G=s+X/(v.length-1)*$,He=y+T-6-(D-x)/N*(T-14);return`${G.toFixed(1)},${He.toFixed(1)}`});R+=`<text x="${s-5}" y="${y+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#64748B">${M.toExponential(1)}</text>`,R+=`<text x="${s-5}" y="${y+T-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#64748B">${x.toExponential(1)}</text>`,R+=`<polyline points="${L.join(" ")}" fill="none" stroke="#0072B2" stroke-width="1.8" />`,R+=`<text x="${s+4}" y="${y+T-3}" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#475569">${p.tMin}</text>`,R+=`<text x="${s+$-4}" y="${y+T-3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#475569">${p.tMax}</text>`}}else{let p=.25;for(let x of i)(x.attnConcentration||0)>p&&(p=x.attnConcentration);p=Math.min(1,Math.ceil(p*20)/20);let v=x=>y+T-4-Math.max(0,Math.min(1,x/p))*(T-10),A=[];for(let x=0;x<r;x+=w){let M=i[x].attnConcentration||0,N=x;for(let L=x+1;L<Math.min(r,x+w);L++)(i[L].attnConcentration||0)>M&&(M=i[L].attnConcentration||0,N=L);A.push(`${F(N+1).toFixed(1)},${v(M).toFixed(1)}`)}R+=`<text x="${s-5}" y="${y+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">${p.toFixed(2)}</text>`,R+=`<text x="${s-5}" y="${y+T-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">0.00</text>`,R+=`<line x1="${s}" y1="${v(p*.5).toFixed(1)}" x2="${s+$}" y2="${v(p*.5).toFixed(1)}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="3,3" />`,R+=`<polyline points="${A.join(" ")}" fill="none" stroke="#059669" stroke-width="1.3" />`,R+=`<circle cx="${j.toFixed(1)}" cy="${v(te.attnConcentration||0).toFixed(1)}" r="3.4" fill="#FFFFFF" stroke="#059669" stroke-width="2" />`}let me="",ye=6;for(let p=0;p<=ye;p++){let v=Math.max(1,Math.round(1+p/ye*(r-1))),A=F(v);me+=`<line x1="${A.toFixed(1)}" y1="${y+T}" x2="${A.toFixed(1)}" y2="${y+T+4}" stroke="#94A3B8" stroke-width="1" />`,me+=`<text x="${A.toFixed(1)}" y="${S-4}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#64748B">${v}</text>`}return{svgHtml:`<svg id="inspector-tracks-svg" class="tracks-svg" viewBox="0 0 ${d} ${S}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Coordinate-aligned 4-track evolutionary evidence canvas">
    <rect x="0" y="0" width="${d}" height="${S}" fill="#FFFFFF" />
    <text x="${s}" y="12" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 1 \xB7 VARIABILITY, EPISTATIC SECTORS &amp; QC ARTIFACT PATCHES</text>
    ${V}
    <text x="${s}" y="60" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 2 \xB7 DISCRETE VERDICTS &amp; CO-SELECTION ARCS (ANCHORED AT CODON ${te.site})</text>
    ${Q}
    <text x="${s}" y="118" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 3 \xB7 NEURAL SELECTION PROFILE (LRT_s)</text>
    ${_}
    <text x="${s}" y="208" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">${pe}</text>
    ${R}
    ${me}
    <!-- Active selection pinned vertical hairline -->
    <line x1="${j.toFixed(1)}" y1="${C}" x2="${j.toFixed(1)}" y2="${y+T}" stroke="#1D4ED8" stroke-width="1.2" opacity="0.6" />
    <!-- Interactive hover scrubbing crosshair (updated at 60fps without re-rendering SVG) -->
    <line id="track-crosshair" x1="${j.toFixed(1)}" y1="${C}" x2="${j.toFixed(1)}" y2="${y+T}" stroke="#0F172A" stroke-width="1" stroke-dasharray="2,2" opacity="0" />
  </svg>`,layout:{W:d,H:S,padL:s,padR:u,plotW:$,L:r}}}var Le="hyphaeon_density_mode",e={mode:"guided",module:"selection",packId:P[0].id,busy:!1,advancedOpen:!1,manifest:null,phenoPresets:[],params:{...P[0].defaultParams},defaultParams:{...P[0].defaultParams},activePreset:"balanced",modelVariant:P[0].modelVariant,maxSpecies:256,cachedAlignmentText:null,cachedTreeText:null,cachedAlignmentName:P[0].alignmentFile,cachedTreeName:P[0].treeFile,result:null,activeSite:1,filterFacet:"all",searchQuery:"",sortCol:"lrt",sortDir:"desc",trackLayout:null,hoverSite:null},$e=new Worker("./worker.js",{type:"module"}),_e=1,ge=new Map;$e.onmessage=t=>{let n=t.data||{};if(n.type==="progress"){qe(n.stage,n.done,n.total,n.message);return}let a=ge.get(n.reqId);a&&(ge.delete(n.reqId),n.ok?a.resolve(n):a.reject(new Error(n.error||"Worker computation failed")))};$e.onerror=t=>{k(`Worker error: ${t.message||"Unexpected failure"}`),I(!1)};function ee(t,n={}){return new Promise((a,i)=>{let r=_e++;ge.set(r,{resolve:a,reject:i}),$e.postMessage({reqId:r,type:t,payload:n})})}var c=t=>document.getElementById(t);function g(t){return String(t??"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;")}function E(t){return t==null||!Number.isFinite(t)?"\u2014":t===0?"<1e-16":t<.001?t.toExponential(2):t.toFixed(4)}function h(t,n=2){return t==null||!Number.isFinite(t)?"\u2014":Number(t).toFixed(n)}function ve(t){switch(t){case"SELECTED":return'<span class="badge badge-pass">\u2713 SELECTED</span>';case"SUGGESTIVE":return'<span class="badge badge-warn">~ SUGGESTIVE</span>';case"ARTIFACT":return'<span class="badge badge-fail">\u2717 ARTIFACT</span>';case"INVARIABLE":return'<span class="badge badge-basal">\xB7 INVARIABLE</span>';default:return'<span class="badge badge-basal">\xB7 NEUTRAL</span>'}}function Re(t){return`<span class="gate-strip" title="G1: Variability \xB7 G2: MEME p\u2264\u03B1 & LRT\u2265min \xB7 G3: BH FDR q\u2264cut \xB7 G4: Clean QC Patch">
    <span class="gate-chip ${t.g1?"pass":"muted"}">G1${t.g1?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${t.g2?"pass":"muted"}">G2${t.g2?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${t.g3?"pass":"muted"}">G3${t.g3?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${t.g4?"pass":"fail"}">G4${t.g4?"\u2713":"\u2717"}</span>
  </span>`}var Te=null;function k(t){let n=c("toast");n.textContent=t,n.classList.remove("hidden"),clearTimeout(Te),Te=setTimeout(()=>n.classList.add("hidden"),2600)}function I(t,n=""){e.busy=t;let a=c("status-dot"),i=c("progress-banner");t?(a.classList.add("busy"),i.classList.remove("hidden"),n&&(c("progress-text").textContent=n)):(a.classList.remove("busy"),i.classList.add("hidden"))}function qe(t,n,a,i){c("progress-banner").classList.remove("hidden");let r=a>0?Math.max(4,Math.min(100,Math.round(n/a*100))):50;c("progress-fill").style.width=`${r}%`,c("progress-text").textContent=i||`${t}: ${r}%`}function Be(){let n=new URL(window.location.href).searchParams.get("mode");return n==="pro"||n==="workbench"?"pro":n==="guided"?"guided":localStorage.getItem(Le)==="pro"?"pro":"guided"}function K(t,n=!0){if(e.mode=t==="pro"?"pro":"guided",document.body.classList.toggle("mode-pro",e.mode==="pro"),document.body.classList.toggle("mode-guided",e.mode==="guided"),c("btn-mode-guided").classList.toggle("active",e.mode==="guided"),c("btn-mode-pro").classList.toggle("active",e.mode==="pro"),localStorage.setItem(Le,e.mode),n){let a=new URL(window.location.href);a.searchParams.set("mode",e.mode),window.history.replaceState({},"",a.toString())}B()}function Oe(t){e.module=t,document.querySelectorAll(".module-tab").forEach(n=>{let a=n.dataset.module===t;n.classList.toggle("active",a),n.setAttribute("aria-selected",String(a))}),B()}var Pe=[{id:"param-alpha",key:"alphaMeme",parse:Number},{id:"param-qfdr",key:"qFdr",parse:Number},{id:"param-lrtmin",key:"lrtMin",parse:Number},{id:"param-patchp",key:"patchPThresh",parse:Number},{id:"param-minsim",key:"minSim",parse:Number},{id:"param-mincesi",key:"minCesi",parse:Number},{id:"param-mincoh",key:"minCoherence",parse:Number}];function q(){c("param-model").value=e.modelVariant;let t=c("param-maxspecies");t&&(t.value=String(e.maxSpecies),t.closest(".param-group")?.classList.toggle("modified",e.maxSpecies!==256));let n=c("upload-maxspecies");n&&(n.value=String(e.maxSpecies));for(let a of Pe){let i=c(a.id);i&&e.params[a.key]!==void 0&&(i.value=String(e.params[a.key]));let r=i?.closest(".param-group");if(r){let d=e.defaultParams[a.key],s=e.params[a.key],u=d!==void 0&&Math.abs(Number(s)-Number(d))>1e-9;r.classList.toggle("modified",u)}}Ue()}function Ue(){let t=c("ribbon-presets"),n=c("guided-presets");t.innerHTML=ae.map(a=>`<button class="preset-pill ${e.activePreset===a.id?"active":""}" data-preset="${a.id}" title="${g(a.hint)}" type="button">${g(a.name.split(" ")[0])}</button>`).join(""),n.innerHTML=ae.map(a=>`<button class="guided-preset-btn ${e.activePreset===a.id?"active":""}" data-preset="${a.id}" title="${g(a.hint)}" type="button">${g(a.name)}</button>`).join("")}var Ae=null;function Y(){clearTimeout(Ae),Ae=setTimeout(async()=>{if(e.result)try{let t=await ee("recompute",{params:e.params});e.result=t.result,B()}catch(t){k(`Recompute error: ${t.message}`)}},40)}function je(t){let n=ae.find(a=>a.id===t);n&&(e.activePreset=t,e.params={...e.params,...n.params},q(),Y())}function we(){if(e.params={...e.defaultParams},e.activePreset="balanced",e.filterFacet==="CHANGED"&&(e.filterFacet="all"),e.maxSpecies!==256&&e.cachedAlignmentText){e.maxSpecies=256,q(),Z({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:e.modelVariant,maxSpecies:e.maxSpecies,params:e.params}),k("Parameters and N_max reset to pack defaults");return}q(),Y(),k("Parameters reset to loaded pack defaults")}async function Ie(t){let n=P.find(a=>a.id===t)||P[0];e.packId=n.id,c("pack-select").value=n.id,e.modelVariant=n.modelVariant,e.params={...n.defaultParams},e.defaultParams={...n.defaultParams},e.activePreset="balanced",e.filterFacet="all",e.searchQuery="",c("pro-search").value="",q(),I(!0,`Fetching ${n.name} alignment...`);try{let a=await fetch(n.fastaUrl);if(!a.ok)throw new Error(`Failed to fetch ${n.fastaUrl}`);let i=await a.text(),r=null;if(n.treeUrl){let d=await fetch(n.treeUrl);d.ok&&(r=await d.text())}e.cachedAlignmentText=i,e.cachedTreeText=r,e.cachedAlignmentName=n.alignmentFile,e.cachedTreeName=n.treeFile,await Z({packId:n.id,alignmentName:n.alignmentFile,treeName:n.treeFile,alignmentText:i,treeText:r,modelVariant:n.modelVariant,maxSpecies:e.maxSpecies,params:e.params,targetModule:n.defaultModule})}catch(a){I(!1),k(`Pack load error: ${a.message}`)}}async function Z({packId:t,alignmentName:n,treeName:a,alignmentText:i,treeText:r,modelVariant:d,maxSpecies:s=e.maxSpecies,params:u,targetModule:$=null}){I(!0,`Running local ONNX WASM inference (${d}.onnx, N_max=${s})...`);try{let C=await ee("analyze",{packId:t,alignmentName:n,treeName:a,alignmentText:i,treeText:r,modelVariant:d,maxSpecies:s,params:u});e.result=C.result,e.defaultParams={...C.result.defaultParams},e.params={...C.result.params},q();let l=[...e.result.rows].sort((m,o)=>o.lrt-m.lrt),f=e.result.rows.find(m=>m.verdict==="SELECTED")||e.result.rows.find(m=>m.verdict==="ARTIFACT")||l[0];e.activeSite=f?f.site:1,$&&(e.module=$,document.querySelectorAll(".module-tab").forEach(m=>{let o=m.dataset.module===$;m.classList.toggle("active",o),m.setAttribute("aria-selected",String(o))})),I(!1),B()}catch(C){I(!1),k(`Inference error: ${C.message}`)}}function ie(){if(!e.result)return[];let t=e.result.rows;if(e.filterFacet==="SELECTED")t=t.filter(i=>i.verdict==="SELECTED");else if(e.filterFacet==="SUGGESTIVE")t=t.filter(i=>i.verdict==="SUGGESTIVE");else if(e.filterFacet==="ARTIFACT")t=t.filter(i=>i.verdict==="ARTIFACT");else if(e.filterFacet==="SECTOR")t=t.filter(i=>!!i.sectorId);else if(e.filterFacet==="CHANGED")t=t.filter(i=>i.changed);else if(e.filterFacet.startsWith("S:")){let i=Number(e.filterFacet.slice(2));t=t.filter(r=>r.sectorId===i)}let n=e.searchQuery.trim();if(n){let i=null;try{i=new RegExp(n,"i")}catch{i=null}let r=n.toLowerCase();t=t.filter(d=>{let s=`c.${d.site} ${d.site} ${d.formula} ${d.verdict} ${d.consensusAa} ${d.sectorId?"S"+d.sectorId:""} ${d.tempClass||""}`;return i?i.test(s):s.toLowerCase().includes(r)})}let a=e.sortDir==="asc"?1:-1;return[...t].sort((i,r)=>{let d=e.sortCol;return d==="site"?(i.site-r.site)*a:d==="verdict"?i.verdict.localeCompare(r.verdict)*a:d==="pVal"?(i.pVal-r.pVal)*a:d==="qVal"?(i.qVal-r.qVal)*a:d==="attn"?(i.attnConcentration-r.attnConcentration)*a:(i.lrt-r.lrt)*a})}function B(){e.result&&(Ge(),We(),e.mode==="guided"?(c("pro-inspector-slot").innerHTML="",ze(),ne(c("guided-inspector-slot"))):(c("guided-inspector-slot").innerHTML="",se(),ne(c("pro-inspector-slot"))))}function Ge(){let{summary:t,epistasis:n,phenotype:a,temporal:i,dmsRecords:r}=e.result;c("tab-count-selection").textContent=`${t.nSelected}/${t.nArtifact}qc`,c("tab-count-epistasis").textContent=`${n.sectors.length}S\xB7${n.totalEdges}E`,c("tab-count-dms").textContent=`${r.length}`,c("tab-count-phenotype").textContent=a&&!a.error?`${a.sigCount}`:"\u2014",c("tab-count-temporal").textContent=i&&!i.error?`${i.nConfirmed}`:"\u2014";let d=c("delta-pill"),s=t.deltaChanged||0;s>0?(d.classList.remove("clean"),d.textContent=`\u0394 ${s} call${s===1?"":"s"} changed vs. default`):(d.classList.add("clean"),d.textContent="0 calls changed")}function We(){let{meta:t,summary:n}=e.result,a=t.tn93Used?`${t.tn93Release||"veg/tn93"} WASM`:"Patristic Tree",i=t.modelVerified?"SHA-256 \u2713":"local",r=t.downsampled&&t.rawTaxaCount>t.N?`${t.N}/${t.rawTaxaCount} taxa (Faith's PD)`:`${t.N} taxa`;c("telemetry-readout").textContent=`Zero server upload \xB7 ${t.codonsPerSec.toLocaleString()} codons/s \xB7 ${t.L} codons \xD7 ${r} in ${t.inferElapsedMs} ms (re-eval ${t.evalElapsedMs} ms) \xB7 ${t.modelVariant}.onnx (${i}) \xB7 ${a} \xB7 ${n.nSelected} selected`}function ze(){let{meta:t,summary:n,busted:a,epistasis:i,phenotype:r,temporal:d}=e.result,s=P.find(o=>o.id===t.packId),u=t.downsampled&&t.rawTaxaCount>t.N?`${t.N}/${t.rawTaxaCount} taxa (Faith's PD)`:`${t.N} taxa`;c("guided-pack-name").textContent=s?s.name:t.alignmentName,c("guided-pack-badge").textContent=`${t.modelVariant}.onnx \xB7 ${t.tn93Used?"TN93 WASM":"Tree"} \xB7 ${u} \xD7 ${t.L} codons`,c("guided-pack-desc").textContent=s?s.description:`Custom local alignment (${t.alignmentName}) scored entirely in-browser via ONNX Runtime WebAssembly.`;let $=a?.pAcat!=null?E(a.pAcat):"\u2014",C=a?.head?.selection_probability!=null?`Neural P = ${(a.head.selection_probability*100).toFixed(1)}%`:`Simes p = ${E(a?.pSimes)}`;c("guided-kpi-strip").innerHTML=`
    <div class="kpi-card">
      <div class="kpi-label">BUSTED Omnibus</div>
      <div class="kpi-value" style="color:${(a?.pAcat??1)<=.05?"var(--pass-ink)":"var(--text-primary)"};">${$}</div>
      <div class="kpi-sub">${g(C)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Selected Codons</div>
      <div class="kpi-value" style="color:var(--pass-ink);">${n.nSelected}</div>
      <div class="kpi-sub">+${n.nSuggestive} suggestive (p\u2264${e.params.alphaMeme})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">QC Artifact Flags</div>
      <div class="kpi-value" style="color:${n.nArtifact>0?"var(--fail-ink)":"var(--text-primary)"};">${n.nArtifact}</div>
      <div class="kpi-sub">${n.nPatches} hypergeometric patch${n.nPatches===1?"":"es"}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Epistatic Sectors</div>
      <div class="kpi-value">${i.sectors.length}</div>
      <div class="kpi-sub">${i.totalEdges} CESI edges (${i.activeSites} sites)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">PhyloWAS Hits</div>
      <div class="kpi-value">${r&&!r.error?r.sigCount:"\u2014"}</div>
      <div class="kpi-sub">${r&&!r.error?`PARS ${r.parsSignature}`:"Select foreground in PhyloWAS"}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Temporal Sweeps</div>
      <div class="kpi-value">${d&&!d.error?d.nConfirmed:"\u2014"}</div>
      <div class="kpi-sub">${d&&!d.error?`${d.datedCount} dated (${d.tMin}\u2013${d.tMax})`:"No dated headers detected"}</div>
    </div>
  `,Ne(c("guided-filter-strip"));let l=c("guided-cards-list");if(e.module==="epistasis"&&i.sectors.length>0){c("guided-list-heading").textContent="Discovered 3D Epistatic Sectors (CESI)",c("guided-list-count").textContent=`${i.sectors.length} sectors \xB7 ${i.totalEdges} edges`,l.innerHTML=i.sectors.map(o=>{let b=o.sites[0]||1;return`<article class="guided-card ${o.sites.includes(e.activeSite)?"active":""}" data-select-site="${b}">
        <div class="guided-card-head">
          <div class="guided-card-title">
            <span style="width:10px;height:10px;border-radius:99px;background:${W(o.id)};display:inline-block;"></span>
            Sector ${o.name} \xB7 ${o.size} coupled residues
          </div>
          <span class="badge ${(o.pPerm??1)<=.05?"badge-pass":"badge-warn"}">
            C = ${h(o.coherence,3)} ${o.pPerm!=null?`(p=${E(o.pPerm)})`:""}
          </span>
        </div>
        <div class="guided-card-narrative">
          Co-selected macromolecular cluster sharing branch attention across <strong>${o.sharedTaxa}</strong> lineages (mean LRT = <span class="mono">${h(o.meanLrt,2)}</span>; null baseline <span class="mono">${h(o.nullMean,3)}</span>). Signature: <span class="mono">${g(o.parsSignature||o.sites.map(T=>"c."+T).join(", "))}</span>.
        </div>
        <div class="guided-card-meta">
          <span class="mono">Sites: ${o.sites.slice(0,10).join(", ")}${o.sites.length>10?"\u2026":""}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Visual Proof \u2192</span>
        </div>
      </article>`}).join("");return}if(e.module==="phenotype"&&r&&!r.error&&r.sites.length>0){c("guided-list-heading").textContent=`PhyloWAS Convergent Sites (${r.description})`,c("guided-list-count").textContent=`${r.sigCount} FDR-sig \xB7 ${r.fgCount} fg / ${r.bgCount} bg`,l.innerHTML=r.sites.slice(0,24).map(o=>{let b=o.site===e.activeSite,y=o.qValue<=e.params.phenoAlpha;return`<article class="guided-card ${b?"active":""}" data-select-site="${o.site}">
        <div class="guided-card-head">
          <div class="guided-card-title">Codon ${o.site} \xB7 ${g(o.wtAa)}\u2192${g(o.derivedAa)}</div>
          <span class="badge ${y?"badge-pass":"badge-basal"}">${y?"\u2713":"\xB7"} \u03C1 = ${h(o.rho,3)} (q=${E(o.qValue)})</span>
        </div>
        <div class="guided-card-narrative">
          Derived residue <strong>${g(o.derivedAa)}</strong> occurs in <strong>${h(o.fgFreqPct,1)}%</strong> of foreground taxa vs. <strong>${h(o.bgFreqPct,1)}%</strong> of background lineages, with directional selection projection <span class="mono">\u03C1 = ${h(o.rho,3)}</span> and neural LRT = <span class="mono">${h(o.lrt,2)}</span>.
        </div>
        <div class="guided-card-meta">
          <span class="mono">Direction: ${o.direction} \xB7 Score: ${h(o.score,2)}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Proof \u2192</span>
        </div>
      </article>`}).join("");return}if(e.module==="temporal"&&d&&!d.error&&d.sites.length>0){c("guided-list-heading").textContent=`Temporal Selection Waves (${d.tMin}\u2013${d.tMax})`,c("guided-list-count").textContent=`${d.nConfirmed} confirmed sweeps \xB7 ${d.nCandidates} candidates`,l.innerHTML=d.sites.slice(0,24).map(o=>{let b=o.site===e.activeSite,y=o.isConfirmed?"badge-pass":o.isCandidate?"badge-warn":"badge-basal";return`<article class="guided-card ${b?"active":""}" data-select-site="${o.site}">
        <div class="guided-card-head">
          <div class="guided-card-title">Codon ${o.site} \xB7 ${g(o.mutation)}</div>
          <span class="badge ${y}">${o.isConfirmed?"\u2713":"~"} ${g(o.classification)}</span>
        </div>
        <div class="guided-card-narrative">
          Selection velocity peaks at calendar year <strong>${o.peakTime}</strong> (fPCA shape gate <span class="mono">R\xB2 = ${h(o.r2Fpca,2)}</span>, date-shuffle <span class="mono">p_perm = ${E(o.pPerm)}</span>, static LRT = <span class="mono">${h(o.lrt,2)}</span>).
        </div>
        <div class="guided-card-meta">
          <span class="mono">Peak v_sel: ${o.peakIntensity.toExponential(2)} \xB7 AUC: ${o.auc.toExponential(2)}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Wave Curve \u2192</span>
        </div>
      </article>`}).join("");return}let f=ie(),m=e.filterFacet==="all"&&!e.searchQuery?f.filter(o=>o.verdict!=="INVARIABLE").slice(0,30):f.slice(0,30);if(c("guided-list-heading").textContent="Codon Selection & QC Verdicts (Top Ranked)",c("guided-list-count").textContent=`Showing ${m.length} of ${f.length} codons`,m.length===0){l.innerHTML='<div class="guided-card"><div class="guided-card-narrative">No codons match the active filter. Try resetting filters or switching preset to <strong>High-Sensitivity Screening</strong>.</div></div>';return}l.innerHTML=m.map(o=>{let b=o.site===e.activeSite,y=o.topTaxa?.[0],T="";return o.verdict==="SELECTED"?T=`Passed all 4 HyphAeon gates: neural LRT = <strong>${h(o.lrt,2)}</strong> (mixture p = ${E(o.pVal)}, BH FDR q = ${E(o.qVal)}) with clean QC spacing. Dominant signal driven by <strong>${g(y?.taxon||"multiple lineages")}</strong> (${g(y?.aa||o.consensusAa)}).`:o.verdict==="ARTIFACT"?T=`Elevated neural LRT (${h(o.lrt,2)}, p = ${E(o.pVal)}) but <strong>flagged by Gate 4 Alignment QC</strong>: sits inside hypergeometric patch QC#${o.patch?.id} (codons ${o.patch?.start}\u2013${o.patch?.end}, p_local = ${E(o.patch?.pLocal)}), indicative of a local frame/indel assembly artifact.`:o.verdict==="SUGGESTIVE"?T=`Nominally significant episodic selection (LRT = ${h(o.lrt,2)}, p = ${E(o.pVal)} \u2264 ${e.params.alphaMeme}) with clean QC, but BH FDR q = ${E(o.qVal)} exceeds the strict ${e.params.qFdr} cutoff.`:T=`Background neutral or purifying evolution (LRT = ${h(o.lrt,2)}, p = ${E(o.pVal)}) across ${o.distinctAas} observed amino acid states (H = ${h(o.entropy,2)} bits).`,`<article class="guided-card ${b?"active":""}" data-select-site="${o.site}">
      <div class="guided-card-head">
        <div class="guided-card-title">
          <span>${g(o.formula)}</span>
          ${o.sectorId?`<span class="badge badge-info">Sector S${o.sectorId}</span>`:""}
          ${o.changed?'<span class="badge badge-warn">\u0394 tuned</span>':""}
        </div>
        ${ve(o.verdict)}
      </div>
      <div class="guided-card-narrative">${T}</div>
      <div class="guided-card-meta">
        ${Re(o.gates)}
        <span style="color:var(--accent-primary);font-weight:600;">Inspect Visual Proof \u2192</span>
      </div>
    </article>`}).join("")}function Ne(t){let{summary:n,epistasis:a}=e.result,i=[{id:"all",label:"All",n:e.result.rows.length},{id:"SELECTED",label:"Selected \u2713",n:n.nSelected},{id:"SUGGESTIVE",label:"Suggestive ~",n:n.nSuggestive},{id:"ARTIFACT",label:"Artifact \u2717",n:n.nArtifact},{id:"SECTOR",label:"In Sector",n:e.result.rows.filter(r=>r.sectorId).length}];n.deltaChanged>0&&i.push({id:"CHANGED",label:"Changed \u0394",n:n.deltaChanged});for(let r of a.sectors.slice(0,3))i.push({id:`S:${r.id}`,label:r.name,n:r.size});t.innerHTML=i.map(r=>`<button class="filter-pill ${e.filterFacet===r.id?"active":""}" data-facet="${g(r.id)}" type="button">${g(r.label)} <span class="pill-n">${r.n}</span></button>`).join("")}function se(){let{epistasis:t,phenotype:n,temporal:a,dmsRecords:i}=e.result;Ne(c("pro-filter-pills"));let r=c("module-context-banner");if(e.module==="epistasis")r.classList.remove("hidden"),r.innerHTML=`
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <strong>Epistatic Sectors (CESI):</strong>
        ${t.sectors.length>0?t.sectors.map(l=>`<button class="filter-pill ${e.filterFacet==="S:"+l.id?"active":""}" data-facet="S:${l.id}" type="button">
                      <span style="width:7px;height:7px;border-radius:99px;background:${W(l.id)};display:inline-block;"></span>
                      ${l.name} (${l.size} sites \xB7 C=${h(l.coherence,2)}${l.pPerm!=null?" \xB7 p="+E(l.pPerm):""})
                    </button>`).join(""):`<span class="mono" style="color:var(--text-muted);">No sectors \u2265 ${e.params.minCliqueSize} sites at C\u2265${e.params.minCoherence} (lower cos_min or CESI_min in ribbon)</span>`}
      </div>
      <span class="mono" style="color:var(--text-secondary);">${t.totalEdges} co-selection edges</span>
    `;else if(e.module==="dms")r.classList.remove("hidden"),r.innerHTML=`
      <div><strong>In Silico Digital DMS (ESSM):</strong> ${i.length} site${i.length===1?"":"s"} swept (19 AA substitutions/site via live ONNX WASM)</div>
      <div style="display:flex;gap:6px;">
        <button id="btn-dms-active" class="btn btn-sm" type="button">Sweep Active Codon c.${e.activeSite}</button>
        <button id="btn-dms-top8" class="btn btn-sm btn-primary" type="button">Sweep Top 8 Selected Codons</button>
      </div>
    `;else if(e.module==="phenotype"){r.classList.remove("hidden");let l=['<option value="">\u2014 Preset \u2014</option>'].concat(e.phenoPresets.map(f=>`<option value="${g(f)}" ${e.params.phenoPreset===f?"selected":""}>${g(f)}</option>`)).join("");r.innerHTML=`
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
        <strong>PhyloWAS / PARS:</strong>
        <select id="pheno-preset-sel" class="param-select">${l}</select>
        <input id="pheno-fg-input" class="param-input wide" type="text" placeholder="Foreground taxa (comma/regex)" value="${g(e.params.phenoForeground||"")}" />
        <button id="btn-run-pheno" class="btn btn-sm btn-primary" type="button">Compute PhyloWAS</button>
      </div>
      <span class="mono" style="color:var(--text-secondary);">
        ${n&&!n.error?`${n.fgCount} fg / ${n.bgCount} bg \xB7 \u03A8=${h(n.spectralEnergy,2)} \xB7 PARS ${g(n.parsSignature)}`:n?.error?`Note: ${g(n.error)}`:"Pick a preset or enter foreground taxa"}
      </span>
    `}else e.module==="temporal"?(r.classList.remove("hidden"),r.innerHTML=`
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <strong>Temporal Surveillance:</strong>
        <select id="temp-mode-sel" class="param-select">
          <option value="auto" ${e.params.temporalSweepMode==="auto"?"selected":""}>mode: auto</option>
          <option value="episodic" ${e.params.temporalSweepMode==="episodic"?"selected":""}>mode: episodic</option>
          <option value="fixation" ${e.params.temporalSweepMode==="fixation"?"selected":""}>mode: fixation</option>
        </select>
        <label class="param-label">bw <input id="temp-bw-in" class="param-input" type="number" step="0.1" min="0" value="${e.params.temporalBandwidth||0}" title="0 = automatic Silverman/timespan bandwidth" /></label>
        <button id="btn-run-temp" class="btn btn-sm btn-primary" type="button">Update Waves</button>
      </div>
      <span class="mono" style="color:var(--text-secondary);">
        ${a&&!a.error?`${a.datedCount} dated (${a.tMin}\u2013${a.tMax}) \xB7 bw=${a.bandwidth} \xB7 ${a.nConfirmed} confirmed / ${a.nCandidates} cand`:"Load H5N1 HA Temporal pack or a FASTA with sampling dates in headers"}
      </span>
    `):r.classList.add("hidden");let d=c("cohort-thead"),s=c("cohort-tbody");if(e.module==="epistasis"&&t.edges.length>0&&e.filterFacet==="all"){d.innerHTML=`<tr>
      <th>Pair (Source \u2194 Target)</th>
      <th>Sector</th>
      <th class="num">CESI</th>
      <th class="num">Cosine</th>
      <th class="num">Shared</th>
      <th class="num">LRT_u / LRT_v</th>
      <th class="num">FDR q</th>
    </tr>`;let l=e.searchQuery.trim().toLowerCase(),f=l?t.edges.filter(m=>`${m.source} ${m.target} ${m.refU}${m.source} ${m.refV}${m.target}`.toLowerCase().includes(l)):t.edges;s.innerHTML=f.slice(0,250).map(m=>{let o=m.source===e.activeSite||m.target===e.activeSite,b=e.result.rows[m.source-1]?.sectorId;return`<tr class="${o?"selected":""}" data-site="${m.source}">
        <td class="mono"><strong>${g(m.refU)}${m.source}</strong> \u2194 <strong>${g(m.refV)}${m.target}</strong></td>
        <td>${b?`<span class="badge badge-info">S${b}</span>`:'<span class="mono" style="color:var(--text-muted)">\u2014</span>'}</td>
        <td class="num"><strong>${h(m.cesi,2)}</strong></td>
        <td class="num">${h(m.similarity,3)}</td>
        <td class="num">${m.sharedTaxa}</td>
        <td class="num">${h(m.lrtU,1)} / ${h(m.lrtV,1)}</td>
        <td class="num">${E(m.qFdr)}</td>
      </tr>`}).join("");return}if(e.module==="dms"&&i.length>0){d.innerHTML=`<tr>
      <th>Codon</th>
      <th>WT AA</th>
      <th class="num">Base LRT</th>
      <th class="num">Plasticity \u03A6</th>
      <th class="num">Mean \u0394LRT</th>
      <th class="num">Max \u0394LRT</th>
      <th class="num">Min \u0394LRT</th>
    </tr>`,s.innerHTML=i.map(l=>`<tr class="${l.site===e.activeSite?"selected":""}" data-site="${l.site}">
        <td class="mono"><strong>c.${l.site}</strong></td>
        <td class="mono">${g(l.wt_aa)}</td>
        <td class="num">${h(l.baseline_lrt,2)}</td>
        <td class="num"><strong>${h(l.intrinsic_plasticity,3)}</strong></td>
        <td class="num">${h(l.mean_delta_lrt,3)}</td>
        <td class="num" style="color:var(--pass-ink)">+${h(l.max_delta_lrt,2)}</td>
        <td class="num" style="color:var(--fail-ink)">${h(l.min_delta_lrt,2)}</td>
      </tr>`).join("");return}if(e.module==="phenotype"&&n&&!n.error&&n.sites.length>0){d.innerHTML=`<tr>
      <th>Codon</th>
      <th>Shift</th>
      <th>Verdict</th>
      <th class="num"><span style="text-transform:none;">\u03C1</span> Assoc</th>
      <th class="num">FG %</th>
      <th class="num">BG %</th>
      <th class="num">LRT</th>
      <th class="num">FDR q</th>
    </tr>`,s.innerHTML=n.sites.slice(0,250).map(l=>{let f=l.site===e.activeSite,m=l.qValue<=e.params.phenoAlpha;return`<tr class="${f?"selected":""}" data-site="${l.site}">
        <td class="mono"><strong>c.${l.site}</strong></td>
        <td class="mono">${g(l.wtAa)}\u2192${g(l.derivedAa)}</td>
        <td><span class="badge ${m?"badge-pass":"badge-basal"}">${m?"\u2713 PHENO":"\xB7 BG"}</span></td>
        <td class="num" style="color:${l.rho>=0?"var(--pass-ink)":"var(--accent-primary)"}">${h(l.rho,3)}</td>
        <td class="num">${h(l.fgFreqPct,1)}%</td>
        <td class="num">${h(l.bgFreqPct,1)}%</td>
        <td class="num">${h(l.lrt,2)}</td>
        <td class="num">${E(l.qValue)}</td>
      </tr>`}).join("");return}if(e.module==="temporal"&&a&&!a.error&&a.sites.length>0){d.innerHTML=`<tr>
      <th>Codon</th>
      <th>Mutation</th>
      <th>Temporal Class</th>
      <th class="num">Peak Yr</th>
      <th class="num">R\xB2 fPCA</th>
      <th class="num">p_perm</th>
      <th class="num">Static LRT</th>
    </tr>`,s.innerHTML=a.sites.slice(0,250).map(l=>{let f=l.site===e.activeSite,m=l.isConfirmed?"badge-pass":l.isCandidate?"badge-warn":"badge-basal";return`<tr class="${f?"selected":""}" data-site="${l.site}">
        <td class="mono"><strong>c.${l.site}</strong></td>
        <td class="mono">${g(l.mutation)}</td>
        <td><span class="badge ${m}">${l.isConfirmed?"\u2713":"~"} ${g(l.classification)}</span></td>
        <td class="num"><strong>${l.peakTime}</strong></td>
        <td class="num">${h(l.r2Fpca,2)}</td>
        <td class="num">${E(l.pPerm)}</td>
        <td class="num">${h(l.lrt,2)}</td>
      </tr>`}).join("");return}let u=l=>e.sortCol===l?e.sortDir==="asc"?" \u25B2":" \u25BC":"";d.innerHTML=`<tr>
    <th data-sort="site">Codon${u("site")}</th>
    <th data-sort="verdict">Verdict${u("verdict")}</th>
    <th>Canonical Call</th>
    <th>Evidence</th>
    <th>4-Gate Strip</th>
    <th class="num" data-sort="lrt">LRT${u("lrt")}</th>
    <th class="num" data-sort="pVal">p-val${u("pVal")}</th>
    <th class="num" data-sort="qVal">FDR q${u("qVal")}</th>
    <th class="num" data-sort="attn">Conc${u("attn")}</th>
  </tr>`;let $=ie(),C=10;for(let l of e.result.rows)l.lrt>C&&(C=l.lrt);s.innerHTML=$.map(l=>`<tr class="${`${l.site===e.activeSite?"selected":""} ${l.changed?"changed-row":""}`.trim()}" data-site="${l.site}">
        <td class="mono"><strong>c.${l.site}</strong>${l.sectorId?` <span style="color:${W(l.sectorId)};font-weight:700;">S${l.sectorId}</span>`:""}</td>
        <td>${ve(l.verdict)}</td>
        <td><span class="copy-formula" data-copy="${g(l.formula)}" title="Click to copy canonical formula">${g(l.formula)}</span></td>
        <td>${Se(l,C)}</td>
        <td>${Re(l.gates)}</td>
        <td class="num"><strong>${h(l.lrt,2)}</strong></td>
        <td class="num">${E(l.pVal)}</td>
        <td class="num">${E(l.qVal)}</td>
        <td class="num">${h(l.attnConcentration,2)}</td>
      </tr>`).join("")}function ne(t){if(!t||!e.result)return;let n=e.result.rows,a=n[Math.max(0,Math.min(n.length-1,e.activeSite-1))];if(!a)return;let{params:i,dmsRecords:r,cfRecords:d}=e.result,s=r.find(S=>S.site===a.site)||null,u=d[String(a.site)]||d[a.site]||null,{svgHtml:$,layout:C}=Ce({result:e.result,activeSite:a.site,module:e.module});e.trackLayout=C;let l=`${a.distinctAas} AA state${a.distinctAas===1?"":"s"}, ${a.nonConsCount} non-consensus taxa (req \u2265 2 AA states)`,f=`LRT = ${h(a.lrt,3)} (req \u2265 ${i.lrtMin}), MEME mixture p = ${E(a.pVal)} (req \u2264 ${i.alphaMeme})`,m=`BH FDR q = ${E(a.qVal)} (cutoff \u2264 ${i.qFdr}) across ${e.result.meta.variableSites} variable codons`,o=a.patch?`Confirmed OCI artifact QC#${a.patch.id} (codons ${a.patch.start}\u2013${a.patch.end}, OCI=${a.patch.oci}, run=${a.patch.topRun}, taxon=${a.patch.topTaxon||"outlier"}, p_local=${E(a.patch.pLocal)})`:`Clean of single-taxon OCI artifact patches (p_local > ${i.patchPThresh} or low OCI)`,b=(e.result.epistasis?.edges||[]).filter(S=>S.source===a.site||S.target===a.site).slice(0,5),y="";if(s&&s.mutant_deltas){let S=Object.entries(s.mutant_deltas).sort((F,w)=>w[1]-F[1]);y=`
      <div class="inspector-section-title">
        <span>In Silico Digital DMS (ESSM \xB7 19 AA Substitutions at c.${a.site} ${g(s.wt_aa)})</span>
        <span class="mono">\u03A6=${h(s.intrinsic_plasticity,3)} \xB7 mean \u0394=${h(s.mean_delta_lrt,2)}</span>
      </div>
      <div class="dms-grid">
        ${S.map(([F,w])=>{let V=w>=.5,H=w<=-.5;return`<div class="dms-cell" style="background:${V?"var(--pass-bg)":H?"var(--fail-bg)":"var(--bg-canvas)"};border-color:${V?"var(--pass-border)":H?"var(--fail-border)":"var(--border-hairline)"};color:${V?"var(--pass-ink)":H?"var(--fail-ink)":"var(--text-secondary)"};" title="${g(s.wt_aa)}${a.site}${g(F)}: \u0394LRT = ${h(w,3)}">
              <div class="dms-cell-aa">${g(F)}</div>
              <div class="dms-cell-val">${w>=0?"+":""}${h(w,1)}</div>
            </div>`}).join("")}
      </div>
    `}let T="";if(u&&Array.isArray(u.driving_species)){let S=u.when_selection_occurred?.evolutionary_epoch||"\u2014",F=u.when_selection_occurred?.mode_of_adaptation||"\u2014";T=`
      <div class="inspector-section-title">
        <span>Counterfactual Leave-One-Out Attribution (c.${a.site})</span>
        <span class="mono">${g(S)}</span>
      </div>
      <div style="padding:6px 12px;font-size:11.5px;color:var(--text-secondary);border-bottom:1px solid var(--border-hairline);">
        Adaptive regime: <strong>${g(F)}</strong> \xB7 Weighted patristic depth ratio = <span class="mono">${h(u.when_selection_occurred?.tree_depth_ratio,3)}</span>
      </div>
      <table class="mini-table">
        <thead><tr><th>Taxon</th><th>AA</th><th class="num">\u0394LRT (Masked)</th><th class="num">% Signal</th></tr></thead>
        <tbody>
          ${u.driving_species.slice(0,6).map(w=>`<tr>
                <td class="mono">${g(w.taxon||w.species)}</td>
                <td class="mono">${g(w.aa||w.derived_aa||"-")}</td>
                <td class="num" style="color:${w.delta_lrt>0?"var(--pass-ink)":"var(--text-muted)"}">${w.delta_lrt>0?"+":""}${h(w.delta_lrt,3)}</td>
                <td class="num">${h(w.pct_signal_explained,1)}%</td>
              </tr>`).join("")}
        </tbody>
      </table>
    `}t.innerHTML=`
    <div class="inspector-card">
      <div class="inspector-head">
        <div class="inspector-title">
          <span class="mono">${g(a.formula)}</span>
          ${ve(a.verdict)}
          ${a.sectorId?`<span class="badge badge-info">Sector S${a.sectorId}</span>`:""}
          ${a.changed?`<span class="badge badge-warn">\u0394 tuned (was ${a.defaultVerdict})</span>`:""}
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button id="btn-inspect-dms" class="btn btn-sm" type="button" title="Run 19-mutant in silico Deep Mutational Scanning via ONNX WASM">
            ${s?"\u2713 DMS Cached":"Run Digital DMS"}
          </button>
          <button id="btn-inspect-cf" class="btn btn-sm" type="button" title="Run taxon-masking counterfactual leave-one-out attribution via ONNX WASM">
            ${u?"\u2713 Counterfactual Cached":"Audit Taxa (CF)"}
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
          <span class="scorecard-name">G1 \xB7 Site Variability</span>
          <span class="scorecard-math">${l}</span>
          <span class="badge ${a.gates.g1?"badge-pass":"badge-basal"}">${a.gates.g1?"PASS \u2713":"INV \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G2 \xB7 Episodic Selection</span>
          <span class="scorecard-math">${f}</span>
          <span class="badge ${a.gates.g2?"badge-pass":"badge-basal"}">${a.gates.g2?"PASS \u2713":"FAIL \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G3 \xB7 Multiple Testing</span>
          <span class="scorecard-math">${m}</span>
          <span class="badge ${a.gates.g3?"badge-pass":a.gates.g2?"badge-warn":"badge-basal"}">${a.gates.g3?"PASS \u2713":a.gates.g2?"WARN ~":"FAIL \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G4 \xB7 Artifact Patch QC</span>
          <span class="scorecard-math">${o}</span>
          <span class="badge ${a.gates.g4?"badge-pass":"badge-fail"}">${a.gates.g4?"PASS \u2713":"FAIL \u2717"}</span>
        </div>
      </div>
    </div>

    <!-- 2. Coordinate-Aligned 4-Track Visual Evidence Canvas -->
    <div class="inspector-card">
      <div class="coord-readout" id="coord-readout">
        <span>Coord: <strong>c.${a.site}</strong></span>
        <span>AA: <strong>${g(a.consensusAa)}</strong> (${a.distinctAas} states)</span>
        <span>LRT: <strong>${h(a.lrt,2)}</strong></span>
        <span>p: <strong>${E(a.pVal)}</strong></span>
        <span>q: <strong>${E(a.qVal)}</strong></span>
        <span>Sector: <strong>${a.sectorId?"S"+a.sectorId:"\u2014"}</strong></span>
        <span>Attn Conc: <strong>${h(a.attnConcentration,3)}</strong></span>
      </div>
      <div class="tracks-wrap">${$}</div>
    </div>

    <!-- 3. Driving Lineages, Co-Selection Partners, Digital DMS & Counterfactual Proof -->
    <div class="inspector-card">
      ${y}
      ${T}
      <div class="inspector-section-title">
        <span>Top Attention-Attributed Taxa at Codon ${a.site}</span>
        <span class="mono">Root Attention Weight \xB7 State</span>
      </div>
      <table class="mini-table">
        <thead>
          <tr><th>Taxon</th><th>Codon / AA</th><th>State</th><th class="num">Root Attention</th></tr>
        </thead>
        <tbody>
          ${(a.topTaxa||[]).slice(0,6).map(S=>`<tr>
                <td class="mono" style="max-width:190px;overflow:hidden;text-overflow:ellipsis;" title="${g(S.taxon)}">${g(S.taxon)}</td>
                <td class="mono">${g(S.codon)} / <strong>${g(S.aa)}</strong></td>
                <td><span class="badge ${S.isNonCons?"badge-warn":"badge-basal"}">${S.isNonCons?"DERIVED":"CONSENSUS"}</span></td>
                <td class="num">${h(S.attn,5)}</td>
              </tr>`).join("")}
        </tbody>
      </table>

      ${b.length>0?`<div class="inspector-section-title">
              <span>Co-Selected Epistatic Partners (Click to Jump)</span>
              <span class="mono">${b.length} shown</span>
            </div>
            <table class="mini-table">
              <thead><tr><th>Partner</th><th class="num">CESI</th><th class="num">Cosine</th><th class="num">Shared</th><th class="num">FDR q</th></tr></thead>
              <tbody>
                ${b.map(S=>{let F=S.source===a.site?S.target:S.source,w=S.source===a.site?S.refV:S.refU;return`<tr style="cursor:pointer;" data-jump-site="${F}">
                      <td class="mono" style="color:var(--accent-primary);font-weight:600;">c.${F} (${g(w)}) \u2192</td>
                      <td class="num"><strong>${h(S.cesi,2)}</strong></td>
                      <td class="num">${h(S.similarity,3)}</td>
                      <td class="num">${S.sharedTaxa}</td>
                      <td class="num">${E(S.qFdr)}</td>
                    </tr>`}).join("")}
              </tbody>
            </table>`:""}
    </div>
  `,Qe(t)}function Qe(t){let n=t.querySelector("#inspector-tracks-svg"),a=t.querySelector("#track-crosshair"),i=t.querySelector("#coord-readout");if(!n||!a||!i||!e.trackLayout||!e.result)return;let{W:r,padL:d,plotW:s,L:u}=e.trackLayout;function $(l){let f=n.getBoundingClientRect(),m=(l-f.left)/Math.max(1,f.width)*r,o=Math.max(0,Math.min(1,(m-d)/s)),b=Math.max(1,Math.min(u,Math.round(o*(u-1)+1))),y=d+(b-.5)/Math.max(1,u)*s;return{site1:b,snappedX:y}}function C(l){let f=e.result.rows[l-1];f&&(i.innerHTML=`
      <span>Coord: <strong>c.${f.site}</strong></span>
      <span>AA: <strong>${g(f.consensusAa)}</strong> (${f.distinctAas} states)</span>
      <span>LRT: <strong>${h(f.lrt,2)}</strong></span>
      <span>p: <strong>${E(f.pVal)}</strong></span>
      <span>q: <strong>${E(f.qVal)}</strong></span>
      <span>Sector: <strong>${f.sectorId?"S"+f.sectorId:"\u2014"}</strong></span>
      <span>Attn Conc: <strong>${h(f.attnConcentration,3)}</strong></span>
    `)}n.addEventListener("mousemove",l=>{let{site1:f,snappedX:m}=$(l.clientX);a.setAttribute("x1",m.toFixed(1)),a.setAttribute("x2",m.toFixed(1)),a.setAttribute("opacity","0.85"),C(f)}),n.addEventListener("mouseleave",()=>{a.setAttribute("opacity","0"),C(e.activeSite)}),n.addEventListener("click",l=>{let{site1:f}=$(l.clientX);z(f,!0)})}function z(t,n=!1){if(!e.result)return;let a=Math.max(1,Math.min(e.result.rows.length,Number(t)||1));e.activeSite=a,e.mode==="pro"?(document.querySelectorAll("#cohort-tbody tr").forEach(i=>{let r=Number(i.dataset.site)===a;i.classList.toggle("selected",r),r&&n&&i.scrollIntoView({block:"nearest"})}),ne(c("pro-inspector-slot"))):(document.querySelectorAll(".guided-card[data-select-site]").forEach(i=>{i.classList.toggle("active",Number(i.dataset.selectSite)===a)}),ne(c("guided-inspector-slot")))}function Ee(t){if(!e.result)return;let n=Array.from(document.querySelectorAll("#cohort-tbody tr[data-site]"));if(e.mode==="pro"&&n.length>0){let a=n.map(r=>Number(r.dataset.site)),i=a.indexOf(e.activeSite);i===-1?i=0:i=Math.max(0,Math.min(a.length-1,i+t)),z(a[i],!0)}else{let a=ie();if(a.length===0)return;let i=a.findIndex(r=>r.site===e.activeSite);i===-1?i=0:i=Math.max(0,Math.min(a.length-1,i+t)),z(a[i].site,!0)}}async function he(t){if(!(!e.result||e.busy)){I(!0,`Running Digital DMS (19 AA mutants \xD7 ${t.length} site${t.length===1?"":"s"})...`);try{let n=await ee("run_dms",{sites:t});e.result.dmsRecords=n.dmsRecords;for(let a of n.dmsRecords){let i=e.result.rows[a.site-1];i&&(i.hasDms=!0)}I(!1),B(),k(`Digital DMS complete for ${t.length} codon${t.length===1?"":"s"}`)}catch(n){I(!1),k(`DMS error: ${n.message}`)}}}async function Je(t){if(!(!e.result||e.busy)){I(!0,`Running taxon counterfactual attribution at codon ${t}...`);try{let n=await ee("audit_site",{site:t});e.result.cfRecords[String(t)]=n.record;let a=e.result.rows[t-1];a&&(a.hasCf=!0),I(!1),B(),k(`Counterfactual attribution complete for c.${t}`)}catch(n){I(!1),k(`Counterfactual error: ${n.message}`)}}}function fe(t,n,a){let i=new Blob([n],{type:a}),r=URL.createObjectURL(i),d=document.createElement("a");d.href=r,d.download=t,document.body.appendChild(d),d.click(),d.remove(),setTimeout(()=>URL.revokeObjectURL(r),1e3)}function Fe(t,n){if(!e.result)return;let a=ie(),r=[["site","verdict","changed_vs_default","consensus_aa","distinct_aas","lrt","p_value","q_value","attn_concentration","sector_id","qc_patch","formula"].join(t)];for(let s of a)r.push([s.site,s.verdict,s.changed?1:0,s.consensusAa,s.distinctAas,s.lrt,s.pVal,s.qVal,s.attnConcentration,s.sectorId??"",s.patch?`QC#${s.patch.id}`:"",`"${s.formula}"`].join(t));let d=(e.result.meta.alignmentName||"hyphaeon").replace(/\.[^.]+$/,"");fe(`${d}_hyphaeon_cohort.${n}`,r.join(`
`)+`
`,t==="	"?"text/tab-separated-values":"text/csv"),k(`Exported ${a.length} rows as .${n}`)}function Xe(t){if(!e.result)return;let n=(e.result.meta.alignmentName||"hyphaeon").replace(/\.[^.]+$/,"");if(t==="tsv")return Fe("	","tsv");if(t==="csv")return Fe(",","csv");if(t==="json"){fe(`${n}_hyphaeon_session.json`,JSON.stringify(e.result,null,2),"application/json"),k("Exported complete JSON session record");return}if(t==="svg"){let a=document.querySelector("#inspector-tracks-svg");if(!a)return k("No Inspector SVG active");let i=`<?xml version="1.0" encoding="UTF-8"?>
${a.outerHTML}`;fe(`${n}_codon${e.activeSite}_tracks.svg`,i,"image/svg+xml"),k(`Exported vector SVG for codon c.${e.activeSite}`);return}if(t==="cli"){let a=ue({module:e.module,meta:e.result.meta,params:e.params});navigator.clipboard?.writeText(a).then(()=>k("Copied reproducible hyphaeon CLI command"),()=>k(a))}}function ke(){if(!e.result)return;let t=e.result.rows[e.activeSite-1];if(!t)return;let n=JSON.stringify({site:t.site,formula:t.formula,verdict:t.verdict,lrt:t.lrt,p_value:t.pVal,q_value:t.qVal,gates:t.gates,sector:t.sectorId?`S${t.sectorId}`:null});navigator.clipboard?.writeText(n).then(()=>k(`Copied ${t.formula} (${t.verdict})`),()=>k(`Active: ${t.formula}`))}function Ke(){let t=c("pack-select");t.innerHTML=P.map(s=>`<option value="${g(s.id)}">${g(s.name)}</option>`).join(""),t.addEventListener("change",()=>Ie(t.value)),c("btn-mode-guided").addEventListener("click",()=>K("guided")),c("btn-mode-pro").addEventListener("click",()=>K("pro")),document.querySelectorAll(".module-tab").forEach(s=>{s.addEventListener("click",()=>Oe(s.dataset.module))}),c("btn-toggle-advanced").addEventListener("click",()=>{e.advancedOpen=!e.advancedOpen,document.body.classList.toggle("show-advanced",e.advancedOpen),c("btn-toggle-advanced").textContent=e.advancedOpen?"Advanced Parameters \u25B4":"Advanced Parameters \u25BE"}),c("param-model").addEventListener("change",()=>{let s=c("param-model").value;s===e.modelVariant||!e.cachedAlignmentText||(e.modelVariant=s,Z({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:s,maxSpecies:e.maxSpecies,params:e.params}))}),c("param-maxspecies").addEventListener("change",()=>{let s=Number(c("param-maxspecies").value)||256;s===e.maxSpecies||!e.cachedAlignmentText||(e.maxSpecies=s,q(),Z({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:e.modelVariant,maxSpecies:s,params:e.params}))});for(let s of Pe){let u=c(s.id);u&&u.addEventListener("input",()=>{let $=s.parse(u.value);Number.isFinite($)&&(e.params[s.key]=$,e.activePreset="",q(),Y())})}document.addEventListener("click",s=>{let u=s.target.closest("[data-preset]");if(u){je(u.dataset.preset);return}let $=s.target.closest("[data-facet]");if($){e.filterFacet=$.dataset.facet,B();return}let C=s.target.closest("th[data-sort]");if(C){let b=C.dataset.sort;e.sortCol===b?e.sortDir=e.sortDir==="asc"?"desc":"asc":(e.sortCol=b,e.sortDir=b==="site"||b==="pVal"||b==="qVal"?"asc":"desc"),se();return}let l=s.target.closest(".copy-formula[data-copy]");if(l){s.stopPropagation(),navigator.clipboard?.writeText(l.dataset.copy).catch(()=>{}),k(`Copied ${l.dataset.copy}`);return}let f=s.target.closest("#cohort-tbody tr[data-site]");if(f){z(Number(f.dataset.site),!1);return}let m=s.target.closest(".guided-card[data-select-site]");if(m){z(Number(m.dataset.selectSite),!1);return}let o=s.target.closest("tr[data-jump-site]");if(o){z(Number(o.dataset.jumpSite),!0);return}if(s.target.closest("#btn-inspect-dms")){he([e.activeSite]);return}if(s.target.closest("#btn-inspect-cf")){Je(e.activeSite);return}if(s.target.closest("#btn-inspect-copy")){ke();return}if(s.target.closest("#btn-dms-active")){he([e.activeSite]);return}if(s.target.closest("#btn-dms-top8")){let b=[...e.result.rows].filter(y=>!y.gates||y.gates.g1).sort((y,T)=>T.lrt-y.lrt).slice(0,8).map(y=>y.site);he(b);return}if(s.target.closest("#btn-run-pheno")){e.params.phenoPreset=c("pheno-preset-sel")?.value||"",e.params.phenoForeground=c("pheno-fg-input")?.value?.trim()||"",Y();return}if(s.target.closest("#btn-run-temp")){e.params.temporalSweepMode=c("temp-mode-sel")?.value||"auto",e.params.temporalBandwidth=Number(c("temp-bw-in")?.value||0),Y();return}s.target.closest(".dropdown")||(c("export-dropdown").classList.add("hidden"),c("btn-export-menu").setAttribute("aria-expanded","false"))}),c("delta-pill").addEventListener("click",()=>{!e.result||!e.result.summary.deltaChanged||(e.filterFacet=e.filterFacet==="CHANGED"?"all":"CHANGED",B())}),c("btn-reset-params").addEventListener("click",we),c("pro-search").addEventListener("input",s=>{e.searchQuery=s.target.value,se()}),c("btn-export-menu").addEventListener("click",()=>{let u=c("export-dropdown").classList.toggle("hidden");c("btn-export-menu").setAttribute("aria-expanded",String(!u))}),document.querySelectorAll("[data-export]").forEach(s=>{s.addEventListener("click",()=>{c("export-dropdown").classList.add("hidden"),Xe(s.dataset.export)})});let n=()=>c("upload-modal").classList.remove("hidden"),a=()=>c("upload-modal").classList.add("hidden");c("btn-upload").addEventListener("click",n),c("btn-close-upload").addEventListener("click",a),c("btn-cancel-upload").addEventListener("click",a);let i=c("dropzone"),r=c("file-input");i.addEventListener("click",()=>r.click()),i.addEventListener("dragover",s=>{s.preventDefault(),i.classList.add("dragover")}),i.addEventListener("dragleave",()=>i.classList.remove("dragover")),i.addEventListener("drop",s=>{s.preventDefault(),i.classList.remove("dragover"),Me(s.dataTransfer.files)}),r.addEventListener("change",()=>Me(r.files)),c("btn-run-upload").addEventListener("click",()=>{let s=c("upload-fasta").value.trim();if(!s)return k("Please paste or drop a codon FASTA alignment");let u=c("upload-tree").value.trim()||null,$=c("upload-fg").value.trim(),C=c("upload-model").value,l=Number(c("upload-maxspecies")?.value)||e.maxSpecies;a(),e.packId="custom",e.modelVariant=C,e.maxSpecies=l,q(),e.cachedAlignmentText=s,e.cachedTreeText=u,e.cachedAlignmentName=e.cachedAlignmentName||"custom.fasta",e.cachedTreeName=u?e.cachedTreeName||"custom.nwk":null,e.params={...e.params,phenoForeground:$,phenoPreset:""},Z({packId:"custom",alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:s,treeText:u,modelVariant:C,maxSpecies:l,params:e.params})});let d=()=>{let s=c("shortcuts-modal");s.classList.contains("hidden")&&e.result&&(c("modal-cli-preview").textContent=ue({module:e.module,meta:e.result.meta,params:e.params})),s.classList.toggle("hidden")};c("btn-shortcuts").addEventListener("click",d),c("btn-close-shortcuts").addEventListener("click",()=>c("shortcuts-modal").classList.add("hidden")),window.addEventListener("keydown",s=>{let u=s.target?.tagName,$=u==="INPUT"||u==="TEXTAREA"||u==="SELECT";if(s.key==="Escape"){c("upload-modal").classList.add("hidden"),c("shortcuts-modal").classList.add("hidden"),c("export-dropdown").classList.add("hidden"),$&&(s.target===c("pro-search")&&(c("pro-search").value="",e.searchQuery="",se()),s.target.blur());return}$||s.metaKey||s.ctrlKey||s.altKey||(s.key==="m"||s.key==="M"?(s.preventDefault(),K(e.mode==="guided"?"pro":"guided")):s.key==="j"||s.key==="ArrowDown"?(s.preventDefault(),Ee(1)):s.key==="k"||s.key==="ArrowUp"?(s.preventDefault(),Ee(-1)):s.key==="/"?(s.preventDefault(),e.mode!=="pro"&&K("pro"),c("pro-search").focus(),c("pro-search").select()):s.key==="r"||s.key==="R"?(s.preventDefault(),we()):s.key==="c"||s.key==="C"?(s.preventDefault(),ke()):s.key==="?"&&(s.preventDefault(),d()))})}async function Me(t){for(let n of Array.from(t||[])){let a=await n.text(),i=n.name.toLowerCase();i.endsWith(".nwk")||i.endsWith(".tree")||i.endsWith(".tre")?(c("upload-tree").value=a,e.cachedTreeName=n.name,k(`Loaded tree: ${n.name}`)):(c("upload-fasta").value=a,e.cachedAlignmentName=n.name,k(`Loaded alignment: ${n.name}`))}}async function Ye(){Ke(),K(Be(),!1);try{let t=await ee("init");e.manifest=t.manifest,e.phenoPresets=t.presets||[];let n=new URL(window.location.href).searchParams.get("pack"),a=P.some(i=>i.id===n)?n:P[0].id;await Ie(a)}catch(t){I(!1),k(`Init failed: ${t.message}`)}}Ye();
