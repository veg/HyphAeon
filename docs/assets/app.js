var P=[{id:"bat_oas1",name:"Bat OAS1 (Innate Immunity)",shortName:"Bat OAS1",category:"Selection & Epistasis",organism:"Chiroptera (12 taxa \xB7 346 codons)",description:"Antiviral 2'-5'-oligoadenylate synthetase 1 across bat lineages. Rapid benchmark for episodic positive selection (MEME), omnibus gene testing (BUSTED), and branch co-selection.",fastaUrl:"./examples/bat_oas1.fasta",treeUrl:"./examples/bat_oas1.nwk",alignmentFile:"bat_oas1.fasta",treeFile:"bat_oas1.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"smc6",name:"Mammalian Smc6 (Antiviral Restriction)",shortName:"Smc6",category:"Selection & Epistasis",organism:"Primates / Mammals (21 taxa \xB7 1,093 codons)",description:"Structural Maintenance of Chromosomes 6 targeted by hepatitis B virus HBx. Classic positive-selection arms-race benchmark across deep mammalian time.",fastaUrl:"./examples/Smc6.fasta",treeUrl:"./examples/Smc6.nwk",alignmentFile:"Smc6.fasta",treeFile:"Smc6.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"camelid",name:"Camelid VHH (Nanobody Domain)",shortName:"Camelid VHH",category:"Selection & QC",organism:"Camelidae (212 codons)",description:"Heavy-chain-only antibody variable domain exhibiting intense diversifying selection concentrated across complementarity-determining regions (CDRs).",fastaUrl:"./examples/camelid.fasta",treeUrl:"./examples/camelid.nwk",alignmentFile:"camelid.fasta",treeFile:"camelid.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"hiv1_rt",name:"HIV-1 RT (Drug Resistance Epistasis)",shortName:"HIV-1 RT",category:"Epistasis & Digital DMS",organism:"HIV-1 Subtype B (256 taxa \xB7 335 codons)",description:"Antiretroviral-treated HIV-1 Reverse Transcriptase. Unsupervised isolation of the Q151M multi-drug resistance complex (F116\u2194Q151) and antagonistic TAM-1 vs. TAM-2 pathways.",fastaUrl:"./examples/HIV1_RT.fasta",treeUrl:"./examples/HIV1_RT.nwk",alignmentFile:"HIV1_RT.fasta",treeFile:"HIV1_RT.nwk",modelVariant:"general",defaultModule:"epistasis",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"rho_marine",name:"Rhodopsin (Marine Diving PhyloWAS)",shortName:"Rhodopsin PhyloWAS",category:"Phenotype (TN93 Tree-Free)",organism:"Mammalia \xB7 Tree-Free veg/tn93 WASM",description:"Convergent spectral tuning in marine diving mammals (cetaceans & pinnipeds). Runs tree-free via compiled veg/tn93 WASM distances and PhyloWAS/PARS directional projection.",fastaUrl:"./examples/RHO.fasta",treeUrl:null,alignmentFile:"RHO.fasta",treeFile:null,modelVariant:"general",defaultModule:"phenotype",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:500,phenoForeground:"turTru,balMus,balPhys,orcOrc,delDelp,phyCat,phoVit,halGryp,mirLeo,zalCali,odoRos",phenoAlpha:.05,phenoPermulations:0}},{id:"h5n1_ha",name:"Avian Influenza H5N1 HA (Temporal Waves)",shortName:"H5N1 HA Temporal",category:"Temporal Surveillance",organism:"Influenza A H5N1 (97 dated taxa \xB7 566 codons)",description:"Longitudinal H5N1 hemagglutinin surveillance alignment with calendar-dated headers. Computes continuous directional selection velocity waves, fPCA shape gates, and date-shuffle nulls.",fastaUrl:"./examples/H5N1_HA_geo.fasta",treeUrl:"./examples/H5N1_HA.nwk",alignmentFile:"H5N1_HA_geo.fasta",treeFile:"H5N1_HA.nwk",modelVariant:"general",defaultModule:"temporal",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:500,temporalSweepMode:"auto",temporalBandwidth:0,temporalPermAlpha:.05,temporalMinR2:.35,temporalPerms:200}}],se=[{id:"balanced",name:"Default Balanced",hint:"Standard MEME \u03B1=0.05, FDR q\u22640.10, CESI\u22652.0, QC patch p\u22640.01",params:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5}},{id:"stringent",name:"Stringent Curation",hint:"High-specificity reference calls: \u03B1=0.01, q\u22640.05, LRT\u22656.0, CESI\u22653.5",params:{alphaMeme:.01,qFdr:.05,lrtMin:6,patchPThresh:.05,minSim:.4,minCesi:3.5,maxEdgeFdr:.01,minCoherence:.6}},{id:"sensitive",name:"High-Sensitivity Screening",hint:"Exploratory / low-divergence screen: \u03B1=0.10, q\u22640.20, LRT\u22651.5, CESI\u22651.5",params:{alphaMeme:.1,qFdr:.2,lrtMin:1.5,patchPThresh:.001,minSim:.25,minCesi:1.5,maxEdgeFdr:.1,minCoherence:.4}}];function ue({module:t,meta:n,params:a}){let i=n?.alignmentName||"alignment.fasta",o=n?.treeName?` -t ${n.treeName}`:" --use-tn93",c=n?.modelVariant==="viral"?" --model-variant viral":"",s=n?.maxSpecies&&(n.downsampled||n.maxSpecies!==256)?` --max-species ${n.maxSpecies}`:"";if(t==="epistasis")return`hyphaeon epistasis -a ${i}${o}${c}${s} --min-sim ${a.minSim} --max-fdr ${a.maxEdgeFdr} --min-coherence ${a.minCoherence} --n-permutations ${a.nPermutations} -o epistasis.json -c edges.csv`;if(t==="dms")return`hyphaeon dms -a ${i}${o}${c}${s} -o dms.json -c dms.csv`;if(t==="phenotype"){let u=a.phenoForeground?` -fg "${a.phenoForeground}"`:a.phenoPreset?` --preset ${a.phenoPreset}`:" --preset marine";return`hyphaeon phenotype -a ${i}${o}${c}${s}${u} --alpha ${a.phenoAlpha} --permulations ${a.phenoPermulations||0} --n-permutations ${a.nPermutations} -o phenotype.json -c phenotype_sites.csv`}if(t==="temporal"){let u=a.temporalBandwidth>0?` -bw ${a.temporalBandwidth}`:"";return`hyphaeon temporal -a ${i}${o}${c}${s} --sweep-mode ${a.temporalSweepMode}${u} -B ${a.temporalPerms} --perm-alpha ${a.temporalPermAlpha} -o temporal_summary.json`}return`hyphaeon meme -a ${i}${o}${c}${s} --filter --filter-p-thresh ${a.patchPThresh} -o results.json -c results.csv`}var be=["#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9"];function W(t){return t?be[(t-1)%be.length]:"#94A3B8"}function Se(t,n){let o=Math.min(1,Math.max(0,t.lrt/Math.max(8,n))),c=Math.max(1.5,o*48),s=t.verdict==="SELECTED"?"#059669":t.verdict==="ARTIFACT"?"#E11D48":t.verdict==="SUGGESTIVE"?"#D97706":t.verdict==="INVARIABLE"?"#CBD5E1":"#64748B",u=Math.max(2,Math.round((t.attnConcentration||0)*12)),$=t.sectorId?`<circle cx="64" cy="9" r="3.5" fill="${W(t.sectorId)}" />`:'<circle cx="64" cy="9" r="2" fill="#E2E8F0" />';return`<svg width="72" height="18" viewBox="0 0 72 18" aria-hidden="true" style="display:block;">
    <rect x="0" y="5" width="48" height="8" rx="1.5" fill="#F1F5F9" />
    <rect x="0" y="5" width="${c.toFixed(1)}" height="8" rx="1.5" fill="${s}" />
    <rect x="52" y="${(15-u).toFixed(1)}" width="5" height="${u}" rx="1" fill="#1D4ED8" opacity="0.75" />
    ${$}
  </svg>`}function Ce({result:t,activeSite:n,module:a}){let i=t.rows||[],o=i.length;if(o===0)return{svgHtml:"",layout:null};let c=640,s=44,u=14,$=c-s-u,T=18,S=34,d=66,p=44,h=124,r=74,v=214,C=68,x=302,F=m=>s+(m-.5)/Math.max(1,o)*$,w=Math.max(1,Math.floor(o/450)),V=`<rect x="${s}" y="${T}" width="${$}" height="${S}" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1" />`,H=Math.min(o,120),re=$/H;for(let m=0;m<H;m++){let y=Math.floor(m/H*o),A=Math.max(y+1,Math.floor((m+1)/H*o)),b=0;for(let L=y;L<A;L++)b+=i[L].entropy||0;let M=b/(A-y),N=Math.min(.65,M/3);N>.03&&(V+=`<rect x="${(s+m*re).toFixed(1)}" y="${T+20}" width="${Math.max(1,re).toFixed(1)}" height="12" fill="#94A3B8" opacity="${N.toFixed(2)}" />`)}for(let m of t.patches||[]){let y=F(m.start),A=Math.max(y+3,F(m.end));V+=`<rect x="${y.toFixed(1)}" y="${T+1}" width="${(A-y).toFixed(1)}" height="${S-2}" fill="#FFF1F2" stroke="#E11D48" stroke-width="1" opacity="0.9" />`,V+=`<text x="${(y+2).toFixed(1)}" y="${T+12}" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="600" fill="#E11D48">QC#${m.id}</text>`}for(let m of(t.epistasis?.sectors||[]).slice(0,6)){let y=W(m.id);for(let A of m.sites){let b=F(A);V+=`<rect x="${(b-1.5).toFixed(1)}" y="${T+3}" width="3" height="11" rx="1" fill="${y}" />`}}let J=`<rect x="${s}" y="${d}" width="${$}" height="${p}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`,O=d+p-10;J+=`<line x1="${s}" y1="${O}" x2="${s+$}" y2="${O}" stroke="#CBD5E1" stroke-width="1" />`;let xe=t.epistasis?.edges||[],oe=xe.filter(m=>m.source===n||m.target===n).slice(0,16),De=oe.length>0?oe:xe.slice(0,10),le=oe.length>0;for(let m of De){let y=F(m.source),A=F(m.target),b=(y+A)/2,M=Math.abs(A-y),N=Math.min(p-14,Math.max(8,M/$*44)),L=le?Math.min(2.4,.9+m.cesi/8):.9,D=le?"#1D4ED8":"#94A3B8",K=le?.78:.45;J+=`<path d="M ${y.toFixed(1)} ${O} Q ${b.toFixed(1)} ${(O-N).toFixed(1)} ${A.toFixed(1)} ${O}" fill="none" stroke="${D}" stroke-width="${L.toFixed(1)}" opacity="${K}" />`}for(let m of i){if(m.verdict==="NEUTRAL"||m.verdict==="INVARIABLE")continue;let y=F(m.site),A=m.verdict==="SELECTED"?"#059669":m.verdict==="ARTIFACT"?"#E11D48":"#D97706";J+=`<rect x="${(y-1.3).toFixed(1)}" y="${O-4}" width="2.6" height="9" rx="1" fill="${A}" />`}let U=8;for(let m of i)m.lrt>U&&(U=m.lrt);U=Math.ceil(U*1.08);let ce=m=>h+r-4-Math.max(0,m)/U*(r-10),de=[];for(let m=0;m<o;m+=w){let y=i[m].lrt,A=m;for(let b=m+1;b<Math.min(o,m+w);b++)i[b].lrt>y&&(y=i[b].lrt,A=b);de.push(`${F(A+1).toFixed(1)},${ce(y).toFixed(1)}`)}let Ve=`${F(1).toFixed(1)},${(h+r-4).toFixed(1)} ${de.join(" ")} ${F(o).toFixed(1)},${(h+r-4).toFixed(1)}`,X=ce(t.params?.lrtMin??3),_=`<rect x="${s}" y="${h}" width="${$}" height="${r}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;_+=`<text x="${s-5}" y="${h+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">${U}</text>`,_+=`<text x="${s-5}" y="${h+r-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">0</text>`,_+=`<polygon points="${Ve}" fill="#1D4ED8" opacity="0.10" />`,_+=`<polyline points="${de.join(" ")}" fill="none" stroke="#1D4ED8" stroke-width="1.3" />`,X>=h+2&&X<=h+r-2&&(_+=`<line x1="${s}" y1="${X.toFixed(1)}" x2="${s+$}" y2="${X.toFixed(1)}" stroke="#D97706" stroke-width="1" stroke-dasharray="4,3" />`,_+=`<text x="${s+$-3}" y="${(X-3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#D97706">LRT\u2265${t.params?.lrtMin??3}</text>`);let ae=i[Math.max(0,Math.min(o-1,n-1))],j=F(ae.site);_+=`<circle cx="${j.toFixed(1)}" cy="${ce(ae.lrt).toFixed(1)}" r="3.6" fill="#FFFFFF" stroke="#1D4ED8" stroke-width="2" />`;let pe="TRACK 4 \xB7 BRANCH ATTENTION CONCENTRATION (LINEAGE BURST EXCURSION)",R=`<rect x="${s}" y="${v}" width="${$}" height="${C}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;if(a==="phenotype"&&t.phenotype&&Array.isArray(t.phenotype.rhoProfile)&&t.phenotype.rhoProfile.length===o){pe="TRACK 4 \xB7 PHYLOWAS DIRECTIONAL PROJECTION \u03C1 (FG+ EMERALD / BG+ BLUE)";let m=t.phenotype.rhoProfile,y=.25;for(let b of m)Math.abs(b)>y&&(y=Math.abs(b));let A=v+C/2;R+=`<line x1="${s}" y1="${A.toFixed(1)}" x2="${s+$}" y2="${A.toFixed(1)}" stroke="#CBD5E1" stroke-width="1" />`,R+=`<text x="${s-5}" y="${v+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#059669">+${y.toFixed(2)}</text>`,R+=`<text x="${s-5}" y="${v+C-3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#1D4ED8">-${y.toFixed(2)}</text>`;for(let b=0;b<o;b+=w){let M=m[b];for(let G=b+1;G<Math.min(o,b+w);G++)Math.abs(m[G])>Math.abs(M)&&(M=m[G]);if(Math.abs(M)<1e-4)continue;let N=F(b+1),L=Math.abs(M)/y*(C/2-4),D=M>=0?A-L:A,K=M>=0?"#059669":"#1D4ED8";R+=`<line x1="${N.toFixed(1)}" y1="${D.toFixed(1)}" x2="${N.toFixed(1)}" y2="${(D+L).toFixed(1)}" stroke="${K}" stroke-width="${Math.max(1.2,$/(o/w)).toFixed(1)}" />`}}else if(a==="temporal"&&t.temporal&&Array.isArray(t.temporal.denseT)&&t.temporal.denseT.length>2){let m=t.temporal,y=m.curves?.[n]||m.waves?.[0]?.curve||null;if(pe=!!m.curves?.[n]?`TRACK 4 \xB7 CODON ${n} SELECTION VELOCITY v_sel(t) (${m.tMin}\u2013${m.tMax})`:`TRACK 4 \xB7 PRINCIPAL SELECTION WAVE 1 (${m.tMin}\u2013${m.tMax})`,y&&y.length>1){let b=1/0,M=-1/0;for(let D of y)D<b&&(b=D),D>M&&(M=D);let N=Math.max(1e-6,M-b),L=y.map((D,K)=>{let G=s+K/(y.length-1)*$,He=v+C-6-(D-b)/N*(C-14);return`${G.toFixed(1)},${He.toFixed(1)}`});R+=`<text x="${s-5}" y="${v+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#64748B">${M.toExponential(1)}</text>`,R+=`<text x="${s-5}" y="${v+C-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#64748B">${b.toExponential(1)}</text>`,R+=`<polyline points="${L.join(" ")}" fill="none" stroke="#0072B2" stroke-width="1.8" />`,R+=`<text x="${s+4}" y="${v+C-3}" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#475569">${m.tMin}</text>`,R+=`<text x="${s+$-4}" y="${v+C-3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#475569">${m.tMax}</text>`}}else{let m=.25;for(let b of i)(b.attnConcentration||0)>m&&(m=b.attnConcentration);m=Math.min(1,Math.ceil(m*20)/20);let y=b=>v+C-4-Math.max(0,Math.min(1,b/m))*(C-10),A=[];for(let b=0;b<o;b+=w){let M=i[b].attnConcentration||0,N=b;for(let L=b+1;L<Math.min(o,b+w);L++)(i[L].attnConcentration||0)>M&&(M=i[L].attnConcentration||0,N=L);A.push(`${F(N+1).toFixed(1)},${y(M).toFixed(1)}`)}R+=`<text x="${s-5}" y="${v+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">${m.toFixed(2)}</text>`,R+=`<text x="${s-5}" y="${v+C-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">0.00</text>`,R+=`<line x1="${s}" y1="${y(m*.5).toFixed(1)}" x2="${s+$}" y2="${y(m*.5).toFixed(1)}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="3,3" />`,R+=`<polyline points="${A.join(" ")}" fill="none" stroke="#059669" stroke-width="1.3" />`,R+=`<circle cx="${j.toFixed(1)}" cy="${y(ae.attnConcentration||0).toFixed(1)}" r="3.4" fill="#FFFFFF" stroke="#059669" stroke-width="2" />`}let me="",ye=6;for(let m=0;m<=ye;m++){let y=Math.max(1,Math.round(1+m/ye*(o-1))),A=F(y);me+=`<line x1="${A.toFixed(1)}" y1="${v+C}" x2="${A.toFixed(1)}" y2="${v+C+4}" stroke="#94A3B8" stroke-width="1" />`,me+=`<text x="${A.toFixed(1)}" y="${x-4}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#64748B">${y}</text>`}return{svgHtml:`<svg id="inspector-tracks-svg" class="tracks-svg" viewBox="0 0 ${c} ${x}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Coordinate-aligned 4-track evolutionary evidence canvas">
    <rect x="0" y="0" width="${c}" height="${x}" fill="#FFFFFF" />
    <text x="${s}" y="12" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 1 \xB7 VARIABILITY, EPISTATIC SECTORS &amp; QC ARTIFACT PATCHES</text>
    ${V}
    <text x="${s}" y="60" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 2 \xB7 DISCRETE VERDICTS &amp; CO-SELECTION ARCS (ANCHORED AT CODON ${ae.site})</text>
    ${J}
    <text x="${s}" y="118" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 3 \xB7 NEURAL SELECTION PROFILE (LRT_s)</text>
    ${_}
    <text x="${s}" y="208" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">${pe}</text>
    ${R}
    ${me}
    <!-- Active selection pinned vertical hairline -->
    <line x1="${j.toFixed(1)}" y1="${T}" x2="${j.toFixed(1)}" y2="${v+C}" stroke="#1D4ED8" stroke-width="1.2" opacity="0.6" />
    <!-- Interactive hover scrubbing crosshair (updated at 60fps without re-rendering SVG) -->
    <line id="track-crosshair" x1="${j.toFixed(1)}" y1="${T}" x2="${j.toFixed(1)}" y2="${v+C}" stroke="#0F172A" stroke-width="1" stroke-dasharray="2,2" opacity="0" />
  </svg>`,layout:{W:c,H:x,padL:s,padR:u,plotW:$,L:o}}}var Le="hyphaeon_density_mode",e={mode:"guided",module:"selection",packId:P[0].id,busy:!1,advancedOpen:!1,manifest:null,phenoPresets:[],params:{...P[0].defaultParams},defaultParams:{...P[0].defaultParams},activePreset:"balanced",modelVariant:P[0].modelVariant,maxSpecies:256,cachedAlignmentText:null,cachedTreeText:null,cachedAlignmentName:P[0].alignmentFile,cachedTreeName:P[0].treeFile,result:null,activeSite:1,filterFacet:"all",searchQuery:"",sortCol:"lrt",sortDir:"desc",trackLayout:null,hoverSite:null},$e=new Worker("./worker.js",{type:"module"}),_e=1,ge=new Map;$e.onmessage=t=>{let n=t.data||{};if(n.type==="progress"){qe(n.stage,n.done,n.total,n.message);return}let a=ge.get(n.reqId);a&&(ge.delete(n.reqId),n.ok?a.resolve(n):a.reject(new Error(n.error||"Worker computation failed")))};$e.onerror=t=>{k(`Worker error: ${t.message||"Unexpected failure"}`),I(!1)};function te(t,n={}){return new Promise((a,i)=>{let o=_e++;ge.set(o,{resolve:a,reject:i}),$e.postMessage({reqId:o,type:t,payload:n})})}var l=t=>document.getElementById(t);function f(t){return String(t??"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;")}function E(t){return t==null||!Number.isFinite(t)?"\u2014":t===0?"<1e-16":t<.001?t.toExponential(2):t.toFixed(4)}function g(t,n=2){return t==null||!Number.isFinite(t)?"\u2014":Number(t).toFixed(n)}function ve(t){switch(t){case"SELECTED":return'<span class="badge badge-pass">\u2713 SELECTED</span>';case"SUGGESTIVE":return'<span class="badge badge-warn">~ SUGGESTIVE</span>';case"ARTIFACT":return'<span class="badge badge-fail">\u2717 ARTIFACT</span>';case"INVARIABLE":return'<span class="badge badge-basal">\xB7 INVARIABLE</span>';default:return'<span class="badge badge-basal">\xB7 NEUTRAL</span>'}}function Re(t){return`<span class="gate-strip" title="G1: Variability \xB7 G2: MEME p\u2264\u03B1 & LRT\u2265min \xB7 G3: BH FDR q\u2264cut \xB7 G4: Clean QC Patch">
    <span class="gate-chip ${t.g1?"pass":"muted"}">G1${t.g1?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${t.g2?"pass":"muted"}">G2${t.g2?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${t.g3?"pass":"muted"}">G3${t.g3?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${t.g4?"pass":"fail"}">G4${t.g4?"\u2713":"\u2717"}</span>
  </span>`}var Te=null;function k(t){let n=l("toast");n.textContent=t,n.classList.remove("hidden"),clearTimeout(Te),Te=setTimeout(()=>n.classList.add("hidden"),2600)}function I(t,n=""){e.busy=t;let a=l("status-dot"),i=l("progress-banner");t?(a.classList.add("busy"),i.classList.remove("hidden"),n&&(l("progress-text").textContent=n)):(a.classList.remove("busy"),i.classList.add("hidden"))}function qe(t,n,a,i){l("progress-banner").classList.remove("hidden");let o=a>0?Math.max(4,Math.min(100,Math.round(n/a*100))):50;l("progress-fill").style.width=`${o}%`,l("progress-text").textContent=i||`${t}: ${o}%`}function Be(){let n=new URL(window.location.href).searchParams.get("mode");return n==="pro"||n==="workbench"?"pro":n==="guided"?"guided":localStorage.getItem(Le)==="pro"?"pro":"guided"}function Y(t,n=!0){if(e.mode=t==="pro"?"pro":"guided",document.body.classList.toggle("mode-pro",e.mode==="pro"),document.body.classList.toggle("mode-guided",e.mode==="guided"),l("btn-mode-guided").classList.toggle("active",e.mode==="guided"),l("btn-mode-pro").classList.toggle("active",e.mode==="pro"),localStorage.setItem(Le,e.mode),n){let a=new URL(window.location.href);a.searchParams.set("mode",e.mode),window.history.replaceState({},"",a.toString())}B()}function Oe(t){e.module=t,document.querySelectorAll(".module-tab").forEach(n=>{let a=n.dataset.module===t;n.classList.toggle("active",a),n.setAttribute("aria-selected",String(a))}),B()}var Pe=[{id:"param-alpha",key:"alphaMeme",parse:Number},{id:"param-qfdr",key:"qFdr",parse:Number},{id:"param-lrtmin",key:"lrtMin",parse:Number},{id:"param-patchp",key:"patchPThresh",parse:Number},{id:"param-minsim",key:"minSim",parse:Number},{id:"param-mincesi",key:"minCesi",parse:Number},{id:"param-mincoh",key:"minCoherence",parse:Number}];function q(){l("param-model").value=e.modelVariant;let t=l("param-maxspecies");t&&(t.value=String(e.maxSpecies),t.closest(".param-group")?.classList.toggle("modified",e.maxSpecies!==256));let n=l("upload-maxspecies");n&&(n.value=String(e.maxSpecies));for(let a of Pe){let i=l(a.id);i&&e.params[a.key]!==void 0&&(i.value=String(e.params[a.key]));let o=i?.closest(".param-group");if(o){let c=e.defaultParams[a.key],s=e.params[a.key],u=c!==void 0&&Math.abs(Number(s)-Number(c))>1e-9;o.classList.toggle("modified",u)}}Ue()}function Ue(){let t=l("ribbon-presets"),n=l("guided-presets");t.innerHTML=se.map(a=>`<button class="preset-pill ${e.activePreset===a.id?"active":""}" data-preset="${a.id}" title="${f(a.hint)}" type="button">${f(a.name.split(" ")[0])}</button>`).join(""),n.innerHTML=se.map(a=>`<button class="guided-preset-btn ${e.activePreset===a.id?"active":""}" data-preset="${a.id}" title="${f(a.hint)}" type="button">${f(a.name)}</button>`).join("")}var Ae=null;function Z(){clearTimeout(Ae),Ae=setTimeout(async()=>{if(e.result)try{let t=await te("recompute",{params:e.params});e.result=t.result,B()}catch(t){k(`Recompute error: ${t.message}`)}},40)}function je(t){let n=se.find(a=>a.id===t);n&&(e.activePreset=t,e.params={...e.params,...n.params},q(),Z())}function we(){if(e.params={...e.defaultParams},e.activePreset="balanced",e.filterFacet==="CHANGED"&&(e.filterFacet="all"),e.maxSpecies!==256&&e.cachedAlignmentText){e.maxSpecies=256,q(),ee({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:e.modelVariant,maxSpecies:e.maxSpecies,params:e.params}),k("Parameters and N_max reset to pack defaults");return}q(),Z(),k("Parameters reset to loaded pack defaults")}async function Ie(t){let n=P.find(a=>a.id===t)||P[0];e.packId=n.id,l("pack-select").value=n.id,e.modelVariant=n.modelVariant,e.params={...n.defaultParams},e.defaultParams={...n.defaultParams},e.activePreset="balanced",e.filterFacet="all",e.searchQuery="",l("pro-search").value="",q(),I(!0,`Fetching ${n.name} alignment...`);try{let a=await fetch(n.fastaUrl);if(!a.ok)throw new Error(`Failed to fetch ${n.fastaUrl}`);let i=await a.text(),o=null;if(n.treeUrl){let c=await fetch(n.treeUrl);c.ok&&(o=await c.text())}e.cachedAlignmentText=i,e.cachedTreeText=o,e.cachedAlignmentName=n.alignmentFile,e.cachedTreeName=n.treeFile,await ee({packId:n.id,alignmentName:n.alignmentFile,treeName:n.treeFile,alignmentText:i,treeText:o,modelVariant:n.modelVariant,maxSpecies:e.maxSpecies,params:e.params,targetModule:n.defaultModule})}catch(a){I(!1),k(`Pack load error: ${a.message}`)}}async function ee({packId:t,alignmentName:n,treeName:a,alignmentText:i,treeText:o,modelVariant:c,maxSpecies:s=e.maxSpecies,params:u,targetModule:$=null}){I(!0,`Running local ONNX WASM inference (${c}.onnx, N_max=${s})...`);try{let T=await te("analyze",{packId:t,alignmentName:n,treeName:a,alignmentText:i,treeText:o,modelVariant:c,maxSpecies:s,params:u});e.result=T.result,e.defaultParams={...T.result.defaultParams},e.params={...T.result.params},q();let S=[...e.result.rows].sort((p,h)=>h.lrt-p.lrt),d=e.result.rows.find(p=>p.verdict==="SELECTED")||e.result.rows.find(p=>p.verdict==="ARTIFACT")||S[0];e.activeSite=d?d.site:1,$&&(e.module=$,document.querySelectorAll(".module-tab").forEach(p=>{let h=p.dataset.module===$;p.classList.toggle("active",h),p.setAttribute("aria-selected",String(h))})),I(!1),B()}catch(T){I(!1),k(`Inference error: ${T.message}`)}}function Q(){if(!e.result)return[];let t=e.result.rows;if(e.filterFacet==="SELECTED")t=t.filter(i=>i.verdict==="SELECTED");else if(e.filterFacet==="SUGGESTIVE")t=t.filter(i=>i.verdict==="SUGGESTIVE");else if(e.filterFacet==="ARTIFACT")t=t.filter(i=>i.verdict==="ARTIFACT");else if(e.filterFacet==="SECTOR")t=t.filter(i=>!!i.sectorId);else if(e.filterFacet==="CHANGED")t=t.filter(i=>i.changed);else if(e.filterFacet.startsWith("S:")){let i=Number(e.filterFacet.slice(2));t=t.filter(o=>o.sectorId===i)}let n=e.searchQuery.trim();if(n){let i=null;try{i=new RegExp(n,"i")}catch{i=null}let o=n.toLowerCase();t=t.filter(c=>{let s=`c.${c.site} ${c.site} ${c.formula} ${c.verdict} ${c.consensusAa} ${c.sectorId?"S"+c.sectorId:""} ${c.tempClass||""}`;return i?i.test(s):s.toLowerCase().includes(o)})}let a=e.sortDir==="asc"?1:-1;return[...t].sort((i,o)=>{let c=e.sortCol;return c==="site"?(i.site-o.site)*a:c==="verdict"?i.verdict.localeCompare(o.verdict)*a:c==="pVal"?(i.pVal-o.pVal)*a:c==="qVal"?(i.qVal-o.qVal)*a:c==="attn"?(i.attnConcentration-o.attnConcentration)*a:(i.lrt-o.lrt)*a})}function B(){e.result&&(Ge(),We(),e.mode==="guided"?(l("pro-inspector-slot").innerHTML="",ze(),ie(l("guided-inspector-slot"))):(l("guided-inspector-slot").innerHTML="",ne(),ie(l("pro-inspector-slot"))))}function Ge(){let{summary:t,epistasis:n,phenotype:a,temporal:i,dmsRecords:o}=e.result;l("tab-count-selection").textContent=`${t.nSelected}/${t.nArtifact}qc`,l("tab-count-epistasis").textContent=`${n.sectors.length}S\xB7${n.totalEdges}E`,l("tab-count-dms").textContent=`${o.length}`,l("tab-count-phenotype").textContent=a&&!a.error?`${a.sigCount}`:"\u2014",l("tab-count-temporal").textContent=i&&!i.error?`${i.nConfirmed}`:"\u2014";let c=l("delta-pill"),s=t.deltaChanged||0;s>0?(c.classList.remove("clean"),c.textContent=`\u0394 ${s} call${s===1?"":"s"} changed vs. default`):(c.classList.add("clean"),c.textContent="0 calls changed")}function We(){let{meta:t,summary:n}=e.result,a=t.tn93Used?`${t.tn93Release||"veg/tn93"} WASM`:"Patristic Tree",i=t.modelVerified?"SHA-256 \u2713":"local",o=t.downsampled&&t.rawTaxaCount>t.N?`${t.N}/${t.rawTaxaCount} taxa (Faith's PD)`:`${t.N} taxa`;l("telemetry-readout").textContent=`Zero server upload \xB7 ${t.codonsPerSec.toLocaleString()} codons/s \xB7 ${t.L} codons \xD7 ${o} in ${t.inferElapsedMs} ms (re-eval ${t.evalElapsedMs} ms) \xB7 ${t.modelVariant}.onnx (${i}) \xB7 ${a} \xB7 ${n.nSelected} selected`}function ze(){let{meta:t,summary:n,busted:a,epistasis:i,phenotype:o,temporal:c}=e.result,s=P.find(r=>r.id===t.packId),u=t.downsampled&&t.rawTaxaCount>t.N?`${t.N}/${t.rawTaxaCount} taxa (Faith's PD)`:`${t.N} taxa`;l("guided-pack-name").textContent=s?s.name:t.alignmentName,l("guided-pack-badge").textContent=`${t.modelVariant}.onnx \xB7 ${t.tn93Used?"TN93 WASM":"Tree"} \xB7 ${u} \xD7 ${t.L} codons`,l("guided-pack-desc").textContent=s?s.description:`Custom local alignment (${t.alignmentName}) scored entirely in-browser via ONNX Runtime WebAssembly.`;let $=a?.pAcat!=null?E(a.pAcat):"\u2014",T=a?.head?.selection_probability!=null?`Neural P = ${(a.head.selection_probability*100).toFixed(1)}%`:`Simes p = ${E(a?.pSimes)}`;l("guided-kpi-strip").innerHTML=`
    <div class="kpi-card">
      <div class="kpi-label">BUSTED Omnibus</div>
      <div class="kpi-value" style="color:${(a?.pAcat??1)<=.05?"var(--pass-ink)":"var(--text-primary)"};">${$}</div>
      <div class="kpi-sub">${f(T)}</div>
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
      <div class="kpi-value">${o&&!o.error?o.sigCount:"\u2014"}</div>
      <div class="kpi-sub">${o&&!o.error?`PARS ${o.parsSignature}`:"Select foreground in PhyloWAS"}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Temporal Sweeps</div>
      <div class="kpi-value">${c&&!c.error?c.nConfirmed:"\u2014"}</div>
      <div class="kpi-sub">${c&&!c.error?`${c.datedCount} dated (${c.tMin}\u2013${c.tMax})`:"No dated headers detected"}</div>
    </div>
  `,Ne(l("guided-filter-strip"));let S=l("guided-cards-list"),d=e.filterFacet==="all"&&!e.searchQuery.trim();if(d&&e.module==="epistasis"&&i.sectors.length>0){l("guided-list-heading").textContent="Discovered 3D Epistatic Sectors (CESI)",l("guided-list-count").textContent=`${i.sectors.length} sectors \xB7 ${i.totalEdges} edges`,S.innerHTML=i.sectors.map(r=>{let v=r.sites[0]||1;return`<article class="guided-card ${r.sites.includes(e.activeSite)?"active":""}" data-select-site="${v}">
        <div class="guided-card-head">
          <div class="guided-card-title">
            <span style="width:10px;height:10px;border-radius:99px;background:${W(r.id)};display:inline-block;"></span>
            Sector ${r.name} \xB7 ${r.size} coupled residues
          </div>
          <span class="badge ${(r.pPerm??1)<=.05?"badge-pass":"badge-warn"}">
            C = ${g(r.coherence,3)} ${r.pPerm!=null?`(p=${E(r.pPerm)})`:""}
          </span>
        </div>
        <div class="guided-card-narrative">
          Co-selected macromolecular cluster sharing branch attention across <strong>${r.sharedTaxa}</strong> lineages (mean LRT = <span class="mono">${g(r.meanLrt,2)}</span>; null baseline <span class="mono">${g(r.nullMean,3)}</span>). Signature: <span class="mono">${f(r.parsSignature||r.sites.map(x=>"c."+x).join(", "))}</span>.
        </div>
        <div class="guided-card-meta">
          <span class="mono">Sites: ${r.sites.slice(0,10).join(", ")}${r.sites.length>10?"\u2026":""}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Visual Proof \u2192</span>
        </div>
      </article>`}).join("");return}if(d&&e.module==="phenotype"&&o&&!o.error&&o.sites.length>0){l("guided-list-heading").textContent=`PhyloWAS Convergent Sites (${o.description})`,l("guided-list-count").textContent=`${o.sigCount} FDR-sig \xB7 ${o.fgCount} fg / ${o.bgCount} bg`,S.innerHTML=o.sites.slice(0,24).map(r=>{let v=r.site===e.activeSite,C=r.qValue<=e.params.phenoAlpha;return`<article class="guided-card ${v?"active":""}" data-select-site="${r.site}">
        <div class="guided-card-head">
          <div class="guided-card-title">Codon ${r.site} \xB7 ${f(r.wtAa)}\u2192${f(r.derivedAa)}</div>
          <span class="badge ${C?"badge-pass":"badge-basal"}">${C?"\u2713":"\xB7"} \u03C1 = ${g(r.rho,3)} (q=${E(r.qValue)})</span>
        </div>
        <div class="guided-card-narrative">
          Derived residue <strong>${f(r.derivedAa)}</strong> occurs in <strong>${g(r.fgFreqPct,1)}%</strong> of foreground taxa vs. <strong>${g(r.bgFreqPct,1)}%</strong> of background lineages, with directional selection projection <span class="mono">\u03C1 = ${g(r.rho,3)}</span> and neural LRT = <span class="mono">${g(r.lrt,2)}</span>.
        </div>
        <div class="guided-card-meta">
          <span class="mono">Direction: ${r.direction} \xB7 Score: ${g(r.score,2)}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Proof \u2192</span>
        </div>
      </article>`}).join("");return}if(d&&e.module==="temporal"&&c&&!c.error&&c.sites.length>0){l("guided-list-heading").textContent=`Temporal Selection Waves (${c.tMin}\u2013${c.tMax})`,l("guided-list-count").textContent=`${c.nConfirmed} confirmed sweeps \xB7 ${c.nCandidates} candidates`,S.innerHTML=c.sites.slice(0,24).map(r=>{let v=r.site===e.activeSite,C=r.isConfirmed?"badge-pass":r.isCandidate?"badge-warn":"badge-basal";return`<article class="guided-card ${v?"active":""}" data-select-site="${r.site}">
        <div class="guided-card-head">
          <div class="guided-card-title">Codon ${r.site} \xB7 ${f(r.mutation)}</div>
          <span class="badge ${C}">${r.isConfirmed?"\u2713":"~"} ${f(r.classification)}</span>
        </div>
        <div class="guided-card-narrative">
          Selection velocity peaks at calendar year <strong>${r.peakTime}</strong> (fPCA shape gate <span class="mono">R\xB2 = ${g(r.r2Fpca,2)}</span>, date-shuffle <span class="mono">p_perm = ${E(r.pPerm)}</span>, static LRT = <span class="mono">${g(r.lrt,2)}</span>).
        </div>
        <div class="guided-card-meta">
          <span class="mono">Peak v_sel: ${r.peakIntensity.toExponential(2)} \xB7 AUC: ${r.auc.toExponential(2)}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Wave Curve \u2192</span>
        </div>
      </article>`}).join("");return}let p=Q(),h=e.filterFacet==="all"&&!e.searchQuery?p.filter(r=>r.verdict!=="INVARIABLE").slice(0,30):p.slice(0,30);if(l("guided-list-heading").textContent="Codon Selection & QC Verdicts (Top Ranked)",l("guided-list-count").textContent=`Showing ${h.length} of ${p.length} codons`,h.length===0){S.innerHTML='<div class="guided-card"><div class="guided-card-narrative">No codons match the active filter. Try resetting filters or switching preset to <strong>High-Sensitivity Screening</strong>.</div></div>';return}S.innerHTML=h.map(r=>{let v=r.site===e.activeSite,C=r.topTaxa?.[0],x="";return r.verdict==="SELECTED"?x=`Passed all 4 HyphAeon gates: neural LRT = <strong>${g(r.lrt,2)}</strong> (mixture p = ${E(r.pVal)}, BH FDR q = ${E(r.qVal)}) with clean QC spacing. Dominant signal driven by <strong>${f(C?.taxon||"multiple lineages")}</strong> (${f(C?.aa||r.consensusAa)}).`:r.verdict==="ARTIFACT"?x=`Elevated neural LRT (${g(r.lrt,2)}, p = ${E(r.pVal)}) but <strong>flagged by Gate 4 Alignment QC</strong>: sits inside hypergeometric patch QC#${r.patch?.id} (codons ${r.patch?.start}\u2013${r.patch?.end}, p_local = ${E(r.patch?.pLocal)}), indicative of a local frame/indel assembly artifact.`:r.verdict==="SUGGESTIVE"?x=`Nominally significant episodic selection (LRT = ${g(r.lrt,2)}, p = ${E(r.pVal)} \u2264 ${e.params.alphaMeme}) with clean QC, but BH FDR q = ${E(r.qVal)} exceeds the strict ${e.params.qFdr} cutoff.`:x=`Background neutral or purifying evolution (LRT = ${g(r.lrt,2)}, p = ${E(r.pVal)}) across ${r.distinctAas} observed amino acid states (H = ${g(r.entropy,2)} bits).`,`<article class="guided-card ${v?"active":""}" data-select-site="${r.site}">
      <div class="guided-card-head">
        <div class="guided-card-title">
          <span>${f(r.formula)}</span>
          ${r.sectorId?`<span class="badge badge-info">Sector S${r.sectorId}</span>`:""}
          ${r.changed?'<span class="badge badge-warn">\u0394 tuned</span>':""}
        </div>
        ${ve(r.verdict)}
      </div>
      <div class="guided-card-narrative">${x}</div>
      <div class="guided-card-meta">
        ${Re(r.gates)}
        <span style="color:var(--accent-primary);font-weight:600;">Inspect Visual Proof \u2192</span>
      </div>
    </article>`}).join("")}function Ne(t){let{summary:n,epistasis:a}=e.result,i=[{id:"all",label:"All",n:e.result.rows.length},{id:"SELECTED",label:"Selected \u2713",n:n.nSelected},{id:"SUGGESTIVE",label:"Suggestive ~",n:n.nSuggestive},{id:"ARTIFACT",label:"Artifact \u2717",n:n.nArtifact},{id:"SECTOR",label:"In Sector",n:e.result.rows.filter(o=>o.sectorId).length}];n.deltaChanged>0&&i.push({id:"CHANGED",label:"Changed \u0394",n:n.deltaChanged});for(let o of a.sectors.slice(0,3))i.push({id:`S:${o.id}`,label:o.name,n:o.size});t.innerHTML=i.map(o=>`<button class="filter-pill ${e.filterFacet===o.id?"active":""}" data-facet="${f(o.id)}" type="button">${f(o.label)} <span class="pill-n">${o.n}</span></button>`).join("")}function ne(){let{epistasis:t,phenotype:n,temporal:a,dmsRecords:i}=e.result;Ne(l("pro-filter-pills"));let o=l("module-context-banner");if(e.module==="epistasis")o.classList.remove("hidden"),o.innerHTML=`
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <strong>Epistatic Sectors (CESI):</strong>
        ${t.sectors.length>0?t.sectors.map(d=>`<button class="filter-pill ${e.filterFacet==="S:"+d.id?"active":""}" data-facet="S:${d.id}" type="button">
                      <span style="width:7px;height:7px;border-radius:99px;background:${W(d.id)};display:inline-block;"></span>
                      ${d.name} (${d.size} sites \xB7 C=${g(d.coherence,2)}${d.pPerm!=null?" \xB7 p="+E(d.pPerm):""})
                    </button>`).join(""):`<span class="mono" style="color:var(--text-muted);">No sectors \u2265 ${e.params.minCliqueSize} sites at C\u2265${e.params.minCoherence} (lower cos_min or CESI_min in ribbon)</span>`}
      </div>
      <span class="mono" style="color:var(--text-secondary);">${t.totalEdges} co-selection edges</span>
    `;else if(e.module==="dms")o.classList.remove("hidden"),o.innerHTML=`
      <div><strong>In Silico Digital DMS (ESSM):</strong> ${i.length} site${i.length===1?"":"s"} swept (19 AA substitutions/site via live ONNX WASM)</div>
      <div style="display:flex;gap:6px;">
        <button id="btn-dms-active" class="btn btn-sm" type="button">Sweep Active Codon c.${e.activeSite}</button>
        <button id="btn-dms-top8" class="btn btn-sm btn-primary" type="button">Sweep Top 8 Selected Codons</button>
      </div>
    `;else if(e.module==="phenotype"){o.classList.remove("hidden");let d=['<option value="">\u2014 Preset \u2014</option>'].concat(e.phenoPresets.map(p=>`<option value="${f(p)}" ${e.params.phenoPreset===p?"selected":""}>${f(p)}</option>`)).join("");o.innerHTML=`
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
        <strong>PhyloWAS / PARS:</strong>
        <select id="pheno-preset-sel" class="param-select">${d}</select>
        <input id="pheno-fg-input" class="param-input wide" type="text" placeholder="Foreground taxa (comma/regex)" value="${f(e.params.phenoForeground||"")}" />
        <button id="btn-run-pheno" class="btn btn-sm btn-primary" type="button">Compute PhyloWAS</button>
      </div>
      <span class="mono" style="color:var(--text-secondary);">
        ${n&&!n.error?`${n.fgCount} fg / ${n.bgCount} bg \xB7 \u03A8=${g(n.spectralEnergy,2)} \xB7 PARS ${f(n.parsSignature)}`:n?.error?`Note: ${f(n.error)}`:"Pick a preset or enter foreground taxa"}
      </span>
    `}else e.module==="temporal"?(o.classList.remove("hidden"),o.innerHTML=`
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
    `):o.classList.add("hidden");let c=l("cohort-thead"),s=l("cohort-tbody"),u=e.filterFacet!=="all"||e.searchQuery.trim()?new Set(Q().map(d=>d.site)):null;if(e.module==="epistasis"&&t.edges.length>0&&e.filterFacet==="all"){c.innerHTML=`<tr>
      <th>Pair (Source \u2194 Target)</th>
      <th>Sector</th>
      <th class="num">CESI</th>
      <th class="num">Cosine</th>
      <th class="num">Shared</th>
      <th class="num">LRT_u / LRT_v</th>
      <th class="num">FDR q</th>
    </tr>`;let d=e.searchQuery.trim().toLowerCase(),p=d?t.edges.filter(h=>`${h.source} ${h.target} ${h.refU}${h.source} ${h.refV}${h.target}`.toLowerCase().includes(d)):t.edges;s.innerHTML=p.slice(0,250).map(h=>{let r=h.source===e.activeSite||h.target===e.activeSite,v=e.result.rows[h.source-1]?.sectorId;return`<tr class="${r?"selected":""}" data-site="${h.source}">
        <td class="mono"><strong>${f(h.refU)}${h.source}</strong> \u2194 <strong>${f(h.refV)}${h.target}</strong></td>
        <td>${v?`<span class="badge badge-info">S${v}</span>`:'<span class="mono" style="color:var(--text-muted)">\u2014</span>'}</td>
        <td class="num"><strong>${g(h.cesi,2)}</strong></td>
        <td class="num">${g(h.similarity,3)}</td>
        <td class="num">${h.sharedTaxa}</td>
        <td class="num">${g(h.lrtU,1)} / ${g(h.lrtV,1)}</td>
        <td class="num">${E(h.qFdr)}</td>
      </tr>`}).join("");return}if(e.module==="dms"&&i.length>0){c.innerHTML=`<tr>
      <th>Codon</th>
      <th>WT AA</th>
      <th class="num">Base LRT</th>
      <th class="num">Plasticity \u03A6</th>
      <th class="num">Mean \u0394LRT</th>
      <th class="num">Max \u0394LRT</th>
      <th class="num">Min \u0394LRT</th>
    </tr>`;let d=u?i.filter(p=>u.has(p.site)):i;s.innerHTML=d.map(p=>`<tr class="${p.site===e.activeSite?"selected":""}" data-site="${p.site}">
        <td class="mono"><strong>c.${p.site}</strong></td>
        <td class="mono">${f(p.wt_aa)}</td>
        <td class="num">${g(p.baseline_lrt,2)}</td>
        <td class="num"><strong>${g(p.intrinsic_plasticity,3)}</strong></td>
        <td class="num">${g(p.mean_delta_lrt,3)}</td>
        <td class="num" style="color:var(--pass-ink)">+${g(p.max_delta_lrt,2)}</td>
        <td class="num" style="color:var(--fail-ink)">${g(p.min_delta_lrt,2)}</td>
      </tr>`).join("");return}if(e.module==="phenotype"&&n&&!n.error&&n.sites.length>0){c.innerHTML=`<tr>
      <th>Codon</th>
      <th>Shift</th>
      <th>Verdict</th>
      <th class="num"><span style="text-transform:none;">\u03C1</span> Assoc</th>
      <th class="num">FG %</th>
      <th class="num">BG %</th>
      <th class="num">LRT</th>
      <th class="num">FDR q</th>
    </tr>`;let d=u?n.sites.filter(p=>u.has(p.site)):n.sites;s.innerHTML=d.slice(0,250).map(p=>{let h=p.site===e.activeSite,r=p.qValue<=e.params.phenoAlpha;return`<tr class="${h?"selected":""}" data-site="${p.site}">
        <td class="mono"><strong>c.${p.site}</strong></td>
        <td class="mono">${f(p.wtAa)}\u2192${f(p.derivedAa)}</td>
        <td><span class="badge ${r?"badge-pass":"badge-basal"}">${r?"\u2713 PHENO":"\xB7 BG"}</span></td>
        <td class="num" style="color:${p.rho>=0?"var(--pass-ink)":"var(--accent-primary)"}">${g(p.rho,3)}</td>
        <td class="num">${g(p.fgFreqPct,1)}%</td>
        <td class="num">${g(p.bgFreqPct,1)}%</td>
        <td class="num">${g(p.lrt,2)}</td>
        <td class="num">${E(p.qValue)}</td>
      </tr>`}).join("");return}if(e.module==="temporal"&&a&&!a.error&&a.sites.length>0){c.innerHTML=`<tr>
      <th>Codon</th>
      <th>Mutation</th>
      <th>Temporal Class</th>
      <th class="num">Peak Yr</th>
      <th class="num">R\xB2 fPCA</th>
      <th class="num">p_perm</th>
      <th class="num">Static LRT</th>
    </tr>`;let d=u?a.sites.filter(p=>u.has(p.site)):a.sites;s.innerHTML=d.slice(0,250).map(p=>{let h=p.site===e.activeSite,r=p.isConfirmed?"badge-pass":p.isCandidate?"badge-warn":"badge-basal";return`<tr class="${h?"selected":""}" data-site="${p.site}">
        <td class="mono"><strong>c.${p.site}</strong></td>
        <td class="mono">${f(p.mutation)}</td>
        <td><span class="badge ${r}">${p.isConfirmed?"\u2713":"~"} ${f(p.classification)}</span></td>
        <td class="num"><strong>${p.peakTime}</strong></td>
        <td class="num">${g(p.r2Fpca,2)}</td>
        <td class="num">${E(p.pPerm)}</td>
        <td class="num">${g(p.lrt,2)}</td>
      </tr>`}).join("");return}let $=d=>e.sortCol===d?e.sortDir==="asc"?" \u25B2":" \u25BC":"";c.innerHTML=`<tr>
    <th data-sort="site">Codon${$("site")}</th>
    <th data-sort="verdict">Verdict${$("verdict")}</th>
    <th>Canonical Call</th>
    <th>Evidence</th>
    <th>4-Gate Strip</th>
    <th class="num" data-sort="lrt">LRT${$("lrt")}</th>
    <th class="num" data-sort="pVal">p-val${$("pVal")}</th>
    <th class="num" data-sort="qVal">FDR q${$("qVal")}</th>
    <th class="num" data-sort="attn">Conc${$("attn")}</th>
  </tr>`;let T=Q(),S=10;for(let d of e.result.rows)d.lrt>S&&(S=d.lrt);s.innerHTML=T.map(d=>`<tr class="${`${d.site===e.activeSite?"selected":""} ${d.changed?"changed-row":""}`.trim()}" data-site="${d.site}">
        <td class="mono"><strong>c.${d.site}</strong>${d.sectorId?` <span style="color:${W(d.sectorId)};font-weight:700;">S${d.sectorId}</span>`:""}</td>
        <td>${ve(d.verdict)}</td>
        <td><span class="copy-formula" data-copy="${f(d.formula)}" title="Click to copy canonical formula">${f(d.formula)}</span></td>
        <td>${Se(d,S)}</td>
        <td>${Re(d.gates)}</td>
        <td class="num"><strong>${g(d.lrt,2)}</strong></td>
        <td class="num">${E(d.pVal)}</td>
        <td class="num">${E(d.qVal)}</td>
        <td class="num">${g(d.attnConcentration,2)}</td>
      </tr>`).join("")}function ie(t){if(!t||!e.result)return;let n=e.result.rows,a=n[Math.max(0,Math.min(n.length-1,e.activeSite-1))];if(!a)return;let{params:i,dmsRecords:o,cfRecords:c}=e.result,s=o.find(x=>x.site===a.site)||null,u=c[String(a.site)]||c[a.site]||null,{svgHtml:$,layout:T}=Ce({result:e.result,activeSite:a.site,module:e.module});e.trackLayout=T;let S=`${a.distinctAas} AA state${a.distinctAas===1?"":"s"}, ${a.nonConsCount} non-consensus taxa (req \u2265 2 AA states)`,d=`LRT = ${g(a.lrt,3)} (req \u2265 ${i.lrtMin}), MEME mixture p = ${E(a.pVal)} (req \u2264 ${i.alphaMeme})`,p=`BH FDR q = ${E(a.qVal)} (cutoff \u2264 ${i.qFdr}) across ${e.result.meta.variableSites} variable codons`,h=a.patch?`Confirmed OCI artifact QC#${a.patch.id} (codons ${a.patch.start}\u2013${a.patch.end}, OCI=${a.patch.oci}, run=${a.patch.topRun}, taxon=${a.patch.topTaxon||"outlier"}, p_local=${E(a.patch.pLocal)})`:`Clean of single-taxon OCI artifact patches (p_local > ${i.patchPThresh} or low OCI)`,r=(e.result.epistasis?.edges||[]).filter(x=>x.source===a.site||x.target===a.site).slice(0,5),v="";if(s&&s.mutant_deltas){let x=Object.entries(s.mutant_deltas).sort((F,w)=>w[1]-F[1]);v=`
      <div class="inspector-section-title">
        <span>In Silico Digital DMS (ESSM \xB7 19 AA Substitutions at c.${a.site} ${f(s.wt_aa)})</span>
        <span class="mono">\u03A6=${g(s.intrinsic_plasticity,3)} \xB7 mean \u0394=${g(s.mean_delta_lrt,2)}</span>
      </div>
      <div class="dms-grid">
        ${x.map(([F,w])=>{let V=w>=.5,H=w<=-.5;return`<div class="dms-cell" style="background:${V?"var(--pass-bg)":H?"var(--fail-bg)":"var(--bg-canvas)"};border-color:${V?"var(--pass-border)":H?"var(--fail-border)":"var(--border-hairline)"};color:${V?"var(--pass-ink)":H?"var(--fail-ink)":"var(--text-secondary)"};" title="${f(s.wt_aa)}${a.site}${f(F)}: \u0394LRT = ${g(w,3)}">
              <div class="dms-cell-aa">${f(F)}</div>
              <div class="dms-cell-val">${w>=0?"+":""}${g(w,1)}</div>
            </div>`}).join("")}
      </div>
    `}let C="";if(u&&Array.isArray(u.driving_species)){let x=u.when_selection_occurred?.evolutionary_epoch||"\u2014",F=u.when_selection_occurred?.mode_of_adaptation||"\u2014";C=`
      <div class="inspector-section-title">
        <span>Counterfactual Leave-One-Out Attribution (c.${a.site})</span>
        <span class="mono">${f(x)}</span>
      </div>
      <div style="padding:6px 12px;font-size:11.5px;color:var(--text-secondary);border-bottom:1px solid var(--border-hairline);">
        Adaptive regime: <strong>${f(F)}</strong> \xB7 Weighted patristic depth ratio = <span class="mono">${g(u.when_selection_occurred?.tree_depth_ratio,3)}</span>
      </div>
      <table class="mini-table">
        <thead><tr><th>Taxon</th><th>AA</th><th class="num">\u0394LRT (Masked)</th><th class="num">% Signal</th></tr></thead>
        <tbody>
          ${u.driving_species.slice(0,6).map(w=>`<tr>
                <td class="mono">${f(w.taxon||w.species)}</td>
                <td class="mono">${f(w.aa||w.derived_aa||"-")}</td>
                <td class="num" style="color:${w.delta_lrt>0?"var(--pass-ink)":"var(--text-muted)"}">${w.delta_lrt>0?"+":""}${g(w.delta_lrt,3)}</td>
                <td class="num">${g(w.pct_signal_explained,1)}%</td>
              </tr>`).join("")}
        </tbody>
      </table>
    `}t.innerHTML=`
    <div class="inspector-card">
      <div class="inspector-head">
        <div class="inspector-title">
          <span class="mono">${f(a.formula)}</span>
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
          <span class="scorecard-math">${S}</span>
          <span class="badge ${a.gates.g1?"badge-pass":"badge-basal"}">${a.gates.g1?"PASS \u2713":"INV \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G2 \xB7 Episodic Selection</span>
          <span class="scorecard-math">${d}</span>
          <span class="badge ${a.gates.g2?"badge-pass":"badge-basal"}">${a.gates.g2?"PASS \u2713":"FAIL \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G3 \xB7 Multiple Testing</span>
          <span class="scorecard-math">${p}</span>
          <span class="badge ${a.gates.g3?"badge-pass":a.gates.g2?"badge-warn":"badge-basal"}">${a.gates.g3?"PASS \u2713":a.gates.g2?"WARN ~":"FAIL \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G4 \xB7 Artifact Patch QC</span>
          <span class="scorecard-math">${h}</span>
          <span class="badge ${a.gates.g4?"badge-pass":"badge-fail"}">${a.gates.g4?"PASS \u2713":"FAIL \u2717"}</span>
        </div>
      </div>
    </div>

    <!-- 2. Coordinate-Aligned 4-Track Visual Evidence Canvas -->
    <div class="inspector-card">
      <div class="coord-readout" id="coord-readout">
        <span>Coord: <strong>c.${a.site}</strong></span>
        <span>AA: <strong>${f(a.consensusAa)}</strong> (${a.distinctAas} states)</span>
        <span>LRT: <strong>${g(a.lrt,2)}</strong></span>
        <span>p: <strong>${E(a.pVal)}</strong></span>
        <span>q: <strong>${E(a.qVal)}</strong></span>
        <span>Sector: <strong>${a.sectorId?"S"+a.sectorId:"\u2014"}</strong></span>
        <span>Attn Conc: <strong>${g(a.attnConcentration,3)}</strong></span>
      </div>
      <div class="tracks-wrap">${$}</div>
    </div>

    <!-- 3. Driving Lineages, Co-Selection Partners, Digital DMS & Counterfactual Proof -->
    <div class="inspector-card">
      ${v}
      ${C}
      <div class="inspector-section-title">
        <span>Top Attention-Attributed Taxa at Codon ${a.site}</span>
        <span class="mono">Root Attention Weight \xB7 State</span>
      </div>
      <table class="mini-table">
        <thead>
          <tr><th>Taxon</th><th>Codon / AA</th><th>State</th><th class="num">Root Attention</th></tr>
        </thead>
        <tbody>
          ${(a.topTaxa||[]).slice(0,6).map(x=>`<tr>
                <td class="mono" style="max-width:190px;overflow:hidden;text-overflow:ellipsis;" title="${f(x.taxon)}">${f(x.taxon)}</td>
                <td class="mono">${f(x.codon)} / <strong>${f(x.aa)}</strong></td>
                <td><span class="badge ${x.isNonCons?"badge-warn":"badge-basal"}">${x.isNonCons?"DERIVED":"CONSENSUS"}</span></td>
                <td class="num">${g(x.attn,5)}</td>
              </tr>`).join("")}
        </tbody>
      </table>

      ${r.length>0?`<div class="inspector-section-title">
              <span>Co-Selected Epistatic Partners (Click to Jump)</span>
              <span class="mono">${r.length} shown</span>
            </div>
            <table class="mini-table">
              <thead><tr><th>Partner</th><th class="num">CESI</th><th class="num">Cosine</th><th class="num">Shared</th><th class="num">FDR q</th></tr></thead>
              <tbody>
                ${r.map(x=>{let F=x.source===a.site?x.target:x.source,w=x.source===a.site?x.refV:x.refU;return`<tr style="cursor:pointer;" data-jump-site="${F}">
                      <td class="mono" style="color:var(--accent-primary);font-weight:600;">c.${F} (${f(w)}) \u2192</td>
                      <td class="num"><strong>${g(x.cesi,2)}</strong></td>
                      <td class="num">${g(x.similarity,3)}</td>
                      <td class="num">${x.sharedTaxa}</td>
                      <td class="num">${E(x.qFdr)}</td>
                    </tr>`}).join("")}
              </tbody>
            </table>`:""}
    </div>
  `,Qe(t)}function Qe(t){let n=t.querySelector("#inspector-tracks-svg"),a=t.querySelector("#track-crosshair"),i=t.querySelector("#coord-readout");if(!n||!a||!i||!e.trackLayout||!e.result)return;let{W:o,padL:c,plotW:s,L:u}=e.trackLayout;function $(S){let d=n.getBoundingClientRect(),p=(S-d.left)/Math.max(1,d.width)*o,h=Math.max(0,Math.min(1,(p-c)/s)),r=Math.max(1,Math.min(u,Math.round(h*(u-1)+1))),v=c+(r-.5)/Math.max(1,u)*s;return{site1:r,snappedX:v}}function T(S){let d=e.result.rows[S-1];d&&(i.innerHTML=`
      <span>Coord: <strong>c.${d.site}</strong></span>
      <span>AA: <strong>${f(d.consensusAa)}</strong> (${d.distinctAas} states)</span>
      <span>LRT: <strong>${g(d.lrt,2)}</strong></span>
      <span>p: <strong>${E(d.pVal)}</strong></span>
      <span>q: <strong>${E(d.qVal)}</strong></span>
      <span>Sector: <strong>${d.sectorId?"S"+d.sectorId:"\u2014"}</strong></span>
      <span>Attn Conc: <strong>${g(d.attnConcentration,3)}</strong></span>
    `)}n.addEventListener("mousemove",S=>{let{site1:d,snappedX:p}=$(S.clientX);a.setAttribute("x1",p.toFixed(1)),a.setAttribute("x2",p.toFixed(1)),a.setAttribute("opacity","0.85"),T(d)}),n.addEventListener("mouseleave",()=>{a.setAttribute("opacity","0"),T(e.activeSite)}),n.addEventListener("click",S=>{let{site1:d}=$(S.clientX);z(d,!0)})}function z(t,n=!1){if(!e.result)return;let a=Math.max(1,Math.min(e.result.rows.length,Number(t)||1));e.activeSite=a,e.mode==="pro"?(document.querySelectorAll("#cohort-tbody tr").forEach(i=>{let o=Number(i.dataset.site)===a;i.classList.toggle("selected",o),o&&n&&i.scrollIntoView({block:"nearest"})}),ie(l("pro-inspector-slot"))):(document.querySelectorAll(".guided-card[data-select-site]").forEach(i=>{i.classList.toggle("active",Number(i.dataset.selectSite)===a)}),ie(l("guided-inspector-slot")))}function Ee(t){if(!e.result)return;let n=Array.from(document.querySelectorAll("#cohort-tbody tr[data-site]"));if(e.mode==="pro"&&n.length>0){let a=n.map(o=>Number(o.dataset.site)),i=a.indexOf(e.activeSite);i===-1?i=0:i=Math.max(0,Math.min(a.length-1,i+t)),z(a[i],!0)}else{let a=Q();if(a.length===0)return;let i=a.findIndex(o=>o.site===e.activeSite);i===-1?i=0:i=Math.max(0,Math.min(a.length-1,i+t)),z(a[i].site,!0)}}async function he(t){if(!(!e.result||e.busy)){I(!0,`Running Digital DMS (19 AA mutants \xD7 ${t.length} site${t.length===1?"":"s"})...`);try{let n=await te("run_dms",{sites:t});e.result.dmsRecords=n.dmsRecords;for(let a of n.dmsRecords){let i=e.result.rows[a.site-1];i&&(i.hasDms=!0)}I(!1),B(),k(`Digital DMS complete for ${t.length} codon${t.length===1?"":"s"}`)}catch(n){I(!1),k(`DMS error: ${n.message}`)}}}async function Je(t){if(!(!e.result||e.busy)){I(!0,`Running taxon counterfactual attribution at codon ${t}...`);try{let n=await te("audit_site",{site:t});e.result.cfRecords[String(t)]=n.record;let a=e.result.rows[t-1];a&&(a.hasCf=!0),I(!1),B(),k(`Counterfactual attribution complete for c.${t}`)}catch(n){I(!1),k(`Counterfactual error: ${n.message}`)}}}function fe(t,n,a){let i=new Blob([n],{type:a}),o=URL.createObjectURL(i),c=document.createElement("a");c.href=o,c.download=t,document.body.appendChild(c),c.click(),c.remove(),setTimeout(()=>URL.revokeObjectURL(o),1e3)}function Fe(t,n){if(!e.result)return;let a=Q(),o=[["site","verdict","changed_vs_default","consensus_aa","distinct_aas","lrt","p_value","q_value","attn_concentration","sector_id","qc_patch","formula"].join(t)];for(let s of a)o.push([s.site,s.verdict,s.changed?1:0,s.consensusAa,s.distinctAas,s.lrt,s.pVal,s.qVal,s.attnConcentration,s.sectorId??"",s.patch?`QC#${s.patch.id}`:"",`"${s.formula}"`].join(t));let c=(e.result.meta.alignmentName||"hyphaeon").replace(/\.[^.]+$/,"");fe(`${c}_hyphaeon_cohort.${n}`,o.join(`
`)+`
`,t==="	"?"text/tab-separated-values":"text/csv"),k(`Exported ${a.length} rows as .${n}`)}function Xe(t){if(!e.result)return;let n=(e.result.meta.alignmentName||"hyphaeon").replace(/\.[^.]+$/,"");if(t==="tsv")return Fe("	","tsv");if(t==="csv")return Fe(",","csv");if(t==="json"){fe(`${n}_hyphaeon_session.json`,JSON.stringify(e.result,null,2),"application/json"),k("Exported complete JSON session record");return}if(t==="svg"){let a=document.querySelector("#inspector-tracks-svg");if(!a)return k("No Inspector SVG active");let i=`<?xml version="1.0" encoding="UTF-8"?>
${a.outerHTML}`;fe(`${n}_codon${e.activeSite}_tracks.svg`,i,"image/svg+xml"),k(`Exported vector SVG for codon c.${e.activeSite}`);return}if(t==="cli"){let a=ue({module:e.module,meta:e.result.meta,params:e.params});navigator.clipboard?.writeText(a).then(()=>k("Copied reproducible hyphaeon CLI command"),()=>k(a))}}function ke(){if(!e.result)return;let t=e.result.rows[e.activeSite-1];if(!t)return;let n=JSON.stringify({site:t.site,formula:t.formula,verdict:t.verdict,lrt:t.lrt,p_value:t.pVal,q_value:t.qVal,gates:t.gates,sector:t.sectorId?`S${t.sectorId}`:null});navigator.clipboard?.writeText(n).then(()=>k(`Copied ${t.formula} (${t.verdict})`),()=>k(`Active: ${t.formula}`))}function Ke(){let t=l("pack-select");t.innerHTML=P.map(s=>`<option value="${f(s.id)}">${f(s.name)}</option>`).join(""),t.addEventListener("change",()=>Ie(t.value)),l("btn-mode-guided").addEventListener("click",()=>Y("guided")),l("btn-mode-pro").addEventListener("click",()=>Y("pro")),document.querySelectorAll(".module-tab").forEach(s=>{s.addEventListener("click",()=>Oe(s.dataset.module))}),l("btn-toggle-advanced").addEventListener("click",()=>{e.advancedOpen=!e.advancedOpen,document.body.classList.toggle("show-advanced",e.advancedOpen),l("btn-toggle-advanced").textContent=e.advancedOpen?"Advanced Parameters \u25B4":"Advanced Parameters \u25BE"}),l("param-model").addEventListener("change",()=>{let s=l("param-model").value;s===e.modelVariant||!e.cachedAlignmentText||(e.modelVariant=s,ee({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:s,maxSpecies:e.maxSpecies,params:e.params}))}),l("param-maxspecies").addEventListener("change",()=>{let s=Number(l("param-maxspecies").value)||256;s===e.maxSpecies||!e.cachedAlignmentText||(e.maxSpecies=s,q(),ee({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:e.modelVariant,maxSpecies:s,params:e.params}))});for(let s of Pe){let u=l(s.id);u&&u.addEventListener("input",()=>{let $=s.parse(u.value);Number.isFinite($)&&(e.params[s.key]=$,e.activePreset="",q(),Z())})}document.addEventListener("click",s=>{let u=s.target.closest("[data-preset]");if(u){je(u.dataset.preset);return}let $=s.target.closest("[data-facet]");if($){e.filterFacet=$.dataset.facet;let r=Q();r.length>0&&!r.some(v=>v.site===e.activeSite)&&(e.activeSite=r[0].site),B();return}let T=s.target.closest("th[data-sort]");if(T){let r=T.dataset.sort;e.sortCol===r?e.sortDir=e.sortDir==="asc"?"desc":"asc":(e.sortCol=r,e.sortDir=r==="site"||r==="pVal"||r==="qVal"?"asc":"desc"),ne();return}let S=s.target.closest(".copy-formula[data-copy]");if(S){s.stopPropagation(),navigator.clipboard?.writeText(S.dataset.copy).catch(()=>{}),k(`Copied ${S.dataset.copy}`);return}let d=s.target.closest("#cohort-tbody tr[data-site]");if(d){z(Number(d.dataset.site),!1);return}let p=s.target.closest(".guided-card[data-select-site]");if(p){z(Number(p.dataset.selectSite),!1);return}let h=s.target.closest("tr[data-jump-site]");if(h){z(Number(h.dataset.jumpSite),!0);return}if(s.target.closest("#btn-inspect-dms")){he([e.activeSite]);return}if(s.target.closest("#btn-inspect-cf")){Je(e.activeSite);return}if(s.target.closest("#btn-inspect-copy")){ke();return}if(s.target.closest("#btn-dms-active")){he([e.activeSite]);return}if(s.target.closest("#btn-dms-top8")){let r=[...e.result.rows].filter(v=>!v.gates||v.gates.g1).sort((v,C)=>C.lrt-v.lrt).slice(0,8).map(v=>v.site);he(r);return}if(s.target.closest("#btn-run-pheno")){e.params.phenoPreset=l("pheno-preset-sel")?.value||"",e.params.phenoForeground=l("pheno-fg-input")?.value?.trim()||"",Z();return}if(s.target.closest("#btn-run-temp")){e.params.temporalSweepMode=l("temp-mode-sel")?.value||"auto",e.params.temporalBandwidth=Number(l("temp-bw-in")?.value||0),Z();return}s.target.closest(".dropdown")||(l("export-dropdown").classList.add("hidden"),l("btn-export-menu").setAttribute("aria-expanded","false"))}),l("delta-pill").addEventListener("click",()=>{!e.result||!e.result.summary.deltaChanged||(e.filterFacet=e.filterFacet==="CHANGED"?"all":"CHANGED",B())}),l("btn-reset-params").addEventListener("click",we),l("pro-search").addEventListener("input",s=>{e.searchQuery=s.target.value,ne()}),l("btn-export-menu").addEventListener("click",()=>{let u=l("export-dropdown").classList.toggle("hidden");l("btn-export-menu").setAttribute("aria-expanded",String(!u))}),document.querySelectorAll("[data-export]").forEach(s=>{s.addEventListener("click",()=>{l("export-dropdown").classList.add("hidden"),Xe(s.dataset.export)})});let n=()=>l("upload-modal").classList.remove("hidden"),a=()=>l("upload-modal").classList.add("hidden");l("btn-upload").addEventListener("click",n),l("btn-close-upload").addEventListener("click",a),l("btn-cancel-upload").addEventListener("click",a);let i=l("dropzone"),o=l("file-input");i.addEventListener("click",()=>o.click()),i.addEventListener("dragover",s=>{s.preventDefault(),i.classList.add("dragover")}),i.addEventListener("dragleave",()=>i.classList.remove("dragover")),i.addEventListener("drop",s=>{s.preventDefault(),i.classList.remove("dragover"),Me(s.dataTransfer.files)}),o.addEventListener("change",()=>Me(o.files)),l("btn-run-upload").addEventListener("click",()=>{let s=l("upload-fasta").value.trim();if(!s)return k("Please paste or drop a codon FASTA alignment");let u=l("upload-tree").value.trim()||null,$=l("upload-fg").value.trim(),T=l("upload-model").value,S=Number(l("upload-maxspecies")?.value)||e.maxSpecies;a(),e.packId="custom",e.modelVariant=T,e.maxSpecies=S,q(),e.cachedAlignmentText=s,e.cachedTreeText=u,e.cachedAlignmentName=e.cachedAlignmentName||"custom.fasta",e.cachedTreeName=u?e.cachedTreeName||"custom.nwk":null,e.params={...e.params,phenoForeground:$,phenoPreset:""},ee({packId:"custom",alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:s,treeText:u,modelVariant:T,maxSpecies:S,params:e.params})});let c=()=>{let s=l("shortcuts-modal");s.classList.contains("hidden")&&e.result&&(l("modal-cli-preview").textContent=ue({module:e.module,meta:e.result.meta,params:e.params})),s.classList.toggle("hidden")};l("btn-shortcuts").addEventListener("click",c),l("btn-close-shortcuts").addEventListener("click",()=>l("shortcuts-modal").classList.add("hidden")),window.addEventListener("keydown",s=>{let u=s.target?.tagName,$=u==="INPUT"||u==="TEXTAREA"||u==="SELECT";if(s.key==="Escape"){l("upload-modal").classList.add("hidden"),l("shortcuts-modal").classList.add("hidden"),l("export-dropdown").classList.add("hidden"),$&&(s.target===l("pro-search")&&(l("pro-search").value="",e.searchQuery="",ne()),s.target.blur());return}$||s.metaKey||s.ctrlKey||s.altKey||(s.key==="m"||s.key==="M"?(s.preventDefault(),Y(e.mode==="guided"?"pro":"guided")):s.key==="j"||s.key==="ArrowDown"?(s.preventDefault(),Ee(1)):s.key==="k"||s.key==="ArrowUp"?(s.preventDefault(),Ee(-1)):s.key==="/"?(s.preventDefault(),e.mode!=="pro"&&Y("pro"),l("pro-search").focus(),l("pro-search").select()):s.key==="r"||s.key==="R"?(s.preventDefault(),we()):s.key==="c"||s.key==="C"?(s.preventDefault(),ke()):s.key==="?"&&(s.preventDefault(),c()))})}async function Me(t){for(let n of Array.from(t||[])){let a=await n.text(),i=n.name.toLowerCase();i.endsWith(".nwk")||i.endsWith(".tree")||i.endsWith(".tre")?(l("upload-tree").value=a,e.cachedTreeName=n.name,k(`Loaded tree: ${n.name}`)):(l("upload-fasta").value=a,e.cachedAlignmentName=n.name,k(`Loaded alignment: ${n.name}`))}}async function Ye(){Ke(),Y(Be(),!1);try{let t=await te("init");e.manifest=t.manifest,e.phenoPresets=t.presets||[];let n=new URL(window.location.href).searchParams.get("pack"),a=P.some(i=>i.id===n)?n:P[0].id;await Ie(a)}catch(t){I(!1),k(`Init failed: ${t.message}`)}}Ye();
