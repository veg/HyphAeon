var N=[{id:"bat_oas1",name:"Bat OAS1 (Innate Immunity)",shortName:"Bat OAS1",category:"Selection & Epistasis",organism:"Chiroptera (12 taxa \xB7 346 codons)",description:"Antiviral 2'-5'-oligoadenylate synthetase 1 across bat lineages. Rapid benchmark for episodic positive selection (MEME), omnibus gene testing (BUSTED), and branch co-selection.",fastaUrl:"./examples/bat_oas1.fasta",treeUrl:"./examples/bat_oas1.nwk",alignmentFile:"bat_oas1.fasta",treeFile:"bat_oas1.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"smc6",name:"Mammalian Smc6 (Antiviral Restriction)",shortName:"Smc6",category:"Selection & Epistasis",organism:"Primates / Mammals (21 taxa \xB7 1,093 codons)",description:"Structural Maintenance of Chromosomes 6 targeted by hepatitis B virus HBx. Classic positive-selection arms-race benchmark across deep mammalian time.",fastaUrl:"./examples/Smc6.fasta",treeUrl:"./examples/Smc6.nwk",alignmentFile:"Smc6.fasta",treeFile:"Smc6.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"camelid",name:"Camelid VHH (Nanobody Domain)",shortName:"Camelid VHH",category:"Selection & QC",organism:"Camelidae (212 codons)",description:"Heavy-chain-only antibody variable domain exhibiting intense diversifying selection concentrated across complementarity-determining regions (CDRs).",fastaUrl:"./examples/camelid.fasta",treeUrl:"./examples/camelid.nwk",alignmentFile:"camelid.fasta",treeFile:"camelid.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"hiv1_rt",name:"HIV-1 RT (Drug Resistance Epistasis)",shortName:"HIV-1 RT",category:"Epistasis & Digital DMS",organism:"HIV-1 Subtype B (256 taxa \xB7 335 codons)",description:"Antiretroviral-treated HIV-1 Reverse Transcriptase. Unsupervised isolation of the Q151M multi-drug resistance complex (F116\u2194Q151) and antagonistic TAM-1 vs. TAM-2 pathways.",fastaUrl:"./examples/HIV1_RT.fasta",treeUrl:"./examples/HIV1_RT.nwk",alignmentFile:"HIV1_RT.fasta",treeFile:"HIV1_RT.nwk",modelVariant:"general",defaultModule:"epistasis",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"rho_marine",name:"Rhodopsin (Marine Diving PhyloWAS)",shortName:"Rhodopsin PhyloWAS",category:"Phenotype (TN93 Tree-Free)",organism:"Mammalia \xB7 Tree-Free veg/tn93 WASM",description:"Convergent spectral tuning in marine diving mammals (cetaceans & pinnipeds). Runs tree-free via compiled veg/tn93 WASM distances and PhyloWAS/PARS directional projection.",fastaUrl:"./examples/RHO.fasta",treeUrl:null,alignmentFile:"RHO.fasta",treeFile:null,modelVariant:"general",defaultModule:"phenotype",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:500,phenoForeground:"turTru,balMus,balPhys,orcOrc,delDelp,phyCat,phoVit,halGryp,mirLeo,zalCali,odoRos",phenoAlpha:.05,phenoPermulations:0}},{id:"h5n1_ha",name:"Avian Influenza H5N1 HA (Temporal Waves)",shortName:"H5N1 HA Temporal",category:"Temporal Surveillance",organism:"Influenza A H5N1 (97 dated taxa \xB7 566 codons)",description:"Longitudinal H5N1 hemagglutinin surveillance alignment with calendar-dated headers. Computes continuous directional selection velocity waves, fPCA shape gates, and date-shuffle nulls.",fastaUrl:"./examples/H5N1_HA_geo.fasta",treeUrl:"./examples/H5N1_HA.nwk",alignmentFile:"H5N1_HA_geo.fasta",treeFile:"H5N1_HA.nwk",modelVariant:"general",defaultModule:"temporal",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:500,temporalSweepMode:"auto",temporalBandwidth:0,temporalPermAlpha:.05,temporalMinR2:.35,temporalPerms:200}}],se=[{id:"balanced",name:"Default Balanced",hint:"Standard MEME \u03B1=0.05, FDR q\u22640.10, CESI\u22652.0, QC patch p\u22640.01",params:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5}},{id:"stringent",name:"Stringent Curation",hint:"High-specificity reference calls: \u03B1=0.01, q\u22640.05, LRT\u22656.0, CESI\u22653.5",params:{alphaMeme:.01,qFdr:.05,lrtMin:6,patchPThresh:.05,minSim:.4,minCesi:3.5,maxEdgeFdr:.01,minCoherence:.6}},{id:"sensitive",name:"High-Sensitivity Screening",hint:"Exploratory / low-divergence screen: \u03B1=0.10, q\u22640.20, LRT\u22651.5, CESI\u22651.5",params:{alphaMeme:.1,qFdr:.2,lrtMin:1.5,patchPThresh:.001,minSim:.25,minCesi:1.5,maxEdgeFdr:.1,minCoherence:.4}}];function ue({module:t,meta:s,params:a}){let n=s?.alignmentName||"alignment.fasta",o=s?.treeName?` -t ${s.treeName}`:" --use-tn93",m=s?.modelVariant==="viral"?" --model-variant viral":"",p=s?.maxSpecies&&(s.downsampled||s.maxSpecies!==256)?` --max-species ${s.maxSpecies}`:"";if(t==="epistasis")return`hyphaeon epistasis -a ${n}${o}${m}${p} --min-sim ${a.minSim} --max-fdr ${a.maxEdgeFdr} --min-coherence ${a.minCoherence} --n-permutations ${a.nPermutations} -o epistasis.json -c edges.csv`;if(t==="dms")return`hyphaeon dms -a ${n}${o}${m}${p} -o dms.json -c dms.csv`;if(t==="phenotype"){let x=a.phenoForeground?` -fg "${a.phenoForeground}"`:a.phenoPreset?` --preset ${a.phenoPreset}`:" --preset marine";return`hyphaeon phenotype -a ${n}${o}${m}${p}${x} --alpha ${a.phenoAlpha} --permulations ${a.phenoPermulations||0} --n-permutations ${a.nPermutations} -o phenotype.json -c phenotype_sites.csv`}if(t==="temporal"){let x=a.temporalBandwidth>0?` -bw ${a.temporalBandwidth}`:"";return`hyphaeon temporal -a ${n}${o}${m}${p} --sweep-mode ${a.temporalSweepMode}${x} -B ${a.temporalPerms} --perm-alpha ${a.temporalPermAlpha} -o temporal_summary.json`}return`hyphaeon meme -a ${n}${o}${m}${p} --filter --filter-p-thresh ${a.patchPThresh} -o results.json -c results.csv`}var be=["#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9"];function W(t){return t?be[(t-1)%be.length]:"#94A3B8"}function Se(t,s){let o=Math.min(1,Math.max(0,t.lrt/Math.max(8,s))),m=Math.max(1.5,o*48),p=t.verdict==="SELECTED"?"#059669":t.verdict==="ARTIFACT"?"#E11D48":t.verdict==="SUGGESTIVE"?"#D97706":t.verdict==="INVARIABLE"?"#CBD5E1":"#64748B",x=Math.max(2,Math.round((t.attnConcentration||0)*12)),b=t.sectorId?`<circle cx="64" cy="9" r="3.5" fill="${W(t.sectorId)}" />`:'<circle cx="64" cy="9" r="2" fill="#E2E8F0" />';return`<svg width="72" height="18" viewBox="0 0 72 18" aria-hidden="true" style="display:block;">
    <rect x="0" y="5" width="48" height="8" rx="1.5" fill="#F1F5F9" />
    <rect x="0" y="5" width="${m.toFixed(1)}" height="8" rx="1.5" fill="${p}" />
    <rect x="52" y="${(15-x).toFixed(1)}" width="5" height="${x}" rx="1" fill="#1D4ED8" opacity="0.75" />
    ${b}
  </svg>`}function Ce({result:t,activeSite:s,module:a}){let n=t.rows||[],o=n.length;if(o===0)return{svgHtml:"",layout:null};let m=640,p=44,x=14,b=m-p-x,F=18,i=34,c=66,d=44,u=124,r=74,$=214,y=68,g=302,T=h=>p+(h-.5)/Math.max(1,o)*b,w=Math.max(1,Math.floor(o/450)),D=`<rect x="${p}" y="${F}" width="${b}" height="${i}" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1" />`,H=Math.min(o,120),re=b/H;for(let h=0;h<H;h++){let S=Math.floor(h/H*o),A=Math.max(S+1,Math.floor((h+1)/H*o)),C=0;for(let L=S;L<A;L++)C+=n[L].entropy||0;let M=C/(A-S),I=Math.min(.65,M/3);I>.03&&(D+=`<rect x="${(p+h*re).toFixed(1)}" y="${F+20}" width="${Math.max(1,re).toFixed(1)}" height="12" fill="#94A3B8" opacity="${I.toFixed(2)}" />`)}for(let h of t.patches||[]){let S=T(h.start),A=Math.max(S+3,T(h.end));D+=`<rect x="${S.toFixed(1)}" y="${F+1}" width="${(A-S).toFixed(1)}" height="${i-2}" fill="#FFF1F2" stroke="#E11D48" stroke-width="1" opacity="0.9" />`,D+=`<text x="${(S+2).toFixed(1)}" y="${F+12}" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="600" fill="#E11D48">QC#${h.id}</text>`}for(let h of(t.epistasis?.sectors||[]).slice(0,6)){let S=W(h.id);for(let A of h.sites){let C=T(A);D+=`<rect x="${(C-1.5).toFixed(1)}" y="${F+3}" width="3" height="11" rx="1" fill="${S}" />`}}let J=`<rect x="${p}" y="${c}" width="${b}" height="${d}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`,U=c+d-10;J+=`<line x1="${p}" y1="${U}" x2="${p+b}" y2="${U}" stroke="#CBD5E1" stroke-width="1" />`;let xe=t.epistasis?.edges||[],oe=xe.filter(h=>h.source===s||h.target===s).slice(0,16),De=oe.length>0?oe:xe.slice(0,10),le=oe.length>0;for(let h of De){let S=T(h.source),A=T(h.target),C=(S+A)/2,M=Math.abs(A-S),I=Math.min(d-14,Math.max(8,M/b*44)),L=le?Math.min(2.4,.9+h.cesi/8):.9,V=le?"#1D4ED8":"#94A3B8",X=le?.78:.45;J+=`<path d="M ${S.toFixed(1)} ${U} Q ${C.toFixed(1)} ${(U-I).toFixed(1)} ${A.toFixed(1)} ${U}" fill="none" stroke="${V}" stroke-width="${L.toFixed(1)}" opacity="${X}" />`}for(let h of n){if(h.verdict==="NEUTRAL"||h.verdict==="INVARIABLE")continue;let S=T(h.site),A=h.verdict==="SELECTED"?"#059669":h.verdict==="ARTIFACT"?"#E11D48":"#D97706";J+=`<rect x="${(S-1.3).toFixed(1)}" y="${U-4}" width="2.6" height="9" rx="1" fill="${A}" />`}let O=8;for(let h of n)h.lrt>O&&(O=h.lrt);O=Math.ceil(O*1.08);let ce=h=>u+r-4-Math.max(0,h)/O*(r-10),de=[];for(let h=0;h<o;h+=w){let S=n[h].lrt,A=h;for(let C=h+1;C<Math.min(o,h+w);C++)n[C].lrt>S&&(S=n[C].lrt,A=C);de.push(`${T(A+1).toFixed(1)},${ce(S).toFixed(1)}`)}let Ve=`${T(1).toFixed(1)},${(u+r-4).toFixed(1)} ${de.join(" ")} ${T(o).toFixed(1)},${(u+r-4).toFixed(1)}`,K=ce(t.params?.lrtMin??3),_=`<rect x="${p}" y="${u}" width="${b}" height="${r}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;_+=`<text x="${p-5}" y="${u+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">${O}</text>`,_+=`<text x="${p-5}" y="${u+r-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">0</text>`,_+=`<polygon points="${Ve}" fill="#1D4ED8" opacity="0.10" />`,_+=`<polyline points="${de.join(" ")}" fill="none" stroke="#1D4ED8" stroke-width="1.3" />`,K>=u+2&&K<=u+r-2&&(_+=`<line x1="${p}" y1="${K.toFixed(1)}" x2="${p+b}" y2="${K.toFixed(1)}" stroke="#D97706" stroke-width="1" stroke-dasharray="4,3" />`,_+=`<text x="${p+b-3}" y="${(K-3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#D97706">LRT\u2265${t.params?.lrtMin??3}</text>`);let ae=n[Math.max(0,Math.min(o-1,s-1))],j=T(ae.site);_+=`<circle cx="${j.toFixed(1)}" cy="${ce(ae.lrt).toFixed(1)}" r="3.6" fill="#FFFFFF" stroke="#1D4ED8" stroke-width="2" />`;let pe="TRACK 4 \xB7 BRANCH ATTENTION CONCENTRATION (LINEAGE BURST EXCURSION)",R=`<rect x="${p}" y="${$}" width="${b}" height="${y}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;if(a==="phenotype"&&t.phenotype&&Array.isArray(t.phenotype.rhoProfile)&&t.phenotype.rhoProfile.length===o){pe="TRACK 4 \xB7 PHYLOWAS DIRECTIONAL PROJECTION \u03C1 (FG+ EMERALD / BG+ BLUE)";let h=t.phenotype.rhoProfile,S=.25;for(let C of h)Math.abs(C)>S&&(S=Math.abs(C));let A=$+y/2;R+=`<line x1="${p}" y1="${A.toFixed(1)}" x2="${p+b}" y2="${A.toFixed(1)}" stroke="#CBD5E1" stroke-width="1" />`,R+=`<text x="${p-5}" y="${$+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#059669">+${S.toFixed(2)}</text>`,R+=`<text x="${p-5}" y="${$+y-3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#1D4ED8">-${S.toFixed(2)}</text>`;for(let C=0;C<o;C+=w){let M=h[C];for(let G=C+1;G<Math.min(o,C+w);G++)Math.abs(h[G])>Math.abs(M)&&(M=h[G]);if(Math.abs(M)<1e-4)continue;let I=T(C+1),L=Math.abs(M)/S*(y/2-4),V=M>=0?A-L:A,X=M>=0?"#059669":"#1D4ED8";R+=`<line x1="${I.toFixed(1)}" y1="${V.toFixed(1)}" x2="${I.toFixed(1)}" y2="${(V+L).toFixed(1)}" stroke="${X}" stroke-width="${Math.max(1.2,b/(o/w)).toFixed(1)}" />`}}else if(a==="temporal"&&t.temporal&&Array.isArray(t.temporal.denseT)&&t.temporal.denseT.length>2){let h=t.temporal,S=h.curves?.[s]||h.waves?.[0]?.curve||null;if(pe=!!h.curves?.[s]?`TRACK 4 \xB7 CODON ${s} SELECTION VELOCITY v_sel(t) (${h.tMin}\u2013${h.tMax})`:`TRACK 4 \xB7 PRINCIPAL SELECTION WAVE 1 (${h.tMin}\u2013${h.tMax})`,S&&S.length>1){let C=1/0,M=-1/0;for(let V of S)V<C&&(C=V),V>M&&(M=V);let I=Math.max(1e-6,M-C),L=S.map((V,X)=>{let G=p+X/(S.length-1)*b,He=$+y-6-(V-C)/I*(y-14);return`${G.toFixed(1)},${He.toFixed(1)}`});R+=`<text x="${p-5}" y="${$+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#64748B">${M.toExponential(1)}</text>`,R+=`<text x="${p-5}" y="${$+y-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#64748B">${C.toExponential(1)}</text>`,R+=`<polyline points="${L.join(" ")}" fill="none" stroke="#0072B2" stroke-width="1.8" />`,R+=`<text x="${p+4}" y="${$+y-3}" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#475569">${h.tMin}</text>`,R+=`<text x="${p+b-4}" y="${$+y-3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#475569">${h.tMax}</text>`}}else{let h=.25;for(let C of n)(C.attnConcentration||0)>h&&(h=C.attnConcentration);h=Math.min(1,Math.ceil(h*20)/20);let S=C=>$+y-4-Math.max(0,Math.min(1,C/h))*(y-10),A=[];for(let C=0;C<o;C+=w){let M=n[C].attnConcentration||0,I=C;for(let L=C+1;L<Math.min(o,C+w);L++)(n[L].attnConcentration||0)>M&&(M=n[L].attnConcentration||0,I=L);A.push(`${T(I+1).toFixed(1)},${S(M).toFixed(1)}`)}R+=`<text x="${p-5}" y="${$+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">${h.toFixed(2)}</text>`,R+=`<text x="${p-5}" y="${$+y-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">0.00</text>`,R+=`<line x1="${p}" y1="${S(h*.5).toFixed(1)}" x2="${p+b}" y2="${S(h*.5).toFixed(1)}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="3,3" />`,R+=`<polyline points="${A.join(" ")}" fill="none" stroke="#059669" stroke-width="1.3" />`,R+=`<circle cx="${j.toFixed(1)}" cy="${S(ae.attnConcentration||0).toFixed(1)}" r="3.4" fill="#FFFFFF" stroke="#059669" stroke-width="2" />`}let me="",ye=6;for(let h=0;h<=ye;h++){let S=Math.max(1,Math.round(1+h/ye*(o-1))),A=T(S);me+=`<line x1="${A.toFixed(1)}" y1="${$+y}" x2="${A.toFixed(1)}" y2="${$+y+4}" stroke="#94A3B8" stroke-width="1" />`,me+=`<text x="${A.toFixed(1)}" y="${g-4}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#64748B">${S}</text>`}return{svgHtml:`<svg id="inspector-tracks-svg" class="tracks-svg" viewBox="0 0 ${m} ${g}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Coordinate-aligned 4-track evolutionary evidence canvas">
    <rect x="0" y="0" width="${m}" height="${g}" fill="#FFFFFF" />
    <text x="${p}" y="12" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 1 \xB7 VARIABILITY, EPISTATIC SECTORS &amp; QC ARTIFACT PATCHES</text>
    ${D}
    <text x="${p}" y="60" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 2 \xB7 DISCRETE VERDICTS &amp; CO-SELECTION ARCS (ANCHORED AT CODON ${ae.site})</text>
    ${J}
    <text x="${p}" y="118" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 3 \xB7 NEURAL SELECTION PROFILE (LRT_s)</text>
    ${_}
    <text x="${p}" y="208" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">${pe}</text>
    ${R}
    ${me}
    <!-- Active selection pinned vertical hairline -->
    <line x1="${j.toFixed(1)}" y1="${F}" x2="${j.toFixed(1)}" y2="${$+y}" stroke="#1D4ED8" stroke-width="1.2" opacity="0.6" />
    <!-- Interactive hover scrubbing crosshair (updated at 60fps without re-rendering SVG) -->
    <line id="track-crosshair" x1="${j.toFixed(1)}" y1="${F}" x2="${j.toFixed(1)}" y2="${$+y}" stroke="#0F172A" stroke-width="1" stroke-dasharray="2,2" opacity="0" />
  </svg>`,layout:{W:m,H:g,padL:p,padR:x,plotW:b,L:o}}}var Le="hyphaeon_density_mode",e={mode:"guided",module:"selection",packId:N[0].id,busy:!1,advancedOpen:!1,manifest:null,phenoPresets:[],params:{...N[0].defaultParams},defaultParams:{...N[0].defaultParams},activePreset:"balanced",modelVariant:N[0].modelVariant,maxSpecies:256,cachedAlignmentText:null,cachedTreeText:null,cachedAlignmentName:N[0].alignmentFile,cachedTreeName:N[0].treeFile,result:null,activeSite:1,filterFacet:"all",searchQuery:"",sortCol:"lrt",sortDir:"desc",trackLayout:null,hoverSite:null},$e=new Worker("./worker.js",{type:"module"}),_e=1,ge=new Map;$e.onmessage=t=>{let s=t.data||{};if(s.type==="progress"){Be(s.stage,s.done,s.total,s.message);return}let a=ge.get(s.reqId);a&&(ge.delete(s.reqId),s.ok?a.resolve(s):a.reject(new Error(s.error||"Worker computation failed")))};$e.onerror=t=>{k(`Worker error: ${t.message||"Unexpected failure"}`),P(!1)};function te(t,s={}){return new Promise((a,n)=>{let o=_e++;ge.set(o,{resolve:a,reject:n}),$e.postMessage({reqId:o,type:t,payload:s})})}var l=t=>document.getElementById(t);function v(t){return String(t??"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;")}function E(t){return t==null||!Number.isFinite(t)?"\u2014":t===0?"<1e-16":t<.001?t.toExponential(2):t.toFixed(4)}function f(t,s=2){return t==null||!Number.isFinite(t)?"\u2014":Number(t).toFixed(s)}function ve(t){switch(t){case"SELECTED":return'<span class="badge badge-pass">\u2713 SELECTED</span>';case"SUGGESTIVE":return'<span class="badge badge-warn">~ SUGGESTIVE</span>';case"ARTIFACT":return'<span class="badge badge-fail">\u2717 ARTIFACT</span>';case"INVARIABLE":return'<span class="badge badge-basal">\xB7 INVARIABLE</span>';default:return'<span class="badge badge-basal">\xB7 NEUTRAL</span>'}}function Re(t){return`<span class="gate-strip" title="G1: Variability \xB7 G2: MEME p\u2264\u03B1 & LRT\u2265min \xB7 G3: BH FDR q\u2264cut \xB7 G4: Clean QC Patch">
    <span class="gate-chip ${t.g1?"pass":"muted"}">G1${t.g1?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${t.g2?"pass":"muted"}">G2${t.g2?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${t.g3?"pass":"muted"}">G3${t.g3?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${t.g4?"pass":"fail"}">G4${t.g4?"\u2713":"\u2717"}</span>
  </span>`}var Te=null;function k(t){let s=l("toast");s.textContent=t,s.classList.remove("hidden"),clearTimeout(Te),Te=setTimeout(()=>s.classList.add("hidden"),2600)}function P(t,s=""){e.busy=t;let a=l("status-dot"),n=l("progress-banner");t?(a.classList.add("busy"),n.classList.remove("hidden"),s&&(l("progress-text").textContent=s)):(a.classList.remove("busy"),n.classList.add("hidden"))}function Be(t,s,a,n){l("progress-banner").classList.remove("hidden");let o=a>0?Math.max(4,Math.min(100,Math.round(s/a*100))):50;l("progress-fill").style.width=`${o}%`,l("progress-text").textContent=n||`${t}: ${o}%`}function qe(){let s=new URL(window.location.href).searchParams.get("mode");return s==="pro"||s==="workbench"?"pro":s==="guided"?"guided":localStorage.getItem(Le)==="pro"?"pro":"guided"}function Y(t,s=!0){if(e.mode=t==="pro"?"pro":"guided",document.body.classList.toggle("mode-pro",e.mode==="pro"),document.body.classList.toggle("mode-guided",e.mode==="guided"),l("btn-mode-guided").classList.toggle("active",e.mode==="guided"),l("btn-mode-pro").classList.toggle("active",e.mode==="pro"),localStorage.setItem(Le,e.mode),s){let a=new URL(window.location.href);a.searchParams.set("mode",e.mode),window.history.replaceState({},"",a.toString())}q()}function Ue(t){e.module=t,document.querySelectorAll(".module-tab").forEach(s=>{let a=s.dataset.module===t;s.classList.toggle("active",a),s.setAttribute("aria-selected",String(a))}),q()}var Ne=[{id:"param-alpha",key:"alphaMeme",parse:Number},{id:"param-qfdr",key:"qFdr",parse:Number},{id:"param-lrtmin",key:"lrtMin",parse:Number},{id:"param-patchp",key:"patchPThresh",parse:Number},{id:"param-minsim",key:"minSim",parse:Number},{id:"param-mincesi",key:"minCesi",parse:Number},{id:"param-mincoh",key:"minCoherence",parse:Number}];function B(){l("param-model").value=e.modelVariant;let t=l("param-maxspecies");t&&(t.value=String(e.maxSpecies),t.closest(".param-group")?.classList.toggle("modified",e.maxSpecies!==256));let s=l("upload-maxspecies");s&&(s.value=String(e.maxSpecies));for(let a of Ne){let n=l(a.id);n&&e.params[a.key]!==void 0&&(n.value=String(e.params[a.key]));let o=n?.closest(".param-group");if(o){let m=e.defaultParams[a.key],p=e.params[a.key],x=m!==void 0&&Math.abs(Number(p)-Number(m))>1e-9;o.classList.toggle("modified",x)}}Oe()}function Oe(){let t=l("ribbon-presets"),s=l("guided-presets");t.innerHTML=se.map(a=>`<button class="preset-pill ${e.activePreset===a.id?"active":""}" data-preset="${a.id}" title="${v(a.hint)}" type="button">${v(a.name.split(" ")[0])}</button>`).join(""),s.innerHTML=se.map(a=>`<button class="guided-preset-btn ${e.activePreset===a.id?"active":""}" data-preset="${a.id}" title="${v(a.hint)}" type="button">${v(a.name)}</button>`).join("")}var we=null;function Z(){clearTimeout(we),we=setTimeout(async()=>{if(e.result)try{let t=await te("recompute",{params:e.params});e.result=t.result,q()}catch(t){k(`Recompute error: ${t.message}`)}},40)}function je(t){let s=se.find(a=>a.id===t);s&&(e.activePreset=t,e.params={...e.params,...s.params},B(),Z())}function Ae(){if(e.params={...e.defaultParams},e.activePreset="balanced",e.filterFacet==="CHANGED"&&(e.filterFacet="all"),e.maxSpecies!==256&&e.cachedAlignmentText){e.maxSpecies=256,B(),ee({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:e.modelVariant,maxSpecies:e.maxSpecies,params:e.params}),k("Parameters and N_max reset to pack defaults");return}B(),Z(),k("Parameters reset to loaded pack defaults")}async function Pe(t){let s=N.find(a=>a.id===t)||N[0];e.packId=s.id,l("pack-select").value=s.id,e.modelVariant=s.modelVariant,e.params={...s.defaultParams},e.defaultParams={...s.defaultParams},e.activePreset="balanced",e.filterFacet="all",e.searchQuery="",l("pro-search").value="",B(),P(!0,`Fetching ${s.name} alignment...`);try{let a=await fetch(s.fastaUrl);if(!a.ok)throw new Error(`Failed to fetch ${s.fastaUrl}`);let n=await a.text(),o=null;if(s.treeUrl){let m=await fetch(s.treeUrl);m.ok&&(o=await m.text())}e.cachedAlignmentText=n,e.cachedTreeText=o,e.cachedAlignmentName=s.alignmentFile,e.cachedTreeName=s.treeFile,await ee({packId:s.id,alignmentName:s.alignmentFile,treeName:s.treeFile,alignmentText:n,treeText:o,modelVariant:s.modelVariant,maxSpecies:e.maxSpecies,params:e.params,targetModule:s.defaultModule})}catch(a){P(!1),k(`Pack load error: ${a.message}`)}}async function ee({packId:t,alignmentName:s,treeName:a,alignmentText:n,treeText:o,modelVariant:m,maxSpecies:p=e.maxSpecies,params:x,targetModule:b=null}){P(!0,`Running local ONNX WASM inference (${m}.onnx, N_max=${p})...`);try{let F=await te("analyze",{packId:t,alignmentName:s,treeName:a,alignmentText:n,treeText:o,modelVariant:m,maxSpecies:p,params:x});e.result=F.result,e.defaultParams={...F.result.defaultParams},e.params={...F.result.params},B();let i=[...e.result.rows].sort((d,u)=>u.lrt-d.lrt),c=e.result.rows.find(d=>d.verdict==="SELECTED")||e.result.rows.find(d=>d.verdict==="ARTIFACT")||i[0];e.activeSite=c?c.site:1,b&&(e.module=b,document.querySelectorAll(".module-tab").forEach(d=>{let u=d.dataset.module===b;d.classList.toggle("active",u),d.setAttribute("aria-selected",String(u))})),P(!1),q()}catch(F){P(!1),k(`Inference error: ${F.message}`)}}function Q(){if(!e.result)return[];let t=e.result.rows;if(e.filterFacet==="SELECTED")t=t.filter(n=>n.verdict==="SELECTED");else if(e.filterFacet==="SUGGESTIVE")t=t.filter(n=>n.verdict==="SUGGESTIVE");else if(e.filterFacet==="ARTIFACT")t=t.filter(n=>n.verdict==="ARTIFACT");else if(e.filterFacet==="SECTOR")t=t.filter(n=>!!n.sectorId);else if(e.filterFacet==="CHANGED")t=t.filter(n=>n.changed);else if(e.filterFacet.startsWith("S:")){let n=Number(e.filterFacet.slice(2));t=t.filter(o=>o.sectorId===n)}let s=e.searchQuery.trim();if(s){let n=null;try{n=new RegExp(s,"i")}catch{n=null}let o=s.toLowerCase();t=t.filter(m=>{let p=`c.${m.site} ${m.site} ${m.formula} ${m.verdict} ${m.consensusAa} ${m.sectorId?"S"+m.sectorId:""} ${m.tempClass||""}`;return n?n.test(p):p.toLowerCase().includes(o)})}let a=e.sortDir==="asc"?1:-1;return[...t].sort((n,o)=>{let m=e.sortCol;return m==="site"?(n.site-o.site)*a:m==="verdict"?n.verdict.localeCompare(o.verdict)*a:m==="pVal"?(n.pVal-o.pVal)*a:m==="qVal"?(n.qVal-o.qVal)*a:m==="attn"?(n.attnConcentration-o.attnConcentration)*a:(n.lrt-o.lrt)*a})}function q(){e.result&&(Ge(),We(),e.mode==="guided"?(l("pro-inspector-slot").innerHTML="",ze(),ie(l("guided-inspector-slot"))):(l("guided-inspector-slot").innerHTML="",ne(),ie(l("pro-inspector-slot"))))}function Ge(){let{summary:t,epistasis:s,phenotype:a,temporal:n,dmsRecords:o}=e.result;l("tab-count-selection").textContent=`${t.nSelected}/${t.nArtifact}qc`,l("tab-count-epistasis").textContent=`${s.sectors.length}S\xB7${s.totalEdges}E`,l("tab-count-dms").textContent=`${o.length}`,l("tab-count-phenotype").textContent=a&&!a.error?`${a.sigCount}`:"\u2014",l("tab-count-temporal").textContent=n&&!n.error?`${n.nConfirmed}`:"\u2014";let m=l("delta-pill"),p=t.deltaChanged||0;p>0?(m.classList.remove("clean"),m.textContent=`\u0394 ${p} call${p===1?"":"s"} changed vs. default`):(m.classList.add("clean"),m.textContent="0 calls changed")}function We(){let{meta:t,summary:s}=e.result,a=t.tn93Used?`${t.tn93Release||"veg/tn93"} WASM`:"Patristic Tree",n=t.modelVerified?"SHA-256 \u2713":"local",o=t.downsampled&&t.rawTaxaCount>t.N?`${t.N}/${t.rawTaxaCount} taxa (Faith's PD)`:`${t.N} taxa`;l("telemetry-readout").textContent=`Zero server upload \xB7 ${t.codonsPerSec.toLocaleString()} codons/s \xB7 ${t.L} codons \xD7 ${o} in ${t.inferElapsedMs} ms (re-eval ${t.evalElapsedMs} ms) \xB7 ${t.modelVariant}.onnx (${n}) \xB7 ${a} \xB7 ${s.nSelected} selected`}function ze(){let{meta:t,summary:s,busted:a,epistasis:n,phenotype:o,temporal:m}=e.result,p=N.find(r=>r.id===t.packId),x=t.downsampled&&t.rawTaxaCount>t.N?`${t.N}/${t.rawTaxaCount} taxa (Faith's PD)`:`${t.N} taxa`;l("guided-pack-name").textContent=p?p.name:t.alignmentName,l("guided-pack-badge").textContent=`${t.modelVariant}.onnx \xB7 ${t.tn93Used?"TN93 WASM":"Tree"} \xB7 ${x} \xD7 ${t.L} codons`,l("guided-pack-desc").textContent=p?p.description:`Custom local alignment (${t.alignmentName}) scored entirely in-browser via ONNX Runtime WebAssembly.`;let b=a?.pAcat!=null?E(a.pAcat):"\u2014",F=a?.head?.selection_probability!=null?`Neural P = ${(a.head.selection_probability*100).toFixed(1)}%`:`Simes p = ${E(a?.pSimes)}`;l("guided-kpi-strip").innerHTML=`
    <div class="kpi-card">
      <div class="kpi-label">BUSTED Omnibus</div>
      <div class="kpi-value" style="color:${(a?.pAcat??1)<=.05?"var(--pass-ink)":"var(--text-primary)"};">${b}</div>
      <div class="kpi-sub">${v(F)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Selected Codons</div>
      <div class="kpi-value" style="color:var(--pass-ink);">${s.nSelected}</div>
      <div class="kpi-sub">+${s.nSuggestive} suggestive (p\u2264${e.params.alphaMeme})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">QC Artifact Flags</div>
      <div class="kpi-value" style="color:${s.nArtifact>0?"var(--fail-ink)":"var(--text-primary)"};">${s.nArtifact}</div>
      <div class="kpi-sub">${s.nPatches} hypergeometric patch${s.nPatches===1?"":"es"}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Epistatic Sectors</div>
      <div class="kpi-value">${n.sectors.length}</div>
      <div class="kpi-sub">${n.totalEdges} CESI edges (${n.activeSites} sites)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">PhyloWAS Hits</div>
      <div class="kpi-value">${o&&!o.error?o.sigCount:"\u2014"}</div>
      <div class="kpi-sub">${o&&!o.error?`PARS ${o.parsSignature}`:"Select foreground in PhyloWAS"}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Temporal Sweeps</div>
      <div class="kpi-value">${m&&!m.error?m.nConfirmed:"\u2014"}</div>
      <div class="kpi-sub">${m&&!m.error?`${m.datedCount} dated (${m.tMin}\u2013${m.tMax})`:"No dated headers detected"}</div>
    </div>
  `,Ie(l("guided-filter-strip"));let i=l("guided-cards-list"),c=e.filterFacet==="all"&&!e.searchQuery.trim();if(c&&e.module==="epistasis"&&n.sectors.length>0){l("guided-list-heading").textContent="Discovered 3D Epistatic Sectors (CESI)",l("guided-list-count").textContent=`${n.sectors.length} sectors \xB7 ${n.totalEdges} edges`,i.innerHTML=n.sectors.map(r=>{let $=r.sites[0]||1;return`<article class="guided-card ${r.sites.includes(e.activeSite)?"active":""}" data-select-site="${$}">
        <div class="guided-card-head">
          <div class="guided-card-title">
            <span style="width:10px;height:10px;border-radius:99px;background:${W(r.id)};display:inline-block;"></span>
            Sector ${r.name} \xB7 ${r.size} coupled residues
          </div>
          <span class="badge ${(r.pPerm??1)<=.05?"badge-pass":"badge-warn"}">
            C = ${f(r.coherence,3)} ${r.pPerm!=null?`(p=${E(r.pPerm)})`:""}
          </span>
        </div>
        <div class="guided-card-narrative">
          Co-selected macromolecular cluster sharing branch attention across <strong>${r.sharedTaxa}</strong> lineages (mean LRT = <span class="mono">${f(r.meanLrt,2)}</span>; null baseline <span class="mono">${f(r.nullMean,3)}</span>). Signature: <span class="mono">${v(r.parsSignature||r.sites.map(g=>"c."+g).join(", "))}</span>.
        </div>
        <div class="guided-card-meta">
          <span class="mono">Sites: ${r.sites.slice(0,10).join(", ")}${r.sites.length>10?"\u2026":""}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Visual Proof \u2192</span>
        </div>
      </article>`}).join("");return}if(c&&e.module==="phenotype"&&o&&!o.error&&o.sites.length>0){l("guided-list-heading").textContent=`PhyloWAS Convergent Sites (${o.description})`,l("guided-list-count").textContent=`${o.sigCount} FDR-sig \xB7 ${o.fgCount} fg / ${o.bgCount} bg`,i.innerHTML=o.sites.slice(0,24).map(r=>{let $=r.site===e.activeSite,y=r.qValue<=e.params.phenoAlpha;return`<article class="guided-card ${$?"active":""}" data-select-site="${r.site}">
        <div class="guided-card-head">
          <div class="guided-card-title">Codon ${r.site} \xB7 ${v(r.wtAa)}\u2192${v(r.derivedAa)}</div>
          <span class="badge ${y?"badge-pass":"badge-basal"}">${y?"\u2713":"\xB7"} \u03C1 = ${f(r.rho,3)} (q=${E(r.qValue)})</span>
        </div>
        <div class="guided-card-narrative">
          Derived residue <strong>${v(r.derivedAa)}</strong> occurs in <strong>${f(r.fgFreqPct,1)}%</strong> of foreground taxa vs. <strong>${f(r.bgFreqPct,1)}%</strong> of background lineages, with directional selection projection <span class="mono">\u03C1 = ${f(r.rho,3)}</span> and neural LRT = <span class="mono">${f(r.lrt,2)}</span>.
        </div>
        <div class="guided-card-meta">
          <span class="mono">Direction: ${r.direction} \xB7 Score: ${f(r.score,2)}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Proof \u2192</span>
        </div>
      </article>`}).join("");return}if(c&&e.module==="temporal"&&m&&!m.error&&m.sites.length>0){l("guided-list-heading").textContent=`Temporal Selection Waves (${m.tMin}\u2013${m.tMax})`,l("guided-list-count").textContent=`${m.nConfirmed} confirmed sweeps \xB7 ${m.nCandidates} candidates`,i.innerHTML=m.sites.slice(0,24).map(r=>{let $=r.site===e.activeSite,y=r.isConfirmed?"badge-pass":r.isCandidate?"badge-warn":"badge-basal";return`<article class="guided-card ${$?"active":""}" data-select-site="${r.site}">
        <div class="guided-card-head">
          <div class="guided-card-title">Codon ${r.site} \xB7 ${v(r.mutation)}</div>
          <span class="badge ${y}">${r.isConfirmed?"\u2713":"~"} ${v(r.classification)}</span>
        </div>
        <div class="guided-card-narrative">
          Selection velocity peaks at calendar year <strong>${r.peakTime}</strong> (fPCA shape gate <span class="mono">R\xB2 = ${f(r.r2Fpca,2)}</span>, date-shuffle <span class="mono">p_perm = ${E(r.pPerm)}</span>, static LRT = <span class="mono">${f(r.lrt,2)}</span>).
        </div>
        <div class="guided-card-meta">
          <span class="mono">Peak v_sel: ${r.peakIntensity.toExponential(2)} \xB7 AUC: ${r.auc.toExponential(2)}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Wave Curve \u2192</span>
        </div>
      </article>`}).join("");return}let d=Q(),u=e.filterFacet==="all"&&!e.searchQuery?d.filter(r=>r.verdict!=="INVARIABLE").slice(0,30):d.slice(0,30);if(l("guided-list-heading").textContent="Codon Selection & QC Verdicts (Top Ranked)",l("guided-list-count").textContent=`Showing ${u.length} of ${d.length} codons`,u.length===0){i.innerHTML='<div class="guided-card"><div class="guided-card-narrative">No codons match the active filter. Try resetting filters or switching preset to <strong>High-Sensitivity Screening</strong>.</div></div>';return}i.innerHTML=u.map(r=>{let $=r.site===e.activeSite,y=r.topTaxa?.[0],g="";return r.verdict==="SELECTED"?g=`Passed all 4 HyphAeon gates: neural LRT = <strong>${f(r.lrt,2)}</strong> (mixture p = ${E(r.pVal)}, BH FDR q = ${E(r.qVal)}) with clean QC spacing. Dominant signal driven by <strong>${v(y?.taxon||"multiple lineages")}</strong> (${v(y?.aa||r.consensusAa)}).`:r.verdict==="ARTIFACT"?g=`Elevated neural LRT (${f(r.lrt,2)}, p = ${E(r.pVal)}) but <strong>flagged by Gate 4 Alignment QC</strong>: sits inside hypergeometric patch QC#${r.patch?.id} (codons ${r.patch?.start}\u2013${r.patch?.end}, p_local = ${E(r.patch?.pLocal)}), indicative of a local frame/indel assembly artifact.`:r.verdict==="SUGGESTIVE"?g=`Nominally significant episodic selection (LRT = ${f(r.lrt,2)}, p = ${E(r.pVal)} \u2264 ${e.params.alphaMeme}) with clean QC, but BH FDR q = ${E(r.qVal)} exceeds the strict ${e.params.qFdr} cutoff.`:g=`Background neutral or purifying evolution (LRT = ${f(r.lrt,2)}, p = ${E(r.pVal)}) across ${r.distinctAas} observed amino acid states (H = ${f(r.entropy,2)} bits).`,`<article class="guided-card ${$?"active":""}" data-select-site="${r.site}">
      <div class="guided-card-head">
        <div class="guided-card-title">
          <span>${v(r.formula)}</span>
          ${r.sectorId?`<span class="badge badge-info">Sector S${r.sectorId}</span>`:""}
          ${r.changed?'<span class="badge badge-warn">\u0394 tuned</span>':""}
        </div>
        ${ve(r.verdict)}
      </div>
      <div class="guided-card-narrative">${g}</div>
      <div class="guided-card-meta">
        ${Re(r.gates)}
        <span style="color:var(--accent-primary);font-weight:600;">Inspect Visual Proof \u2192</span>
      </div>
    </article>`}).join("")}function Ie(t){let{summary:s,epistasis:a}=e.result,n=[{id:"all",label:"All",n:e.result.rows.length},{id:"SELECTED",label:"Selected \u2713",n:s.nSelected},{id:"SUGGESTIVE",label:"Suggestive ~",n:s.nSuggestive},{id:"ARTIFACT",label:"Artifact \u2717",n:s.nArtifact},{id:"SECTOR",label:"In Sector",n:e.result.rows.filter(o=>o.sectorId).length}];s.deltaChanged>0&&n.push({id:"CHANGED",label:"Changed \u0394",n:s.deltaChanged});for(let o of a.sectors.slice(0,3))n.push({id:`S:${o.id}`,label:o.name,n:o.size});t.innerHTML=n.map(o=>`<button class="filter-pill ${e.filterFacet===o.id?"active":""}" data-facet="${v(o.id)}" type="button">${v(o.label)} <span class="pill-n">${o.n}</span></button>`).join("")}function ne(){let{epistasis:t,phenotype:s,temporal:a,dmsRecords:n}=e.result;Ie(l("pro-filter-pills"));let o=l("module-context-banner");if(e.module==="epistasis")o.classList.remove("hidden"),o.innerHTML=`
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <strong>Epistatic Sectors (CESI):</strong>
        ${t.sectors.length>0?t.sectors.map(c=>`<button class="filter-pill ${e.filterFacet==="S:"+c.id?"active":""}" data-facet="S:${c.id}" type="button">
                      <span style="width:7px;height:7px;border-radius:99px;background:${W(c.id)};display:inline-block;"></span>
                      ${c.name} (${c.size} sites \xB7 C=${f(c.coherence,2)}${c.pPerm!=null?" \xB7 p="+E(c.pPerm):""})
                    </button>`).join(""):`<span class="mono" style="color:var(--text-muted);">No sectors \u2265 ${e.params.minCliqueSize} sites at C\u2265${e.params.minCoherence} (lower cos_min or CESI_min in ribbon)</span>`}
      </div>
      <span class="mono" style="color:var(--text-secondary);">${t.totalEdges} co-selection edges</span>
    `;else if(e.module==="dms")o.classList.remove("hidden"),o.innerHTML=`
      <div><strong>In Silico Digital DMS (ESSM):</strong> ${n.length} site${n.length===1?"":"s"} swept (19 AA substitutions/site via live ONNX WASM)</div>
      <div style="display:flex;gap:6px;">
        <button id="btn-dms-active" class="btn btn-sm" type="button">Sweep Active Codon c.${e.activeSite}</button>
        <button id="btn-dms-top8" class="btn btn-sm btn-primary" type="button">Sweep Top 8 Selected Codons</button>
      </div>
    `;else if(e.module==="phenotype"){o.classList.remove("hidden");let c=['<option value="">\u2014 Preset \u2014</option>'].concat(e.phenoPresets.map(d=>`<option value="${v(d)}" ${e.params.phenoPreset===d?"selected":""}>${v(d)}</option>`)).join("");o.innerHTML=`
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
        <strong>PhyloWAS / PARS:</strong>
        <select id="pheno-preset-sel" class="param-select">${c}</select>
        <input id="pheno-fg-input" class="param-input wide" type="text" placeholder="Foreground taxa (comma/regex)" value="${v(e.params.phenoForeground||"")}" />
        <button id="btn-run-pheno" class="btn btn-sm btn-primary" type="button">Compute PhyloWAS</button>
      </div>
      <span class="mono" style="color:var(--text-secondary);">
        ${s&&!s.error?`${s.fgCount} fg / ${s.bgCount} bg \xB7 \u03A8=${f(s.spectralEnergy,2)} \xB7 PARS ${v(s.parsSignature)}`:s?.error?`Note: ${v(s.error)}`:"Pick a preset or enter foreground taxa"}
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
    `):o.classList.add("hidden");let m=l("cohort-thead"),p=l("cohort-tbody"),x=e.filterFacet!=="all"||e.searchQuery.trim()?new Set(Q().map(c=>c.site)):null;if(e.module==="epistasis"&&t.edges.length>0&&e.filterFacet==="all"){m.innerHTML=`<tr>
      <th>Pair (Source \u2194 Target)</th>
      <th>Sector</th>
      <th class="num">CESI</th>
      <th class="num">Cosine</th>
      <th class="num">Shared</th>
      <th class="num">LRT_u / LRT_v</th>
      <th class="num">FDR q</th>
    </tr>`;let c=e.searchQuery.trim().toLowerCase(),d=c?t.edges.filter(u=>`${u.source} ${u.target} ${u.refU}${u.source} ${u.refV}${u.target}`.toLowerCase().includes(c)):t.edges;p.innerHTML=d.slice(0,250).map(u=>{let r=u.source===e.activeSite||u.target===e.activeSite,$=e.result.rows[u.source-1]?.sectorId;return`<tr class="${r?"selected":""}" data-site="${u.source}">
        <td class="mono"><strong>${v(u.refU)}${u.source}</strong> \u2194 <strong>${v(u.refV)}${u.target}</strong></td>
        <td>${$?`<span class="badge badge-info">S${$}</span>`:'<span class="mono" style="color:var(--text-muted)">\u2014</span>'}</td>
        <td class="num"><strong>${f(u.cesi,2)}</strong></td>
        <td class="num">${f(u.similarity,3)}</td>
        <td class="num">${u.sharedTaxa}</td>
        <td class="num">${f(u.lrtU,1)} / ${f(u.lrtV,1)}</td>
        <td class="num">${E(u.qFdr)}</td>
      </tr>`}).join("");return}if(e.module==="dms"&&n.length>0){m.innerHTML=`<tr>
      <th>Codon</th>
      <th>WT AA</th>
      <th class="num">Base LRT</th>
      <th class="num">Plasticity \u03A6</th>
      <th class="num">Mean \u0394LRT</th>
      <th class="num">Max \u0394LRT</th>
      <th class="num">Min \u0394LRT</th>
    </tr>`;let c=x?n.filter(d=>x.has(d.site)):n;p.innerHTML=c.map(d=>`<tr class="${d.site===e.activeSite?"selected":""}" data-site="${d.site}">
        <td class="mono"><strong>c.${d.site}</strong></td>
        <td class="mono">${v(d.wt_aa)}</td>
        <td class="num">${f(d.baseline_lrt,2)}</td>
        <td class="num"><strong>${f(d.intrinsic_plasticity,3)}</strong></td>
        <td class="num">${f(d.mean_delta_lrt,3)}</td>
        <td class="num" style="color:var(--pass-ink)">+${f(d.max_delta_lrt,2)}</td>
        <td class="num" style="color:var(--fail-ink)">${f(d.min_delta_lrt,2)}</td>
      </tr>`).join("");return}if(e.module==="phenotype"&&s&&!s.error&&s.sites.length>0){m.innerHTML=`<tr>
      <th>Codon</th>
      <th>Shift</th>
      <th>Verdict</th>
      <th class="num"><span style="text-transform:none;">\u03C1</span> Assoc</th>
      <th class="num">FG %</th>
      <th class="num">BG %</th>
      <th class="num">LRT</th>
      <th class="num">FDR q</th>
    </tr>`;let c=x?s.sites.filter(d=>x.has(d.site)):s.sites;p.innerHTML=c.slice(0,250).map(d=>{let u=d.site===e.activeSite,r=d.qValue<=e.params.phenoAlpha;return`<tr class="${u?"selected":""}" data-site="${d.site}">
        <td class="mono"><strong>c.${d.site}</strong></td>
        <td class="mono">${v(d.wtAa)}\u2192${v(d.derivedAa)}</td>
        <td><span class="badge ${r?"badge-pass":"badge-basal"}">${r?"\u2713 PHENO":"\xB7 BG"}</span></td>
        <td class="num" style="color:${d.rho>=0?"var(--pass-ink)":"var(--accent-primary)"}">${f(d.rho,3)}</td>
        <td class="num">${f(d.fgFreqPct,1)}%</td>
        <td class="num">${f(d.bgFreqPct,1)}%</td>
        <td class="num">${f(d.lrt,2)}</td>
        <td class="num">${E(d.qValue)}</td>
      </tr>`}).join("");return}if(e.module==="temporal"&&a&&!a.error&&a.sites.length>0){m.innerHTML=`<tr>
      <th>Codon</th>
      <th>Mutation</th>
      <th>Temporal Class</th>
      <th class="num">Peak Yr</th>
      <th class="num">R\xB2 fPCA</th>
      <th class="num">p_perm</th>
      <th class="num">Static LRT</th>
    </tr>`;let c=x?a.sites.filter(d=>x.has(d.site)):a.sites;p.innerHTML=c.slice(0,250).map(d=>{let u=d.site===e.activeSite,r=d.isConfirmed?"badge-pass":d.isCandidate?"badge-warn":"badge-basal";return`<tr class="${u?"selected":""}" data-site="${d.site}">
        <td class="mono"><strong>c.${d.site}</strong></td>
        <td class="mono">${v(d.mutation)}</td>
        <td><span class="badge ${r}">${d.isConfirmed?"\u2713":"~"} ${v(d.classification)}</span></td>
        <td class="num"><strong>${d.peakTime}</strong></td>
        <td class="num">${f(d.r2Fpca,2)}</td>
        <td class="num">${E(d.pPerm)}</td>
        <td class="num">${f(d.lrt,2)}</td>
      </tr>`}).join("");return}let b=c=>e.sortCol===c?e.sortDir==="asc"?" \u25B2":" \u25BC":"";m.innerHTML=`<tr>
    <th data-sort="site">Codon${b("site")}</th>
    <th data-sort="verdict">Verdict${b("verdict")}</th>
    <th>Canonical Call</th>
    <th>Evidence</th>
    <th>4-Gate Strip</th>
    <th class="num" data-sort="lrt">LRT${b("lrt")}</th>
    <th class="num" data-sort="pVal">p-val${b("pVal")}</th>
    <th class="num" data-sort="qVal">FDR q${b("qVal")}</th>
    <th class="num" data-sort="attn">Conc${b("attn")}</th>
  </tr>`;let F=Q(),i=10;for(let c of e.result.rows)c.lrt>i&&(i=c.lrt);p.innerHTML=F.map(c=>`<tr class="${`${c.site===e.activeSite?"selected":""} ${c.changed?"changed-row":""}`.trim()}" data-site="${c.site}">
        <td class="mono"><strong>c.${c.site}</strong>${c.sectorId?` <span style="color:${W(c.sectorId)};font-weight:700;">S${c.sectorId}</span>`:""}</td>
        <td>${ve(c.verdict)}</td>
        <td><span class="copy-formula" data-copy="${v(c.formula)}" title="Click to copy canonical formula">${v(c.formula)}</span></td>
        <td>${Se(c,i)}</td>
        <td>${Re(c.gates)}</td>
        <td class="num"><strong>${f(c.lrt,2)}</strong></td>
        <td class="num">${E(c.pVal)}</td>
        <td class="num">${E(c.qVal)}</td>
        <td class="num">${f(c.attnConcentration,2)}</td>
      </tr>`).join("")}function ie(t){if(!t||!e.result)return;let s=e.result.rows,a=s[Math.max(0,Math.min(s.length-1,e.activeSite-1))];if(!a)return;let{params:n,dmsRecords:o,cfRecords:m}=e.result,p=o.find(g=>g.site===a.site)||null,x=m[String(a.site)]||m[a.site]||null,{svgHtml:b,layout:F}=Ce({result:e.result,activeSite:a.site,module:e.module});e.trackLayout=F;let i=`${a.distinctAas} AA state${a.distinctAas===1?"":"s"}, ${a.nonConsCount} non-consensus taxa (req \u2265 2 AA states)`,c=`LRT = ${f(a.lrt,3)} (req \u2265 ${n.lrtMin}), MEME mixture p = ${E(a.pVal)} (req \u2264 ${n.alphaMeme})`,d=`BH FDR q = ${E(a.qVal)} (cutoff \u2264 ${n.qFdr}) across ${e.result.meta.variableSites} variable codons`,u=a.patch?`Confirmed OCI artifact QC#${a.patch.id} (codons ${a.patch.start}\u2013${a.patch.end}, OCI=${a.patch.oci}, run=${a.patch.topRun}, taxon=${a.patch.topTaxon||"outlier"}, p_local=${E(a.patch.pLocal)})`:`Clean of single-taxon OCI artifact patches (p_local > ${n.patchPThresh} or low OCI)`,r=(e.result.epistasis?.edges||[]).filter(g=>g.source===a.site||g.target===a.site).slice(0,5),$="";if(p&&p.mutant_deltas){let g=Object.entries(p.mutant_deltas).sort((T,w)=>w[1]-T[1]);$=`
      <div class="inspector-section-title">
        <span>In Silico Digital DMS (ESSM \xB7 19 AA Substitutions at c.${a.site} ${v(p.wt_aa)})</span>
        <span class="mono">\u03A6=${f(p.intrinsic_plasticity,3)} \xB7 mean \u0394=${f(p.mean_delta_lrt,2)}</span>
      </div>
      <div class="dms-grid">
        ${g.map(([T,w])=>{let D=w>=.5,H=w<=-.5;return`<div class="dms-cell" style="background:${D?"var(--pass-bg)":H?"var(--fail-bg)":"var(--bg-canvas)"};border-color:${D?"var(--pass-border)":H?"var(--fail-border)":"var(--border-hairline)"};color:${D?"var(--pass-ink)":H?"var(--fail-ink)":"var(--text-secondary)"};" title="${v(p.wt_aa)}${a.site}${v(T)}: \u0394LRT = ${f(w,3)}">
              <div class="dms-cell-aa">${v(T)}</div>
              <div class="dms-cell-val">${w>=0?"+":""}${f(w,1)}</div>
            </div>`}).join("")}
      </div>
    `}let y="";if(x&&Array.isArray(x.driving_species)){let g=x.when_selection_occurred?.evolutionary_epoch||"\u2014",T=x.when_selection_occurred?.mode_of_adaptation||"\u2014";y=`
      <div class="inspector-section-title">
        <span>Counterfactual Leave-One-Out Attribution (c.${a.site})</span>
        <span class="mono">${v(g)}</span>
      </div>
      <div style="padding:6px 12px;font-size:11.5px;color:var(--text-secondary);border-bottom:1px solid var(--border-hairline);">
        Adaptive regime: <strong>${v(T)}</strong> \xB7 Weighted patristic depth ratio = <span class="mono">${f(x.when_selection_occurred?.tree_depth_ratio,3)}</span>
      </div>
      <table class="mini-table">
        <thead><tr><th>Taxon</th><th>AA</th><th class="num">\u0394LRT (Masked)</th><th class="num">% Signal</th></tr></thead>
        <tbody>
          ${x.driving_species.slice(0,6).map(w=>`<tr>
                <td class="mono">${v(w.taxon||w.species)}</td>
                <td class="mono">${v(w.aa||w.derived_aa||"-")}</td>
                <td class="num" style="color:${w.delta_lrt>0?"var(--pass-ink)":"var(--text-muted)"}">${w.delta_lrt>0?"+":""}${f(w.delta_lrt,3)}</td>
                <td class="num">${f(w.pct_signal_explained,1)}%</td>
              </tr>`).join("")}
        </tbody>
      </table>
    `}t.innerHTML=`
    <div class="inspector-card">
      <div class="inspector-head">
        <div class="inspector-title">
          <span class="mono">${v(a.formula)}</span>
          ${ve(a.verdict)}
          ${a.sectorId?`<span class="badge badge-info">Sector S${a.sectorId}</span>`:""}
          ${a.changed?`<span class="badge badge-warn">\u0394 tuned (was ${a.defaultVerdict})</span>`:""}
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button id="btn-inspect-dms" class="btn btn-sm" type="button" title="Run 19-mutant in silico Deep Mutational Scanning via ONNX WASM">
            ${p?"\u2713 DMS Cached":"Run Digital DMS"}
          </button>
          <button id="btn-inspect-cf" class="btn btn-sm" type="button" title="Run taxon-masking counterfactual leave-one-out attribution via ONNX WASM">
            ${x?"\u2713 Counterfactual Cached":"Audit Taxa (CF)"}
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
          <span class="scorecard-math">${i}</span>
          <span class="badge ${a.gates.g1?"badge-pass":"badge-basal"}">${a.gates.g1?"PASS \u2713":"INV \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G2 \xB7 Episodic Selection</span>
          <span class="scorecard-math">${c}</span>
          <span class="badge ${a.gates.g2?"badge-pass":"badge-basal"}">${a.gates.g2?"PASS \u2713":"FAIL \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G3 \xB7 Multiple Testing</span>
          <span class="scorecard-math">${d}</span>
          <span class="badge ${a.gates.g3?"badge-pass":a.gates.g2?"badge-warn":"badge-basal"}">${a.gates.g3?"PASS \u2713":a.gates.g2?"WARN ~":"FAIL \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G4 \xB7 Artifact Patch QC</span>
          <span class="scorecard-math">${u}</span>
          <span class="badge ${a.gates.g4?"badge-pass":"badge-fail"}">${a.gates.g4?"PASS \u2713":"FAIL \u2717"}</span>
        </div>
      </div>
    </div>

    <!-- 2. Coordinate-Aligned 4-Track Visual Evidence Canvas -->
    <div class="inspector-card">
      <div class="coord-readout" id="coord-readout">
        <span>Coord: <strong>c.${a.site}</strong></span>
        <span>AA: <strong>${v(a.consensusAa)}</strong> (${a.distinctAas} states)</span>
        <span>LRT: <strong>${f(a.lrt,2)}</strong></span>
        <span>p: <strong>${E(a.pVal)}</strong></span>
        <span>q: <strong>${E(a.qVal)}</strong></span>
        <span>Sector: <strong>${a.sectorId?"S"+a.sectorId:"\u2014"}</strong></span>
        <span>Attn Conc: <strong>${f(a.attnConcentration,3)}</strong></span>
      </div>
      <div class="tracks-wrap">${b}</div>
    </div>

    <!-- 3. Driving Lineages, Co-Selection Partners, Digital DMS & Counterfactual Proof -->
    <div class="inspector-card">
      ${$}
      ${y}
      <div class="inspector-section-title">
        <span>Top Attention-Attributed Taxa at Codon ${a.site}</span>
        <span class="mono">Root Attention Weight \xB7 State</span>
      </div>
      <table class="mini-table">
        <thead>
          <tr><th>Taxon</th><th>Codon / AA</th><th>State</th><th class="num">Root Attention</th></tr>
        </thead>
        <tbody>
          ${(a.topTaxa||[]).slice(0,6).map(g=>`<tr>
                <td class="mono" style="max-width:190px;overflow:hidden;text-overflow:ellipsis;" title="${v(g.taxon)}">${v(g.taxon)}</td>
                <td class="mono">${v(g.codon)} / <strong>${v(g.aa)}</strong></td>
                <td><span class="badge ${g.isNonCons?"badge-warn":"badge-basal"}">${g.isNonCons?"DERIVED":"CONSENSUS"}</span></td>
                <td class="num">${f(g.attn,5)}</td>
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
                ${r.map(g=>{let T=g.source===a.site?g.target:g.source,w=g.source===a.site?g.refV:g.refU;return`<tr style="cursor:pointer;" data-jump-site="${T}">
                      <td class="mono" style="color:var(--accent-primary);font-weight:600;">c.${T} (${v(w)}) \u2192</td>
                      <td class="num"><strong>${f(g.cesi,2)}</strong></td>
                      <td class="num">${f(g.similarity,3)}</td>
                      <td class="num">${g.sharedTaxa}</td>
                      <td class="num">${E(g.qFdr)}</td>
                    </tr>`}).join("")}
              </tbody>
            </table>`:""}
    </div>
  `,Qe(t)}function Qe(t){let s=t.querySelector("#inspector-tracks-svg"),a=t.querySelector("#track-crosshair"),n=t.querySelector("#coord-readout");if(!s||!a||!n||!e.trackLayout||!e.result)return;let{W:o,padL:m,plotW:p,L:x}=e.trackLayout;function b(i){let c=s.getBoundingClientRect(),d=(i-c.left)/Math.max(1,c.width)*o,u=Math.max(0,Math.min(1,(d-m)/p)),r=Math.max(1,Math.min(x,Math.round(u*(x-1)+1))),$=m+(r-.5)/Math.max(1,x)*p;return{site1:r,snappedX:$}}function F(i){let c=e.result.rows[i-1];c&&(n.innerHTML=`
      <span>Coord: <strong>c.${c.site}</strong></span>
      <span>AA: <strong>${v(c.consensusAa)}</strong> (${c.distinctAas} states)</span>
      <span>LRT: <strong>${f(c.lrt,2)}</strong></span>
      <span>p: <strong>${E(c.pVal)}</strong></span>
      <span>q: <strong>${E(c.qVal)}</strong></span>
      <span>Sector: <strong>${c.sectorId?"S"+c.sectorId:"\u2014"}</strong></span>
      <span>Attn Conc: <strong>${f(c.attnConcentration,3)}</strong></span>
    `)}s.addEventListener("mousemove",i=>{let{site1:c,snappedX:d}=b(i.clientX);a.setAttribute("x1",d.toFixed(1)),a.setAttribute("x2",d.toFixed(1)),a.setAttribute("opacity","0.85"),F(c)}),s.addEventListener("mouseleave",()=>{a.setAttribute("opacity","0"),F(e.activeSite)}),s.addEventListener("click",i=>{let{site1:c}=b(i.clientX);z(c,!0)})}function z(t,s=!1){if(!e.result)return;let a=Math.max(1,Math.min(e.result.rows.length,Number(t)||1));e.activeSite=a,e.mode==="pro"?(document.querySelectorAll("#cohort-tbody tr").forEach(n=>{let o=Number(n.dataset.site)===a;n.classList.toggle("selected",o),o&&s&&n.scrollIntoView({block:"nearest"})}),ie(l("pro-inspector-slot"))):(document.querySelectorAll(".guided-card[data-select-site]").forEach(n=>{n.classList.toggle("active",Number(n.dataset.selectSite)===a)}),ie(l("guided-inspector-slot")))}function Ee(t){if(!e.result)return;let s=Array.from(document.querySelectorAll("#cohort-tbody tr[data-site]"));if(e.mode==="pro"&&s.length>0){let a=s.map(o=>Number(o.dataset.site)),n=a.indexOf(e.activeSite);n===-1?n=0:n=Math.max(0,Math.min(a.length-1,n+t)),z(a[n],!0)}else{let a=Q();if(a.length===0)return;let n=a.findIndex(o=>o.site===e.activeSite);n===-1?n=0:n=Math.max(0,Math.min(a.length-1,n+t)),z(a[n].site,!0)}}async function he(t){if(!(!e.result||e.busy)){P(!0,`Running Digital DMS (19 AA mutants \xD7 ${t.length} site${t.length===1?"":"s"})...`);try{let s=await te("run_dms",{sites:t});e.result.dmsRecords=s.dmsRecords;for(let a of s.dmsRecords){let n=e.result.rows[a.site-1];n&&(n.hasDms=!0)}P(!1),q(),k(`Digital DMS complete for ${t.length} codon${t.length===1?"":"s"}`)}catch(s){P(!1),k(`DMS error: ${s.message}`)}}}async function Je(t){if(!(!e.result||e.busy)){P(!0,`Running taxon counterfactual attribution at codon ${t}...`);try{let s=await te("audit_site",{site:t});e.result.cfRecords[String(t)]=s.record;let a=e.result.rows[t-1];a&&(a.hasCf=!0),P(!1),q(),k(`Counterfactual attribution complete for c.${t}`)}catch(s){P(!1),k(`Counterfactual error: ${s.message}`)}}}function fe(t,s,a){let n=new Blob([s],{type:a}),o=URL.createObjectURL(n),m=document.createElement("a");m.href=o,m.download=t,document.body.appendChild(m),m.click(),m.remove(),setTimeout(()=>URL.revokeObjectURL(o),1e3)}function Fe(t,s){if(!e.result)return;let a=Q(),o=[["site","verdict","changed_vs_default","consensus_aa","distinct_aas","lrt","p_value","q_value","attn_concentration","sector_id","qc_patch","formula"].join(t)];for(let p of a)o.push([p.site,p.verdict,p.changed?1:0,p.consensusAa,p.distinctAas,p.lrt,p.pVal,p.qVal,p.attnConcentration,p.sectorId??"",p.patch?`QC#${p.patch.id}`:"",`"${p.formula}"`].join(t));let m=(e.result.meta.alignmentName||"hyphaeon").replace(/\.[^.]+$/,"");fe(`${m}_hyphaeon_cohort.${s}`,o.join(`
`)+`
`,t==="	"?"text/tab-separated-values":"text/csv"),k(`Exported ${a.length} rows as .${s}`)}function Ke(t){if(!e.result)return;let s=(e.result.meta.alignmentName||"hyphaeon").replace(/\.[^.]+$/,"");if(t==="tsv")return Fe("	","tsv");if(t==="csv")return Fe(",","csv");if(t==="json"){fe(`${s}_hyphaeon_session.json`,JSON.stringify(e.result,null,2),"application/json"),k("Exported complete JSON session record");return}if(t==="svg"){let a=document.querySelector("#inspector-tracks-svg");if(!a)return k("No Inspector SVG active");let n=`<?xml version="1.0" encoding="UTF-8"?>
${a.outerHTML}`;fe(`${s}_codon${e.activeSite}_tracks.svg`,n,"image/svg+xml"),k(`Exported vector SVG for codon c.${e.activeSite}`);return}if(t==="cli"){let a=ue({module:e.module,meta:e.result.meta,params:e.params});navigator.clipboard?.writeText(a).then(()=>k("Copied reproducible hyphaeon CLI command"),()=>k(a))}}function ke(){if(!e.result)return;let t=e.result.rows[e.activeSite-1];if(!t)return;let s=JSON.stringify({site:t.site,formula:t.formula,verdict:t.verdict,lrt:t.lrt,p_value:t.pVal,q_value:t.qVal,gates:t.gates,sector:t.sectorId?`S${t.sectorId}`:null});navigator.clipboard?.writeText(s).then(()=>k(`Copied ${t.formula} (${t.verdict})`),()=>k(`Active: ${t.formula}`))}function Xe(){let t=l("pack-select");t.innerHTML=N.map(i=>`<option value="${v(i.id)}">${v(i.name)}</option>`).join(""),t.addEventListener("change",()=>Pe(t.value)),l("btn-mode-guided").addEventListener("click",()=>Y("guided")),l("btn-mode-pro").addEventListener("click",()=>Y("pro")),document.querySelectorAll(".module-tab").forEach(i=>{i.addEventListener("click",()=>Ue(i.dataset.module))}),l("btn-toggle-advanced").addEventListener("click",()=>{e.advancedOpen=!e.advancedOpen,document.body.classList.toggle("show-advanced",e.advancedOpen),l("btn-toggle-advanced").textContent=e.advancedOpen?"Advanced Parameters \u25B4":"Advanced Parameters \u25BE"}),l("param-model").addEventListener("change",()=>{let i=l("param-model").value;i===e.modelVariant||!e.cachedAlignmentText||(e.modelVariant=i,ee({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:i,maxSpecies:e.maxSpecies,params:e.params}))}),l("param-maxspecies").addEventListener("change",()=>{let i=Number(l("param-maxspecies").value)||256;i===e.maxSpecies||!e.cachedAlignmentText||(e.maxSpecies=i,B(),ee({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:e.modelVariant,maxSpecies:i,params:e.params}))});for(let i of Ne){let c=l(i.id);c&&c.addEventListener("input",()=>{let d=i.parse(c.value);Number.isFinite(d)&&(e.params[i.key]=d,e.activePreset="",B(),Z())})}document.addEventListener("click",i=>{let c=i.target.closest("[data-preset]");if(c){je(c.dataset.preset);return}let d=i.target.closest("[data-facet]");if(d){e.filterFacet=d.dataset.facet;let T=Q();T.length>0&&!T.some(w=>w.site===e.activeSite)&&(e.activeSite=T[0].site),q();return}let u=i.target.closest("th[data-sort]");if(u){let T=u.dataset.sort;e.sortCol===T?e.sortDir=e.sortDir==="asc"?"desc":"asc":(e.sortCol=T,e.sortDir=T==="site"||T==="pVal"||T==="qVal"?"asc":"desc"),ne();return}let r=i.target.closest(".copy-formula[data-copy]");if(r){i.stopPropagation(),navigator.clipboard?.writeText(r.dataset.copy).catch(()=>{}),k(`Copied ${r.dataset.copy}`);return}let $=i.target.closest("#cohort-tbody tr[data-site]");if($){z(Number($.dataset.site),!1);return}let y=i.target.closest(".guided-card[data-select-site]");if(y){z(Number(y.dataset.selectSite),!1);return}let g=i.target.closest("tr[data-jump-site]");if(g){z(Number(g.dataset.jumpSite),!0);return}if(i.target.closest("#btn-inspect-dms")){he([e.activeSite]);return}if(i.target.closest("#btn-inspect-cf")){Je(e.activeSite);return}if(i.target.closest("#btn-inspect-copy")){ke();return}if(i.target.closest("#btn-dms-active")){he([e.activeSite]);return}if(i.target.closest("#btn-dms-top8")){let T=[...e.result.rows].filter(w=>!w.gates||w.gates.g1).sort((w,D)=>D.lrt-w.lrt).slice(0,8).map(w=>w.site);he(T);return}if(i.target.closest("#btn-run-pheno")){e.params.phenoPreset=l("pheno-preset-sel")?.value||"",e.params.phenoForeground=l("pheno-fg-input")?.value?.trim()||"",Z();return}if(i.target.closest("#btn-run-temp")){e.params.temporalSweepMode=l("temp-mode-sel")?.value||"auto",e.params.temporalBandwidth=Number(l("temp-bw-in")?.value||0),Z();return}i.target.closest(".dropdown")||(l("export-dropdown").classList.add("hidden"),l("btn-export-menu").setAttribute("aria-expanded","false"))}),l("delta-pill").addEventListener("click",()=>{!e.result||!e.result.summary.deltaChanged||(e.filterFacet=e.filterFacet==="CHANGED"?"all":"CHANGED",q())}),l("btn-reset-params").addEventListener("click",Ae),l("pro-search").addEventListener("input",i=>{e.searchQuery=i.target.value,ne()}),l("btn-export-menu").addEventListener("click",()=>{let c=l("export-dropdown").classList.toggle("hidden");l("btn-export-menu").setAttribute("aria-expanded",String(!c))}),document.querySelectorAll("[data-export]").forEach(i=>{i.addEventListener("click",()=>{l("export-dropdown").classList.add("hidden"),Ke(i.dataset.export)})});let s=(i,c="")=>{let d=l("upload-url-status");if(d){if(!i){d.classList.add("hidden"),d.textContent="",d.className="url-status hidden";return}d.textContent=i,d.className=`url-status ${c}`.trim()}},a=i=>{let c=(i||"").trim();if(!c)return null;let d=new URL(c,window.location.href);if(d.protocol!=="http:"&&d.protocol!=="https:")throw new Error(`Unsupported URL protocol "${d.protocol}" (use http:// or https://)`);if(d.hostname==="github.com"){let u=d.pathname.match(/^\/([^/]+)\/([^/]+)\/blob\/(.+)$/);if(u)return`https://raw.githubusercontent.com/${u[1]}/${u[2]}/${u[3]}`}return d.href},n=(i,c)=>{try{let u=new URL(i).pathname.split("/").filter(Boolean).pop();return u?decodeURIComponent(u):c}catch{return c}},o=async()=>{let i=l("upload-fasta-url")?.value.trim()||"",c=l("upload-tree-url")?.value.trim()||"";if(!i&&!c)return s("Enter an Alignment URL (and optional Tree URL) to fetch.","err"),!1;let d=l("btn-fetch-urls");d&&(d.disabled=!0),s("Fetching remote file(s)...");try{let u=[];if(i){let r=a(i),$=await fetch(r);if(!$.ok)throw new Error(`Alignment HTTP ${$.status} (${$.statusText||"failed"})`);let y=await $.text();if(!y.trim())throw new Error("Fetched alignment file is empty");l("upload-fasta").value=y;let g=n(r,"remote.fasta");e.cachedAlignmentName=g,u.push(`${g} (${(y.length/1024).toFixed(1)} KB)`)}if(c){let r=a(c),$=await fetch(r);if(!$.ok)throw new Error(`Tree HTTP ${$.status} (${$.statusText||"failed"})`);let y=await $.text();l("upload-tree").value=y;let g=n(r,"remote.nwk");e.cachedTreeName=g,u.push(`${g} (${(y.length/1024).toFixed(1)} KB)`)}return s(`\u2713 Fetched ${u.join(" + ")}`,"ok"),k(`Fetched ${u.join(" + ")}`),!0}catch(u){let r=u?.name==="TypeError"?"Fetch blocked (CORS or network error). Ensure the server allows cross-origin reads, or use a GitHub raw / Zenodo URL.":`Fetch failed: ${u?.message||String(u)}`;return s(r,"err"),k(r),!1}finally{d&&(d.disabled=!1)}},m=()=>{s(""),l("upload-modal").classList.remove("hidden")},p=()=>l("upload-modal").classList.add("hidden");l("btn-upload").addEventListener("click",m),l("btn-close-upload").addEventListener("click",p),l("btn-cancel-upload").addEventListener("click",p),l("btn-fetch-urls")?.addEventListener("click",()=>{o()});for(let i of["upload-fasta-url","upload-tree-url"])l(i)?.addEventListener("keydown",c=>{c.key==="Enter"&&(c.preventDefault(),o())});let x=l("dropzone"),b=l("file-input");x.addEventListener("click",()=>b.click()),x.addEventListener("dragover",i=>{i.preventDefault(),x.classList.add("dragover")}),x.addEventListener("dragleave",()=>x.classList.remove("dragover")),x.addEventListener("drop",i=>{i.preventDefault(),x.classList.remove("dragover"),Me(i.dataTransfer.files)}),b.addEventListener("change",()=>Me(b.files)),l("btn-run-upload").addEventListener("click",async()=>{let i=l("upload-fasta").value.trim(),c=!!l("upload-fasta-url")?.value.trim(),d=!!l("upload-tree-url")?.value.trim();if(!i&&c||d&&!l("upload-tree").value.trim()){if(!await o())return;i=l("upload-fasta").value.trim()}if(!i)return k("Please paste, drop, or fetch a codon FASTA alignment URL");let u=l("upload-tree").value.trim()||null,r=l("upload-fg").value.trim(),$=l("upload-model").value,y=Number(l("upload-maxspecies")?.value)||e.maxSpecies;p(),e.packId="custom",e.modelVariant=$,e.maxSpecies=y,B(),e.cachedAlignmentText=i,e.cachedTreeText=u,e.cachedAlignmentName=e.cachedAlignmentName||"custom.fasta",e.cachedTreeName=u?e.cachedTreeName||"custom.nwk":null,e.params={...e.params,phenoForeground:r,phenoPreset:""},ee({packId:"custom",alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:i,treeText:u,modelVariant:$,maxSpecies:y,params:e.params})});let F=()=>{let i=l("shortcuts-modal");i.classList.contains("hidden")&&e.result&&(l("modal-cli-preview").textContent=ue({module:e.module,meta:e.result.meta,params:e.params})),i.classList.toggle("hidden")};l("btn-shortcuts").addEventListener("click",F),l("btn-close-shortcuts").addEventListener("click",()=>l("shortcuts-modal").classList.add("hidden")),window.addEventListener("keydown",i=>{let c=i.target?.tagName,d=c==="INPUT"||c==="TEXTAREA"||c==="SELECT";if(i.key==="Escape"){l("upload-modal").classList.add("hidden"),l("shortcuts-modal").classList.add("hidden"),l("export-dropdown").classList.add("hidden"),d&&(i.target===l("pro-search")&&(l("pro-search").value="",e.searchQuery="",ne()),i.target.blur());return}d||i.metaKey||i.ctrlKey||i.altKey||(i.key==="m"||i.key==="M"?(i.preventDefault(),Y(e.mode==="guided"?"pro":"guided")):i.key==="j"||i.key==="ArrowDown"?(i.preventDefault(),Ee(1)):i.key==="k"||i.key==="ArrowUp"?(i.preventDefault(),Ee(-1)):i.key==="/"?(i.preventDefault(),e.mode!=="pro"&&Y("pro"),l("pro-search").focus(),l("pro-search").select()):i.key==="r"||i.key==="R"?(i.preventDefault(),Ae()):i.key==="c"||i.key==="C"?(i.preventDefault(),ke()):i.key==="?"&&(i.preventDefault(),F()))})}async function Me(t){for(let s of Array.from(t||[])){let a=await s.text(),n=s.name.toLowerCase();n.endsWith(".nwk")||n.endsWith(".tree")||n.endsWith(".tre")?(l("upload-tree").value=a,e.cachedTreeName=s.name,k(`Loaded tree: ${s.name}`)):(l("upload-fasta").value=a,e.cachedAlignmentName=s.name,k(`Loaded alignment: ${s.name}`))}}async function Ye(){Xe(),Y(qe(),!1);try{let t=await te("init");e.manifest=t.manifest,e.phenoPresets=t.presets||[];let s=new URL(window.location.href).searchParams.get("pack"),a=N.some(n=>n.id===s)?s:N[0].id;await Pe(a)}catch(t){P(!1),k(`Init failed: ${t.message}`)}}Ye();
