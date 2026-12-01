var P=[{id:"bat_oas1",name:"Bat OAS1 (Innate Immunity)",shortName:"Bat OAS1",category:"Selection & Epistasis",organism:"Chiroptera (12 taxa \xB7 346 codons)",description:"Antiviral 2'-5'-oligoadenylate synthetase 1 across bat lineages. Rapid benchmark for episodic positive selection (MEME), omnibus gene testing (BUSTED), and branch co-selection.",fastaUrl:"./examples/bat_oas1.fasta",treeUrl:"./examples/bat_oas1.nwk",alignmentFile:"bat_oas1.fasta",treeFile:"bat_oas1.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"smc6",name:"Mammalian Smc6 (Antiviral Restriction)",shortName:"Smc6",category:"Selection & Epistasis",organism:"Primates / Mammals (21 taxa \xB7 1,093 codons)",description:"Structural Maintenance of Chromosomes 6 targeted by hepatitis B virus HBx. Classic positive-selection arms-race benchmark across deep mammalian time.",fastaUrl:"./examples/Smc6.fasta",treeUrl:"./examples/Smc6.nwk",alignmentFile:"Smc6.fasta",treeFile:"Smc6.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"camelid",name:"Camelid VHH (Nanobody Domain)",shortName:"Camelid VHH",category:"Selection & QC",organism:"Camelidae (212 codons)",description:"Heavy-chain-only antibody variable domain exhibiting intense diversifying selection concentrated across complementarity-determining regions (CDRs).",fastaUrl:"./examples/camelid.fasta",treeUrl:"./examples/camelid.nwk",alignmentFile:"camelid.fasta",treeFile:"camelid.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"hiv1_rt",name:"HIV-1 RT (Drug Resistance Epistasis)",shortName:"HIV-1 RT",category:"Epistasis & Digital DMS",organism:"HIV-1 Subtype B (256 taxa \xB7 335 codons)",description:"Antiretroviral-treated HIV-1 Reverse Transcriptase. Unsupervised isolation of the Q151M multi-drug resistance complex (F116\u2194Q151) and antagonistic TAM-1 vs. TAM-2 pathways.",fastaUrl:"./examples/HIV1_RT.fasta",treeUrl:"./examples/HIV1_RT.nwk",alignmentFile:"HIV1_RT.fasta",treeFile:"HIV1_RT.nwk",modelVariant:"general",defaultModule:"epistasis",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"rho_marine",name:"Rhodopsin (Marine Diving PhyloWAS)",shortName:"Rhodopsin PhyloWAS",category:"Phenotype (TN93 Tree-Free)",organism:"Mammalia \xB7 Tree-Free veg/tn93 WASM",description:"Convergent spectral tuning in marine diving mammals (cetaceans & pinnipeds). Runs tree-free via compiled veg/tn93 WASM distances and PhyloWAS/PARS directional projection.",fastaUrl:"./examples/RHO.fasta",treeUrl:null,alignmentFile:"RHO.fasta",treeFile:null,modelVariant:"general",defaultModule:"phenotype",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:500,phenoForeground:"turTru,balMus,balPhys,orcOrc,delDelp,phyCat,phoVit,halGryp,mirLeo,zalCali,odoRos",phenoAlpha:.05,phenoPermulations:0}},{id:"h5n1_ha",name:"Avian Influenza H5N1 HA (Temporal Waves)",shortName:"H5N1 HA Temporal",category:"Temporal Surveillance",organism:"Influenza A H5N1 (97 dated taxa \xB7 566 codons)",description:"Longitudinal H5N1 hemagglutinin surveillance alignment with calendar-dated headers. Computes continuous directional selection velocity waves, fPCA shape gates, and date-shuffle nulls.",fastaUrl:"./examples/H5N1_HA_geo.fasta",treeUrl:"./examples/H5N1_HA.nwk",alignmentFile:"H5N1_HA_geo.fasta",treeFile:"H5N1_HA.nwk",modelVariant:"general",defaultModule:"temporal",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:500,temporalSweepMode:"auto",temporalBandwidth:0,temporalPermAlpha:.05,temporalMinR2:.35,temporalPerms:200}}],et=[{id:"balanced",name:"Default Balanced",hint:"Standard MEME \u03B1=0.05, FDR q\u22640.10, CESI\u22652.0, QC patch p\u22640.01",params:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5}},{id:"stringent",name:"Stringent Curation",hint:"High-specificity reference calls: \u03B1=0.01, q\u22640.05, LRT\u22656.0, CESI\u22653.5",params:{alphaMeme:.01,qFdr:.05,lrtMin:6,patchPThresh:.05,minSim:.4,minCesi:3.5,maxEdgeFdr:.01,minCoherence:.6}},{id:"sensitive",name:"High-Sensitivity Screening",hint:"Exploratory / low-divergence screen: \u03B1=0.10, q\u22640.20, LRT\u22651.5, CESI\u22651.5",params:{alphaMeme:.1,qFdr:.2,lrtMin:1.5,patchPThresh:.001,minSim:.25,minCesi:1.5,maxEdgeFdr:.1,minCoherence:.4}}];function mt({module:e,meta:n,params:a}){let i=n?.alignmentName||"alignment.fasta",o=n?.treeName?` -t ${n.treeName}`:" --use-tn93",d=n?.modelVariant==="viral"?" --model-variant viral":"";if(e==="epistasis")return`hyphaeon epistasis -a ${i}${o}${d} --min-sim ${a.minSim} --max-fdr ${a.maxEdgeFdr} --min-coherence ${a.minCoherence} --n-permutations ${a.nPermutations} -o epistasis.json -c edges.csv`;if(e==="dms")return`hyphaeon dms -a ${i}${o}${d} -o dms.json -c dms.csv`;if(e==="phenotype"){let s=a.phenoForeground?` -fg "${a.phenoForeground}"`:a.phenoPreset?` --preset ${a.phenoPreset}`:" --preset marine";return`hyphaeon phenotype -a ${i}${o}${d}${s} --alpha ${a.phenoAlpha} --permulations ${a.phenoPermulations||0} --n-permutations ${a.nPermutations} -o phenotype.json -c phenotype_sites.csv`}if(e==="temporal"){let s=a.temporalBandwidth>0?` -bw ${a.temporalBandwidth}`:"";return`hyphaeon temporal -a ${i}${o}${d} --sweep-mode ${a.temporalSweepMode}${s} -B ${a.temporalPerms} --perm-alpha ${a.temporalPermAlpha} -o temporal_summary.json`}return`hyphaeon meme -a ${i}${o}${d} --filter --filter-p-thresh ${a.patchPThresh} -o results.json -c results.csv`}var bt=["#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9"];function G(e){return e?bt[(e-1)%bt.length]:"#94A3B8"}function St(e,n){let o=Math.min(1,Math.max(0,e.lrt/Math.max(8,n))),d=Math.max(1.5,o*48),s=e.verdict==="SELECTED"?"#059669":e.verdict==="ARTIFACT"?"#E11D48":e.verdict==="SUGGESTIVE"?"#D97706":e.verdict==="INVARIABLE"?"#CBD5E1":"#64748B",h=Math.max(2,Math.round((e.attnConcentration||0)*12)),f=e.sectorId?`<circle cx="64" cy="9" r="3.5" fill="${G(e.sectorId)}" />`:'<circle cx="64" cy="9" r="2" fill="#E2E8F0" />';return`<svg width="72" height="18" viewBox="0 0 72 18" aria-hidden="true" style="display:block;">
    <rect x="0" y="5" width="48" height="8" rx="1.5" fill="#F1F5F9" />
    <rect x="0" y="5" width="${d.toFixed(1)}" height="8" rx="1.5" fill="${s}" />
    <rect x="52" y="${(15-h).toFixed(1)}" width="5" height="${h}" rx="1" fill="#1D4ED8" opacity="0.75" />
    ${f}
  </svg>`}function Ct({result:e,activeSite:n,module:a}){let i=e.rows||[],o=i.length;if(o===0)return{svgHtml:"",layout:null};let d=640,s=44,h=14,f=d-s-h,S=18,l=34,m=66,r=44,E=124,y=74,x=214,k=68,b=302,w=p=>s+(p-.5)/Math.max(1,o)*f,T=Math.max(1,Math.floor(o/450)),V=`<rect x="${s}" y="${S}" width="${f}" height="${l}" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1" />`,H=Math.min(o,120),it=f/H;for(let p=0;p<H;p++){let $=Math.floor(p/H*o),C=Math.max($+1,Math.floor((p+1)/H*o)),v=0;for(let L=$;L<C;L++)v+=i[L].entropy||0;let M=v/(C-$),N=Math.min(.65,M/3);N>.03&&(V+=`<rect x="${(s+p*it).toFixed(1)}" y="${S+20}" width="${Math.max(1,it).toFixed(1)}" height="12" fill="#94A3B8" opacity="${N.toFixed(2)}" />`)}for(let p of e.patches||[]){let $=w(p.start),C=Math.max($+3,w(p.end));V+=`<rect x="${$.toFixed(1)}" y="${S+1}" width="${(C-$).toFixed(1)}" height="${l-2}" fill="#FFF1F2" stroke="#E11D48" stroke-width="1" opacity="0.9" />`,V+=`<text x="${($+2).toFixed(1)}" y="${S+12}" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="600" fill="#E11D48">QC#${p.id}</text>`}for(let p of(e.epistasis?.sectors||[]).slice(0,6)){let $=G(p.id);for(let C of p.sites){let v=w(C);V+=`<rect x="${(v-1.5).toFixed(1)}" y="${S+3}" width="3" height="11" rx="1" fill="${$}" />`}}let z=`<rect x="${s}" y="${m}" width="${f}" height="${r}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`,B=m+r-10;z+=`<line x1="${s}" y1="${B}" x2="${s+f}" y2="${B}" stroke="#CBD5E1" stroke-width="1" />`;let xt=e.epistasis?.edges||[],rt=xt.filter(p=>p.source===n||p.target===n).slice(0,16),Dt=rt.length>0?rt:xt.slice(0,10),ot=rt.length>0;for(let p of Dt){let $=w(p.source),C=w(p.target),v=($+C)/2,M=Math.abs(C-$),N=Math.min(r-14,Math.max(8,M/f*44)),L=ot?Math.min(2.4,.9+p.cesi/8):.9,D=ot?"#1D4ED8":"#94A3B8",J=ot?.78:.45;z+=`<path d="M ${$.toFixed(1)} ${B} Q ${v.toFixed(1)} ${(B-N).toFixed(1)} ${C.toFixed(1)} ${B}" fill="none" stroke="${D}" stroke-width="${L.toFixed(1)}" opacity="${J}" />`}for(let p of i){if(p.verdict==="NEUTRAL"||p.verdict==="INVARIABLE")continue;let $=w(p.site),C=p.verdict==="SELECTED"?"#059669":p.verdict==="ARTIFACT"?"#E11D48":"#D97706";z+=`<rect x="${($-1.3).toFixed(1)}" y="${B-4}" width="2.6" height="9" rx="1" fill="${C}" />`}let O=8;for(let p of i)p.lrt>O&&(O=p.lrt);O=Math.ceil(O*1.08);let lt=p=>E+y-4-Math.max(0,p)/O*(y-10),ct=[];for(let p=0;p<o;p+=T){let $=i[p].lrt,C=p;for(let v=p+1;v<Math.min(o,p+T);v++)i[v].lrt>$&&($=i[v].lrt,C=v);ct.push(`${w(C+1).toFixed(1)},${lt($).toFixed(1)}`)}let Vt=`${w(1).toFixed(1)},${(E+y-4).toFixed(1)} ${ct.join(" ")} ${w(o).toFixed(1)},${(E+y-4).toFixed(1)}`,Q=lt(e.params?.lrtMin??3),_=`<rect x="${s}" y="${E}" width="${f}" height="${y}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;_+=`<text x="${s-5}" y="${E+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">${O}</text>`,_+=`<text x="${s-5}" y="${E+y-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">0</text>`,_+=`<polygon points="${Vt}" fill="#1D4ED8" opacity="0.10" />`,_+=`<polyline points="${ct.join(" ")}" fill="none" stroke="#1D4ED8" stroke-width="1.3" />`,Q>=E+2&&Q<=E+y-2&&(_+=`<line x1="${s}" y1="${Q.toFixed(1)}" x2="${s+f}" y2="${Q.toFixed(1)}" stroke="#D97706" stroke-width="1" stroke-dasharray="4,3" />`,_+=`<text x="${s+f-3}" y="${(Q-3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#D97706">LRT\u2265${e.params?.lrtMin??3}</text>`);let tt=i[Math.max(0,Math.min(o-1,n-1))],U=w(tt.site);_+=`<circle cx="${U.toFixed(1)}" cy="${lt(tt.lrt).toFixed(1)}" r="3.6" fill="#FFFFFF" stroke="#1D4ED8" stroke-width="2" />`;let dt="TRACK 4 \xB7 BRANCH ATTENTION CONCENTRATION (LINEAGE BURST EXCURSION)",R=`<rect x="${s}" y="${x}" width="${f}" height="${k}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;if(a==="phenotype"&&e.phenotype&&Array.isArray(e.phenotype.rhoProfile)&&e.phenotype.rhoProfile.length===o){dt="TRACK 4 \xB7 PHYLOWAS DIRECTIONAL PROJECTION \u03C1 (FG+ EMERALD / BG+ BLUE)";let p=e.phenotype.rhoProfile,$=.25;for(let v of p)Math.abs(v)>$&&($=Math.abs(v));let C=x+k/2;R+=`<line x1="${s}" y1="${C.toFixed(1)}" x2="${s+f}" y2="${C.toFixed(1)}" stroke="#CBD5E1" stroke-width="1" />`,R+=`<text x="${s-5}" y="${x+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#059669">+${$.toFixed(2)}</text>`,R+=`<text x="${s-5}" y="${x+k-3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#1D4ED8">-${$.toFixed(2)}</text>`;for(let v=0;v<o;v+=T){let M=p[v];for(let j=v+1;j<Math.min(o,v+T);j++)Math.abs(p[j])>Math.abs(M)&&(M=p[j]);if(Math.abs(M)<1e-4)continue;let N=w(v+1),L=Math.abs(M)/$*(k/2-4),D=M>=0?C-L:C,J=M>=0?"#059669":"#1D4ED8";R+=`<line x1="${N.toFixed(1)}" y1="${D.toFixed(1)}" x2="${N.toFixed(1)}" y2="${(D+L).toFixed(1)}" stroke="${J}" stroke-width="${Math.max(1.2,f/(o/T)).toFixed(1)}" />`}}else if(a==="temporal"&&e.temporal&&Array.isArray(e.temporal.denseT)&&e.temporal.denseT.length>2){let p=e.temporal,$=p.curves?.[n]||p.waves?.[0]?.curve||null;if(dt=!!p.curves?.[n]?`TRACK 4 \xB7 CODON ${n} SELECTION VELOCITY v_sel(t) (${p.tMin}\u2013${p.tMax})`:`TRACK 4 \xB7 PRINCIPAL SELECTION WAVE 1 (${p.tMin}\u2013${p.tMax})`,$&&$.length>1){let v=1/0,M=-1/0;for(let D of $)D<v&&(v=D),D>M&&(M=D);let N=Math.max(1e-6,M-v),L=$.map((D,J)=>{let j=s+J/($.length-1)*f,Ht=x+k-6-(D-v)/N*(k-14);return`${j.toFixed(1)},${Ht.toFixed(1)}`});R+=`<text x="${s-5}" y="${x+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#64748B">${M.toExponential(1)}</text>`,R+=`<text x="${s-5}" y="${x+k-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#64748B">${v.toExponential(1)}</text>`,R+=`<polyline points="${L.join(" ")}" fill="none" stroke="#0072B2" stroke-width="1.8" />`,R+=`<text x="${s+4}" y="${x+k-3}" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#475569">${p.tMin}</text>`,R+=`<text x="${s+f-4}" y="${x+k-3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#475569">${p.tMax}</text>`}}else{let p=.25;for(let v of i)(v.attnConcentration||0)>p&&(p=v.attnConcentration);p=Math.min(1,Math.ceil(p*20)/20);let $=v=>x+k-4-Math.max(0,Math.min(1,v/p))*(k-10),C=[];for(let v=0;v<o;v+=T){let M=i[v].attnConcentration||0,N=v;for(let L=v+1;L<Math.min(o,v+T);L++)(i[L].attnConcentration||0)>M&&(M=i[L].attnConcentration||0,N=L);C.push(`${w(N+1).toFixed(1)},${$(M).toFixed(1)}`)}R+=`<text x="${s-5}" y="${x+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">${p.toFixed(2)}</text>`,R+=`<text x="${s-5}" y="${x+k-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">0.00</text>`,R+=`<line x1="${s}" y1="${$(p*.5).toFixed(1)}" x2="${s+f}" y2="${$(p*.5).toFixed(1)}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="3,3" />`,R+=`<polyline points="${C.join(" ")}" fill="none" stroke="#059669" stroke-width="1.3" />`,R+=`<circle cx="${U.toFixed(1)}" cy="${$(tt.attnConcentration||0).toFixed(1)}" r="3.4" fill="#FFFFFF" stroke="#059669" stroke-width="2" />`}let pt="",yt=6;for(let p=0;p<=yt;p++){let $=Math.max(1,Math.round(1+p/yt*(o-1))),C=w($);pt+=`<line x1="${C.toFixed(1)}" y1="${x+k}" x2="${C.toFixed(1)}" y2="${x+k+4}" stroke="#94A3B8" stroke-width="1" />`,pt+=`<text x="${C.toFixed(1)}" y="${b-4}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#64748B">${$}</text>`}return{svgHtml:`<svg id="inspector-tracks-svg" class="tracks-svg" viewBox="0 0 ${d} ${b}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Coordinate-aligned 4-track evolutionary evidence canvas">
    <rect x="0" y="0" width="${d}" height="${b}" fill="#FFFFFF" />
    <text x="${s}" y="12" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 1 \xB7 VARIABILITY, EPISTATIC SECTORS &amp; QC ARTIFACT PATCHES</text>
    ${V}
    <text x="${s}" y="60" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 2 \xB7 DISCRETE VERDICTS &amp; CO-SELECTION ARCS (ANCHORED AT CODON ${tt.site})</text>
    ${z}
    <text x="${s}" y="118" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 3 \xB7 NEURAL SELECTION PROFILE (LRT_s)</text>
    ${_}
    <text x="${s}" y="208" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">${dt}</text>
    ${R}
    ${pt}
    <!-- Active selection pinned vertical hairline -->
    <line x1="${U.toFixed(1)}" y1="${S}" x2="${U.toFixed(1)}" y2="${x+k}" stroke="#1D4ED8" stroke-width="1.2" opacity="0.6" />
    <!-- Interactive hover scrubbing crosshair (updated at 60fps without re-rendering SVG) -->
    <line id="track-crosshair" x1="${U.toFixed(1)}" y1="${S}" x2="${U.toFixed(1)}" y2="${x+k}" stroke="#0F172A" stroke-width="1" stroke-dasharray="2,2" opacity="0" />
  </svg>`,layout:{W:d,H:b,padL:s,padR:h,plotW:f,L:o}}}var Lt="hyphaeon_density_mode",t={mode:"guided",module:"selection",packId:P[0].id,busy:!1,advancedOpen:!1,manifest:null,phenoPresets:[],params:{...P[0].defaultParams},defaultParams:{...P[0].defaultParams},activePreset:"balanced",modelVariant:P[0].modelVariant,cachedAlignmentText:null,cachedTreeText:null,cachedAlignmentName:P[0].alignmentFile,cachedTreeName:P[0].treeFile,result:null,activeSite:1,filterFacet:"all",searchQuery:"",sortCol:"lrt",sortDir:"desc",trackLayout:null,hoverSite:null},$t=new Worker("./worker.js",{type:"module"}),_t=1,ht=new Map;$t.onmessage=e=>{let n=e.data||{};if(n.type==="progress"){qt(n.stage,n.done,n.total,n.message);return}let a=ht.get(n.reqId);a&&(ht.delete(n.reqId),n.ok?a.resolve(n):a.reject(new Error(n.error||"Worker computation failed")))};$t.onerror=e=>{F(`Worker error: ${e.message||"Unexpected failure"}`),I(!1)};function Y(e,n={}){return new Promise((a,i)=>{let o=_t++;ht.set(o,{resolve:a,reject:i}),$t.postMessage({reqId:o,type:e,payload:n})})}var c=e=>document.getElementById(e);function g(e){return String(e??"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;")}function A(e){return e==null||!Number.isFinite(e)?"\u2014":e===0?"<1e-16":e<.001?e.toExponential(2):e.toFixed(4)}function u(e,n=2){return e==null||!Number.isFinite(e)?"\u2014":Number(e).toFixed(n)}function vt(e){switch(e){case"SELECTED":return'<span class="badge badge-pass">\u2713 SELECTED</span>';case"SUGGESTIVE":return'<span class="badge badge-warn">~ SUGGESTIVE</span>';case"ARTIFACT":return'<span class="badge badge-fail">\u2717 ARTIFACT</span>';case"INVARIABLE":return'<span class="badge badge-basal">\xB7 INVARIABLE</span>';default:return'<span class="badge badge-basal">\xB7 NEUTRAL</span>'}}function Rt(e){return`<span class="gate-strip" title="G1: Variability \xB7 G2: MEME p\u2264\u03B1 & LRT\u2265min \xB7 G3: BH FDR q\u2264cut \xB7 G4: Clean QC Patch">
    <span class="gate-chip ${e.g1?"pass":"muted"}">G1${e.g1?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${e.g2?"pass":"muted"}">G2${e.g2?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${e.g3?"pass":"muted"}">G3${e.g3?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${e.g4?"pass":"fail"}">G4${e.g4?"\u2713":"\u2717"}</span>
  </span>`}var Tt=null;function F(e){let n=c("toast");n.textContent=e,n.classList.remove("hidden"),clearTimeout(Tt),Tt=setTimeout(()=>n.classList.add("hidden"),2600)}function I(e,n=""){t.busy=e;let a=c("status-dot"),i=c("progress-banner");e?(a.classList.add("busy"),i.classList.remove("hidden"),n&&(c("progress-text").textContent=n)):(a.classList.remove("busy"),i.classList.add("hidden"))}function qt(e,n,a,i){c("progress-banner").classList.remove("hidden");let o=a>0?Math.max(4,Math.min(100,Math.round(n/a*100))):50;c("progress-fill").style.width=`${o}%`,c("progress-text").textContent=i||`${e}: ${o}%`}function Bt(){let n=new URL(window.location.href).searchParams.get("mode");return n==="pro"||n==="workbench"?"pro":n==="guided"?"guided":localStorage.getItem(Lt)==="pro"?"pro":"guided"}function X(e,n=!0){if(t.mode=e==="pro"?"pro":"guided",document.body.classList.toggle("mode-pro",t.mode==="pro"),document.body.classList.toggle("mode-guided",t.mode==="guided"),c("btn-mode-guided").classList.toggle("active",t.mode==="guided"),c("btn-mode-pro").classList.toggle("active",t.mode==="pro"),localStorage.setItem(Lt,t.mode),n){let a=new URL(window.location.href);a.searchParams.set("mode",t.mode),window.history.replaceState({},"",a.toString())}q()}function Ot(e){t.module=e,document.querySelectorAll(".module-tab").forEach(n=>{let a=n.dataset.module===e;n.classList.toggle("active",a),n.setAttribute("aria-selected",String(a))}),q()}var Pt=[{id:"param-alpha",key:"alphaMeme",parse:Number},{id:"param-qfdr",key:"qFdr",parse:Number},{id:"param-lrtmin",key:"lrtMin",parse:Number},{id:"param-patchp",key:"patchPThresh",parse:Number},{id:"param-minsim",key:"minSim",parse:Number},{id:"param-mincesi",key:"minCesi",parse:Number},{id:"param-mincoh",key:"minCoherence",parse:Number}];function Z(){c("param-model").value=t.modelVariant;for(let e of Pt){let n=c(e.id);n&&t.params[e.key]!==void 0&&(n.value=String(t.params[e.key]));let a=n?.closest(".param-group");if(a){let i=t.defaultParams[e.key],o=t.params[e.key],d=i!==void 0&&Math.abs(Number(o)-Number(i))>1e-9;a.classList.toggle("modified",d)}}Ut()}function Ut(){let e=c("ribbon-presets"),n=c("guided-presets");e.innerHTML=et.map(a=>`<button class="preset-pill ${t.activePreset===a.id?"active":""}" data-preset="${a.id}" title="${g(a.hint)}" type="button">${g(a.name.split(" ")[0])}</button>`).join(""),n.innerHTML=et.map(a=>`<button class="guided-preset-btn ${t.activePreset===a.id?"active":""}" data-preset="${a.id}" title="${g(a.hint)}" type="button">${g(a.name)}</button>`).join("")}var At=null;function K(){clearTimeout(At),At=setTimeout(async()=>{if(t.result)try{let e=await Y("recompute",{params:t.params});t.result=e.result,q()}catch(e){F(`Recompute error: ${e.message}`)}},40)}function jt(e){let n=et.find(a=>a.id===e);n&&(t.activePreset=e,t.params={...t.params,...n.params},Z(),K())}function Et(){t.params={...t.defaultParams},t.activePreset="balanced",t.filterFacet==="CHANGED"&&(t.filterFacet="all"),Z(),K(),F("Parameters reset to loaded pack defaults")}async function It(e){let n=P.find(a=>a.id===e)||P[0];t.packId=n.id,c("pack-select").value=n.id,t.modelVariant=n.modelVariant,t.params={...n.defaultParams},t.defaultParams={...n.defaultParams},t.activePreset="balanced",t.filterFacet="all",t.searchQuery="",c("pro-search").value="",Z(),I(!0,`Fetching ${n.name} alignment...`);try{let a=await fetch(n.fastaUrl);if(!a.ok)throw new Error(`Failed to fetch ${n.fastaUrl}`);let i=await a.text(),o=null;if(n.treeUrl){let d=await fetch(n.treeUrl);d.ok&&(o=await d.text())}t.cachedAlignmentText=i,t.cachedTreeText=o,t.cachedAlignmentName=n.alignmentFile,t.cachedTreeName=n.treeFile,await gt({packId:n.id,alignmentName:n.alignmentFile,treeName:n.treeFile,alignmentText:i,treeText:o,modelVariant:n.modelVariant,params:t.params,targetModule:n.defaultModule})}catch(a){I(!1),F(`Pack load error: ${a.message}`)}}async function gt({packId:e,alignmentName:n,treeName:a,alignmentText:i,treeText:o,modelVariant:d,params:s,targetModule:h=null}){I(!0,`Running local ONNX WASM inference (${d}.onnx)...`);try{let f=await Y("analyze",{packId:e,alignmentName:n,treeName:a,alignmentText:i,treeText:o,modelVariant:d,maxSpecies:256,params:s});t.result=f.result,t.defaultParams={...f.result.defaultParams},t.params={...f.result.params},Z();let S=[...t.result.rows].sort((m,r)=>r.lrt-m.lrt),l=t.result.rows.find(m=>m.verdict==="SELECTED")||t.result.rows.find(m=>m.verdict==="ARTIFACT")||S[0];t.activeSite=l?l.site:1,h&&(t.module=h,document.querySelectorAll(".module-tab").forEach(m=>{let r=m.dataset.module===h;m.classList.toggle("active",r),m.setAttribute("aria-selected",String(r))})),I(!1),q()}catch(f){I(!1),F(`Inference error: ${f.message}`)}}function nt(){if(!t.result)return[];let e=t.result.rows;if(t.filterFacet==="SELECTED")e=e.filter(i=>i.verdict==="SELECTED");else if(t.filterFacet==="SUGGESTIVE")e=e.filter(i=>i.verdict==="SUGGESTIVE");else if(t.filterFacet==="ARTIFACT")e=e.filter(i=>i.verdict==="ARTIFACT");else if(t.filterFacet==="SECTOR")e=e.filter(i=>!!i.sectorId);else if(t.filterFacet==="CHANGED")e=e.filter(i=>i.changed);else if(t.filterFacet.startsWith("S:")){let i=Number(t.filterFacet.slice(2));e=e.filter(o=>o.sectorId===i)}let n=t.searchQuery.trim();if(n){let i=null;try{i=new RegExp(n,"i")}catch{i=null}let o=n.toLowerCase();e=e.filter(d=>{let s=`c.${d.site} ${d.site} ${d.formula} ${d.verdict} ${d.consensusAa} ${d.sectorId?"S"+d.sectorId:""} ${d.tempClass||""}`;return i?i.test(s):s.toLowerCase().includes(o)})}let a=t.sortDir==="asc"?1:-1;return[...e].sort((i,o)=>{let d=t.sortCol;return d==="site"?(i.site-o.site)*a:d==="verdict"?i.verdict.localeCompare(o.verdict)*a:d==="pVal"?(i.pVal-o.pVal)*a:d==="qVal"?(i.qVal-o.qVal)*a:d==="attn"?(i.attnConcentration-o.attnConcentration)*a:(i.lrt-o.lrt)*a})}function q(){t.result&&(Gt(),Wt(),t.mode==="guided"?(c("pro-inspector-slot").innerHTML="",zt(),st(c("guided-inspector-slot"))):(c("guided-inspector-slot").innerHTML="",at(),st(c("pro-inspector-slot"))))}function Gt(){let{summary:e,epistasis:n,phenotype:a,temporal:i,dmsRecords:o}=t.result;c("tab-count-selection").textContent=`${e.nSelected}/${e.nArtifact}qc`,c("tab-count-epistasis").textContent=`${n.sectors.length}S\xB7${n.totalEdges}E`,c("tab-count-dms").textContent=`${o.length}`,c("tab-count-phenotype").textContent=a&&!a.error?`${a.sigCount}`:"\u2014",c("tab-count-temporal").textContent=i&&!i.error?`${i.nConfirmed}`:"\u2014";let d=c("delta-pill"),s=e.deltaChanged||0;s>0?(d.classList.remove("clean"),d.textContent=`\u0394 ${s} call${s===1?"":"s"} changed vs. default`):(d.classList.add("clean"),d.textContent="0 calls changed")}function Wt(){let{meta:e,summary:n}=t.result,a=e.tn93Used?`${e.tn93Release||"veg/tn93"} WASM`:"Patristic Tree",i=e.modelVerified?"SHA-256 \u2713":"local";c("telemetry-readout").textContent=`Zero server upload \xB7 ${e.codonsPerSec.toLocaleString()} codons/s \xB7 ${e.L} codons \xD7 ${e.N} taxa in ${e.inferElapsedMs} ms (re-eval ${e.evalElapsedMs} ms) \xB7 ${e.modelVariant}.onnx (${i}) \xB7 ${a} \xB7 ${n.nSelected} selected`}function zt(){let{meta:e,summary:n,busted:a,epistasis:i,phenotype:o,temporal:d}=t.result,s=P.find(r=>r.id===e.packId);c("guided-pack-name").textContent=s?s.name:e.alignmentName,c("guided-pack-badge").textContent=`${e.modelVariant}.onnx \xB7 ${e.tn93Used?"TN93 WASM":"Tree"} \xB7 ${e.N} taxa \xD7 ${e.L} codons`,c("guided-pack-desc").textContent=s?s.description:`Custom local alignment (${e.alignmentName}) scored entirely in-browser via ONNX Runtime WebAssembly.`;let h=a?.pAcat!=null?A(a.pAcat):"\u2014",f=a?.head?.selection_probability!=null?`Neural P = ${(a.head.selection_probability*100).toFixed(1)}%`:`Simes p = ${A(a?.pSimes)}`;c("guided-kpi-strip").innerHTML=`
    <div class="kpi-card">
      <div class="kpi-label">BUSTED Omnibus</div>
      <div class="kpi-value" style="color:${(a?.pAcat??1)<=.05?"var(--pass-ink)":"var(--text-primary)"};">${h}</div>
      <div class="kpi-sub">${g(f)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Selected Codons</div>
      <div class="kpi-value" style="color:var(--pass-ink);">${n.nSelected}</div>
      <div class="kpi-sub">+${n.nSuggestive} suggestive (p\u2264${t.params.alphaMeme})</div>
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
      <div class="kpi-value">${d&&!d.error?d.nConfirmed:"\u2014"}</div>
      <div class="kpi-sub">${d&&!d.error?`${d.datedCount} dated (${d.tMin}\u2013${d.tMax})`:"No dated headers detected"}</div>
    </div>
  `,Nt(c("guided-filter-strip"));let S=c("guided-cards-list");if(t.module==="epistasis"&&i.sectors.length>0){c("guided-list-heading").textContent="Discovered 3D Epistatic Sectors (CESI)",c("guided-list-count").textContent=`${i.sectors.length} sectors \xB7 ${i.totalEdges} edges`,S.innerHTML=i.sectors.map(r=>{let E=r.sites[0]||1;return`<article class="guided-card ${r.sites.includes(t.activeSite)?"active":""}" data-select-site="${E}">
        <div class="guided-card-head">
          <div class="guided-card-title">
            <span style="width:10px;height:10px;border-radius:99px;background:${G(r.id)};display:inline-block;"></span>
            Sector ${r.name} \xB7 ${r.size} coupled residues
          </div>
          <span class="badge ${(r.pPerm??1)<=.05?"badge-pass":"badge-warn"}">
            C = ${u(r.coherence,3)} ${r.pPerm!=null?`(p=${A(r.pPerm)})`:""}
          </span>
        </div>
        <div class="guided-card-narrative">
          Co-selected macromolecular cluster sharing branch attention across <strong>${r.sharedTaxa}</strong> lineages (mean LRT = <span class="mono">${u(r.meanLrt,2)}</span>; null baseline <span class="mono">${u(r.nullMean,3)}</span>). Signature: <span class="mono">${g(r.parsSignature||r.sites.map(x=>"c."+x).join(", "))}</span>.
        </div>
        <div class="guided-card-meta">
          <span class="mono">Sites: ${r.sites.slice(0,10).join(", ")}${r.sites.length>10?"\u2026":""}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Visual Proof \u2192</span>
        </div>
      </article>`}).join("");return}if(t.module==="phenotype"&&o&&!o.error&&o.sites.length>0){c("guided-list-heading").textContent=`PhyloWAS Convergent Sites (${o.description})`,c("guided-list-count").textContent=`${o.sigCount} FDR-sig \xB7 ${o.fgCount} fg / ${o.bgCount} bg`,S.innerHTML=o.sites.slice(0,24).map(r=>{let E=r.site===t.activeSite,y=r.qValue<=t.params.phenoAlpha;return`<article class="guided-card ${E?"active":""}" data-select-site="${r.site}">
        <div class="guided-card-head">
          <div class="guided-card-title">Codon ${r.site} \xB7 ${g(r.wtAa)}\u2192${g(r.derivedAa)}</div>
          <span class="badge ${y?"badge-pass":"badge-basal"}">${y?"\u2713":"\xB7"} \u03C1 = ${u(r.rho,3)} (q=${A(r.qValue)})</span>
        </div>
        <div class="guided-card-narrative">
          Derived residue <strong>${g(r.derivedAa)}</strong> occurs in <strong>${u(r.fgFreqPct,1)}%</strong> of foreground taxa vs. <strong>${u(r.bgFreqPct,1)}%</strong> of background lineages, with directional selection projection <span class="mono">\u03C1 = ${u(r.rho,3)}</span> and neural LRT = <span class="mono">${u(r.lrt,2)}</span>.
        </div>
        <div class="guided-card-meta">
          <span class="mono">Direction: ${r.direction} \xB7 Score: ${u(r.score,2)}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Proof \u2192</span>
        </div>
      </article>`}).join("");return}if(t.module==="temporal"&&d&&!d.error&&d.sites.length>0){c("guided-list-heading").textContent=`Temporal Selection Waves (${d.tMin}\u2013${d.tMax})`,c("guided-list-count").textContent=`${d.nConfirmed} confirmed sweeps \xB7 ${d.nCandidates} candidates`,S.innerHTML=d.sites.slice(0,24).map(r=>{let E=r.site===t.activeSite,y=r.isConfirmed?"badge-pass":r.isCandidate?"badge-warn":"badge-basal";return`<article class="guided-card ${E?"active":""}" data-select-site="${r.site}">
        <div class="guided-card-head">
          <div class="guided-card-title">Codon ${r.site} \xB7 ${g(r.mutation)}</div>
          <span class="badge ${y}">${r.isConfirmed?"\u2713":"~"} ${g(r.classification)}</span>
        </div>
        <div class="guided-card-narrative">
          Selection velocity peaks at calendar year <strong>${r.peakTime}</strong> (fPCA shape gate <span class="mono">R\xB2 = ${u(r.r2Fpca,2)}</span>, date-shuffle <span class="mono">p_perm = ${A(r.pPerm)}</span>, static LRT = <span class="mono">${u(r.lrt,2)}</span>).
        </div>
        <div class="guided-card-meta">
          <span class="mono">Peak v_sel: ${r.peakIntensity.toExponential(2)} \xB7 AUC: ${r.auc.toExponential(2)}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Wave Curve \u2192</span>
        </div>
      </article>`}).join("");return}let l=nt(),m=t.filterFacet==="all"&&!t.searchQuery?l.filter(r=>r.verdict!=="INVARIABLE").slice(0,30):l.slice(0,30);if(c("guided-list-heading").textContent="Codon Selection & QC Verdicts (Top Ranked)",c("guided-list-count").textContent=`Showing ${m.length} of ${l.length} codons`,m.length===0){S.innerHTML='<div class="guided-card"><div class="guided-card-narrative">No codons match the active filter. Try resetting filters or switching preset to <strong>High-Sensitivity Screening</strong>.</div></div>';return}S.innerHTML=m.map(r=>{let E=r.site===t.activeSite,y=r.topTaxa?.[0],x="";return r.verdict==="SELECTED"?x=`Passed all 4 HyphAeon gates: neural LRT = <strong>${u(r.lrt,2)}</strong> (mixture p = ${A(r.pVal)}, BH FDR q = ${A(r.qVal)}) with clean QC spacing. Dominant signal driven by <strong>${g(y?.taxon||"multiple lineages")}</strong> (${g(y?.aa||r.consensusAa)}).`:r.verdict==="ARTIFACT"?x=`Elevated neural LRT (${u(r.lrt,2)}, p = ${A(r.pVal)}) but <strong>flagged by Gate 4 Alignment QC</strong>: sits inside hypergeometric patch QC#${r.patch?.id} (codons ${r.patch?.start}\u2013${r.patch?.end}, p_local = ${A(r.patch?.pLocal)}), indicative of a local frame/indel assembly artifact.`:r.verdict==="SUGGESTIVE"?x=`Nominally significant episodic selection (LRT = ${u(r.lrt,2)}, p = ${A(r.pVal)} \u2264 ${t.params.alphaMeme}) with clean QC, but BH FDR q = ${A(r.qVal)} exceeds the strict ${t.params.qFdr} cutoff.`:x=`Background neutral or purifying evolution (LRT = ${u(r.lrt,2)}, p = ${A(r.pVal)}) across ${r.distinctAas} observed amino acid states (H = ${u(r.entropy,2)} bits).`,`<article class="guided-card ${E?"active":""}" data-select-site="${r.site}">
      <div class="guided-card-head">
        <div class="guided-card-title">
          <span>${g(r.formula)}</span>
          ${r.sectorId?`<span class="badge badge-info">Sector S${r.sectorId}</span>`:""}
          ${r.changed?'<span class="badge badge-warn">\u0394 tuned</span>':""}
        </div>
        ${vt(r.verdict)}
      </div>
      <div class="guided-card-narrative">${x}</div>
      <div class="guided-card-meta">
        ${Rt(r.gates)}
        <span style="color:var(--accent-primary);font-weight:600;">Inspect Visual Proof \u2192</span>
      </div>
    </article>`}).join("")}function Nt(e){let{summary:n,epistasis:a}=t.result,i=[{id:"all",label:"All",n:t.result.rows.length},{id:"SELECTED",label:"Selected \u2713",n:n.nSelected},{id:"SUGGESTIVE",label:"Suggestive ~",n:n.nSuggestive},{id:"ARTIFACT",label:"Artifact \u2717",n:n.nArtifact},{id:"SECTOR",label:"In Sector",n:t.result.rows.filter(o=>o.sectorId).length}];n.deltaChanged>0&&i.push({id:"CHANGED",label:"Changed \u0394",n:n.deltaChanged});for(let o of a.sectors.slice(0,3))i.push({id:`S:${o.id}`,label:o.name,n:o.size});e.innerHTML=i.map(o=>`<button class="filter-pill ${t.filterFacet===o.id?"active":""}" data-facet="${g(o.id)}" type="button">${g(o.label)} <span class="pill-n">${o.n}</span></button>`).join("")}function at(){let{epistasis:e,phenotype:n,temporal:a,dmsRecords:i}=t.result;Nt(c("pro-filter-pills"));let o=c("module-context-banner");if(t.module==="epistasis")o.classList.remove("hidden"),o.innerHTML=`
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <strong>Epistatic Sectors (CESI):</strong>
        ${e.sectors.length>0?e.sectors.map(l=>`<button class="filter-pill ${t.filterFacet==="S:"+l.id?"active":""}" data-facet="S:${l.id}" type="button">
                      <span style="width:7px;height:7px;border-radius:99px;background:${G(l.id)};display:inline-block;"></span>
                      ${l.name} (${l.size} sites \xB7 C=${u(l.coherence,2)}${l.pPerm!=null?" \xB7 p="+A(l.pPerm):""})
                    </button>`).join(""):`<span class="mono" style="color:var(--text-muted);">No sectors \u2265 ${t.params.minCliqueSize} sites at C\u2265${t.params.minCoherence} (lower cos_min or CESI_min in ribbon)</span>`}
      </div>
      <span class="mono" style="color:var(--text-secondary);">${e.totalEdges} co-selection edges</span>
    `;else if(t.module==="dms")o.classList.remove("hidden"),o.innerHTML=`
      <div><strong>In Silico Digital DMS (ESSM):</strong> ${i.length} site${i.length===1?"":"s"} swept (19 AA substitutions/site via live ONNX WASM)</div>
      <div style="display:flex;gap:6px;">
        <button id="btn-dms-active" class="btn btn-sm" type="button">Sweep Active Codon c.${t.activeSite}</button>
        <button id="btn-dms-top8" class="btn btn-sm btn-primary" type="button">Sweep Top 8 Selected Codons</button>
      </div>
    `;else if(t.module==="phenotype"){o.classList.remove("hidden");let l=['<option value="">\u2014 Preset \u2014</option>'].concat(t.phenoPresets.map(m=>`<option value="${g(m)}" ${t.params.phenoPreset===m?"selected":""}>${g(m)}</option>`)).join("");o.innerHTML=`
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
        <strong>PhyloWAS / PARS:</strong>
        <select id="pheno-preset-sel" class="param-select">${l}</select>
        <input id="pheno-fg-input" class="param-input wide" type="text" placeholder="Foreground taxa (comma/regex)" value="${g(t.params.phenoForeground||"")}" />
        <button id="btn-run-pheno" class="btn btn-sm btn-primary" type="button">Compute PhyloWAS</button>
      </div>
      <span class="mono" style="color:var(--text-secondary);">
        ${n&&!n.error?`${n.fgCount} fg / ${n.bgCount} bg \xB7 \u03A8=${u(n.spectralEnergy,2)} \xB7 PARS ${g(n.parsSignature)}`:n?.error?`Note: ${g(n.error)}`:"Pick a preset or enter foreground taxa"}
      </span>
    `}else t.module==="temporal"?(o.classList.remove("hidden"),o.innerHTML=`
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <strong>Temporal Surveillance:</strong>
        <select id="temp-mode-sel" class="param-select">
          <option value="auto" ${t.params.temporalSweepMode==="auto"?"selected":""}>mode: auto</option>
          <option value="episodic" ${t.params.temporalSweepMode==="episodic"?"selected":""}>mode: episodic</option>
          <option value="fixation" ${t.params.temporalSweepMode==="fixation"?"selected":""}>mode: fixation</option>
        </select>
        <label class="param-label">bw <input id="temp-bw-in" class="param-input" type="number" step="0.1" min="0" value="${t.params.temporalBandwidth||0}" title="0 = automatic Silverman/timespan bandwidth" /></label>
        <button id="btn-run-temp" class="btn btn-sm btn-primary" type="button">Update Waves</button>
      </div>
      <span class="mono" style="color:var(--text-secondary);">
        ${a&&!a.error?`${a.datedCount} dated (${a.tMin}\u2013${a.tMax}) \xB7 bw=${a.bandwidth} \xB7 ${a.nConfirmed} confirmed / ${a.nCandidates} cand`:"Load H5N1 HA Temporal pack or a FASTA with sampling dates in headers"}
      </span>
    `):o.classList.add("hidden");let d=c("cohort-thead"),s=c("cohort-tbody");if(t.module==="epistasis"&&e.edges.length>0&&t.filterFacet==="all"){d.innerHTML=`<tr>
      <th>Pair (Source \u2194 Target)</th>
      <th>Sector</th>
      <th class="num">CESI</th>
      <th class="num">Cosine</th>
      <th class="num">Shared</th>
      <th class="num">LRT_u / LRT_v</th>
      <th class="num">FDR q</th>
    </tr>`;let l=t.searchQuery.trim().toLowerCase(),m=l?e.edges.filter(r=>`${r.source} ${r.target} ${r.refU}${r.source} ${r.refV}${r.target}`.toLowerCase().includes(l)):e.edges;s.innerHTML=m.slice(0,250).map(r=>{let E=r.source===t.activeSite||r.target===t.activeSite,y=t.result.rows[r.source-1]?.sectorId;return`<tr class="${E?"selected":""}" data-site="${r.source}">
        <td class="mono"><strong>${g(r.refU)}${r.source}</strong> \u2194 <strong>${g(r.refV)}${r.target}</strong></td>
        <td>${y?`<span class="badge badge-info">S${y}</span>`:'<span class="mono" style="color:var(--text-muted)">\u2014</span>'}</td>
        <td class="num"><strong>${u(r.cesi,2)}</strong></td>
        <td class="num">${u(r.similarity,3)}</td>
        <td class="num">${r.sharedTaxa}</td>
        <td class="num">${u(r.lrtU,1)} / ${u(r.lrtV,1)}</td>
        <td class="num">${A(r.qFdr)}</td>
      </tr>`}).join("");return}if(t.module==="dms"&&i.length>0){d.innerHTML=`<tr>
      <th>Codon</th>
      <th>WT AA</th>
      <th class="num">Base LRT</th>
      <th class="num">Plasticity \u03A6</th>
      <th class="num">Mean \u0394LRT</th>
      <th class="num">Max \u0394LRT</th>
      <th class="num">Min \u0394LRT</th>
    </tr>`,s.innerHTML=i.map(l=>`<tr class="${l.site===t.activeSite?"selected":""}" data-site="${l.site}">
        <td class="mono"><strong>c.${l.site}</strong></td>
        <td class="mono">${g(l.wt_aa)}</td>
        <td class="num">${u(l.baseline_lrt,2)}</td>
        <td class="num"><strong>${u(l.intrinsic_plasticity,3)}</strong></td>
        <td class="num">${u(l.mean_delta_lrt,3)}</td>
        <td class="num" style="color:var(--pass-ink)">+${u(l.max_delta_lrt,2)}</td>
        <td class="num" style="color:var(--fail-ink)">${u(l.min_delta_lrt,2)}</td>
      </tr>`).join("");return}if(t.module==="phenotype"&&n&&!n.error&&n.sites.length>0){d.innerHTML=`<tr>
      <th>Codon</th>
      <th>Shift</th>
      <th>Verdict</th>
      <th class="num"><span style="text-transform:none;">\u03C1</span> Assoc</th>
      <th class="num">FG %</th>
      <th class="num">BG %</th>
      <th class="num">LRT</th>
      <th class="num">FDR q</th>
    </tr>`,s.innerHTML=n.sites.slice(0,250).map(l=>{let m=l.site===t.activeSite,r=l.qValue<=t.params.phenoAlpha;return`<tr class="${m?"selected":""}" data-site="${l.site}">
        <td class="mono"><strong>c.${l.site}</strong></td>
        <td class="mono">${g(l.wtAa)}\u2192${g(l.derivedAa)}</td>
        <td><span class="badge ${r?"badge-pass":"badge-basal"}">${r?"\u2713 PHENO":"\xB7 BG"}</span></td>
        <td class="num" style="color:${l.rho>=0?"var(--pass-ink)":"var(--accent-primary)"}">${u(l.rho,3)}</td>
        <td class="num">${u(l.fgFreqPct,1)}%</td>
        <td class="num">${u(l.bgFreqPct,1)}%</td>
        <td class="num">${u(l.lrt,2)}</td>
        <td class="num">${A(l.qValue)}</td>
      </tr>`}).join("");return}if(t.module==="temporal"&&a&&!a.error&&a.sites.length>0){d.innerHTML=`<tr>
      <th>Codon</th>
      <th>Mutation</th>
      <th>Temporal Class</th>
      <th class="num">Peak Yr</th>
      <th class="num">R\xB2 fPCA</th>
      <th class="num">p_perm</th>
      <th class="num">Static LRT</th>
    </tr>`,s.innerHTML=a.sites.slice(0,250).map(l=>{let m=l.site===t.activeSite,r=l.isConfirmed?"badge-pass":l.isCandidate?"badge-warn":"badge-basal";return`<tr class="${m?"selected":""}" data-site="${l.site}">
        <td class="mono"><strong>c.${l.site}</strong></td>
        <td class="mono">${g(l.mutation)}</td>
        <td><span class="badge ${r}">${l.isConfirmed?"\u2713":"~"} ${g(l.classification)}</span></td>
        <td class="num"><strong>${l.peakTime}</strong></td>
        <td class="num">${u(l.r2Fpca,2)}</td>
        <td class="num">${A(l.pPerm)}</td>
        <td class="num">${u(l.lrt,2)}</td>
      </tr>`}).join("");return}let h=l=>t.sortCol===l?t.sortDir==="asc"?" \u25B2":" \u25BC":"";d.innerHTML=`<tr>
    <th data-sort="site">Codon${h("site")}</th>
    <th data-sort="verdict">Verdict${h("verdict")}</th>
    <th>Canonical Call</th>
    <th>Evidence</th>
    <th>4-Gate Strip</th>
    <th class="num" data-sort="lrt">LRT${h("lrt")}</th>
    <th class="num" data-sort="pVal">p-val${h("pVal")}</th>
    <th class="num" data-sort="qVal">FDR q${h("qVal")}</th>
    <th class="num" data-sort="attn">Conc${h("attn")}</th>
  </tr>`;let f=nt(),S=10;for(let l of t.result.rows)l.lrt>S&&(S=l.lrt);s.innerHTML=f.map(l=>`<tr class="${`${l.site===t.activeSite?"selected":""} ${l.changed?"changed-row":""}`.trim()}" data-site="${l.site}">
        <td class="mono"><strong>c.${l.site}</strong>${l.sectorId?` <span style="color:${G(l.sectorId)};font-weight:700;">S${l.sectorId}</span>`:""}</td>
        <td>${vt(l.verdict)}</td>
        <td><span class="copy-formula" data-copy="${g(l.formula)}" title="Click to copy canonical formula">${g(l.formula)}</span></td>
        <td>${St(l,S)}</td>
        <td>${Rt(l.gates)}</td>
        <td class="num"><strong>${u(l.lrt,2)}</strong></td>
        <td class="num">${A(l.pVal)}</td>
        <td class="num">${A(l.qVal)}</td>
        <td class="num">${u(l.attnConcentration,2)}</td>
      </tr>`).join("")}function st(e){if(!e||!t.result)return;let n=t.result.rows,a=n[Math.max(0,Math.min(n.length-1,t.activeSite-1))];if(!a)return;let{params:i,dmsRecords:o,cfRecords:d}=t.result,s=o.find(b=>b.site===a.site)||null,h=d[String(a.site)]||d[a.site]||null,{svgHtml:f,layout:S}=Ct({result:t.result,activeSite:a.site,module:t.module});t.trackLayout=S;let l=`${a.distinctAas} AA state${a.distinctAas===1?"":"s"}, ${a.nonConsCount} non-consensus taxa (req \u2265 2 AA states)`,m=`LRT = ${u(a.lrt,3)} (req \u2265 ${i.lrtMin}), MEME mixture p = ${A(a.pVal)} (req \u2264 ${i.alphaMeme})`,r=`BH FDR q = ${A(a.qVal)} (cutoff \u2264 ${i.qFdr}) across ${t.result.meta.variableSites} variable codons`,E=a.patch?`Confirmed OCI artifact QC#${a.patch.id} (codons ${a.patch.start}\u2013${a.patch.end}, OCI=${a.patch.oci}, run=${a.patch.topRun}, taxon=${a.patch.topTaxon||"outlier"}, p_local=${A(a.patch.pLocal)})`:`Clean of single-taxon OCI artifact patches (p_local > ${i.patchPThresh} or low OCI)`,y=(t.result.epistasis?.edges||[]).filter(b=>b.source===a.site||b.target===a.site).slice(0,5),x="";if(s&&s.mutant_deltas){let b=Object.entries(s.mutant_deltas).sort((w,T)=>T[1]-w[1]);x=`
      <div class="inspector-section-title">
        <span>In Silico Digital DMS (ESSM \xB7 19 AA Substitutions at c.${a.site} ${g(s.wt_aa)})</span>
        <span class="mono">\u03A6=${u(s.intrinsic_plasticity,3)} \xB7 mean \u0394=${u(s.mean_delta_lrt,2)}</span>
      </div>
      <div class="dms-grid">
        ${b.map(([w,T])=>{let V=T>=.5,H=T<=-.5;return`<div class="dms-cell" style="background:${V?"var(--pass-bg)":H?"var(--fail-bg)":"var(--bg-canvas)"};border-color:${V?"var(--pass-border)":H?"var(--fail-border)":"var(--border-hairline)"};color:${V?"var(--pass-ink)":H?"var(--fail-ink)":"var(--text-secondary)"};" title="${g(s.wt_aa)}${a.site}${g(w)}: \u0394LRT = ${u(T,3)}">
              <div class="dms-cell-aa">${g(w)}</div>
              <div class="dms-cell-val">${T>=0?"+":""}${u(T,1)}</div>
            </div>`}).join("")}
      </div>
    `}let k="";if(h&&Array.isArray(h.driving_species)){let b=h.when_selection_occurred?.evolutionary_epoch||"\u2014",w=h.when_selection_occurred?.mode_of_adaptation||"\u2014";k=`
      <div class="inspector-section-title">
        <span>Counterfactual Leave-One-Out Attribution (c.${a.site})</span>
        <span class="mono">${g(b)}</span>
      </div>
      <div style="padding:6px 12px;font-size:11.5px;color:var(--text-secondary);border-bottom:1px solid var(--border-hairline);">
        Adaptive regime: <strong>${g(w)}</strong> \xB7 Weighted patristic depth ratio = <span class="mono">${u(h.when_selection_occurred?.tree_depth_ratio,3)}</span>
      </div>
      <table class="mini-table">
        <thead><tr><th>Taxon</th><th>AA</th><th class="num">\u0394LRT (Masked)</th><th class="num">% Signal</th></tr></thead>
        <tbody>
          ${h.driving_species.slice(0,6).map(T=>`<tr>
                <td class="mono">${g(T.taxon||T.species)}</td>
                <td class="mono">${g(T.aa||T.derived_aa||"-")}</td>
                <td class="num" style="color:${T.delta_lrt>0?"var(--pass-ink)":"var(--text-muted)"}">${T.delta_lrt>0?"+":""}${u(T.delta_lrt,3)}</td>
                <td class="num">${u(T.pct_signal_explained,1)}%</td>
              </tr>`).join("")}
        </tbody>
      </table>
    `}e.innerHTML=`
    <div class="inspector-card">
      <div class="inspector-head">
        <div class="inspector-title">
          <span class="mono">${g(a.formula)}</span>
          ${vt(a.verdict)}
          ${a.sectorId?`<span class="badge badge-info">Sector S${a.sectorId}</span>`:""}
          ${a.changed?`<span class="badge badge-warn">\u0394 tuned (was ${a.defaultVerdict})</span>`:""}
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button id="btn-inspect-dms" class="btn btn-sm" type="button" title="Run 19-mutant in silico Deep Mutational Scanning via ONNX WASM">
            ${s?"\u2713 DMS Cached":"Run Digital DMS"}
          </button>
          <button id="btn-inspect-cf" class="btn btn-sm" type="button" title="Run taxon-masking counterfactual leave-one-out attribution via ONNX WASM">
            ${h?"\u2713 Counterfactual Cached":"Audit Taxa (CF)"}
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
          <span class="scorecard-math">${m}</span>
          <span class="badge ${a.gates.g2?"badge-pass":"badge-basal"}">${a.gates.g2?"PASS \u2713":"FAIL \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G3 \xB7 Multiple Testing</span>
          <span class="scorecard-math">${r}</span>
          <span class="badge ${a.gates.g3?"badge-pass":a.gates.g2?"badge-warn":"badge-basal"}">${a.gates.g3?"PASS \u2713":a.gates.g2?"WARN ~":"FAIL \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G4 \xB7 Artifact Patch QC</span>
          <span class="scorecard-math">${E}</span>
          <span class="badge ${a.gates.g4?"badge-pass":"badge-fail"}">${a.gates.g4?"PASS \u2713":"FAIL \u2717"}</span>
        </div>
      </div>
    </div>

    <!-- 2. Coordinate-Aligned 4-Track Visual Evidence Canvas -->
    <div class="inspector-card">
      <div class="coord-readout" id="coord-readout">
        <span>Coord: <strong>c.${a.site}</strong></span>
        <span>AA: <strong>${g(a.consensusAa)}</strong> (${a.distinctAas} states)</span>
        <span>LRT: <strong>${u(a.lrt,2)}</strong></span>
        <span>p: <strong>${A(a.pVal)}</strong></span>
        <span>q: <strong>${A(a.qVal)}</strong></span>
        <span>Sector: <strong>${a.sectorId?"S"+a.sectorId:"\u2014"}</strong></span>
        <span>Attn Conc: <strong>${u(a.attnConcentration,3)}</strong></span>
      </div>
      <div class="tracks-wrap">${f}</div>
    </div>

    <!-- 3. Driving Lineages, Co-Selection Partners, Digital DMS & Counterfactual Proof -->
    <div class="inspector-card">
      ${x}
      ${k}
      <div class="inspector-section-title">
        <span>Top Attention-Attributed Taxa at Codon ${a.site}</span>
        <span class="mono">Root Attention Weight \xB7 State</span>
      </div>
      <table class="mini-table">
        <thead>
          <tr><th>Taxon</th><th>Codon / AA</th><th>State</th><th class="num">Root Attention</th></tr>
        </thead>
        <tbody>
          ${(a.topTaxa||[]).slice(0,6).map(b=>`<tr>
                <td class="mono" style="max-width:190px;overflow:hidden;text-overflow:ellipsis;" title="${g(b.taxon)}">${g(b.taxon)}</td>
                <td class="mono">${g(b.codon)} / <strong>${g(b.aa)}</strong></td>
                <td><span class="badge ${b.isNonCons?"badge-warn":"badge-basal"}">${b.isNonCons?"DERIVED":"CONSENSUS"}</span></td>
                <td class="num">${u(b.attn,5)}</td>
              </tr>`).join("")}
        </tbody>
      </table>

      ${y.length>0?`<div class="inspector-section-title">
              <span>Co-Selected Epistatic Partners (Click to Jump)</span>
              <span class="mono">${y.length} shown</span>
            </div>
            <table class="mini-table">
              <thead><tr><th>Partner</th><th class="num">CESI</th><th class="num">Cosine</th><th class="num">Shared</th><th class="num">FDR q</th></tr></thead>
              <tbody>
                ${y.map(b=>{let w=b.source===a.site?b.target:b.source,T=b.source===a.site?b.refV:b.refU;return`<tr style="cursor:pointer;" data-jump-site="${w}">
                      <td class="mono" style="color:var(--accent-primary);font-weight:600;">c.${w} (${g(T)}) \u2192</td>
                      <td class="num"><strong>${u(b.cesi,2)}</strong></td>
                      <td class="num">${u(b.similarity,3)}</td>
                      <td class="num">${b.sharedTaxa}</td>
                      <td class="num">${A(b.qFdr)}</td>
                    </tr>`}).join("")}
              </tbody>
            </table>`:""}
    </div>
  `,Qt(e)}function Qt(e){let n=e.querySelector("#inspector-tracks-svg"),a=e.querySelector("#track-crosshair"),i=e.querySelector("#coord-readout");if(!n||!a||!i||!t.trackLayout||!t.result)return;let{W:o,padL:d,plotW:s,L:h}=t.trackLayout;function f(l){let m=n.getBoundingClientRect(),r=(l-m.left)/Math.max(1,m.width)*o,E=Math.max(0,Math.min(1,(r-d)/s)),y=Math.max(1,Math.min(h,Math.round(E*(h-1)+1))),x=d+(y-.5)/Math.max(1,h)*s;return{site1:y,snappedX:x}}function S(l){let m=t.result.rows[l-1];m&&(i.innerHTML=`
      <span>Coord: <strong>c.${m.site}</strong></span>
      <span>AA: <strong>${g(m.consensusAa)}</strong> (${m.distinctAas} states)</span>
      <span>LRT: <strong>${u(m.lrt,2)}</strong></span>
      <span>p: <strong>${A(m.pVal)}</strong></span>
      <span>q: <strong>${A(m.qVal)}</strong></span>
      <span>Sector: <strong>${m.sectorId?"S"+m.sectorId:"\u2014"}</strong></span>
      <span>Attn Conc: <strong>${u(m.attnConcentration,3)}</strong></span>
    `)}n.addEventListener("mousemove",l=>{let{site1:m,snappedX:r}=f(l.clientX);a.setAttribute("x1",r.toFixed(1)),a.setAttribute("x2",r.toFixed(1)),a.setAttribute("opacity","0.85"),S(m)}),n.addEventListener("mouseleave",()=>{a.setAttribute("opacity","0"),S(t.activeSite)}),n.addEventListener("click",l=>{let{site1:m}=f(l.clientX);W(m,!0)})}function W(e,n=!1){if(!t.result)return;let a=Math.max(1,Math.min(t.result.rows.length,Number(e)||1));t.activeSite=a,t.mode==="pro"?(document.querySelectorAll("#cohort-tbody tr").forEach(i=>{let o=Number(i.dataset.site)===a;i.classList.toggle("selected",o),o&&n&&i.scrollIntoView({block:"nearest"})}),st(c("pro-inspector-slot"))):(document.querySelectorAll(".guided-card[data-select-site]").forEach(i=>{i.classList.toggle("active",Number(i.dataset.selectSite)===a)}),st(c("guided-inspector-slot")))}function wt(e){if(!t.result)return;let n=Array.from(document.querySelectorAll("#cohort-tbody tr[data-site]"));if(t.mode==="pro"&&n.length>0){let a=n.map(o=>Number(o.dataset.site)),i=a.indexOf(t.activeSite);i===-1?i=0:i=Math.max(0,Math.min(a.length-1,i+e)),W(a[i],!0)}else{let a=nt();if(a.length===0)return;let i=a.findIndex(o=>o.site===t.activeSite);i===-1?i=0:i=Math.max(0,Math.min(a.length-1,i+e)),W(a[i].site,!0)}}async function ut(e){if(!(!t.result||t.busy)){I(!0,`Running Digital DMS (19 AA mutants \xD7 ${e.length} site${e.length===1?"":"s"})...`);try{let n=await Y("run_dms",{sites:e});t.result.dmsRecords=n.dmsRecords;for(let a of n.dmsRecords){let i=t.result.rows[a.site-1];i&&(i.hasDms=!0)}I(!1),q(),F(`Digital DMS complete for ${e.length} codon${e.length===1?"":"s"}`)}catch(n){I(!1),F(`DMS error: ${n.message}`)}}}async function Jt(e){if(!(!t.result||t.busy)){I(!0,`Running taxon counterfactual attribution at codon ${e}...`);try{let n=await Y("audit_site",{site:e});t.result.cfRecords[String(e)]=n.record;let a=t.result.rows[e-1];a&&(a.hasCf=!0),I(!1),q(),F(`Counterfactual attribution complete for c.${e}`)}catch(n){I(!1),F(`Counterfactual error: ${n.message}`)}}}function ft(e,n,a){let i=new Blob([n],{type:a}),o=URL.createObjectURL(i),d=document.createElement("a");d.href=o,d.download=e,document.body.appendChild(d),d.click(),d.remove(),setTimeout(()=>URL.revokeObjectURL(o),1e3)}function Ft(e,n){if(!t.result)return;let a=nt(),o=[["site","verdict","changed_vs_default","consensus_aa","distinct_aas","lrt","p_value","q_value","attn_concentration","sector_id","qc_patch","formula"].join(e)];for(let s of a)o.push([s.site,s.verdict,s.changed?1:0,s.consensusAa,s.distinctAas,s.lrt,s.pVal,s.qVal,s.attnConcentration,s.sectorId??"",s.patch?`QC#${s.patch.id}`:"",`"${s.formula}"`].join(e));let d=(t.result.meta.alignmentName||"hyphaeon").replace(/\.[^.]+$/,"");ft(`${d}_hyphaeon_cohort.${n}`,o.join(`
`)+`
`,e==="	"?"text/tab-separated-values":"text/csv"),F(`Exported ${a.length} rows as .${n}`)}function Xt(e){if(!t.result)return;let n=(t.result.meta.alignmentName||"hyphaeon").replace(/\.[^.]+$/,"");if(e==="tsv")return Ft("	","tsv");if(e==="csv")return Ft(",","csv");if(e==="json"){ft(`${n}_hyphaeon_session.json`,JSON.stringify(t.result,null,2),"application/json"),F("Exported complete JSON session record");return}if(e==="svg"){let a=document.querySelector("#inspector-tracks-svg");if(!a)return F("No Inspector SVG active");let i=`<?xml version="1.0" encoding="UTF-8"?>
${a.outerHTML}`;ft(`${n}_codon${t.activeSite}_tracks.svg`,i,"image/svg+xml"),F(`Exported vector SVG for codon c.${t.activeSite}`);return}if(e==="cli"){let a=mt({module:t.module,meta:t.result.meta,params:t.params});navigator.clipboard?.writeText(a).then(()=>F("Copied reproducible hyphaeon CLI command"),()=>F(a))}}function kt(){if(!t.result)return;let e=t.result.rows[t.activeSite-1];if(!e)return;let n=JSON.stringify({site:e.site,formula:e.formula,verdict:e.verdict,lrt:e.lrt,p_value:e.pVal,q_value:e.qVal,gates:e.gates,sector:e.sectorId?`S${e.sectorId}`:null});navigator.clipboard?.writeText(n).then(()=>F(`Copied ${e.formula} (${e.verdict})`),()=>F(`Active: ${e.formula}`))}function Kt(){let e=c("pack-select");e.innerHTML=P.map(s=>`<option value="${g(s.id)}">${g(s.name)}</option>`).join(""),e.addEventListener("change",()=>It(e.value)),c("btn-mode-guided").addEventListener("click",()=>X("guided")),c("btn-mode-pro").addEventListener("click",()=>X("pro")),document.querySelectorAll(".module-tab").forEach(s=>{s.addEventListener("click",()=>Ot(s.dataset.module))}),c("btn-toggle-advanced").addEventListener("click",()=>{t.advancedOpen=!t.advancedOpen,document.body.classList.toggle("show-advanced",t.advancedOpen),c("btn-toggle-advanced").textContent=t.advancedOpen?"Advanced Parameters \u25B4":"Advanced Parameters \u25BE"}),c("param-model").addEventListener("change",()=>{let s=c("param-model").value;s===t.modelVariant||!t.cachedAlignmentText||(t.modelVariant=s,gt({packId:t.packId,alignmentName:t.cachedAlignmentName,treeName:t.cachedTreeName,alignmentText:t.cachedAlignmentText,treeText:t.cachedTreeText,modelVariant:s,params:t.params}))});for(let s of Pt){let h=c(s.id);h&&h.addEventListener("input",()=>{let f=s.parse(h.value);Number.isFinite(f)&&(t.params[s.key]=f,t.activePreset="",Z(),K())})}document.addEventListener("click",s=>{let h=s.target.closest("[data-preset]");if(h){jt(h.dataset.preset);return}let f=s.target.closest("[data-facet]");if(f){t.filterFacet=f.dataset.facet,q();return}let S=s.target.closest("th[data-sort]");if(S){let y=S.dataset.sort;t.sortCol===y?t.sortDir=t.sortDir==="asc"?"desc":"asc":(t.sortCol=y,t.sortDir=y==="site"||y==="pVal"||y==="qVal"?"asc":"desc"),at();return}let l=s.target.closest(".copy-formula[data-copy]");if(l){s.stopPropagation(),navigator.clipboard?.writeText(l.dataset.copy).catch(()=>{}),F(`Copied ${l.dataset.copy}`);return}let m=s.target.closest("#cohort-tbody tr[data-site]");if(m){W(Number(m.dataset.site),!1);return}let r=s.target.closest(".guided-card[data-select-site]");if(r){W(Number(r.dataset.selectSite),!1);return}let E=s.target.closest("tr[data-jump-site]");if(E){W(Number(E.dataset.jumpSite),!0);return}if(s.target.closest("#btn-inspect-dms")){ut([t.activeSite]);return}if(s.target.closest("#btn-inspect-cf")){Jt(t.activeSite);return}if(s.target.closest("#btn-inspect-copy")){kt();return}if(s.target.closest("#btn-dms-active")){ut([t.activeSite]);return}if(s.target.closest("#btn-dms-top8")){let y=[...t.result.rows].filter(x=>!x.gates||x.gates.g1).sort((x,k)=>k.lrt-x.lrt).slice(0,8).map(x=>x.site);ut(y);return}if(s.target.closest("#btn-run-pheno")){t.params.phenoPreset=c("pheno-preset-sel")?.value||"",t.params.phenoForeground=c("pheno-fg-input")?.value?.trim()||"",K();return}if(s.target.closest("#btn-run-temp")){t.params.temporalSweepMode=c("temp-mode-sel")?.value||"auto",t.params.temporalBandwidth=Number(c("temp-bw-in")?.value||0),K();return}s.target.closest(".dropdown")||(c("export-dropdown").classList.add("hidden"),c("btn-export-menu").setAttribute("aria-expanded","false"))}),c("delta-pill").addEventListener("click",()=>{!t.result||!t.result.summary.deltaChanged||(t.filterFacet=t.filterFacet==="CHANGED"?"all":"CHANGED",q())}),c("btn-reset-params").addEventListener("click",Et),c("pro-search").addEventListener("input",s=>{t.searchQuery=s.target.value,at()}),c("btn-export-menu").addEventListener("click",()=>{let h=c("export-dropdown").classList.toggle("hidden");c("btn-export-menu").setAttribute("aria-expanded",String(!h))}),document.querySelectorAll("[data-export]").forEach(s=>{s.addEventListener("click",()=>{c("export-dropdown").classList.add("hidden"),Xt(s.dataset.export)})});let n=()=>c("upload-modal").classList.remove("hidden"),a=()=>c("upload-modal").classList.add("hidden");c("btn-upload").addEventListener("click",n),c("btn-close-upload").addEventListener("click",a),c("btn-cancel-upload").addEventListener("click",a);let i=c("dropzone"),o=c("file-input");i.addEventListener("click",()=>o.click()),i.addEventListener("dragover",s=>{s.preventDefault(),i.classList.add("dragover")}),i.addEventListener("dragleave",()=>i.classList.remove("dragover")),i.addEventListener("drop",s=>{s.preventDefault(),i.classList.remove("dragover"),Mt(s.dataTransfer.files)}),o.addEventListener("change",()=>Mt(o.files)),c("btn-run-upload").addEventListener("click",()=>{let s=c("upload-fasta").value.trim();if(!s)return F("Please paste or drop a codon FASTA alignment");let h=c("upload-tree").value.trim()||null,f=c("upload-fg").value.trim(),S=c("upload-model").value;a(),t.packId="custom",t.modelVariant=S,t.cachedAlignmentText=s,t.cachedTreeText=h,t.cachedAlignmentName=t.cachedAlignmentName||"custom.fasta",t.cachedTreeName=h?t.cachedTreeName||"custom.nwk":null,t.params={...t.params,phenoForeground:f,phenoPreset:""},gt({packId:"custom",alignmentName:t.cachedAlignmentName,treeName:t.cachedTreeName,alignmentText:s,treeText:h,modelVariant:S,params:t.params})});let d=()=>{let s=c("shortcuts-modal");s.classList.contains("hidden")&&t.result&&(c("modal-cli-preview").textContent=mt({module:t.module,meta:t.result.meta,params:t.params})),s.classList.toggle("hidden")};c("btn-shortcuts").addEventListener("click",d),c("btn-close-shortcuts").addEventListener("click",()=>c("shortcuts-modal").classList.add("hidden")),window.addEventListener("keydown",s=>{let h=s.target?.tagName,f=h==="INPUT"||h==="TEXTAREA"||h==="SELECT";if(s.key==="Escape"){c("upload-modal").classList.add("hidden"),c("shortcuts-modal").classList.add("hidden"),c("export-dropdown").classList.add("hidden"),f&&(s.target===c("pro-search")&&(c("pro-search").value="",t.searchQuery="",at()),s.target.blur());return}f||s.metaKey||s.ctrlKey||s.altKey||(s.key==="m"||s.key==="M"?(s.preventDefault(),X(t.mode==="guided"?"pro":"guided")):s.key==="j"||s.key==="ArrowDown"?(s.preventDefault(),wt(1)):s.key==="k"||s.key==="ArrowUp"?(s.preventDefault(),wt(-1)):s.key==="/"?(s.preventDefault(),t.mode!=="pro"&&X("pro"),c("pro-search").focus(),c("pro-search").select()):s.key==="r"||s.key==="R"?(s.preventDefault(),Et()):s.key==="c"||s.key==="C"?(s.preventDefault(),kt()):s.key==="?"&&(s.preventDefault(),d()))})}async function Mt(e){for(let n of Array.from(e||[])){let a=await n.text(),i=n.name.toLowerCase();i.endsWith(".nwk")||i.endsWith(".tree")||i.endsWith(".tre")?(c("upload-tree").value=a,t.cachedTreeName=n.name,F(`Loaded tree: ${n.name}`)):(c("upload-fasta").value=a,t.cachedAlignmentName=n.name,F(`Loaded alignment: ${n.name}`))}}async function Yt(){Kt(),X(Bt(),!1);try{let e=await Y("init");t.manifest=e.manifest,t.phenoPresets=e.presets||[];let n=new URL(window.location.href).searchParams.get("pack"),a=P.some(i=>i.id===n)?n:P[0].id;await It(a)}catch(e){I(!1),F(`Init failed: ${e.message}`)}}Yt();
