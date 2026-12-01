var H=[{id:"bat_oas1",name:"Bat OAS1 (Innate Immunity)",shortName:"Bat OAS1",category:"Selection & Epistasis",organism:"Chiroptera (12 taxa \xB7 346 codons)",description:"Antiviral 2'-5'-oligoadenylate synthetase 1 across bat lineages. Rapid benchmark for episodic positive selection (MEME), omnibus gene testing (BUSTED), and branch co-selection.",fastaUrl:"./examples/bat_oas1.fasta",treeUrl:"./examples/bat_oas1.nwk",alignmentFile:"bat_oas1.fasta",treeFile:"bat_oas1.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"smc6",name:"Mammalian Smc6 (Antiviral Restriction)",shortName:"Smc6",category:"Selection & Epistasis",organism:"Primates / Mammals (21 taxa \xB7 1,093 codons)",description:"Structural Maintenance of Chromosomes 6 targeted by hepatitis B virus HBx. Classic positive-selection arms-race benchmark across deep mammalian time.",fastaUrl:"./examples/Smc6.fasta",treeUrl:"./examples/Smc6.nwk",alignmentFile:"Smc6.fasta",treeFile:"Smc6.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"camelid",name:"Camelid VHH (Nanobody Domain)",shortName:"Camelid VHH",category:"Selection & QC",organism:"Camelidae (212 codons)",description:"Heavy-chain-only antibody variable domain exhibiting intense diversifying selection concentrated across complementarity-determining regions (CDRs).",fastaUrl:"./examples/camelid.fasta",treeUrl:"./examples/camelid.nwk",alignmentFile:"camelid.fasta",treeFile:"camelid.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"hiv1_rt",name:"HIV-1 RT (Drug Resistance Epistasis)",shortName:"HIV-1 RT",category:"Epistasis & Digital DMS",organism:"HIV-1 Subtype B (256 taxa \xB7 335 codons)",description:"Antiretroviral-treated HIV-1 Reverse Transcriptase. Unsupervised isolation of the Q151M multi-drug resistance complex (F116\u2194Q151) and antagonistic TAM-1 vs. TAM-2 pathways.",fastaUrl:"./examples/HIV1_RT.fasta",treeUrl:"./examples/HIV1_RT.nwk",alignmentFile:"HIV1_RT.fasta",treeFile:"HIV1_RT.nwk",modelVariant:"general",defaultModule:"epistasis",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"rho_marine",name:"Rhodopsin (Marine Diving PhyloWAS)",shortName:"Rhodopsin PhyloWAS",category:"Phenotype (TN93 Tree-Free)",organism:"Mammalia \xB7 Tree-Free veg/tn93 WASM",description:"Convergent spectral tuning in marine diving mammals (cetaceans & pinnipeds). Runs tree-free via compiled veg/tn93 WASM distances and PhyloWAS/PARS directional projection.",fastaUrl:"./examples/RHO.fasta",treeUrl:null,alignmentFile:"RHO.fasta",treeFile:null,modelVariant:"general",defaultModule:"phenotype",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:500,phenoForeground:"turTru,balMus,balPhys,orcOrc,delDelp,phyCat,phoVit,halGryp,mirLeo,zalCali,odoRos",phenoAlpha:.05,phenoPermulations:0}},{id:"h5n1_ha",name:"Avian Influenza H5N1 HA (Temporal Waves)",shortName:"H5N1 HA Temporal",category:"Temporal Surveillance",organism:"Influenza A H5N1 (97 dated taxa \xB7 566 codons)",description:"Longitudinal H5N1 hemagglutinin surveillance alignment with calendar-dated headers. Computes continuous directional selection velocity waves, fPCA shape gates, and date-shuffle nulls.",fastaUrl:"./examples/H5N1_HA_geo.fasta",treeUrl:"./examples/H5N1_HA.nwk",alignmentFile:"H5N1_HA_geo.fasta",treeFile:"H5N1_HA.nwk",modelVariant:"general",defaultModule:"temporal",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:500,temporalSweepMode:"auto",temporalBandwidth:0,temporalPermAlpha:.05,temporalMinR2:.35,temporalPerms:200}}],ne=[{id:"balanced",name:"Default Balanced",hint:"Standard MEME \u03B1=0.05, FDR q\u22640.10, CESI\u22652.0, QC patch p\u22640.01",params:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5}},{id:"stringent",name:"Stringent Curation",hint:"High-specificity reference calls: \u03B1=0.01, q\u22640.05, LRT\u22656.0, CESI\u22653.5",params:{alphaMeme:.01,qFdr:.05,lrtMin:6,patchPThresh:.05,minSim:.4,minCesi:3.5,maxEdgeFdr:.01,minCoherence:.6}},{id:"sensitive",name:"High-Sensitivity Screening",hint:"Exploratory / low-divergence screen: \u03B1=0.10, q\u22640.20, LRT\u22651.5, CESI\u22651.5",params:{alphaMeme:.1,qFdr:.2,lrtMin:1.5,patchPThresh:.001,minSim:.25,minCesi:1.5,maxEdgeFdr:.1,minCoherence:.4}}];function ue({module:t,meta:s,params:a}){let o=s?.alignmentName||"alignment.fasta",i=s?.treeName?` -t ${s.treeName}`:" --use-tn93",p=s?.modelVariant==="viral"?" --model-variant viral":"",d=s?.maxSpecies&&(s.downsampled||s.maxSpecies!==256)?` --max-species ${s.maxSpecies}`:"";if(t==="epistasis")return`hyphaeon epistasis -a ${o}${i}${p}${d} --min-sim ${a.minSim} --max-fdr ${a.maxEdgeFdr} --min-coherence ${a.minCoherence} --n-permutations ${a.nPermutations} -o epistasis.json -c edges.csv`;if(t==="dms")return`hyphaeon dms -a ${o}${i}${p}${d} -o dms.json -c dms.csv`;if(t==="phenotype"){let C=a.phenoForeground?` -fg "${a.phenoForeground}"`:a.phenoPreset?` --preset ${a.phenoPreset}`:" --preset marine";return`hyphaeon phenotype -a ${o}${i}${p}${d}${C} --alpha ${a.phenoAlpha} --permulations ${a.phenoPermulations||0} --n-permutations ${a.nPermutations} -o phenotype.json -c phenotype_sites.csv`}if(t==="temporal"){let C=a.temporalBandwidth>0?` -bw ${a.temporalBandwidth}`:"";return`hyphaeon temporal -a ${o}${i}${p}${d} --sweep-mode ${a.temporalSweepMode}${C} -B ${a.temporalPerms} --perm-alpha ${a.temporalPermAlpha} -o temporal_summary.json`}return`hyphaeon meme -a ${o}${i}${p}${d} --filter --filter-p-thresh ${a.patchPThresh} -o results.json -c results.csv`}var be=["#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9"];function Q(t){return t?be[(t-1)%be.length]:"#94A3B8"}function Se(t,s){let i=Math.min(1,Math.max(0,t.lrt/Math.max(8,s))),p=Math.max(1.5,i*48),d=t.verdict==="SELECTED"?"#059669":t.verdict==="ARTIFACT"?"#E11D48":t.verdict==="SUGGESTIVE"?"#D97706":t.verdict==="INVARIABLE"?"#CBD5E1":"#64748B",C=Math.max(2,Math.round((t.attnConcentration||0)*12)),w=t.sectorId?`<circle cx="64" cy="9" r="3.5" fill="${Q(t.sectorId)}" />`:'<circle cx="64" cy="9" r="2" fill="#E2E8F0" />';return`<svg width="72" height="18" viewBox="0 0 72 18" aria-hidden="true" style="display:block;">
    <rect x="0" y="5" width="48" height="8" rx="1.5" fill="#F1F5F9" />
    <rect x="0" y="5" width="${p.toFixed(1)}" height="8" rx="1.5" fill="${d}" />
    <rect x="52" y="${(15-C).toFixed(1)}" width="5" height="${C}" rx="1" fill="#1D4ED8" opacity="0.75" />
    ${w}
  </svg>`}function Ce({result:t,activeSite:s,module:a}){let o=t.rows||[],i=o.length;if(i===0)return{svgHtml:"",layout:null};let p=640,d=44,C=14,w=p-d-C,k=18,T=34,m=66,u=44,n=124,r=74,l=214,g=68,f=302,y=h=>d+(h-.5)/Math.max(1,i)*w,$=Math.max(1,Math.floor(i/450)),L=`<rect x="${d}" y="${k}" width="${w}" height="${T}" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1" />`,A=Math.min(i,120),R=w/A;for(let h=0;h<A;h++){let b=Math.floor(h/A*i),E=Math.max(b+1,Math.floor((h+1)/A*i)),S=0;for(let N=b;N<E;N++)S+=o[N].entropy||0;let P=S/(E-b),B=Math.min(.65,P/3);B>.03&&(L+=`<rect x="${(d+h*R).toFixed(1)}" y="${k+20}" width="${Math.max(1,R).toFixed(1)}" height="12" fill="#94A3B8" opacity="${B.toFixed(2)}" />`)}for(let h of t.patches||[]){let b=y(h.start),E=Math.max(b+3,y(h.end));L+=`<rect x="${b.toFixed(1)}" y="${k+1}" width="${(E-b).toFixed(1)}" height="${T-2}" fill="#FFF1F2" stroke="#E11D48" stroke-width="1" opacity="0.9" />`,L+=`<text x="${(b+2).toFixed(1)}" y="${k+12}" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="600" fill="#E11D48">QC#${h.id}</text>`}for(let h of(t.epistasis?.sectors||[]).slice(0,6)){let b=Q(h.id);for(let E of h.sites){let S=y(E);L+=`<rect x="${(S-1.5).toFixed(1)}" y="${k+3}" width="3" height="11" rx="1" fill="${b}" />`}}let D=`<rect x="${d}" y="${m}" width="${w}" height="${u}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`,V=m+u-10;D+=`<line x1="${d}" y1="${V}" x2="${d+w}" y2="${V}" stroke="#CBD5E1" stroke-width="1" />`;let xe=t.epistasis?.edges||[],ie=xe.filter(h=>h.source===s||h.target===s).slice(0,16),De=ie.length>0?ie:xe.slice(0,10),ce=ie.length>0;for(let h of De){let b=y(h.source),E=y(h.target),S=(b+E)/2,P=Math.abs(E-b),B=Math.min(u-14,Math.max(8,P/w*44)),N=ce?Math.min(2.4,.9+h.cesi/8):.9,q=ce?"#1D4ED8":"#94A3B8",Y=ce?.78:.45;D+=`<path d="M ${b.toFixed(1)} ${V} Q ${S.toFixed(1)} ${(V-B).toFixed(1)} ${E.toFixed(1)} ${V}" fill="none" stroke="${q}" stroke-width="${N.toFixed(1)}" opacity="${Y}" />`}for(let h of o){if(h.verdict==="NEUTRAL"||h.verdict==="INVARIABLE")continue;let b=y(h.site),E=h.verdict==="SELECTED"?"#059669":h.verdict==="ARTIFACT"?"#E11D48":"#D97706";D+=`<rect x="${(b-1.3).toFixed(1)}" y="${V-4}" width="2.6" height="9" rx="1" fill="${E}" />`}let G=8;for(let h of o)h.lrt>G&&(G=h.lrt);G=Math.ceil(G*1.08);let le=h=>n+r-4-Math.max(0,h)/G*(r-10),de=[];for(let h=0;h<i;h+=$){let b=o[h].lrt,E=h;for(let S=h+1;S<Math.min(i,h+$);S++)o[S].lrt>b&&(b=o[S].lrt,E=S);de.push(`${y(E+1).toFixed(1)},${le(b).toFixed(1)}`)}let Ve=`${y(1).toFixed(1)},${(n+r-4).toFixed(1)} ${de.join(" ")} ${y(i).toFixed(1)},${(n+r-4).toFixed(1)}`,K=le(t.params?.lrtMin??3),U=`<rect x="${d}" y="${n}" width="${w}" height="${r}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;U+=`<text x="${d-5}" y="${n+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">${G}</text>`,U+=`<text x="${d-5}" y="${n+r-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">0</text>`,U+=`<polygon points="${Ve}" fill="#1D4ED8" opacity="0.10" />`,U+=`<polyline points="${de.join(" ")}" fill="none" stroke="#1D4ED8" stroke-width="1.3" />`,K>=n+2&&K<=n+r-2&&(U+=`<line x1="${d}" y1="${K.toFixed(1)}" x2="${d+w}" y2="${K.toFixed(1)}" stroke="#D97706" stroke-width="1" stroke-dasharray="4,3" />`,U+=`<text x="${d+w-3}" y="${(K-3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#D97706">LRT\u2265${t.params?.lrtMin??3}</text>`);let se=o[Math.max(0,Math.min(i-1,s-1))],W=y(se.site);U+=`<circle cx="${W.toFixed(1)}" cy="${le(se.lrt).toFixed(1)}" r="3.6" fill="#FFFFFF" stroke="#1D4ED8" stroke-width="2" />`;let pe="TRACK 4 \xB7 BRANCH ATTENTION CONCENTRATION (LINEAGE BURST EXCURSION)",I=`<rect x="${d}" y="${l}" width="${w}" height="${g}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;if(a==="phenotype"&&t.phenotype&&Array.isArray(t.phenotype.rhoProfile)&&t.phenotype.rhoProfile.length===i){pe="TRACK 4 \xB7 PHYLOWAS DIRECTIONAL PROJECTION \u03C1 (FG+ EMERALD / BG+ BLUE)";let h=t.phenotype.rhoProfile,b=.25;for(let S of h)Math.abs(S)>b&&(b=Math.abs(S));let E=l+g/2;I+=`<line x1="${d}" y1="${E.toFixed(1)}" x2="${d+w}" y2="${E.toFixed(1)}" stroke="#CBD5E1" stroke-width="1" />`,I+=`<text x="${d-5}" y="${l+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#059669">+${b.toFixed(2)}</text>`,I+=`<text x="${d-5}" y="${l+g-3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#1D4ED8">-${b.toFixed(2)}</text>`;for(let S=0;S<i;S+=$){let P=h[S];for(let z=S+1;z<Math.min(i,S+$);z++)Math.abs(h[z])>Math.abs(P)&&(P=h[z]);if(Math.abs(P)<1e-4)continue;let B=y(S+1),N=Math.abs(P)/b*(g/2-4),q=P>=0?E-N:E,Y=P>=0?"#059669":"#1D4ED8";I+=`<line x1="${B.toFixed(1)}" y1="${q.toFixed(1)}" x2="${B.toFixed(1)}" y2="${(q+N).toFixed(1)}" stroke="${Y}" stroke-width="${Math.max(1.2,w/(i/$)).toFixed(1)}" />`}}else if(a==="temporal"&&t.temporal&&Array.isArray(t.temporal.denseT)&&t.temporal.denseT.length>2){let h=t.temporal,b=h.curves?.[s]||h.waves?.[0]?.curve||null;if(pe=!!h.curves?.[s]?`TRACK 4 \xB7 CODON ${s} SELECTION VELOCITY v_sel(t) (${h.tMin}\u2013${h.tMax})`:`TRACK 4 \xB7 PRINCIPAL SELECTION WAVE 1 (${h.tMin}\u2013${h.tMax})`,b&&b.length>1){let S=1/0,P=-1/0;for(let q of b)q<S&&(S=q),q>P&&(P=q);let B=Math.max(1e-6,P-S),N=b.map((q,Y)=>{let z=d+Y/(b.length-1)*w,He=l+g-6-(q-S)/B*(g-14);return`${z.toFixed(1)},${He.toFixed(1)}`});I+=`<text x="${d-5}" y="${l+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#64748B">${P.toExponential(1)}</text>`,I+=`<text x="${d-5}" y="${l+g-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#64748B">${S.toExponential(1)}</text>`,I+=`<polyline points="${N.join(" ")}" fill="none" stroke="#0072B2" stroke-width="1.8" />`,I+=`<text x="${d+4}" y="${l+g-3}" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#475569">${h.tMin}</text>`,I+=`<text x="${d+w-4}" y="${l+g-3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#475569">${h.tMax}</text>`}}else{let h=.25;for(let S of o)(S.attnConcentration||0)>h&&(h=S.attnConcentration);h=Math.min(1,Math.ceil(h*20)/20);let b=S=>l+g-4-Math.max(0,Math.min(1,S/h))*(g-10),E=[];for(let S=0;S<i;S+=$){let P=o[S].attnConcentration||0,B=S;for(let N=S+1;N<Math.min(i,S+$);N++)(o[N].attnConcentration||0)>P&&(P=o[N].attnConcentration||0,B=N);E.push(`${y(B+1).toFixed(1)},${b(P).toFixed(1)}`)}I+=`<text x="${d-5}" y="${l+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">${h.toFixed(2)}</text>`,I+=`<text x="${d-5}" y="${l+g-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">0.00</text>`,I+=`<line x1="${d}" y1="${b(h*.5).toFixed(1)}" x2="${d+w}" y2="${b(h*.5).toFixed(1)}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="3,3" />`,I+=`<polyline points="${E.join(" ")}" fill="none" stroke="#059669" stroke-width="1.3" />`,I+=`<circle cx="${W.toFixed(1)}" cy="${b(se.attnConcentration||0).toFixed(1)}" r="3.4" fill="#FFFFFF" stroke="#059669" stroke-width="2" />`}let me="",ye=6;for(let h=0;h<=ye;h++){let b=Math.max(1,Math.round(1+h/ye*(i-1))),E=y(b);me+=`<line x1="${E.toFixed(1)}" y1="${l+g}" x2="${E.toFixed(1)}" y2="${l+g+4}" stroke="#94A3B8" stroke-width="1" />`,me+=`<text x="${E.toFixed(1)}" y="${f-4}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#64748B">${b}</text>`}return{svgHtml:`<svg id="inspector-tracks-svg" class="tracks-svg" viewBox="0 0 ${p} ${f}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Coordinate-aligned 4-track evolutionary evidence canvas">
    <rect x="0" y="0" width="${p}" height="${f}" fill="#FFFFFF" />
    <text x="${d}" y="12" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 1 \xB7 VARIABILITY, EPISTATIC SECTORS &amp; QC ARTIFACT PATCHES</text>
    ${L}
    <text x="${d}" y="60" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 2 \xB7 DISCRETE VERDICTS &amp; CO-SELECTION ARCS (ANCHORED AT CODON ${se.site})</text>
    ${D}
    <text x="${d}" y="118" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 3 \xB7 NEURAL SELECTION PROFILE (LRT_s)</text>
    ${U}
    <text x="${d}" y="208" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">${pe}</text>
    ${I}
    ${me}
    <!-- Active selection pinned vertical hairline -->
    <line x1="${W.toFixed(1)}" y1="${k}" x2="${W.toFixed(1)}" y2="${l+g}" stroke="#1D4ED8" stroke-width="1.2" opacity="0.6" />
    <!-- Interactive hover scrubbing crosshair (updated at 60fps without re-rendering SVG) -->
    <line id="track-crosshair" x1="${W.toFixed(1)}" y1="${k}" x2="${W.toFixed(1)}" y2="${l+g}" stroke="#0F172A" stroke-width="1" stroke-dasharray="2,2" opacity="0" />
  </svg>`,layout:{W:p,H:f,padL:d,padR:C,plotW:w,L:i}}}var Le="hyphaeon_density_mode",e={mode:"guided",module:"selection",packId:H[0].id,busy:!1,advancedOpen:!1,manifest:null,phenoPresets:[],params:{...H[0].defaultParams},defaultParams:{...H[0].defaultParams},activePreset:"balanced",modelVariant:H[0].modelVariant,maxSpecies:256,cachedAlignmentText:null,cachedTreeText:null,cachedAlignmentName:H[0].alignmentFile,cachedTreeName:H[0].treeFile,result:null,activeSite:1,filterFacet:"all",searchQuery:"",sortCol:"lrt",sortDir:"desc",trackLayout:null,hoverSite:null},$e=new Worker("./worker.js",{type:"module"}),_e=1,ge=new Map;$e.onmessage=t=>{let s=t.data||{};if(s.type==="progress"){Be(s.stage,s.done,s.total,s.message);return}let a=ge.get(s.reqId);a&&(ge.delete(s.reqId),s.ok?a.resolve(s):a.reject(new Error(s.error||"Worker computation failed")))};$e.onerror=t=>{F(`Worker error: ${t.message||"Unexpected failure"}`),_(!1)};function ae(t,s={}){return new Promise((a,o)=>{let i=_e++;ge.set(i,{resolve:a,reject:o}),$e.postMessage({reqId:i,type:t,payload:s})})}var c=t=>document.getElementById(t);function x(t){return String(t??"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;")}function M(t){return t==null||!Number.isFinite(t)?"\u2014":t===0?"<1e-16":t<.001?t.toExponential(2):t.toFixed(4)}function v(t,s=2){return t==null||!Number.isFinite(t)?"\u2014":Number(t).toFixed(s)}function ve(t){switch(t){case"SELECTED":return'<span class="badge badge-pass">\u2713 SELECTED</span>';case"SUGGESTIVE":return'<span class="badge badge-warn">~ SUGGESTIVE</span>';case"ARTIFACT":return'<span class="badge badge-fail">\u2717 ARTIFACT</span>';case"INVARIABLE":return'<span class="badge badge-basal">\xB7 INVARIABLE</span>';default:return'<span class="badge badge-basal">\xB7 NEUTRAL</span>'}}function Re(t){return`<span class="gate-strip" title="G1: Variability \xB7 G2: MEME p\u2264\u03B1 & LRT\u2265min \xB7 G3: BH FDR q\u2264cut \xB7 G4: Clean QC Patch">
    <span class="gate-chip ${t.g1?"pass":"muted"}">G1${t.g1?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${t.g2?"pass":"muted"}">G2${t.g2?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${t.g3?"pass":"muted"}">G3${t.g3?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${t.g4?"pass":"fail"}">G4${t.g4?"\u2713":"\u2717"}</span>
  </span>`}var we=null;function F(t){let s=c("toast");s.textContent=t,s.classList.remove("hidden"),clearTimeout(we),we=setTimeout(()=>s.classList.add("hidden"),2600)}function _(t,s=""){e.busy=t;let a=c("status-dot"),o=c("progress-banner");t?(a.classList.add("busy"),o.classList.remove("hidden"),s&&(c("progress-text").textContent=s)):(a.classList.remove("busy"),o.classList.add("hidden"))}function Be(t,s,a,o){c("progress-banner").classList.remove("hidden");let i=a>0?Math.max(4,Math.min(100,Math.round(s/a*100))):50;c("progress-fill").style.width=`${i}%`,c("progress-text").textContent=o||`${t}: ${i}%`}function qe(){let s=new URL(window.location.href).searchParams.get("mode");return s==="pro"||s==="workbench"?"pro":s==="guided"?"guided":localStorage.getItem(Le)==="pro"?"pro":"guided"}function Z(t,s=!0){if(e.mode=t==="pro"?"pro":"guided",document.body.classList.toggle("mode-pro",e.mode==="pro"),document.body.classList.toggle("mode-guided",e.mode==="guided"),c("btn-mode-guided").classList.toggle("active",e.mode==="guided"),c("btn-mode-pro").classList.toggle("active",e.mode==="pro"),localStorage.setItem(Le,e.mode),s){let a=new URL(window.location.href);a.searchParams.set("mode",e.mode),window.history.replaceState({},"",a.toString())}j()}function Ue(t){e.module=t,document.querySelectorAll(".module-tab").forEach(s=>{let a=s.dataset.module===t;s.classList.toggle("active",a),s.setAttribute("aria-selected",String(a))}),j()}var Pe=[{id:"param-alpha",key:"alphaMeme",parse:Number},{id:"param-qfdr",key:"qFdr",parse:Number},{id:"param-lrtmin",key:"lrtMin",parse:Number},{id:"param-patchp",key:"patchPThresh",parse:Number},{id:"param-minsim",key:"minSim",parse:Number},{id:"param-mincesi",key:"minCesi",parse:Number},{id:"param-mincoh",key:"minCoherence",parse:Number}];function O(){c("param-model").value=e.modelVariant;let t=c("param-maxspecies");t&&(t.value=String(e.maxSpecies),t.closest(".param-group")?.classList.toggle("modified",e.maxSpecies!==256));let s=c("upload-maxspecies");s&&(s.value=String(e.maxSpecies));for(let a of Pe){let o=c(a.id);o&&e.params[a.key]!==void 0&&(o.value=String(e.params[a.key]));let i=o?.closest(".param-group");if(i){let p=e.defaultParams[a.key],d=e.params[a.key],C=p!==void 0&&Math.abs(Number(d)-Number(p))>1e-9;i.classList.toggle("modified",C)}}Oe()}function Oe(){let t=c("ribbon-presets"),s=c("guided-presets");t.innerHTML=ne.map(a=>`<button class="preset-pill ${e.activePreset===a.id?"active":""}" data-preset="${a.id}" title="${x(a.hint)}" type="button">${x(a.name.split(" ")[0])}</button>`).join(""),s.innerHTML=ne.map(a=>`<button class="guided-preset-btn ${e.activePreset===a.id?"active":""}" data-preset="${a.id}" title="${x(a.hint)}" type="button">${x(a.name)}</button>`).join("")}var Te=null;function ee(){clearTimeout(Te),Te=setTimeout(async()=>{if(e.result)try{let t=await ae("recompute",{params:e.params});e.result=t.result,j()}catch(t){F(`Recompute error: ${t.message}`)}},40)}function je(t){let s=ne.find(a=>a.id===t);s&&(e.activePreset=t,e.params={...e.params,...s.params},O(),ee())}function Ae(){if(e.params={...e.defaultParams},e.activePreset="balanced",e.filterFacet==="CHANGED"&&(e.filterFacet="all"),e.maxSpecies!==256&&e.cachedAlignmentText){e.maxSpecies=256,O(),te({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:e.modelVariant,maxSpecies:e.maxSpecies,params:e.params}),F("Parameters and N_max reset to pack defaults");return}O(),ee(),F("Parameters reset to loaded pack defaults")}async function Ne(t){let s=H.find(a=>a.id===t)||H[0];e.packId=s.id,c("pack-select").value=s.id,e.modelVariant=s.modelVariant,e.params={...s.defaultParams},e.defaultParams={...s.defaultParams},e.activePreset="balanced",e.filterFacet="all",e.searchQuery="",c("pro-search").value="",O(),_(!0,`Fetching ${s.name} alignment...`);try{let a=await fetch(s.fastaUrl);if(!a.ok)throw new Error(`Failed to fetch ${s.fastaUrl}`);let o=await a.text(),i=null;if(s.treeUrl){let p=await fetch(s.treeUrl);p.ok&&(i=await p.text())}e.cachedAlignmentText=o,e.cachedTreeText=i,e.cachedAlignmentName=s.alignmentFile,e.cachedTreeName=s.treeFile,await te({packId:s.id,alignmentName:s.alignmentFile,treeName:s.treeFile,alignmentText:o,treeText:i,modelVariant:s.modelVariant,maxSpecies:e.maxSpecies,params:e.params,targetModule:s.defaultModule})}catch(a){_(!1),F(`Pack load error: ${a.message}`)}}async function te({packId:t,alignmentName:s,treeName:a,alignmentText:o,treeText:i,modelVariant:p,maxSpecies:d=e.maxSpecies,params:C,targetModule:w=null}){_(!0,`Running local ONNX WASM inference (${p}.onnx, N_max=${d})...`);try{let k=await ae("analyze",{packId:t,alignmentName:s,treeName:a,alignmentText:o,treeText:i,modelVariant:p,maxSpecies:d,params:C});e.result=k.result,e.defaultParams={...k.result.defaultParams},e.params={...k.result.params},O();let T=[...e.result.rows].sort((u,n)=>n.lrt-u.lrt),m=e.result.rows.find(u=>u.verdict==="SELECTED")||e.result.rows.find(u=>u.verdict==="ARTIFACT")||T[0];e.activeSite=m?m.site:1,w&&(e.module=w,document.querySelectorAll(".module-tab").forEach(u=>{let n=u.dataset.module===w;u.classList.toggle("active",n),u.setAttribute("aria-selected",String(n))})),_(!1),j()}catch(k){_(!1),F(`Inference error: ${k.message}`)}}function X(){if(!e.result)return[];let t=e.result.rows;if(e.filterFacet==="SELECTED")t=t.filter(o=>o.verdict==="SELECTED");else if(e.filterFacet==="SUGGESTIVE")t=t.filter(o=>o.verdict==="SUGGESTIVE");else if(e.filterFacet==="ARTIFACT")t=t.filter(o=>o.verdict==="ARTIFACT");else if(e.filterFacet==="SECTOR")t=t.filter(o=>!!o.sectorId);else if(e.filterFacet==="CHANGED")t=t.filter(o=>o.changed);else if(e.filterFacet.startsWith("S:")){let o=Number(e.filterFacet.slice(2));t=t.filter(i=>i.sectorId===o)}let s=e.searchQuery.trim();if(s){let o=null;try{o=new RegExp(s,"i")}catch{o=null}let i=s.toLowerCase();t=t.filter(p=>{let d=`c.${p.site} ${p.site} ${p.formula} ${p.verdict} ${p.consensusAa} ${p.sectorId?"S"+p.sectorId:""} ${p.tempClass||""}`;return o?o.test(d):d.toLowerCase().includes(i)})}let a=e.sortDir==="asc"?1:-1;return[...t].sort((o,i)=>{let p=e.sortCol;return p==="site"?(o.site-i.site)*a:p==="verdict"?o.verdict.localeCompare(i.verdict)*a:p==="pVal"?(o.pVal-i.pVal)*a:p==="qVal"?(o.qVal-i.qVal)*a:p==="attn"?(o.attnConcentration-i.attnConcentration)*a:(o.lrt-i.lrt)*a})}function j(){e.result&&(Ge(),We(),e.mode==="guided"?(c("pro-inspector-slot").innerHTML="",ze(),oe(c("guided-inspector-slot"))):(c("guided-inspector-slot").innerHTML="",re(),oe(c("pro-inspector-slot"))))}function Ge(){let{summary:t,epistasis:s,phenotype:a,temporal:o,dmsRecords:i}=e.result;c("tab-count-selection").textContent=`${t.nSelected}/${t.nArtifact}qc`,c("tab-count-epistasis").textContent=`${s.sectors.length}S\xB7${s.totalEdges}E`,c("tab-count-dms").textContent=`${i.length}`,c("tab-count-phenotype").textContent=a&&!a.error?`${a.sigCount}`:"\u2014",c("tab-count-temporal").textContent=o&&!o.error?`${o.nConfirmed}`:"\u2014";let p=c("delta-pill"),d=t.deltaChanged||0;d>0?(p.classList.remove("clean"),p.textContent=`\u0394 ${d} call${d===1?"":"s"} changed vs. default`):(p.classList.add("clean"),p.textContent="0 calls changed")}function We(){let{meta:t,summary:s}=e.result,a=t.tn93Used?`${t.tn93Release||"veg/tn93"} WASM`:"Patristic Tree",o=t.modelVerified?"SHA-256 \u2713":"local",i=t.downsampled&&t.rawTaxaCount>t.N?`${t.N}/${t.rawTaxaCount} taxa (Faith's PD)`:`${t.N} taxa`;c("telemetry-readout").textContent=`Zero server upload \xB7 ${t.codonsPerSec.toLocaleString()} codons/s \xB7 ${t.L} codons \xD7 ${i} in ${t.inferElapsedMs} ms (re-eval ${t.evalElapsedMs} ms) \xB7 ${t.modelVariant}.onnx (${o}) \xB7 ${a} \xB7 ${s.nSelected} selected`}function ze(){let{meta:t,summary:s,busted:a,epistasis:o,phenotype:i,temporal:p}=e.result,d=H.find(r=>r.id===t.packId),C=t.downsampled&&t.rawTaxaCount>t.N?`${t.N}/${t.rawTaxaCount} taxa (Faith's PD)`:`${t.N} taxa`;c("guided-pack-name").textContent=d?d.name:t.alignmentName,c("guided-pack-badge").textContent=`${t.modelVariant}.onnx \xB7 ${t.tn93Used?"TN93 WASM":"Tree"} \xB7 ${C} \xD7 ${t.L} codons`,c("guided-pack-desc").textContent=d?d.description:`Custom local alignment (${t.alignmentName}) scored entirely in-browser via ONNX Runtime WebAssembly.`;let w=a?.pAcat!=null?M(a.pAcat):"\u2014",k=a?.head?.selection_probability!=null?`Neural P = ${(a.head.selection_probability*100).toFixed(1)}%`:`Simes p = ${M(a?.pSimes)}`;c("guided-kpi-strip").innerHTML=`
    <div class="kpi-card">
      <div class="kpi-label">BUSTED Omnibus</div>
      <div class="kpi-value" style="color:${(a?.pAcat??1)<=.05?"var(--pass-ink)":"var(--text-primary)"};">${w}</div>
      <div class="kpi-sub">${x(k)}</div>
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
      <div class="kpi-value">${o.sectors.length}</div>
      <div class="kpi-sub">${o.totalEdges} CESI edges (${o.activeSites} sites)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">PhyloWAS Hits</div>
      <div class="kpi-value">${i&&!i.error?i.sigCount:"\u2014"}</div>
      <div class="kpi-sub">${i&&!i.error?`PARS ${i.parsSignature}`:"Select foreground in PhyloWAS"}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Temporal Sweeps</div>
      <div class="kpi-value">${p&&!p.error?p.nConfirmed:"\u2014"}</div>
      <div class="kpi-sub">${p&&!p.error?`${p.datedCount} dated (${p.tMin}\u2013${p.tMax})`:"No dated headers detected"}</div>
    </div>
  `,Ie(c("guided-filter-strip"));let T=c("guided-cards-list"),m=e.filterFacet==="all"&&!e.searchQuery.trim();if(m&&e.module==="epistasis"&&o.sectors.length>0){c("guided-list-heading").textContent="Discovered 3D Epistatic Sectors (CESI)",c("guided-list-count").textContent=`${o.sectors.length} sectors \xB7 ${o.totalEdges} edges`,T.innerHTML=o.sectors.map(r=>{let l=r.sites[0]||1;return`<article class="guided-card ${r.sites.includes(e.activeSite)?"active":""}" data-select-site="${l}">
        <div class="guided-card-head">
          <div class="guided-card-title">
            <span style="width:10px;height:10px;border-radius:99px;background:${Q(r.id)};display:inline-block;"></span>
            Sector ${r.name} \xB7 ${r.size} coupled residues
          </div>
          <span class="badge ${(r.pPerm??1)<=.05?"badge-pass":"badge-warn"}">
            C = ${v(r.coherence,3)} ${r.pPerm!=null?`(p=${M(r.pPerm)})`:""}
          </span>
        </div>
        <div class="guided-card-narrative">
          Co-selected macromolecular cluster sharing branch attention across <strong>${r.sharedTaxa}</strong> lineages (mean LRT = <span class="mono">${v(r.meanLrt,2)}</span>; null baseline <span class="mono">${v(r.nullMean,3)}</span>). Signature: <span class="mono">${x(r.parsSignature||r.sites.map(f=>"c."+f).join(", "))}</span>.
        </div>
        <div class="guided-card-meta">
          <span class="mono">Sites: ${r.sites.slice(0,10).join(", ")}${r.sites.length>10?"\u2026":""}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Visual Proof \u2192</span>
        </div>
      </article>`}).join("");return}if(m&&e.module==="phenotype"&&i&&!i.error&&i.sites.length>0){c("guided-list-heading").textContent=`PhyloWAS Convergent Sites (${i.description})`,c("guided-list-count").textContent=`${i.sigCount} FDR-sig \xB7 ${i.fgCount} fg / ${i.bgCount} bg`,T.innerHTML=i.sites.slice(0,24).map(r=>{let l=r.site===e.activeSite,g=r.qValue<=e.params.phenoAlpha;return`<article class="guided-card ${l?"active":""}" data-select-site="${r.site}">
        <div class="guided-card-head">
          <div class="guided-card-title">Codon ${r.site} \xB7 ${x(r.wtAa)}\u2192${x(r.derivedAa)}</div>
          <span class="badge ${g?"badge-pass":"badge-basal"}">${g?"\u2713":"\xB7"} \u03C1 = ${v(r.rho,3)} (q=${M(r.qValue)})</span>
        </div>
        <div class="guided-card-narrative">
          Derived residue <strong>${x(r.derivedAa)}</strong> occurs in <strong>${v(r.fgFreqPct,1)}%</strong> of foreground taxa vs. <strong>${v(r.bgFreqPct,1)}%</strong> of background lineages, with directional selection projection <span class="mono">\u03C1 = ${v(r.rho,3)}</span> and neural LRT = <span class="mono">${v(r.lrt,2)}</span>.
        </div>
        <div class="guided-card-meta">
          <span class="mono">Direction: ${r.direction} \xB7 Score: ${v(r.score,2)}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Proof \u2192</span>
        </div>
      </article>`}).join("");return}if(m&&e.module==="temporal"&&p&&!p.error&&p.sites.length>0){c("guided-list-heading").textContent=`Temporal Selection Waves (${p.tMin}\u2013${p.tMax})`,c("guided-list-count").textContent=`${p.nConfirmed} confirmed sweeps \xB7 ${p.nCandidates} candidates`,T.innerHTML=p.sites.slice(0,24).map(r=>{let l=r.site===e.activeSite,g=r.isConfirmed?"badge-pass":r.isCandidate?"badge-warn":"badge-basal";return`<article class="guided-card ${l?"active":""}" data-select-site="${r.site}">
        <div class="guided-card-head">
          <div class="guided-card-title">Codon ${r.site} \xB7 ${x(r.mutation)}</div>
          <span class="badge ${g}">${r.isConfirmed?"\u2713":"~"} ${x(r.classification)}</span>
        </div>
        <div class="guided-card-narrative">
          Selection velocity peaks at calendar year <strong>${r.peakTime}</strong> (fPCA shape gate <span class="mono">R\xB2 = ${v(r.r2Fpca,2)}</span>, date-shuffle <span class="mono">p_perm = ${M(r.pPerm)}</span>, static LRT = <span class="mono">${v(r.lrt,2)}</span>).
        </div>
        <div class="guided-card-meta">
          <span class="mono">Peak v_sel: ${r.peakIntensity.toExponential(2)} \xB7 AUC: ${r.auc.toExponential(2)}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Wave Curve \u2192</span>
        </div>
      </article>`}).join("");return}let u=X(),n=e.filterFacet==="all"&&!e.searchQuery?u.filter(r=>r.verdict!=="INVARIABLE").slice(0,30):u.slice(0,30);if(c("guided-list-heading").textContent="Codon Selection & QC Verdicts (Top Ranked)",c("guided-list-count").textContent=`Showing ${n.length} of ${u.length} codons`,n.length===0){T.innerHTML='<div class="guided-card"><div class="guided-card-narrative">No codons match the active filter. Try resetting filters or switching preset to <strong>High-Sensitivity Screening</strong>.</div></div>';return}T.innerHTML=n.map(r=>{let l=r.site===e.activeSite,g=r.topTaxa?.[0],f="";return r.verdict==="SELECTED"?f=`Passed all 4 HyphAeon gates: neural LRT = <strong>${v(r.lrt,2)}</strong> (mixture p = ${M(r.pVal)}, BH FDR q = ${M(r.qVal)}) with clean QC spacing. Dominant signal driven by <strong>${x(g?.taxon||"multiple lineages")}</strong> (${x(g?.aa||r.consensusAa)}).`:r.verdict==="ARTIFACT"?f=`Elevated neural LRT (${v(r.lrt,2)}, p = ${M(r.pVal)}) but <strong>flagged by Gate 4 Alignment QC</strong>: sits inside hypergeometric patch QC#${r.patch?.id} (codons ${r.patch?.start}\u2013${r.patch?.end}, p_local = ${M(r.patch?.pLocal)}), indicative of a local frame/indel assembly artifact.`:r.verdict==="SUGGESTIVE"?f=`Nominally significant episodic selection (LRT = ${v(r.lrt,2)}, p = ${M(r.pVal)} \u2264 ${e.params.alphaMeme}) with clean QC, but BH FDR q = ${M(r.qVal)} exceeds the strict ${e.params.qFdr} cutoff.`:f=`Background neutral or purifying evolution (LRT = ${v(r.lrt,2)}, p = ${M(r.pVal)}) across ${r.distinctAas} observed amino acid states (H = ${v(r.entropy,2)} bits).`,`<article class="guided-card ${l?"active":""}" data-select-site="${r.site}">
      <div class="guided-card-head">
        <div class="guided-card-title">
          <span>${x(r.formula)}</span>
          ${r.sectorId?`<span class="badge badge-info">Sector S${r.sectorId}</span>`:""}
          ${r.changed?'<span class="badge badge-warn">\u0394 tuned</span>':""}
        </div>
        ${ve(r.verdict)}
      </div>
      <div class="guided-card-narrative">${f}</div>
      <div class="guided-card-meta">
        ${Re(r.gates)}
        <span style="color:var(--accent-primary);font-weight:600;">Inspect Visual Proof \u2192</span>
      </div>
    </article>`}).join("")}function Ie(t){let{summary:s,epistasis:a}=e.result,o=[{id:"all",label:"All",n:e.result.rows.length},{id:"SELECTED",label:"Selected \u2713",n:s.nSelected},{id:"SUGGESTIVE",label:"Suggestive ~",n:s.nSuggestive},{id:"ARTIFACT",label:"Artifact \u2717",n:s.nArtifact},{id:"SECTOR",label:"In Sector",n:e.result.rows.filter(i=>i.sectorId).length}];s.deltaChanged>0&&o.push({id:"CHANGED",label:"Changed \u0394",n:s.deltaChanged});for(let i of a.sectors.slice(0,3))o.push({id:`S:${i.id}`,label:i.name,n:i.size});t.innerHTML=o.map(i=>`<button class="filter-pill ${e.filterFacet===i.id?"active":""}" data-facet="${x(i.id)}" type="button">${x(i.label)} <span class="pill-n">${i.n}</span></button>`).join("")}function re(){let{epistasis:t,phenotype:s,temporal:a,dmsRecords:o}=e.result;Ie(c("pro-filter-pills"));let i=c("module-context-banner");if(e.module==="epistasis")i.classList.remove("hidden"),i.innerHTML=`
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <strong>Epistatic Sectors (CESI):</strong>
        ${t.sectors.length>0?t.sectors.map(m=>`<button class="filter-pill ${e.filterFacet==="S:"+m.id?"active":""}" data-facet="S:${m.id}" type="button">
                      <span style="width:7px;height:7px;border-radius:99px;background:${Q(m.id)};display:inline-block;"></span>
                      ${m.name} (${m.size} sites \xB7 C=${v(m.coherence,2)}${m.pPerm!=null?" \xB7 p="+M(m.pPerm):""})
                    </button>`).join(""):`<span class="mono" style="color:var(--text-muted);">No sectors \u2265 ${e.params.minCliqueSize} sites at C\u2265${e.params.minCoherence} (lower cos_min or CESI_min in ribbon)</span>`}
      </div>
      <span class="mono" style="color:var(--text-secondary);">${t.totalEdges} co-selection edges</span>
    `;else if(e.module==="dms")i.classList.remove("hidden"),i.innerHTML=`
      <div><strong>In Silico Digital DMS (ESSM):</strong> ${o.length} site${o.length===1?"":"s"} swept (19 AA substitutions/site via live ONNX WASM)</div>
      <div style="display:flex;gap:6px;">
        <button id="btn-dms-active" class="btn btn-sm" type="button">Sweep Active Codon c.${e.activeSite}</button>
        <button id="btn-dms-top8" class="btn btn-sm btn-primary" type="button">Sweep Top 8 Selected Codons</button>
      </div>
    `;else if(e.module==="phenotype"){i.classList.remove("hidden");let m=['<option value="">\u2014 Preset \u2014</option>'].concat(e.phenoPresets.map(u=>`<option value="${x(u)}" ${e.params.phenoPreset===u?"selected":""}>${x(u)}</option>`)).join("");i.innerHTML=`
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
        <strong>PhyloWAS / PARS:</strong>
        <select id="pheno-preset-sel" class="param-select">${m}</select>
        <input id="pheno-fg-input" class="param-input wide" type="text" placeholder="Foreground taxa (comma/regex)" value="${x(e.params.phenoForeground||"")}" />
        <button id="btn-run-pheno" class="btn btn-sm btn-primary" type="button">Compute PhyloWAS</button>
      </div>
      <span class="mono" style="color:var(--text-secondary);">
        ${s&&!s.error?`${s.fgCount} fg / ${s.bgCount} bg \xB7 \u03A8=${v(s.spectralEnergy,2)} \xB7 PARS ${x(s.parsSignature)}`:s?.error?`Note: ${x(s.error)}`:"Pick a preset or enter foreground taxa"}
      </span>
    `}else e.module==="temporal"?(i.classList.remove("hidden"),i.innerHTML=`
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
    `):i.classList.add("hidden");let p=c("cohort-thead"),d=c("cohort-tbody"),C=e.filterFacet!=="all"||e.searchQuery.trim()?new Set(X().map(m=>m.site)):null;if(e.module==="epistasis"&&t.edges.length>0&&e.filterFacet==="all"){p.innerHTML=`<tr>
      <th>Pair (Source \u2194 Target)</th>
      <th>Sector</th>
      <th class="num">CESI</th>
      <th class="num">Cosine</th>
      <th class="num">Shared</th>
      <th class="num">LRT_u / LRT_v</th>
      <th class="num">FDR q</th>
    </tr>`;let m=e.searchQuery.trim().toLowerCase(),u=m?t.edges.filter(n=>`${n.source} ${n.target} ${n.refU}${n.source} ${n.refV}${n.target}`.toLowerCase().includes(m)):t.edges;d.innerHTML=u.slice(0,250).map(n=>{let r=n.source===e.activeSite||n.target===e.activeSite,l=e.result.rows[n.source-1]?.sectorId;return`<tr class="${r?"selected":""}" data-site="${n.source}">
        <td class="mono"><strong>${x(n.refU)}${n.source}</strong> \u2194 <strong>${x(n.refV)}${n.target}</strong></td>
        <td>${l?`<span class="badge badge-info">S${l}</span>`:'<span class="mono" style="color:var(--text-muted)">\u2014</span>'}</td>
        <td class="num"><strong>${v(n.cesi,2)}</strong></td>
        <td class="num">${v(n.similarity,3)}</td>
        <td class="num">${n.sharedTaxa}</td>
        <td class="num">${v(n.lrtU,1)} / ${v(n.lrtV,1)}</td>
        <td class="num">${M(n.qFdr)}</td>
      </tr>`}).join("");return}if(e.module==="dms"&&o.length>0){p.innerHTML=`<tr>
      <th>Codon</th>
      <th>WT AA</th>
      <th class="num">Base LRT</th>
      <th class="num">Plasticity \u03A6</th>
      <th class="num">Mean \u0394LRT</th>
      <th class="num">Max \u0394LRT</th>
      <th class="num">Min \u0394LRT</th>
    </tr>`;let m=C?o.filter(u=>C.has(u.site)):o;d.innerHTML=m.map(u=>`<tr class="${u.site===e.activeSite?"selected":""}" data-site="${u.site}">
        <td class="mono"><strong>c.${u.site}</strong></td>
        <td class="mono">${x(u.wt_aa)}</td>
        <td class="num">${v(u.baseline_lrt,2)}</td>
        <td class="num"><strong>${v(u.intrinsic_plasticity,3)}</strong></td>
        <td class="num">${v(u.mean_delta_lrt,3)}</td>
        <td class="num" style="color:var(--pass-ink)">+${v(u.max_delta_lrt,2)}</td>
        <td class="num" style="color:var(--fail-ink)">${v(u.min_delta_lrt,2)}</td>
      </tr>`).join("");return}if(e.module==="phenotype"&&s&&!s.error&&s.sites.length>0){p.innerHTML=`<tr>
      <th>Codon</th>
      <th>Shift</th>
      <th>Verdict</th>
      <th class="num"><span style="text-transform:none;">\u03C1</span> Assoc</th>
      <th class="num">FG %</th>
      <th class="num">BG %</th>
      <th class="num">LRT</th>
      <th class="num">FDR q</th>
    </tr>`;let m=C?s.sites.filter(u=>C.has(u.site)):s.sites;d.innerHTML=m.slice(0,250).map(u=>{let n=u.site===e.activeSite,r=u.qValue<=e.params.phenoAlpha;return`<tr class="${n?"selected":""}" data-site="${u.site}">
        <td class="mono"><strong>c.${u.site}</strong></td>
        <td class="mono">${x(u.wtAa)}\u2192${x(u.derivedAa)}</td>
        <td><span class="badge ${r?"badge-pass":"badge-basal"}">${r?"\u2713 PHENO":"\xB7 BG"}</span></td>
        <td class="num" style="color:${u.rho>=0?"var(--pass-ink)":"var(--accent-primary)"}">${v(u.rho,3)}</td>
        <td class="num">${v(u.fgFreqPct,1)}%</td>
        <td class="num">${v(u.bgFreqPct,1)}%</td>
        <td class="num">${v(u.lrt,2)}</td>
        <td class="num">${M(u.qValue)}</td>
      </tr>`}).join("");return}if(e.module==="temporal"&&a&&!a.error&&a.sites.length>0){p.innerHTML=`<tr>
      <th>Codon</th>
      <th>Mutation</th>
      <th>Temporal Class</th>
      <th class="num">Peak Yr</th>
      <th class="num">R\xB2 fPCA</th>
      <th class="num">p_perm</th>
      <th class="num">Static LRT</th>
    </tr>`;let m=C?a.sites.filter(u=>C.has(u.site)):a.sites;d.innerHTML=m.slice(0,250).map(u=>{let n=u.site===e.activeSite,r=u.isConfirmed?"badge-pass":u.isCandidate?"badge-warn":"badge-basal";return`<tr class="${n?"selected":""}" data-site="${u.site}">
        <td class="mono"><strong>c.${u.site}</strong></td>
        <td class="mono">${x(u.mutation)}</td>
        <td><span class="badge ${r}">${u.isConfirmed?"\u2713":"~"} ${x(u.classification)}</span></td>
        <td class="num"><strong>${u.peakTime}</strong></td>
        <td class="num">${v(u.r2Fpca,2)}</td>
        <td class="num">${M(u.pPerm)}</td>
        <td class="num">${v(u.lrt,2)}</td>
      </tr>`}).join("");return}let w=m=>e.sortCol===m?e.sortDir==="asc"?" \u25B2":" \u25BC":"";p.innerHTML=`<tr>
    <th data-sort="site">Codon${w("site")}</th>
    <th data-sort="verdict">Verdict${w("verdict")}</th>
    <th>Canonical Call</th>
    <th>Evidence</th>
    <th>4-Gate Strip</th>
    <th class="num" data-sort="lrt">LRT${w("lrt")}</th>
    <th class="num" data-sort="pVal">p-val${w("pVal")}</th>
    <th class="num" data-sort="qVal">FDR q${w("qVal")}</th>
    <th class="num" data-sort="attn">Conc${w("attn")}</th>
  </tr>`;let k=X(),T=10;for(let m of e.result.rows)m.lrt>T&&(T=m.lrt);d.innerHTML=k.map(m=>`<tr class="${`${m.site===e.activeSite?"selected":""} ${m.changed?"changed-row":""}`.trim()}" data-site="${m.site}">
        <td class="mono"><strong>c.${m.site}</strong>${m.sectorId?` <span style="color:${Q(m.sectorId)};font-weight:700;">S${m.sectorId}</span>`:""}</td>
        <td>${ve(m.verdict)}</td>
        <td><span class="copy-formula" data-copy="${x(m.formula)}" title="Click to copy canonical formula">${x(m.formula)}</span></td>
        <td>${Se(m,T)}</td>
        <td>${Re(m.gates)}</td>
        <td class="num"><strong>${v(m.lrt,2)}</strong></td>
        <td class="num">${M(m.pVal)}</td>
        <td class="num">${M(m.qVal)}</td>
        <td class="num">${v(m.attnConcentration,2)}</td>
      </tr>`).join("")}function oe(t){if(!t||!e.result)return;let s=e.result.rows,a=s[Math.max(0,Math.min(s.length-1,e.activeSite-1))];if(!a)return;let{params:o,dmsRecords:i,cfRecords:p}=e.result,d=i.find(f=>f.site===a.site)||null,C=p[String(a.site)]||p[a.site]||null,{svgHtml:w,layout:k}=Ce({result:e.result,activeSite:a.site,module:e.module});e.trackLayout=k;let T=`${a.distinctAas} AA state${a.distinctAas===1?"":"s"}, ${a.nonConsCount} non-consensus taxa (req \u2265 2 AA states)`,m=`LRT = ${v(a.lrt,3)} (req \u2265 ${o.lrtMin}), MEME mixture p = ${M(a.pVal)} (req \u2264 ${o.alphaMeme})`,u=`BH FDR q = ${M(a.qVal)} (cutoff \u2264 ${o.qFdr}) across ${e.result.meta.variableSites} variable codons`,n=a.patch?`Confirmed OCI artifact QC#${a.patch.id} (codons ${a.patch.start}\u2013${a.patch.end}, OCI=${a.patch.oci}, run=${a.patch.topRun}, taxon=${a.patch.topTaxon||"outlier"}, p_local=${M(a.patch.pLocal)})`:`Clean of single-taxon OCI artifact patches (p_local > ${o.patchPThresh} or low OCI)`,r=(e.result.epistasis?.edges||[]).filter(f=>f.source===a.site||f.target===a.site).slice(0,5),l="";if(d&&d.mutant_deltas){let f=Object.entries(d.mutant_deltas).sort((y,$)=>$[1]-y[1]);l=`
      <div class="inspector-section-title">
        <span>In Silico Digital DMS (ESSM \xB7 19 AA Substitutions at c.${a.site} ${x(d.wt_aa)})</span>
        <span class="mono">\u03A6=${v(d.intrinsic_plasticity,3)} \xB7 mean \u0394=${v(d.mean_delta_lrt,2)}</span>
      </div>
      <div class="dms-grid">
        ${f.map(([y,$])=>{let L=$>=.5,A=$<=-.5;return`<div class="dms-cell" style="background:${L?"var(--pass-bg)":A?"var(--fail-bg)":"var(--bg-canvas)"};border-color:${L?"var(--pass-border)":A?"var(--fail-border)":"var(--border-hairline)"};color:${L?"var(--pass-ink)":A?"var(--fail-ink)":"var(--text-secondary)"};" title="${x(d.wt_aa)}${a.site}${x(y)}: \u0394LRT = ${v($,3)}">
              <div class="dms-cell-aa">${x(y)}</div>
              <div class="dms-cell-val">${$>=0?"+":""}${v($,1)}</div>
            </div>`}).join("")}
      </div>
    `}let g="";if(C&&Array.isArray(C.driving_species)){let f=C.when_selection_occurred?.evolutionary_epoch||"\u2014",y=C.when_selection_occurred?.mode_of_adaptation||"\u2014";g=`
      <div class="inspector-section-title">
        <span>Counterfactual Leave-One-Out Attribution (c.${a.site})</span>
        <span class="mono">${x(f)}</span>
      </div>
      <div style="padding:6px 12px;font-size:11.5px;color:var(--text-secondary);border-bottom:1px solid var(--border-hairline);">
        Adaptive regime: <strong>${x(y)}</strong> \xB7 Weighted patristic depth ratio = <span class="mono">${v(C.when_selection_occurred?.tree_depth_ratio,3)}</span>
      </div>
      <table class="mini-table">
        <thead><tr><th>Taxon</th><th>AA</th><th class="num">\u0394LRT (Masked)</th><th class="num">% Signal</th></tr></thead>
        <tbody>
          ${C.driving_species.slice(0,6).map($=>`<tr>
                <td class="mono">${x($.taxon||$.species)}</td>
                <td class="mono">${x($.aa||$.derived_aa||"-")}</td>
                <td class="num" style="color:${$.delta_lrt>0?"var(--pass-ink)":"var(--text-muted)"}">${$.delta_lrt>0?"+":""}${v($.delta_lrt,3)}</td>
                <td class="num">${v($.pct_signal_explained,1)}%</td>
              </tr>`).join("")}
        </tbody>
      </table>
    `}t.innerHTML=`
    <div class="inspector-card">
      <div class="inspector-head">
        <div class="inspector-title">
          <span class="mono">${x(a.formula)}</span>
          ${ve(a.verdict)}
          ${a.sectorId?`<span class="badge badge-info">Sector S${a.sectorId}</span>`:""}
          ${a.changed?`<span class="badge badge-warn">\u0394 tuned (was ${a.defaultVerdict})</span>`:""}
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button id="btn-inspect-dms" class="btn btn-sm" type="button" title="Run 19-mutant in silico Deep Mutational Scanning via ONNX WASM">
            ${d?"\u2713 DMS Cached":"Run Digital DMS"}
          </button>
          <button id="btn-inspect-cf" class="btn btn-sm" type="button" title="Run taxon-masking counterfactual leave-one-out attribution via ONNX WASM">
            ${C?"\u2713 Counterfactual Cached":"Audit Taxa (CF)"}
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
          <span class="scorecard-math">${T}</span>
          <span class="badge ${a.gates.g1?"badge-pass":"badge-basal"}">${a.gates.g1?"PASS \u2713":"INV \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G2 \xB7 Episodic Selection</span>
          <span class="scorecard-math">${m}</span>
          <span class="badge ${a.gates.g2?"badge-pass":"badge-basal"}">${a.gates.g2?"PASS \u2713":"FAIL \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G3 \xB7 Multiple Testing</span>
          <span class="scorecard-math">${u}</span>
          <span class="badge ${a.gates.g3?"badge-pass":a.gates.g2?"badge-warn":"badge-basal"}">${a.gates.g3?"PASS \u2713":a.gates.g2?"WARN ~":"FAIL \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G4 \xB7 Artifact Patch QC</span>
          <span class="scorecard-math">${n}</span>
          <span class="badge ${a.gates.g4?"badge-pass":"badge-fail"}">${a.gates.g4?"PASS \u2713":"FAIL \u2717"}</span>
        </div>
      </div>
    </div>

    <!-- 2. Coordinate-Aligned 4-Track Visual Evidence Canvas -->
    <div class="inspector-card">
      <div class="coord-readout" id="coord-readout">
        <span>Coord: <strong>c.${a.site}</strong></span>
        <span>AA: <strong>${x(a.consensusAa)}</strong> (${a.distinctAas} states)</span>
        <span>LRT: <strong>${v(a.lrt,2)}</strong></span>
        <span>p: <strong>${M(a.pVal)}</strong></span>
        <span>q: <strong>${M(a.qVal)}</strong></span>
        <span>Sector: <strong>${a.sectorId?"S"+a.sectorId:"\u2014"}</strong></span>
        <span>Attn Conc: <strong>${v(a.attnConcentration,3)}</strong></span>
      </div>
      <div class="tracks-wrap">${w}</div>
    </div>

    <!-- 3. Driving Lineages, Co-Selection Partners, Digital DMS & Counterfactual Proof -->
    <div class="inspector-card">
      ${l}
      ${g}
      <div class="inspector-section-title">
        <span>Top Attention-Attributed Taxa at Codon ${a.site}</span>
        <span class="mono">Root Attention Weight \xB7 State</span>
      </div>
      <table class="mini-table">
        <thead>
          <tr><th>Taxon</th><th>Codon / AA</th><th>State</th><th class="num">Root Attention</th></tr>
        </thead>
        <tbody>
          ${(a.topTaxa||[]).slice(0,6).map(f=>`<tr>
                <td class="mono" style="max-width:190px;overflow:hidden;text-overflow:ellipsis;" title="${x(f.taxon)}">${x(f.taxon)}</td>
                <td class="mono">${x(f.codon)} / <strong>${x(f.aa)}</strong></td>
                <td><span class="badge ${f.isNonCons?"badge-warn":"badge-basal"}">${f.isNonCons?"DERIVED":"CONSENSUS"}</span></td>
                <td class="num">${v(f.attn,5)}</td>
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
                ${r.map(f=>{let y=f.source===a.site?f.target:f.source,$=f.source===a.site?f.refV:f.refU;return`<tr style="cursor:pointer;" data-jump-site="${y}">
                      <td class="mono" style="color:var(--accent-primary);font-weight:600;">c.${y} (${x($)}) \u2192</td>
                      <td class="num"><strong>${v(f.cesi,2)}</strong></td>
                      <td class="num">${v(f.similarity,3)}</td>
                      <td class="num">${f.sharedTaxa}</td>
                      <td class="num">${M(f.qFdr)}</td>
                    </tr>`}).join("")}
              </tbody>
            </table>`:""}
    </div>
  `,Qe(t)}function Qe(t){let s=t.querySelector("#inspector-tracks-svg"),a=t.querySelector("#track-crosshair"),o=t.querySelector("#coord-readout");if(!s||!a||!o||!e.trackLayout||!e.result)return;let{W:i,padL:p,plotW:d,L:C}=e.trackLayout;function w(T){let m=s.getBoundingClientRect(),u=(T-m.left)/Math.max(1,m.width)*i,n=Math.max(0,Math.min(1,(u-p)/d)),r=Math.max(1,Math.min(C,Math.round(n*(C-1)+1))),l=p+(r-.5)/Math.max(1,C)*d;return{site1:r,snappedX:l}}function k(T){let m=e.result.rows[T-1];m&&(o.innerHTML=`
      <span>Coord: <strong>c.${m.site}</strong></span>
      <span>AA: <strong>${x(m.consensusAa)}</strong> (${m.distinctAas} states)</span>
      <span>LRT: <strong>${v(m.lrt,2)}</strong></span>
      <span>p: <strong>${M(m.pVal)}</strong></span>
      <span>q: <strong>${M(m.qVal)}</strong></span>
      <span>Sector: <strong>${m.sectorId?"S"+m.sectorId:"\u2014"}</strong></span>
      <span>Attn Conc: <strong>${v(m.attnConcentration,3)}</strong></span>
    `)}s.addEventListener("mousemove",T=>{let{site1:m,snappedX:u}=w(T.clientX);a.setAttribute("x1",u.toFixed(1)),a.setAttribute("x2",u.toFixed(1)),a.setAttribute("opacity","0.85"),k(m)}),s.addEventListener("mouseleave",()=>{a.setAttribute("opacity","0"),k(e.activeSite)}),s.addEventListener("click",T=>{let{site1:m}=w(T.clientX);J(m,!0)})}function J(t,s=!1){if(!e.result)return;let a=Math.max(1,Math.min(e.result.rows.length,Number(t)||1));e.activeSite=a,e.mode==="pro"?(document.querySelectorAll("#cohort-tbody tr").forEach(o=>{let i=Number(o.dataset.site)===a;o.classList.toggle("selected",i),i&&s&&o.scrollIntoView({block:"nearest"})}),oe(c("pro-inspector-slot"))):(document.querySelectorAll(".guided-card[data-select-site]").forEach(o=>{o.classList.toggle("active",Number(o.dataset.selectSite)===a)}),oe(c("guided-inspector-slot")))}function Ee(t){if(!e.result)return;let s=Array.from(document.querySelectorAll("#cohort-tbody tr[data-site]"));if(e.mode==="pro"&&s.length>0){let a=s.map(i=>Number(i.dataset.site)),o=a.indexOf(e.activeSite);o===-1?o=0:o=Math.max(0,Math.min(a.length-1,o+t)),J(a[o],!0)}else{let a=X();if(a.length===0)return;let o=a.findIndex(i=>i.site===e.activeSite);o===-1?o=0:o=Math.max(0,Math.min(a.length-1,o+t)),J(a[o].site,!0)}}async function he(t){if(!(!e.result||e.busy)){_(!0,`Running Digital DMS (19 AA mutants \xD7 ${t.length} site${t.length===1?"":"s"})...`);try{let s=await ae("run_dms",{sites:t});e.result.dmsRecords=s.dmsRecords;for(let a of s.dmsRecords){let o=e.result.rows[a.site-1];o&&(o.hasDms=!0)}_(!1),j(),F(`Digital DMS complete for ${t.length} codon${t.length===1?"":"s"}`)}catch(s){_(!1),F(`DMS error: ${s.message}`)}}}async function Je(t){if(!(!e.result||e.busy)){_(!0,`Running taxon counterfactual attribution at codon ${t}...`);try{let s=await ae("audit_site",{site:t});e.result.cfRecords[String(t)]=s.record;let a=e.result.rows[t-1];a&&(a.hasCf=!0),_(!1),j(),F(`Counterfactual attribution complete for c.${t}`)}catch(s){_(!1),F(`Counterfactual error: ${s.message}`)}}}function fe(t,s,a){let o=new Blob([s],{type:a}),i=URL.createObjectURL(o),p=document.createElement("a");p.href=i,p.download=t,document.body.appendChild(p),p.click(),p.remove(),setTimeout(()=>URL.revokeObjectURL(i),1e3)}function Fe(t,s){if(!e.result)return;let a=X(),i=[["site","verdict","changed_vs_default","consensus_aa","distinct_aas","lrt","p_value","q_value","attn_concentration","sector_id","qc_patch","formula"].join(t)];for(let d of a)i.push([d.site,d.verdict,d.changed?1:0,d.consensusAa,d.distinctAas,d.lrt,d.pVal,d.qVal,d.attnConcentration,d.sectorId??"",d.patch?`QC#${d.patch.id}`:"",`"${d.formula}"`].join(t));let p=(e.result.meta.alignmentName||"hyphaeon").replace(/\.[^.]+$/,"");fe(`${p}_hyphaeon_cohort.${s}`,i.join(`
`)+`
`,t==="	"?"text/tab-separated-values":"text/csv"),F(`Exported ${a.length} rows as .${s}`)}function Xe(t){if(!e.result)return;let s=(e.result.meta.alignmentName||"hyphaeon").replace(/\.[^.]+$/,"");if(t==="tsv")return Fe("	","tsv");if(t==="csv")return Fe(",","csv");if(t==="json"){fe(`${s}_hyphaeon_session.json`,JSON.stringify(e.result,null,2),"application/json"),F("Exported complete JSON session record");return}if(t==="svg"){let a=document.querySelector("#inspector-tracks-svg");if(!a)return F("No Inspector SVG active");let o=`<?xml version="1.0" encoding="UTF-8"?>
${a.outerHTML}`;fe(`${s}_codon${e.activeSite}_tracks.svg`,o,"image/svg+xml"),F(`Exported vector SVG for codon c.${e.activeSite}`);return}if(t==="cli"){let a=ue({module:e.module,meta:e.result.meta,params:e.params});navigator.clipboard?.writeText(a).then(()=>F("Copied reproducible hyphaeon CLI command"),()=>F(a))}}function ke(){if(!e.result)return;let t=e.result.rows[e.activeSite-1];if(!t)return;let s=JSON.stringify({site:t.site,formula:t.formula,verdict:t.verdict,lrt:t.lrt,p_value:t.pVal,q_value:t.qVal,gates:t.gates,sector:t.sectorId?`S${t.sectorId}`:null});navigator.clipboard?.writeText(s).then(()=>F(`Copied ${t.formula} (${t.verdict})`),()=>F(`Active: ${t.formula}`))}function Ke(){let t=c("pack-select");t.innerHTML=H.map(n=>`<option value="${x(n.id)}">${x(n.name)}</option>`).join(""),t.addEventListener("change",()=>Ne(t.value)),c("btn-mode-guided").addEventListener("click",()=>Z("guided")),c("btn-mode-pro").addEventListener("click",()=>Z("pro")),document.querySelectorAll(".module-tab").forEach(n=>{n.addEventListener("click",()=>Ue(n.dataset.module))}),c("btn-toggle-advanced").addEventListener("click",()=>{e.advancedOpen=!e.advancedOpen,document.body.classList.toggle("show-advanced",e.advancedOpen),c("btn-toggle-advanced").textContent=e.advancedOpen?"Advanced Parameters \u25B4":"Advanced Parameters \u25BE"}),c("param-model").addEventListener("change",()=>{let n=c("param-model").value;n===e.modelVariant||!e.cachedAlignmentText||(e.modelVariant=n,te({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:n,maxSpecies:e.maxSpecies,params:e.params}))}),c("param-maxspecies").addEventListener("change",()=>{let n=Number(c("param-maxspecies").value)||256;n===e.maxSpecies||!e.cachedAlignmentText||(e.maxSpecies=n,O(),te({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:e.modelVariant,maxSpecies:n,params:e.params}))});for(let n of Pe){let r=c(n.id);r&&r.addEventListener("input",()=>{let l=n.parse(r.value);Number.isFinite(l)&&(e.params[n.key]=l,e.activePreset="",O(),ee())})}document.addEventListener("click",n=>{let r=n.target.closest("[data-preset]");if(r){je(r.dataset.preset);return}let l=n.target.closest("[data-facet]");if(l){e.filterFacet=l.dataset.facet;let A=X();A.length>0&&!A.some(R=>R.site===e.activeSite)&&(e.activeSite=A[0].site),j();return}let g=n.target.closest("th[data-sort]");if(g){let A=g.dataset.sort;e.sortCol===A?e.sortDir=e.sortDir==="asc"?"desc":"asc":(e.sortCol=A,e.sortDir=A==="site"||A==="pVal"||A==="qVal"?"asc":"desc"),re();return}let f=n.target.closest(".copy-formula[data-copy]");if(f){n.stopPropagation(),navigator.clipboard?.writeText(f.dataset.copy).catch(()=>{}),F(`Copied ${f.dataset.copy}`);return}let y=n.target.closest("#cohort-tbody tr[data-site]");if(y){J(Number(y.dataset.site),!1);return}let $=n.target.closest(".guided-card[data-select-site]");if($){J(Number($.dataset.selectSite),!1);return}let L=n.target.closest("tr[data-jump-site]");if(L){J(Number(L.dataset.jumpSite),!0);return}if(n.target.closest("#btn-inspect-dms")){he([e.activeSite]);return}if(n.target.closest("#btn-inspect-cf")){Je(e.activeSite);return}if(n.target.closest("#btn-inspect-copy")){ke();return}if(n.target.closest("#btn-dms-active")){he([e.activeSite]);return}if(n.target.closest("#btn-dms-top8")){let A=[...e.result.rows].filter(R=>!R.gates||R.gates.g1).sort((R,D)=>D.lrt-R.lrt).slice(0,8).map(R=>R.site);he(A);return}if(n.target.closest("#btn-run-pheno")){e.params.phenoPreset=c("pheno-preset-sel")?.value||"",e.params.phenoForeground=c("pheno-fg-input")?.value?.trim()||"",ee();return}if(n.target.closest("#btn-run-temp")){e.params.temporalSweepMode=c("temp-mode-sel")?.value||"auto",e.params.temporalBandwidth=Number(c("temp-bw-in")?.value||0),ee();return}n.target.closest(".dropdown")||(c("export-dropdown").classList.add("hidden"),c("btn-export-menu").setAttribute("aria-expanded","false"))}),c("delta-pill").addEventListener("click",()=>{!e.result||!e.result.summary.deltaChanged||(e.filterFacet=e.filterFacet==="CHANGED"?"all":"CHANGED",j())}),c("btn-reset-params").addEventListener("click",Ae),c("pro-search").addEventListener("input",n=>{e.searchQuery=n.target.value,re()}),c("btn-export-menu").addEventListener("click",()=>{let r=c("export-dropdown").classList.toggle("hidden");c("btn-export-menu").setAttribute("aria-expanded",String(!r))}),document.querySelectorAll("[data-export]").forEach(n=>{n.addEventListener("click",()=>{c("export-dropdown").classList.add("hidden"),Xe(n.dataset.export)})});let s=[{name:"corsproxy.io",build:n=>`https://corsproxy.io/?url=${encodeURIComponent(n)}`},{name:"allorigins.win",build:n=>`https://api.allorigins.win/raw?url=${encodeURIComponent(n)}`},{name:"codetabs.com",build:n=>`https://api.codetabs.com/v1/proxy?quest=${encodeURIComponent(n)}`}],a=(n,r="")=>{let l=c("upload-url-status");if(l){if(!n){l.classList.add("hidden"),l.textContent="",l.className="url-status hidden";return}l.textContent=n,l.className=`url-status ${r}`.trim()}},o=(n=[])=>{let r=c("upload-cors-helper");if(!r)return;if(!n.length){r.classList.add("hidden"),r.innerHTML="";return}let g=`curl -fsSL "${n[0]}" | pbcopy`;r.classList.remove("hidden"),r.innerHTML=`
      <div><strong>Direct browser fetch was blocked by remote CORS policy.</strong> Choose how to proceed:</div>
      <div class="cors-helper-actions">
        <button id="btn-retry-cors-proxy" class="btn btn-sm btn-primary" type="button">
          Retry via Public CORS Proxy (public URLs only)
        </button>
        <button id="btn-copy-curl" class="btn btn-sm" type="button" data-curl="${x(g)}">
          Copy curl \u2192 clipboard (private / zero proxy)
        </button>
      </div>
      <div class="cors-curl-code">${x(g)}</div>
    `},i=n=>{let r=(n||"").trim();if(!r)return null;let l=new URL(r,window.location.href);if(l.protocol!=="http:"&&l.protocol!=="https:")throw new Error(`Unsupported URL protocol "${l.protocol}" (use http:// or https://)`);if(l.hostname==="github.com"){let g=l.pathname.match(/^\/([^/]+)\/([^/]+)\/blob\/(.+)$/);if(g)return`https://raw.githubusercontent.com/${g[1]}/${g[2]}/${g[3]}`}if(l.hostname==="gist.github.com"){let g=l.pathname.split("/").filter(Boolean);if(g.length>=2&&!g.includes("raw"))return`https://gist.githubusercontent.com/${g[0]}/${g[1]}/raw`}if(l.hostname==="www.dropbox.com"||l.hostname==="dropbox.com")return l.hostname="dl.dropboxusercontent.com",l.searchParams.delete("dl"),l.searchParams.set("raw","1"),l.href;if(l.hostname==="zenodo.org"&&/\/records\/\d+\/files\//.test(l.pathname))return l.searchParams.has("download")||l.searchParams.set("download","1"),l.href;if(l.hostname==="drive.google.com"){let g=l.pathname.match(/^\/file\/d\/([^/]+)/);if(g)return`https://drive.google.com/uc?export=download&id=${g[1]}`}return l.href},p=(n,r)=>{try{let g=new URL(n).pathname.split("/").filter(Boolean).pop();return g?decodeURIComponent(g):r}catch{return r}},d=async(n,r)=>{try{let l=await fetch(n);if(!l.ok)throw new Error(`HTTP ${l.status} (${l.statusText||"failed"})`);return{text:await l.text(),via:null}}catch(l){let g=l?.name==="TypeError";if(!g||!r){let $=l instanceof Error?l:new Error(String(l));throw $.isCorsOrNet=g,$.targetUrl=n,$}let f=l;for(let $ of s)try{let L=await fetch($.build(n));if(!L.ok){f=new Error(`${$.name} HTTP ${L.status}`);continue}let A=await L.text();if(A.trim())return{text:A,via:$.name}}catch(L){f=L}let y=new Error(`All public CORS proxies failed (${f?.message||"network error"})`);throw y.isCorsOrNet=!0,y.targetUrl=n,y}},C=async({forceProxy:n=!1}={})=>{let r=c("upload-fasta-url")?.value.trim()||"",l=c("upload-tree-url")?.value.trim()||"";if(!r&&!l)return o([]),a("Enter an Alignment URL (and optional Tree URL) to fetch.","err"),!1;let g=n||!!c("upload-use-proxy")?.checked,f=c("btn-fetch-urls");f&&(f.disabled=!0),o([]),a(g?"Fetching remote file(s) (with public CORS proxy fallback enabled)...":"Fetching remote file(s) directly...");try{let y=[],$=new Set;if(r){let A=i(r),{text:R,via:D}=await d(A,g);if(!R.trim())throw new Error("Fetched alignment file is empty");c("upload-fasta").value=R;let V=p(A,"remote.fasta");e.cachedAlignmentName=V,y.push(`${V} (${(R.length/1024).toFixed(1)} KB)`),D&&$.add(D)}if(l){let A=i(l),{text:R,via:D}=await d(A,g);c("upload-tree").value=R;let V=p(A,"remote.nwk");e.cachedTreeName=V,y.push(`${V} (${(R.length/1024).toFixed(1)} KB)`),D&&$.add(D)}let L=$.size>0?` via ${Array.from($).join(", ")}`:"";return a(`\u2713 Fetched ${y.join(" + ")}${L}`,"ok"),F(`Fetched ${y.join(" + ")}${L}`),!0}catch(y){if(y?.isCorsOrNet){let $=[];try{r&&$.push(i(r))}catch{}try{l&&$.push(i(l))}catch{}a(`Blocked by remote CORS policy: ${y?.message||"TypeError: Failed to fetch"}`,"err"),o($.length?$:[r||l])}else o([]),a(`Fetch failed: ${y?.message||String(y)}`,"err");return F("Remote URL fetch blocked or failed \u2014 see options in dialog"),!1}finally{f&&(f.disabled=!1)}},w=()=>{a(""),o([]),c("upload-modal").classList.remove("hidden")},k=()=>c("upload-modal").classList.add("hidden");c("btn-upload").addEventListener("click",w),c("btn-close-upload").addEventListener("click",k),c("btn-cancel-upload").addEventListener("click",k),c("btn-fetch-urls")?.addEventListener("click",()=>{C()}),c("upload-cors-helper")?.addEventListener("click",n=>{if(n.target.closest("#btn-retry-cors-proxy")){let l=c("upload-use-proxy");l&&(l.checked=!0),C({forceProxy:!0});return}let r=n.target.closest("#btn-copy-curl");if(r){let l=r.dataset.curl||"";navigator.clipboard?.writeText(l).then(()=>F("Copied curl command to clipboard"),()=>F(l))}});for(let n of["upload-fasta-url","upload-tree-url"])c(n)?.addEventListener("keydown",r=>{r.key==="Enter"&&(r.preventDefault(),C())});let T=c("dropzone"),m=c("file-input");T.addEventListener("click",()=>m.click()),T.addEventListener("dragover",n=>{n.preventDefault(),T.classList.add("dragover")}),T.addEventListener("dragleave",()=>T.classList.remove("dragover")),T.addEventListener("drop",n=>{n.preventDefault(),T.classList.remove("dragover"),Me(n.dataTransfer.files)}),m.addEventListener("change",()=>Me(m.files)),c("btn-run-upload").addEventListener("click",async()=>{let n=c("upload-fasta").value.trim(),r=!!c("upload-fasta-url")?.value.trim(),l=!!c("upload-tree-url")?.value.trim();if(!n&&r||l&&!c("upload-tree").value.trim()){if(!await C())return;n=c("upload-fasta").value.trim()}if(!n)return F("Please paste, drop, or fetch a codon FASTA alignment URL");let g=c("upload-tree").value.trim()||null,f=c("upload-fg").value.trim(),y=c("upload-model").value,$=Number(c("upload-maxspecies")?.value)||e.maxSpecies;k(),e.packId="custom",e.modelVariant=y,e.maxSpecies=$,O(),e.cachedAlignmentText=n,e.cachedTreeText=g,e.cachedAlignmentName=e.cachedAlignmentName||"custom.fasta",e.cachedTreeName=g?e.cachedTreeName||"custom.nwk":null,e.params={...e.params,phenoForeground:f,phenoPreset:""},te({packId:"custom",alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:n,treeText:g,modelVariant:y,maxSpecies:$,params:e.params})});let u=()=>{let n=c("shortcuts-modal");n.classList.contains("hidden")&&e.result&&(c("modal-cli-preview").textContent=ue({module:e.module,meta:e.result.meta,params:e.params})),n.classList.toggle("hidden")};c("btn-shortcuts").addEventListener("click",u),c("btn-close-shortcuts").addEventListener("click",()=>c("shortcuts-modal").classList.add("hidden")),window.addEventListener("keydown",n=>{let r=n.target?.tagName,l=r==="INPUT"||r==="TEXTAREA"||r==="SELECT";if(n.key==="Escape"){c("upload-modal").classList.add("hidden"),c("shortcuts-modal").classList.add("hidden"),c("export-dropdown").classList.add("hidden"),l&&(n.target===c("pro-search")&&(c("pro-search").value="",e.searchQuery="",re()),n.target.blur());return}l||n.metaKey||n.ctrlKey||n.altKey||(n.key==="m"||n.key==="M"?(n.preventDefault(),Z(e.mode==="guided"?"pro":"guided")):n.key==="j"||n.key==="ArrowDown"?(n.preventDefault(),Ee(1)):n.key==="k"||n.key==="ArrowUp"?(n.preventDefault(),Ee(-1)):n.key==="/"?(n.preventDefault(),e.mode!=="pro"&&Z("pro"),c("pro-search").focus(),c("pro-search").select()):n.key==="r"||n.key==="R"?(n.preventDefault(),Ae()):n.key==="c"||n.key==="C"?(n.preventDefault(),ke()):n.key==="?"&&(n.preventDefault(),u()))})}async function Me(t){for(let s of Array.from(t||[])){let a=await s.text(),o=s.name.toLowerCase();o.endsWith(".nwk")||o.endsWith(".tree")||o.endsWith(".tre")?(c("upload-tree").value=a,e.cachedTreeName=s.name,F(`Loaded tree: ${s.name}`)):(c("upload-fasta").value=a,e.cachedAlignmentName=s.name,F(`Loaded alignment: ${s.name}`))}}async function Ye(){Ke(),Z(qe(),!1);try{let t=await ae("init");e.manifest=t.manifest,e.phenoPresets=t.presets||[];let s=new URL(window.location.href).searchParams.get("pack"),a=H.some(o=>o.id===s)?s:H[0].id;await Ne(a)}catch(t){_(!1),F(`Init failed: ${t.message}`)}}Ye();
