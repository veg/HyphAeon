var D=[{id:"bat_oas1",name:"Bat OAS1 (Innate Immunity)",shortName:"Bat OAS1",category:"Selection & Epistasis",organism:"Chiroptera (12 taxa \xB7 346 codons)",description:"Antiviral 2'-5'-oligoadenylate synthetase 1 across bat lineages. Rapid benchmark for episodic positive selection (MEME), omnibus gene testing (BUSTED), and branch co-selection.",fastaUrl:"./examples/bat_oas1.fasta",treeUrl:"./examples/bat_oas1.nwk",alignmentFile:"bat_oas1.fasta",treeFile:"bat_oas1.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"smc6",name:"Mammalian Smc6 (Antiviral Restriction)",shortName:"Smc6",category:"Selection & Epistasis",organism:"Primates / Mammals (21 taxa \xB7 1,093 codons)",description:"Structural Maintenance of Chromosomes 6 targeted by hepatitis B virus HBx. Classic positive-selection arms-race benchmark across deep mammalian time.",fastaUrl:"./examples/Smc6.fasta",treeUrl:"./examples/Smc6.nwk",alignmentFile:"Smc6.fasta",treeFile:"Smc6.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"camelid",name:"Camelid VHH (Nanobody Domain)",shortName:"Camelid VHH",category:"Selection & QC",organism:"Camelidae (212 codons)",description:"Heavy-chain-only antibody variable domain exhibiting intense diversifying selection concentrated across complementarity-determining regions (CDRs).",fastaUrl:"./examples/camelid.fasta",treeUrl:"./examples/camelid.nwk",alignmentFile:"camelid.fasta",treeFile:"camelid.nwk",modelVariant:"general",defaultModule:"selection",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"hiv1_rt",name:"HIV-1 RT (Drug Resistance Epistasis)",shortName:"HIV-1 RT",category:"Epistasis & Digital DMS",organism:"HIV-1 Subtype B (256 taxa \xB7 335 codons)",description:"Antiretroviral-treated HIV-1 Reverse Transcriptase. Unsupervised isolation of the Q151M multi-drug resistance complex (F116\u2194Q151) and antagonistic TAM-1 vs. TAM-2 pathways.",fastaUrl:"./examples/HIV1_RT.fasta",treeUrl:"./examples/HIV1_RT.nwk",alignmentFile:"HIV1_RT.fasta",treeFile:"HIV1_RT.nwk",modelVariant:"general",defaultModule:"epistasis",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:1e3}},{id:"rho_marine",name:"Rhodopsin (Marine Diving PhyloWAS)",shortName:"Rhodopsin PhyloWAS",category:"Phenotype (TN93 Tree-Free)",organism:"Mammalia \xB7 Tree-Free veg/tn93 WASM",description:"Convergent spectral tuning in marine diving mammals (cetaceans & pinnipeds). Runs tree-free via compiled veg/tn93 WASM distances and PhyloWAS/PARS directional projection.",fastaUrl:"./examples/RHO.fasta",treeUrl:null,alignmentFile:"RHO.fasta",treeFile:null,modelVariant:"general",defaultModule:"phenotype",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:500,phenoForeground:"turTru,balMus,balPhys,orcOrc,delDelp,phyCat,phoVit,halGryp,mirLeo,zalCali,odoRos",phenoAlpha:.05,phenoPermulations:0}},{id:"h5n1_ha",name:"Avian Influenza H5N1 HA (Temporal Waves)",shortName:"H5N1 HA Temporal",category:"Temporal Surveillance",organism:"Influenza A H5N1 (97 dated taxa \xB7 566 codons)",description:"Longitudinal H5N1 hemagglutinin surveillance alignment with calendar-dated headers. Computes continuous directional selection velocity waves, fPCA shape gates, and date-shuffle nulls.",fastaUrl:"./examples/H5N1_HA_geo.fasta",treeUrl:"./examples/H5N1_HA.nwk",alignmentFile:"H5N1_HA_geo.fasta",treeFile:"H5N1_HA.nwk",modelVariant:"general",defaultModule:"temporal",defaultParams:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5,nPermutations:500,temporalSweepMode:"auto",temporalBandwidth:0,temporalPermAlpha:.05,temporalMinR2:.35,temporalPerms:200}}],ie=[{id:"balanced",name:"Default Balanced",hint:"Standard MEME \u03B1=0.05, FDR q\u22640.10, CESI\u22652.0, QC patch p\u22640.01",params:{alphaMeme:.05,qFdr:.1,lrtMin:3,patchPThresh:.01,minSim:.3,minCesi:2,maxEdgeFdr:.05,minCoherence:.5}},{id:"stringent",name:"Stringent Curation",hint:"High-specificity reference calls: \u03B1=0.01, q\u22640.05, LRT\u22656.0, CESI\u22653.5",params:{alphaMeme:.01,qFdr:.05,lrtMin:6,patchPThresh:.05,minSim:.4,minCesi:3.5,maxEdgeFdr:.01,minCoherence:.6}},{id:"sensitive",name:"High-Sensitivity Screening",hint:"Exploratory / low-divergence screen: \u03B1=0.10, q\u22640.20, LRT\u22651.5, CESI\u22651.5",params:{alphaMeme:.1,qFdr:.2,lrtMin:1.5,patchPThresh:.001,minSim:.25,minCesi:1.5,maxEdgeFdr:.1,minCoherence:.4}}];function ve({module:a,meta:n,params:t}){let r=n?.alignmentName||"alignment.fasta",i=n?.treeName?` -t ${n.treeName}`:" --use-tn93",c=n?.modelVariant==="viral"?" --model-variant viral":"",d=n?.maxSpecies&&(n.downsampled||n.maxSpecies!==256)?` --max-species ${n.maxSpecies}`:"";if(a==="epistasis")return`hyphaeon epistasis -a ${r}${i}${c}${d} --min-sim ${t.minSim} --max-fdr ${t.maxEdgeFdr} --min-coherence ${t.minCoherence} --n-permutations ${t.nPermutations} -o epistasis.json -c edges.csv`;if(a==="dms")return`hyphaeon dms -a ${r}${i}${c}${d} -o dms.json -c dms.csv`;if(a==="phenotype"){let y=t.phenoForeground?` -fg "${t.phenoForeground}"`:t.phenoPreset?` --preset ${t.phenoPreset}`:" --preset marine";return`hyphaeon phenotype -a ${r}${i}${c}${d}${y} --alpha ${t.phenoAlpha} --permulations ${t.phenoPermulations||0} --n-permutations ${t.nPermutations} -o phenotype.json -c phenotype_sites.csv`}if(a==="temporal"){let y=t.temporalBandwidth>0?` -bw ${t.temporalBandwidth}`:"";return`hyphaeon temporal -a ${r}${i}${c}${d} --sweep-mode ${t.temporalSweepMode}${y} -B ${t.temporalPerms} --perm-alpha ${t.temporalPermAlpha} -o temporal_summary.json`}return`hyphaeon meme -a ${r}${i}${c}${d} --filter --filter-p-thresh ${t.patchPThresh} -o results.json -c results.csv`}var Re=["#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9"];function Q(a){return a?Re[(a-1)%Re.length]:"#94A3B8"}function Me(a,n){let i=Math.min(1,Math.max(0,a.lrt/Math.max(8,n))),c=Math.max(1.5,i*48),d=a.verdict==="SELECTED"?"#059669":a.verdict==="ARTIFACT"?"#E11D48":a.verdict==="SUGGESTIVE"?"#D97706":a.verdict==="INVARIABLE"?"#CBD5E1":"#64748B",y=Math.max(2,Math.round((a.attnConcentration||0)*12)),v=a.sectorId?`<circle cx="64" cy="9" r="3.5" fill="${Q(a.sectorId)}" />`:'<circle cx="64" cy="9" r="2" fill="#E2E8F0" />';return`<svg width="72" height="18" viewBox="0 0 72 18" aria-hidden="true" style="display:block;">
    <rect x="0" y="5" width="48" height="8" rx="1.5" fill="#F1F5F9" />
    <rect x="0" y="5" width="${c.toFixed(1)}" height="8" rx="1.5" fill="${d}" />
    <rect x="52" y="${(15-y).toFixed(1)}" width="5" height="${y}" rx="1" fill="#1D4ED8" opacity="0.75" />
    ${v}
  </svg>`}function Ie({result:a,activeSite:n,module:t}){let r=a.rows||[],i=r.length;if(i===0)return{svgHtml:"",layout:null};let c=640,d=44,y=14,v=c-d-y,T=18,A=34,p=66,s=44,m=124,o=74,g=214,b=68,f=302,x=u=>d+(u-.5)/Math.max(1,i)*v,C=Math.max(1,Math.floor(i/450)),L=`<rect x="${d}" y="${T}" width="${v}" height="${A}" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1" />`,M=Math.min(i,120),R=v/M;for(let u=0;u<M;u++){let S=Math.floor(u/M*i),E=Math.max(S+1,Math.floor((u+1)/M*i)),w=0;for(let P=S;P<E;P++)w+=r[P].entropy||0;let I=w/(E-S),V=Math.min(.65,I/3);V>.03&&(L+=`<rect x="${(d+u*R).toFixed(1)}" y="${T+20}" width="${Math.max(1,R).toFixed(1)}" height="12" fill="#94A3B8" opacity="${V.toFixed(2)}" />`)}for(let u of a.patches||[]){let S=x(u.start),E=Math.max(S+3,x(u.end));L+=`<rect x="${S.toFixed(1)}" y="${T+1}" width="${(E-S).toFixed(1)}" height="${A-2}" fill="#FFF1F2" stroke="#E11D48" stroke-width="1" opacity="0.9" />`,L+=`<text x="${(S+2).toFixed(1)}" y="${T+12}" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="600" fill="#E11D48">QC#${u.id}</text>`}for(let u of(a.epistasis?.sectors||[]).slice(0,6)){let S=Q(u.id);for(let E of u.sites){let w=x(E);L+=`<rect x="${(w-1.5).toFixed(1)}" y="${T+3}" width="3" height="11" rx="1" fill="${S}" />`}}let Z=`<rect x="${d}" y="${p}" width="${v}" height="${s}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`,q=p+s-10;Z+=`<line x1="${d}" y1="${q}" x2="${d+v}" y2="${q}" stroke="#CBD5E1" stroke-width="1" />`;let ke=a.epistasis?.edges||[],me=ke.filter(u=>u.source===n||u.target===n).slice(0,16),Je=me.length>0?me:ke.slice(0,10),ue=me.length>0;for(let u of Je){let S=x(u.source),E=x(u.target),w=(S+E)/2,I=Math.abs(E-S),V=Math.min(s-14,Math.max(8,I/v*44)),P=ue?Math.min(2.4,.9+u.cesi/8):.9,H=ue?"#1D4ED8":"#94A3B8",te=ue?.78:.45;Z+=`<path d="M ${S.toFixed(1)} ${q} Q ${w.toFixed(1)} ${(q-V).toFixed(1)} ${E.toFixed(1)} ${q}" fill="none" stroke="${H}" stroke-width="${P.toFixed(1)}" opacity="${te}" />`}for(let u of r){if(u.verdict==="NEUTRAL"||u.verdict==="INVARIABLE")continue;let S=x(u.site),E=u.verdict==="SELECTED"?"#059669":u.verdict==="ARTIFACT"?"#E11D48":"#D97706";Z+=`<rect x="${(S-1.3).toFixed(1)}" y="${q-4}" width="2.6" height="9" rx="1" fill="${E}" />`}let G=8;for(let u of r)u.lrt>G&&(G=u.lrt);G=Math.ceil(G*1.08);let he=u=>m+o-4-Math.max(0,u)/G*(o-10),fe=[];for(let u=0;u<i;u+=C){let S=r[u].lrt,E=u;for(let w=u+1;w<Math.min(i,u+C);w++)r[w].lrt>S&&(S=r[w].lrt,E=w);fe.push(`${x(E+1).toFixed(1)},${he(S).toFixed(1)}`)}let Ke=`${x(1).toFixed(1)},${(m+o-4).toFixed(1)} ${fe.join(" ")} ${x(i).toFixed(1)},${(m+o-4).toFixed(1)}`,ee=he(a.params?.lrtMin??3),B=`<rect x="${d}" y="${m}" width="${v}" height="${o}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;B+=`<text x="${d-5}" y="${m+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">${G}</text>`,B+=`<text x="${d-5}" y="${m+o-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">0</text>`,B+=`<polygon points="${Ke}" fill="#1D4ED8" opacity="0.10" />`,B+=`<polyline points="${fe.join(" ")}" fill="none" stroke="#1D4ED8" stroke-width="1.3" />`,ee>=m+2&&ee<=m+o-2&&(B+=`<line x1="${d}" y1="${ee.toFixed(1)}" x2="${d+v}" y2="${ee.toFixed(1)}" stroke="#D97706" stroke-width="1" stroke-dasharray="4,3" />`,B+=`<text x="${d+v-3}" y="${(ee-3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#D97706">LRT\u2265${a.params?.lrtMin??3}</text>`);let oe=r[Math.max(0,Math.min(i-1,n-1))],z=x(oe.site);B+=`<circle cx="${z.toFixed(1)}" cy="${he(oe.lrt).toFixed(1)}" r="3.6" fill="#FFFFFF" stroke="#1D4ED8" stroke-width="2" />`;let ge="TRACK 4 \xB7 BRANCH ATTENTION CONCENTRATION (LINEAGE BURST EXCURSION)",N=`<rect x="${d}" y="${g}" width="${v}" height="${b}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" />`;if(t==="phenotype"&&a.phenotype&&Array.isArray(a.phenotype.rhoProfile)&&a.phenotype.rhoProfile.length===i){ge="TRACK 4 \xB7 PHYLOWAS DIRECTIONAL PROJECTION \u03C1 (FG+ EMERALD / BG+ BLUE)";let u=a.phenotype.rhoProfile,S=.25;for(let w of u)Math.abs(w)>S&&(S=Math.abs(w));let E=g+b/2;N+=`<line x1="${d}" y1="${E.toFixed(1)}" x2="${d+v}" y2="${E.toFixed(1)}" stroke="#CBD5E1" stroke-width="1" />`,N+=`<text x="${d-5}" y="${g+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#059669">+${S.toFixed(2)}</text>`,N+=`<text x="${d-5}" y="${g+b-3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#1D4ED8">-${S.toFixed(2)}</text>`;for(let w=0;w<i;w+=C){let I=u[w];for(let W=w+1;W<Math.min(i,w+C);W++)Math.abs(u[W])>Math.abs(I)&&(I=u[W]);if(Math.abs(I)<1e-4)continue;let V=x(w+1),P=Math.abs(I)/S*(b/2-4),H=I>=0?E-P:E,te=I>=0?"#059669":"#1D4ED8";N+=`<line x1="${V.toFixed(1)}" y1="${H.toFixed(1)}" x2="${V.toFixed(1)}" y2="${(H+P).toFixed(1)}" stroke="${te}" stroke-width="${Math.max(1.2,v/(i/C)).toFixed(1)}" />`}}else if(t==="temporal"&&a.temporal&&Array.isArray(a.temporal.denseT)&&a.temporal.denseT.length>2){let u=a.temporal,S=u.curves?.[n]||u.waves?.[0]?.curve||null;if(ge=!!u.curves?.[n]?`TRACK 4 \xB7 CODON ${n} SELECTION VELOCITY v_sel(t) (${u.tMin}\u2013${u.tMax})`:`TRACK 4 \xB7 PRINCIPAL SELECTION WAVE 1 (${u.tMin}\u2013${u.tMax})`,S&&S.length>1){let w=1/0,I=-1/0;for(let H of S)H<w&&(w=H),H>I&&(I=H);let V=Math.max(1e-6,I-w),P=S.map((H,te)=>{let W=d+te/(S.length-1)*v,Ye=g+b-6-(H-w)/V*(b-14);return`${W.toFixed(1)},${Ye.toFixed(1)}`});N+=`<text x="${d-5}" y="${g+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#64748B">${I.toExponential(1)}</text>`,N+=`<text x="${d-5}" y="${g+b-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#64748B">${w.toExponential(1)}</text>`,N+=`<polyline points="${P.join(" ")}" fill="none" stroke="#0072B2" stroke-width="1.8" />`,N+=`<text x="${d+4}" y="${g+b-3}" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#475569">${u.tMin}</text>`,N+=`<text x="${d+v-4}" y="${g+b-3}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#475569">${u.tMax}</text>`}}else{let u=.25;for(let w of r)(w.attnConcentration||0)>u&&(u=w.attnConcentration);u=Math.min(1,Math.ceil(u*20)/20);let S=w=>g+b-4-Math.max(0,Math.min(1,w/u))*(b-10),E=[];for(let w=0;w<i;w+=C){let I=r[w].attnConcentration||0,V=w;for(let P=w+1;P<Math.min(i,w+C);P++)(r[P].attnConcentration||0)>I&&(I=r[P].attnConcentration||0,V=P);E.push(`${x(V+1).toFixed(1)},${S(I).toFixed(1)}`)}N+=`<text x="${d-5}" y="${g+10}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">${u.toFixed(2)}</text>`,N+=`<text x="${d-5}" y="${g+b-4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748B">0.00</text>`,N+=`<line x1="${d}" y1="${S(u*.5).toFixed(1)}" x2="${d+v}" y2="${S(u*.5).toFixed(1)}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="3,3" />`,N+=`<polyline points="${E.join(" ")}" fill="none" stroke="#059669" stroke-width="1.3" />`,N+=`<circle cx="${z.toFixed(1)}" cy="${S(oe.attnConcentration||0).toFixed(1)}" r="3.4" fill="#FFFFFF" stroke="#059669" stroke-width="2" />`}let $e="",Le=6;for(let u=0;u<=Le;u++){let S=Math.max(1,Math.round(1+u/Le*(i-1))),E=x(S);$e+=`<line x1="${E.toFixed(1)}" y1="${g+b}" x2="${E.toFixed(1)}" y2="${g+b+4}" stroke="#94A3B8" stroke-width="1" />`,$e+=`<text x="${E.toFixed(1)}" y="${f-4}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#64748B">${S}</text>`}return{svgHtml:`<svg id="inspector-tracks-svg" class="tracks-svg" viewBox="0 0 ${c} ${f}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Coordinate-aligned 4-track evolutionary evidence canvas">
    <rect x="0" y="0" width="${c}" height="${f}" fill="#FFFFFF" />
    <text x="${d}" y="12" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 1 \xB7 VARIABILITY, EPISTATIC SECTORS &amp; QC ARTIFACT PATCHES</text>
    ${L}
    <text x="${d}" y="60" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 2 \xB7 DISCRETE VERDICTS &amp; CO-SELECTION ARCS (ANCHORED AT CODON ${oe.site})</text>
    ${Z}
    <text x="${d}" y="118" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">TRACK 3 \xB7 NEURAL SELECTION PROFILE (LRT_s)</text>
    ${B}
    <text x="${d}" y="208" font-family="Inter, sans-serif" font-size="9.5" font-weight="700" letter-spacing="0.04em" fill="#475569">${ge}</text>
    ${N}
    ${$e}
    <!-- Active selection pinned vertical hairline -->
    <line x1="${z.toFixed(1)}" y1="${T}" x2="${z.toFixed(1)}" y2="${g+b}" stroke="#1D4ED8" stroke-width="1.2" opacity="0.6" />
    <!-- Interactive hover scrubbing crosshair (updated at 60fps without re-rendering SVG) -->
    <line id="track-crosshair" x1="${z.toFixed(1)}" y1="${T}" x2="${z.toFixed(1)}" y2="${g+b}" stroke="#0F172A" stroke-width="1" stroke-dasharray="2,2" opacity="0" />
  </svg>`,layout:{W:c,H:f,padL:d,padR:y,plotW:v,L:i}}}var J="https://relay.slkp.info/?url={url}",Ne="hyphaeon_cors_relay_optin",ye="hyphaeon_cors_relay_url",K=class extends Error{constructor(n,{originalUrl:t,canonicalUrl:r,origin:i,relayAttempted:c=!1,relayError:d=null}={}){super(n),this.name="CorsBlockedError",this.isCorsBlocked=!0,this.originalUrl=t||r,this.canonicalUrl=r||t,this.origin=i||"",this.relayAttempted=c,this.relayError=d}};function Xe(a){if(!a)return!1;if(a.name==="TypeError")return!0;let n=String(a.message||a);return/failed to fetch|networkerror|load failed|cors/i.test(n)}function xe(){try{return localStorage.getItem(Ne)==="true"}catch{return!1}}function be(a){try{localStorage.setItem(Ne,a?"true":"false")}catch{}}function j(){try{return(localStorage.getItem(ye)||"").trim()||J}catch{return J}}function le(a){let n=(a||"").trim();try{!n||n===J?localStorage.removeItem(ye):localStorage.setItem(ye,n)}catch{}}function De(a,n=j()){let t=(n||J).trim(),r=encodeURIComponent(a);return t.includes("{url}")?t.replace(/\{url\}/g,r):`${t}${r}`}function ce(a=j()){try{let n=De("https://example.org/data.fasta",a);return new URL(n).host}catch{return"relay.slkp.info"}}function _e(a){return`'${String(a).replace(/'/g,"'\\''")}'`}function Ze(a,n="remote.fasta"){try{let t=new URL(a),r=t.pathname.match(/\/api\/records\/\d+\/files\/([^/]+)\/content$/);if(r)return decodeURIComponent(r[1]);let i=t.pathname.match(/\/repository\/files\/([^/]+)\/raw$/);if(i)return decodeURIComponent(i[1]).split("/").filter(Boolean).pop()||n;let c=t.pathname.split("/").filter(Boolean).pop();return c?decodeURIComponent(c):n}catch{return n}}async function et(a){let n=(a||"").trim();if(!n)throw new Error("URL is empty");let t=new URL(n,typeof window<"u"?window.location.href:void 0);if(t.protocol!=="https:"&&t.protocol!=="http:")throw new Error(`Unsupported URL protocol "${t.protocol}" (use https://)`);if(t.username||t.password)throw new Error("URLs with embedded credentials (username:password@) are not allowed");let r=t.href,i=null;if(t.hostname==="github.com"){let c=t.pathname.match(/^\/([^/]+)\/([^/]+)\/(?:blob|raw)\/(.+)$/);c&&(r=`https://raw.githubusercontent.com/${c[1]}/${c[2]}/${c[3]}`,i=t.href)}else if(t.hostname==="gist.github.com"){let c=t.pathname.match(/^\/([^/]+)\/([0-9a-fA-F]+)\/raw(\/.*)?$/);if(c)r=`https://gist.githubusercontent.com/${c[1]}/${c[2]}/raw${c[3]||""}`,i=t.href;else{let d=t.pathname.match(/^\/(?:[^/]+\/)?([0-9a-fA-F]+)\/?$/);if(d){let y=d[1],v=await fetch(`https://api.github.com/gists/${y}`,{mode:"cors",credentials:"omit"});if(!v.ok)throw new Error(`GitHub Gist API returned HTTP ${v.status} ${v.statusText||""}`.trim());let T=await v.json(),p=Object.values(T?.files||{}).find(s=>s?.raw_url);if(!p)throw new Error(`No raw files found in Gist ${y}`);r=p.raw_url,i=t.href}}}else if(t.hostname==="gitlab.com"){let c=t.pathname.match(/^\/(.+?)\/-\/(?:blob|raw)\/([^/]+)\/(.+)$/);if(c){let d=c[1],y=c[2],v=c[3];r=`https://gitlab.com/api/v4/projects/${encodeURIComponent(d)}/repository/files/${encodeURIComponent(v)}/raw?ref=${encodeURIComponent(y)}`,i=t.href}}else if(t.hostname==="zenodo.org"||t.hostname==="www.zenodo.org"){let c=t.pathname.match(/^\/records?\/(\d+)\/files\/([^/]+)\/?$/);c&&(r=`https://zenodo.org/api/records/${c[1]}/files/${c[2]}/content`,i=t.href)}else if(t.hostname==="huggingface.co"){let c=t.pathname.match(/^\/((?:datasets\/|spaces\/)?[^/]+\/[^/]+)\/blob\/(.+)$/);c&&(r=`https://huggingface.co/${c[1]}/resolve/${c[2]}`,i=t.href)}return{url:r,rewrittenFrom:i,filename:Ze(r)}}async function Pe(a,n=""){let t=new Uint8Array(a);if((t.length>=2&&t[0]===31&&t[1]===139||n.toLowerCase().endsWith(".gz"))&&typeof DecompressionStream=="function"){let i=new DecompressionStream("gzip"),c=new Blob([t]).stream().pipeThrough(i),d=await new Response(c).arrayBuffer();return{text:new TextDecoder("utf-8").decode(d),bytes:d.byteLength,gunzipped:!0}}return{text:new TextDecoder("utf-8").decode(t),bytes:t.byteLength,gunzipped:!1}}async function Se(a,n={}){let t=!!n.allowRelay,r=n.relayTemplate||j(),{url:i,rewrittenFrom:c,filename:d}=await et(a),y=(()=>{try{return new URL(i).origin}catch{return i}})(),v=null;try{let p=await fetch(i,{mode:"cors",credentials:"omit"});if(!p.ok)throw new Error(`HTTP ${p.status} ${p.statusText||""}`.trim());let s=await p.arrayBuffer(),{text:m,bytes:o,gunzipped:g}=await Pe(s,d);return{text:m,buffer:s,bytes:o,filename:g?d.replace(/\.gz$/i,""):d,canonicalUrl:i,rewrittenFrom:c,viaRelay:null,gunzipped:g}}catch(p){if(!Xe(p))throw p;v=p}if(!t)throw new K(`CORS Blocked by ${y}`,{originalUrl:a.trim(),canonicalUrl:i,origin:y,relayAttempted:!1});let T=De(i,r),A=ce(r);try{let p=await fetch(T,{mode:"cors",credentials:"omit"});if(!p.ok)throw new Error(`Relay ${A} returned HTTP ${p.status} ${p.statusText||""}`.trim());let s=await p.arrayBuffer(),{text:m,bytes:o,gunzipped:g}=await Pe(s,d);return{text:m,buffer:s,bytes:o,filename:g?d.replace(/\.gz$/i,""):d,canonicalUrl:i,rewrittenFrom:c,viaRelay:A,gunzipped:g}}catch(p){throw new K(`CORS Blocked by ${y} (relay ${A} also failed: ${p?.message||p})`,{originalUrl:a.trim(),canonicalUrl:i,origin:y,relayAttempted:!0,relayError:p?.message||String(p)})}}var je="hyphaeon_density_mode",e={mode:"guided",module:"selection",packId:D[0].id,busy:!1,advancedOpen:!1,manifest:null,phenoPresets:[],params:{...D[0].defaultParams},defaultParams:{...D[0].defaultParams},activePreset:"balanced",modelVariant:D[0].modelVariant,maxSpecies:256,cachedAlignmentText:null,cachedTreeText:null,cachedAlignmentName:D[0].alignmentFile,cachedTreeName:D[0].treeFile,result:null,activeSite:1,filterFacet:"all",searchQuery:"",sortCol:"lrt",sortDir:"desc",trackLayout:null,hoverSite:null},Ee=new Worker("./worker.js",{type:"module"}),tt=1,Te=new Map;Ee.onmessage=a=>{let n=a.data||{};if(n.type==="progress"){at(n.stage,n.done,n.total,n.message);return}let t=Te.get(n.reqId);t&&(Te.delete(n.reqId),n.ok?t.resolve(n):t.reject(new Error(n.error||"Worker computation failed")))};Ee.onerror=a=>{F(`Worker error: ${a.message||"Unexpected failure"}`),_(!1)};function re(a,n={}){return new Promise((t,r)=>{let i=tt++;Te.set(i,{resolve:t,reject:r}),Ee.postMessage({reqId:i,type:a,payload:n})})}var l=a=>document.getElementById(a);function h(a){return String(a??"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;")}function k(a){return a==null||!Number.isFinite(a)?"\u2014":a===0?"<1e-16":a<.001?a.toExponential(2):a.toFixed(4)}function $(a,n=2){return a==null||!Number.isFinite(a)?"\u2014":Number(a).toFixed(n)}function Fe(a){switch(a){case"SELECTED":return'<span class="badge badge-pass">\u2713 SELECTED</span>';case"SUGGESTIVE":return'<span class="badge badge-warn">~ SUGGESTIVE</span>';case"ARTIFACT":return'<span class="badge badge-fail">\u2717 ARTIFACT</span>';case"INVARIABLE":return'<span class="badge badge-basal">\xB7 INVARIABLE</span>';default:return'<span class="badge badge-basal">\xB7 NEUTRAL</span>'}}function Ge(a){return`<span class="gate-strip" title="G1: Variability \xB7 G2: MEME p\u2264\u03B1 & LRT\u2265min \xB7 G3: BH FDR q\u2264cut \xB7 G4: Clean QC Patch">
    <span class="gate-chip ${a.g1?"pass":"muted"}">G1${a.g1?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${a.g2?"pass":"muted"}">G2${a.g2?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${a.g3?"pass":"muted"}">G3${a.g3?"\u2713":"\xB7"}</span>
    <span class="gate-chip ${a.g4?"pass":"fail"}">G4${a.g4?"\u2713":"\u2717"}</span>
  </span>`}var Ve=null;function F(a){let n=l("toast");n.textContent=a,n.classList.remove("hidden"),clearTimeout(Ve),Ve=setTimeout(()=>n.classList.add("hidden"),2600)}function _(a,n=""){e.busy=a;let t=l("status-dot"),r=l("progress-banner");a?(t.classList.add("busy"),r.classList.remove("hidden"),n&&(l("progress-text").textContent=n)):(t.classList.remove("busy"),r.classList.add("hidden"))}function at(a,n,t,r){l("progress-banner").classList.remove("hidden");let i=t>0?Math.max(4,Math.min(100,Math.round(n/t*100))):50;l("progress-fill").style.width=`${i}%`,l("progress-text").textContent=r||`${a}: ${i}%`}function st(){let n=new URL(window.location.href).searchParams.get("mode");return n==="pro"||n==="workbench"?"pro":n==="guided"?"guided":localStorage.getItem(je)==="pro"?"pro":"guided"}function ae(a,n=!0){if(e.mode=a==="pro"?"pro":"guided",document.body.classList.toggle("mode-pro",e.mode==="pro"),document.body.classList.toggle("mode-guided",e.mode==="guided"),l("btn-mode-guided").classList.toggle("active",e.mode==="guided"),l("btn-mode-pro").classList.toggle("active",e.mode==="pro"),localStorage.setItem(je,e.mode),n){let t=new URL(window.location.href);t.searchParams.set("mode",e.mode),window.history.replaceState({},"",t.toString())}O()}function nt(a){e.module=a,document.querySelectorAll(".module-tab").forEach(n=>{let t=n.dataset.module===a;n.classList.toggle("active",t),n.setAttribute("aria-selected",String(t))}),O()}var ze=[{id:"param-alpha",key:"alphaMeme",parse:Number},{id:"param-qfdr",key:"qFdr",parse:Number},{id:"param-lrtmin",key:"lrtMin",parse:Number},{id:"param-patchp",key:"patchPThresh",parse:Number},{id:"param-minsim",key:"minSim",parse:Number},{id:"param-mincesi",key:"minCesi",parse:Number},{id:"param-mincoh",key:"minCoherence",parse:Number}];function U(){l("param-model").value=e.modelVariant;let a=l("param-maxspecies");a&&(a.value=String(e.maxSpecies),a.closest(".param-group")?.classList.toggle("modified",e.maxSpecies!==256));let n=l("upload-maxspecies");n&&(n.value=String(e.maxSpecies));for(let t of ze){let r=l(t.id);r&&e.params[t.key]!==void 0&&(r.value=String(e.params[t.key]));let i=r?.closest(".param-group");if(i){let c=e.defaultParams[t.key],d=e.params[t.key],y=c!==void 0&&Math.abs(Number(d)-Number(c))>1e-9;i.classList.toggle("modified",y)}}rt()}function rt(){let a=l("ribbon-presets"),n=l("guided-presets");a.innerHTML=ie.map(t=>`<button class="preset-pill ${e.activePreset===t.id?"active":""}" data-preset="${t.id}" title="${h(t.hint)}" type="button">${h(t.name.split(" ")[0])}</button>`).join(""),n.innerHTML=ie.map(t=>`<button class="guided-preset-btn ${e.activePreset===t.id?"active":""}" data-preset="${t.id}" title="${h(t.hint)}" type="button">${h(t.name)}</button>`).join("")}var He=null;function se(){clearTimeout(He),He=setTimeout(async()=>{if(e.result)try{let a=await re("recompute",{params:e.params});e.result=a.result,O()}catch(a){F(`Recompute error: ${a.message}`)}},40)}function ot(a){let n=ie.find(t=>t.id===a);n&&(e.activePreset=a,e.params={...e.params,...n.params},U(),se())}function Be(){if(e.params={...e.defaultParams},e.activePreset="balanced",e.filterFacet==="CHANGED"&&(e.filterFacet="all"),e.maxSpecies!==256&&e.cachedAlignmentText){e.maxSpecies=256,U(),ne({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:e.modelVariant,maxSpecies:e.maxSpecies,params:e.params}),F("Parameters and N_max reset to pack defaults");return}U(),se(),F("Parameters reset to loaded pack defaults")}async function We(a){let n=D.find(t=>t.id===a)||D[0];e.packId=n.id,l("pack-select").value=n.id,e.modelVariant=n.modelVariant,e.params={...n.defaultParams},e.defaultParams={...n.defaultParams},e.activePreset="balanced",e.filterFacet="all",e.searchQuery="",l("pro-search").value="",U(),_(!0,`Fetching ${n.name} alignment...`);try{let t=await fetch(n.fastaUrl);if(!t.ok)throw new Error(`Failed to fetch ${n.fastaUrl}`);let r=await t.text(),i=null;if(n.treeUrl){let c=await fetch(n.treeUrl);c.ok&&(i=await c.text())}e.cachedAlignmentText=r,e.cachedTreeText=i,e.cachedAlignmentName=n.alignmentFile,e.cachedTreeName=n.treeFile,await ne({packId:n.id,alignmentName:n.alignmentFile,treeName:n.treeFile,alignmentText:r,treeText:i,modelVariant:n.modelVariant,maxSpecies:e.maxSpecies,params:e.params,targetModule:n.defaultModule})}catch(t){_(!1),F(`Pack load error: ${t.message}`)}}async function ne({packId:a,alignmentName:n,treeName:t,alignmentText:r,treeText:i,modelVariant:c,maxSpecies:d=e.maxSpecies,params:y,targetModule:v=null}){_(!0,`Running local ONNX WASM inference (${c}.onnx, N_max=${d})...`);try{let T=await re("analyze",{packId:a,alignmentName:n,treeName:t,alignmentText:r,treeText:i,modelVariant:c,maxSpecies:d,params:y});e.result=T.result,e.defaultParams={...T.result.defaultParams},e.params={...T.result.params},U();let A=[...e.result.rows].sort((s,m)=>m.lrt-s.lrt),p=e.result.rows.find(s=>s.verdict==="SELECTED")||e.result.rows.find(s=>s.verdict==="ARTIFACT")||A[0];e.activeSite=p?p.site:1,v&&(e.module=v,document.querySelectorAll(".module-tab").forEach(s=>{let m=s.dataset.module===v;s.classList.toggle("active",m),s.setAttribute("aria-selected",String(m))})),_(!1),O()}catch(T){_(!1),F(`Inference error: ${T.message}`)}}function X(){if(!e.result)return[];let a=e.result.rows;if(e.filterFacet==="SELECTED")a=a.filter(r=>r.verdict==="SELECTED");else if(e.filterFacet==="SUGGESTIVE")a=a.filter(r=>r.verdict==="SUGGESTIVE");else if(e.filterFacet==="ARTIFACT")a=a.filter(r=>r.verdict==="ARTIFACT");else if(e.filterFacet==="SECTOR")a=a.filter(r=>!!r.sectorId);else if(e.filterFacet==="CHANGED")a=a.filter(r=>r.changed);else if(e.filterFacet.startsWith("S:")){let r=Number(e.filterFacet.slice(2));a=a.filter(i=>i.sectorId===r)}let n=e.searchQuery.trim();if(n){let r=null;try{r=new RegExp(n,"i")}catch{r=null}let i=n.toLowerCase();a=a.filter(c=>{let d=`c.${c.site} ${c.site} ${c.formula} ${c.verdict} ${c.consensusAa} ${c.sectorId?"S"+c.sectorId:""} ${c.tempClass||""}`;return r?r.test(d):d.toLowerCase().includes(i)})}let t=e.sortDir==="asc"?1:-1;return[...a].sort((r,i)=>{let c=e.sortCol;return c==="site"?(r.site-i.site)*t:c==="verdict"?r.verdict.localeCompare(i.verdict)*t:c==="pVal"?(r.pVal-i.pVal)*t:c==="qVal"?(r.qVal-i.qVal)*t:c==="attn"?(r.attnConcentration-i.attnConcentration)*t:(r.lrt-i.lrt)*t})}function O(){e.result&&(it(),lt(),e.mode==="guided"?(l("pro-inspector-slot").innerHTML="",ct(),pe(l("guided-inspector-slot"))):(l("guided-inspector-slot").innerHTML="",de(),pe(l("pro-inspector-slot"))))}function it(){let{summary:a,epistasis:n,phenotype:t,temporal:r,dmsRecords:i}=e.result;l("tab-count-selection").textContent=`${a.nSelected}/${a.nArtifact}qc`,l("tab-count-epistasis").textContent=`${n.sectors.length}S\xB7${n.totalEdges}E`,l("tab-count-dms").textContent=`${i.length}`,l("tab-count-phenotype").textContent=t&&!t.error?`${t.sigCount}`:"\u2014",l("tab-count-temporal").textContent=r&&!r.error?`${r.nConfirmed}`:"\u2014";let c=l("delta-pill"),d=a.deltaChanged||0;d>0?(c.classList.remove("clean"),c.textContent=`\u0394 ${d} call${d===1?"":"s"} changed vs. default`):(c.classList.add("clean"),c.textContent="0 calls changed")}function lt(){let{meta:a,summary:n}=e.result,t=a.tn93Used?`${a.tn93Release||"veg/tn93"} WASM`:"Patristic Tree",r=a.modelVerified?"SHA-256 \u2713":"local",i=a.downsampled&&a.rawTaxaCount>a.N?`${a.N}/${a.rawTaxaCount} taxa (Faith's PD)`:`${a.N} taxa`;l("telemetry-readout").textContent=`Zero server upload \xB7 ${a.codonsPerSec.toLocaleString()} codons/s \xB7 ${a.L} codons \xD7 ${i} in ${a.inferElapsedMs} ms (re-eval ${a.evalElapsedMs} ms) \xB7 ${a.modelVariant}.onnx (${r}) \xB7 ${t} \xB7 ${n.nSelected} selected`}function ct(){let{meta:a,summary:n,busted:t,epistasis:r,phenotype:i,temporal:c}=e.result,d=D.find(o=>o.id===a.packId),y=a.downsampled&&a.rawTaxaCount>a.N?`${a.N}/${a.rawTaxaCount} taxa (Faith's PD)`:`${a.N} taxa`;l("guided-pack-name").textContent=d?d.name:a.alignmentName,l("guided-pack-badge").textContent=`${a.modelVariant}.onnx \xB7 ${a.tn93Used?"TN93 WASM":"Tree"} \xB7 ${y} \xD7 ${a.L} codons`,l("guided-pack-desc").textContent=d?d.description:`Custom local alignment (${a.alignmentName}) scored entirely in-browser via ONNX Runtime WebAssembly.`;let v=t?.pAcat!=null?k(t.pAcat):"\u2014",T=t?.head?.selection_probability!=null?`Neural P = ${(t.head.selection_probability*100).toFixed(1)}%`:`Simes p = ${k(t?.pSimes)}`;l("guided-kpi-strip").innerHTML=`
    <div class="kpi-card">
      <div class="kpi-label">BUSTED Omnibus</div>
      <div class="kpi-value" style="color:${(t?.pAcat??1)<=.05?"var(--pass-ink)":"var(--text-primary)"};">${v}</div>
      <div class="kpi-sub">${h(T)}</div>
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
      <div class="kpi-value">${r.sectors.length}</div>
      <div class="kpi-sub">${r.totalEdges} CESI edges (${r.activeSites} sites)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">PhyloWAS Hits</div>
      <div class="kpi-value">${i&&!i.error?i.sigCount:"\u2014"}</div>
      <div class="kpi-sub">${i&&!i.error?`PARS ${i.parsSignature}`:"Select foreground in PhyloWAS"}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Temporal Sweeps</div>
      <div class="kpi-value">${c&&!c.error?c.nConfirmed:"\u2014"}</div>
      <div class="kpi-sub">${c&&!c.error?`${c.datedCount} dated (${c.tMin}\u2013${c.tMax})`:"No dated headers detected"}</div>
    </div>
  `,Qe(l("guided-filter-strip"));let A=l("guided-cards-list"),p=e.filterFacet==="all"&&!e.searchQuery.trim();if(p&&e.module==="epistasis"&&r.sectors.length>0){l("guided-list-heading").textContent="Discovered 3D Epistatic Sectors (CESI)",l("guided-list-count").textContent=`${r.sectors.length} sectors \xB7 ${r.totalEdges} edges`,A.innerHTML=r.sectors.map(o=>{let g=o.sites[0]||1;return`<article class="guided-card ${o.sites.includes(e.activeSite)?"active":""}" data-select-site="${g}">
        <div class="guided-card-head">
          <div class="guided-card-title">
            <span style="width:10px;height:10px;border-radius:99px;background:${Q(o.id)};display:inline-block;"></span>
            Sector ${o.name} \xB7 ${o.size} coupled residues
          </div>
          <span class="badge ${(o.pPerm??1)<=.05?"badge-pass":"badge-warn"}">
            C = ${$(o.coherence,3)} ${o.pPerm!=null?`(p=${k(o.pPerm)})`:""}
          </span>
        </div>
        <div class="guided-card-narrative">
          Co-selected macromolecular cluster sharing branch attention across <strong>${o.sharedTaxa}</strong> lineages (mean LRT = <span class="mono">${$(o.meanLrt,2)}</span>; null baseline <span class="mono">${$(o.nullMean,3)}</span>). Signature: <span class="mono">${h(o.parsSignature||o.sites.map(f=>"c."+f).join(", "))}</span>.
        </div>
        <div class="guided-card-meta">
          <span class="mono">Sites: ${o.sites.slice(0,10).join(", ")}${o.sites.length>10?"\u2026":""}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Visual Proof \u2192</span>
        </div>
      </article>`}).join("");return}if(p&&e.module==="phenotype"&&i&&!i.error&&i.sites.length>0){l("guided-list-heading").textContent=`PhyloWAS Convergent Sites (${i.description})`,l("guided-list-count").textContent=`${i.sigCount} FDR-sig \xB7 ${i.fgCount} fg / ${i.bgCount} bg`,A.innerHTML=i.sites.slice(0,24).map(o=>{let g=o.site===e.activeSite,b=o.qValue<=e.params.phenoAlpha;return`<article class="guided-card ${g?"active":""}" data-select-site="${o.site}">
        <div class="guided-card-head">
          <div class="guided-card-title">Codon ${o.site} \xB7 ${h(o.wtAa)}\u2192${h(o.derivedAa)}</div>
          <span class="badge ${b?"badge-pass":"badge-basal"}">${b?"\u2713":"\xB7"} \u03C1 = ${$(o.rho,3)} (q=${k(o.qValue)})</span>
        </div>
        <div class="guided-card-narrative">
          Derived residue <strong>${h(o.derivedAa)}</strong> occurs in <strong>${$(o.fgFreqPct,1)}%</strong> of foreground taxa vs. <strong>${$(o.bgFreqPct,1)}%</strong> of background lineages, with directional selection projection <span class="mono">\u03C1 = ${$(o.rho,3)}</span> and neural LRT = <span class="mono">${$(o.lrt,2)}</span>.
        </div>
        <div class="guided-card-meta">
          <span class="mono">Direction: ${o.direction} \xB7 Score: ${$(o.score,2)}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Proof \u2192</span>
        </div>
      </article>`}).join("");return}if(p&&e.module==="temporal"&&c&&!c.error&&c.sites.length>0){l("guided-list-heading").textContent=`Temporal Selection Waves (${c.tMin}\u2013${c.tMax})`,l("guided-list-count").textContent=`${c.nConfirmed} confirmed sweeps \xB7 ${c.nCandidates} candidates`,A.innerHTML=c.sites.slice(0,24).map(o=>{let g=o.site===e.activeSite,b=o.isConfirmed?"badge-pass":o.isCandidate?"badge-warn":"badge-basal";return`<article class="guided-card ${g?"active":""}" data-select-site="${o.site}">
        <div class="guided-card-head">
          <div class="guided-card-title">Codon ${o.site} \xB7 ${h(o.mutation)}</div>
          <span class="badge ${b}">${o.isConfirmed?"\u2713":"~"} ${h(o.classification)}</span>
        </div>
        <div class="guided-card-narrative">
          Selection velocity peaks at calendar year <strong>${o.peakTime}</strong> (fPCA shape gate <span class="mono">R\xB2 = ${$(o.r2Fpca,2)}</span>, date-shuffle <span class="mono">p_perm = ${k(o.pPerm)}</span>, static LRT = <span class="mono">${$(o.lrt,2)}</span>).
        </div>
        <div class="guided-card-meta">
          <span class="mono">Peak v_sel: ${o.peakIntensity.toExponential(2)} \xB7 AUC: ${o.auc.toExponential(2)}</span>
          <span style="color:var(--accent-primary);font-weight:600;">Inspect Wave Curve \u2192</span>
        </div>
      </article>`}).join("");return}let s=X(),m=e.filterFacet==="all"&&!e.searchQuery?s.filter(o=>o.verdict!=="INVARIABLE").slice(0,30):s.slice(0,30);if(l("guided-list-heading").textContent="Codon Selection & QC Verdicts (Top Ranked)",l("guided-list-count").textContent=`Showing ${m.length} of ${s.length} codons`,m.length===0){A.innerHTML='<div class="guided-card"><div class="guided-card-narrative">No codons match the active filter. Try resetting filters or switching preset to <strong>High-Sensitivity Screening</strong>.</div></div>';return}A.innerHTML=m.map(o=>{let g=o.site===e.activeSite,b=o.topTaxa?.[0],f="";return o.verdict==="SELECTED"?f=`Passed all 4 HyphAeon gates: neural LRT = <strong>${$(o.lrt,2)}</strong> (mixture p = ${k(o.pVal)}, BH FDR q = ${k(o.qVal)}) with clean QC spacing. Dominant signal driven by <strong>${h(b?.taxon||"multiple lineages")}</strong> (${h(b?.aa||o.consensusAa)}).`:o.verdict==="ARTIFACT"?f=`Elevated neural LRT (${$(o.lrt,2)}, p = ${k(o.pVal)}) but <strong>flagged by Gate 4 Alignment QC</strong>: sits inside hypergeometric patch QC#${o.patch?.id} (codons ${o.patch?.start}\u2013${o.patch?.end}, p_local = ${k(o.patch?.pLocal)}), indicative of a local frame/indel assembly artifact.`:o.verdict==="SUGGESTIVE"?f=`Nominally significant episodic selection (LRT = ${$(o.lrt,2)}, p = ${k(o.pVal)} \u2264 ${e.params.alphaMeme}) with clean QC, but BH FDR q = ${k(o.qVal)} exceeds the strict ${e.params.qFdr} cutoff.`:f=`Background neutral or purifying evolution (LRT = ${$(o.lrt,2)}, p = ${k(o.pVal)}) across ${o.distinctAas} observed amino acid states (H = ${$(o.entropy,2)} bits).`,`<article class="guided-card ${g?"active":""}" data-select-site="${o.site}">
      <div class="guided-card-head">
        <div class="guided-card-title">
          <span>${h(o.formula)}</span>
          ${o.sectorId?`<span class="badge badge-info">Sector S${o.sectorId}</span>`:""}
          ${o.changed?'<span class="badge badge-warn">\u0394 tuned</span>':""}
        </div>
        ${Fe(o.verdict)}
      </div>
      <div class="guided-card-narrative">${f}</div>
      <div class="guided-card-meta">
        ${Ge(o.gates)}
        <span style="color:var(--accent-primary);font-weight:600;">Inspect Visual Proof \u2192</span>
      </div>
    </article>`}).join("")}function Qe(a){let{summary:n,epistasis:t}=e.result,r=[{id:"all",label:"All",n:e.result.rows.length},{id:"SELECTED",label:"Selected \u2713",n:n.nSelected},{id:"SUGGESTIVE",label:"Suggestive ~",n:n.nSuggestive},{id:"ARTIFACT",label:"Artifact \u2717",n:n.nArtifact},{id:"SECTOR",label:"In Sector",n:e.result.rows.filter(i=>i.sectorId).length}];n.deltaChanged>0&&r.push({id:"CHANGED",label:"Changed \u0394",n:n.deltaChanged});for(let i of t.sectors.slice(0,3))r.push({id:`S:${i.id}`,label:i.name,n:i.size});a.innerHTML=r.map(i=>`<button class="filter-pill ${e.filterFacet===i.id?"active":""}" data-facet="${h(i.id)}" type="button">${h(i.label)} <span class="pill-n">${i.n}</span></button>`).join("")}function de(){let{epistasis:a,phenotype:n,temporal:t,dmsRecords:r}=e.result;Qe(l("pro-filter-pills"));let i=l("module-context-banner");if(e.module==="epistasis")i.classList.remove("hidden"),i.innerHTML=`
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <strong>Epistatic Sectors (CESI):</strong>
        ${a.sectors.length>0?a.sectors.map(p=>`<button class="filter-pill ${e.filterFacet==="S:"+p.id?"active":""}" data-facet="S:${p.id}" type="button">
                      <span style="width:7px;height:7px;border-radius:99px;background:${Q(p.id)};display:inline-block;"></span>
                      ${p.name} (${p.size} sites \xB7 C=${$(p.coherence,2)}${p.pPerm!=null?" \xB7 p="+k(p.pPerm):""})
                    </button>`).join(""):`<span class="mono" style="color:var(--text-muted);">No sectors \u2265 ${e.params.minCliqueSize} sites at C\u2265${e.params.minCoherence} (lower cos_min or CESI_min in ribbon)</span>`}
      </div>
      <span class="mono" style="color:var(--text-secondary);">${a.totalEdges} co-selection edges</span>
    `;else if(e.module==="dms")i.classList.remove("hidden"),i.innerHTML=`
      <div><strong>In Silico Digital DMS (ESSM):</strong> ${r.length} site${r.length===1?"":"s"} swept (19 AA substitutions/site via live ONNX WASM)</div>
      <div style="display:flex;gap:6px;">
        <button id="btn-dms-active" class="btn btn-sm" type="button">Sweep Active Codon c.${e.activeSite}</button>
        <button id="btn-dms-top8" class="btn btn-sm btn-primary" type="button">Sweep Top 8 Selected Codons</button>
      </div>
    `;else if(e.module==="phenotype"){i.classList.remove("hidden");let p=['<option value="">\u2014 Preset \u2014</option>'].concat(e.phenoPresets.map(s=>`<option value="${h(s)}" ${e.params.phenoPreset===s?"selected":""}>${h(s)}</option>`)).join("");i.innerHTML=`
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
        <strong>PhyloWAS / PARS:</strong>
        <select id="pheno-preset-sel" class="param-select">${p}</select>
        <input id="pheno-fg-input" class="param-input wide" type="text" placeholder="Foreground taxa (comma/regex)" value="${h(e.params.phenoForeground||"")}" />
        <button id="btn-run-pheno" class="btn btn-sm btn-primary" type="button">Compute PhyloWAS</button>
      </div>
      <span class="mono" style="color:var(--text-secondary);">
        ${n&&!n.error?`${n.fgCount} fg / ${n.bgCount} bg \xB7 \u03A8=${$(n.spectralEnergy,2)} \xB7 PARS ${h(n.parsSignature)}`:n?.error?`Note: ${h(n.error)}`:"Pick a preset or enter foreground taxa"}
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
        ${t&&!t.error?`${t.datedCount} dated (${t.tMin}\u2013${t.tMax}) \xB7 bw=${t.bandwidth} \xB7 ${t.nConfirmed} confirmed / ${t.nCandidates} cand`:"Load H5N1 HA Temporal pack or a FASTA with sampling dates in headers"}
      </span>
    `):i.classList.add("hidden");let c=l("cohort-thead"),d=l("cohort-tbody"),y=e.filterFacet!=="all"||e.searchQuery.trim()?new Set(X().map(p=>p.site)):null;if(e.module==="epistasis"&&a.edges.length>0&&e.filterFacet==="all"){c.innerHTML=`<tr>
      <th>Pair (Source \u2194 Target)</th>
      <th>Sector</th>
      <th class="num">CESI</th>
      <th class="num">Cosine</th>
      <th class="num">Shared</th>
      <th class="num">LRT_u / LRT_v</th>
      <th class="num">FDR q</th>
    </tr>`;let p=e.searchQuery.trim().toLowerCase(),s=p?a.edges.filter(m=>`${m.source} ${m.target} ${m.refU}${m.source} ${m.refV}${m.target}`.toLowerCase().includes(p)):a.edges;d.innerHTML=s.slice(0,250).map(m=>{let o=m.source===e.activeSite||m.target===e.activeSite,g=e.result.rows[m.source-1]?.sectorId;return`<tr class="${o?"selected":""}" data-site="${m.source}">
        <td class="mono"><strong>${h(m.refU)}${m.source}</strong> \u2194 <strong>${h(m.refV)}${m.target}</strong></td>
        <td>${g?`<span class="badge badge-info">S${g}</span>`:'<span class="mono" style="color:var(--text-muted)">\u2014</span>'}</td>
        <td class="num"><strong>${$(m.cesi,2)}</strong></td>
        <td class="num">${$(m.similarity,3)}</td>
        <td class="num">${m.sharedTaxa}</td>
        <td class="num">${$(m.lrtU,1)} / ${$(m.lrtV,1)}</td>
        <td class="num">${k(m.qFdr)}</td>
      </tr>`}).join("");return}if(e.module==="dms"&&r.length>0){c.innerHTML=`<tr>
      <th>Codon</th>
      <th>WT AA</th>
      <th class="num">Base LRT</th>
      <th class="num">Plasticity \u03A6</th>
      <th class="num">Mean \u0394LRT</th>
      <th class="num">Max \u0394LRT</th>
      <th class="num">Min \u0394LRT</th>
    </tr>`;let p=y?r.filter(s=>y.has(s.site)):r;d.innerHTML=p.map(s=>`<tr class="${s.site===e.activeSite?"selected":""}" data-site="${s.site}">
        <td class="mono"><strong>c.${s.site}</strong></td>
        <td class="mono">${h(s.wt_aa)}</td>
        <td class="num">${$(s.baseline_lrt,2)}</td>
        <td class="num"><strong>${$(s.intrinsic_plasticity,3)}</strong></td>
        <td class="num">${$(s.mean_delta_lrt,3)}</td>
        <td class="num" style="color:var(--pass-ink)">+${$(s.max_delta_lrt,2)}</td>
        <td class="num" style="color:var(--fail-ink)">${$(s.min_delta_lrt,2)}</td>
      </tr>`).join("");return}if(e.module==="phenotype"&&n&&!n.error&&n.sites.length>0){c.innerHTML=`<tr>
      <th>Codon</th>
      <th>Shift</th>
      <th>Verdict</th>
      <th class="num"><span style="text-transform:none;">\u03C1</span> Assoc</th>
      <th class="num">FG %</th>
      <th class="num">BG %</th>
      <th class="num">LRT</th>
      <th class="num">FDR q</th>
    </tr>`;let p=y?n.sites.filter(s=>y.has(s.site)):n.sites;d.innerHTML=p.slice(0,250).map(s=>{let m=s.site===e.activeSite,o=s.qValue<=e.params.phenoAlpha;return`<tr class="${m?"selected":""}" data-site="${s.site}">
        <td class="mono"><strong>c.${s.site}</strong></td>
        <td class="mono">${h(s.wtAa)}\u2192${h(s.derivedAa)}</td>
        <td><span class="badge ${o?"badge-pass":"badge-basal"}">${o?"\u2713 PHENO":"\xB7 BG"}</span></td>
        <td class="num" style="color:${s.rho>=0?"var(--pass-ink)":"var(--accent-primary)"}">${$(s.rho,3)}</td>
        <td class="num">${$(s.fgFreqPct,1)}%</td>
        <td class="num">${$(s.bgFreqPct,1)}%</td>
        <td class="num">${$(s.lrt,2)}</td>
        <td class="num">${k(s.qValue)}</td>
      </tr>`}).join("");return}if(e.module==="temporal"&&t&&!t.error&&t.sites.length>0){c.innerHTML=`<tr>
      <th>Codon</th>
      <th>Mutation</th>
      <th>Temporal Class</th>
      <th class="num">Peak Yr</th>
      <th class="num">R\xB2 fPCA</th>
      <th class="num">p_perm</th>
      <th class="num">Static LRT</th>
    </tr>`;let p=y?t.sites.filter(s=>y.has(s.site)):t.sites;d.innerHTML=p.slice(0,250).map(s=>{let m=s.site===e.activeSite,o=s.isConfirmed?"badge-pass":s.isCandidate?"badge-warn":"badge-basal";return`<tr class="${m?"selected":""}" data-site="${s.site}">
        <td class="mono"><strong>c.${s.site}</strong></td>
        <td class="mono">${h(s.mutation)}</td>
        <td><span class="badge ${o}">${s.isConfirmed?"\u2713":"~"} ${h(s.classification)}</span></td>
        <td class="num"><strong>${s.peakTime}</strong></td>
        <td class="num">${$(s.r2Fpca,2)}</td>
        <td class="num">${k(s.pPerm)}</td>
        <td class="num">${$(s.lrt,2)}</td>
      </tr>`}).join("");return}let v=p=>e.sortCol===p?e.sortDir==="asc"?" \u25B2":" \u25BC":"";c.innerHTML=`<tr>
    <th data-sort="site">Codon${v("site")}</th>
    <th data-sort="verdict">Verdict${v("verdict")}</th>
    <th>Canonical Call</th>
    <th>Evidence</th>
    <th>4-Gate Strip</th>
    <th class="num" data-sort="lrt">LRT${v("lrt")}</th>
    <th class="num" data-sort="pVal">p-val${v("pVal")}</th>
    <th class="num" data-sort="qVal">FDR q${v("qVal")}</th>
    <th class="num" data-sort="attn">Conc${v("attn")}</th>
  </tr>`;let T=X(),A=10;for(let p of e.result.rows)p.lrt>A&&(A=p.lrt);d.innerHTML=T.map(p=>`<tr class="${`${p.site===e.activeSite?"selected":""} ${p.changed?"changed-row":""}`.trim()}" data-site="${p.site}">
        <td class="mono"><strong>c.${p.site}</strong>${p.sectorId?` <span style="color:${Q(p.sectorId)};font-weight:700;">S${p.sectorId}</span>`:""}</td>
        <td>${Fe(p.verdict)}</td>
        <td><span class="copy-formula" data-copy="${h(p.formula)}" title="Click to copy canonical formula">${h(p.formula)}</span></td>
        <td>${Me(p,A)}</td>
        <td>${Ge(p.gates)}</td>
        <td class="num"><strong>${$(p.lrt,2)}</strong></td>
        <td class="num">${k(p.pVal)}</td>
        <td class="num">${k(p.qVal)}</td>
        <td class="num">${$(p.attnConcentration,2)}</td>
      </tr>`).join("")}function pe(a){if(!a||!e.result)return;let n=e.result.rows,t=n[Math.max(0,Math.min(n.length-1,e.activeSite-1))];if(!t)return;let{params:r,dmsRecords:i,cfRecords:c}=e.result,d=i.find(f=>f.site===t.site)||null,y=c[String(t.site)]||c[t.site]||null,{svgHtml:v,layout:T}=Ie({result:e.result,activeSite:t.site,module:e.module});e.trackLayout=T;let A=`${t.distinctAas} AA state${t.distinctAas===1?"":"s"}, ${t.nonConsCount} non-consensus taxa (req \u2265 2 AA states)`,p=`LRT = ${$(t.lrt,3)} (req \u2265 ${r.lrtMin}), MEME mixture p = ${k(t.pVal)} (req \u2264 ${r.alphaMeme})`,s=`BH FDR q = ${k(t.qVal)} (cutoff \u2264 ${r.qFdr}) across ${e.result.meta.variableSites} variable codons`,m=t.patch?`Confirmed OCI artifact QC#${t.patch.id} (codons ${t.patch.start}\u2013${t.patch.end}, OCI=${t.patch.oci}, run=${t.patch.topRun}, taxon=${t.patch.topTaxon||"outlier"}, p_local=${k(t.patch.pLocal)})`:`Clean of single-taxon OCI artifact patches (p_local > ${r.patchPThresh} or low OCI)`,o=(e.result.epistasis?.edges||[]).filter(f=>f.source===t.site||f.target===t.site).slice(0,5),g="";if(d&&d.mutant_deltas){let f=Object.entries(d.mutant_deltas).sort((x,C)=>C[1]-x[1]);g=`
      <div class="inspector-section-title">
        <span>In Silico Digital DMS (ESSM \xB7 19 AA Substitutions at c.${t.site} ${h(d.wt_aa)})</span>
        <span class="mono">\u03A6=${$(d.intrinsic_plasticity,3)} \xB7 mean \u0394=${$(d.mean_delta_lrt,2)}</span>
      </div>
      <div class="dms-grid">
        ${f.map(([x,C])=>{let L=C>=.5,M=C<=-.5;return`<div class="dms-cell" style="background:${L?"var(--pass-bg)":M?"var(--fail-bg)":"var(--bg-canvas)"};border-color:${L?"var(--pass-border)":M?"var(--fail-border)":"var(--border-hairline)"};color:${L?"var(--pass-ink)":M?"var(--fail-ink)":"var(--text-secondary)"};" title="${h(d.wt_aa)}${t.site}${h(x)}: \u0394LRT = ${$(C,3)}">
              <div class="dms-cell-aa">${h(x)}</div>
              <div class="dms-cell-val">${C>=0?"+":""}${$(C,1)}</div>
            </div>`}).join("")}
      </div>
    `}let b="";if(y&&Array.isArray(y.driving_species)){let f=y.when_selection_occurred?.evolutionary_epoch||"\u2014",x=y.when_selection_occurred?.mode_of_adaptation||"\u2014";b=`
      <div class="inspector-section-title">
        <span>Counterfactual Leave-One-Out Attribution (c.${t.site})</span>
        <span class="mono">${h(f)}</span>
      </div>
      <div style="padding:6px 12px;font-size:11.5px;color:var(--text-secondary);border-bottom:1px solid var(--border-hairline);">
        Adaptive regime: <strong>${h(x)}</strong> \xB7 Weighted patristic depth ratio = <span class="mono">${$(y.when_selection_occurred?.tree_depth_ratio,3)}</span>
      </div>
      <table class="mini-table">
        <thead><tr><th>Taxon</th><th>AA</th><th class="num">\u0394LRT (Masked)</th><th class="num">% Signal</th></tr></thead>
        <tbody>
          ${y.driving_species.slice(0,6).map(C=>`<tr>
                <td class="mono">${h(C.taxon||C.species)}</td>
                <td class="mono">${h(C.aa||C.derived_aa||"-")}</td>
                <td class="num" style="color:${C.delta_lrt>0?"var(--pass-ink)":"var(--text-muted)"}">${C.delta_lrt>0?"+":""}${$(C.delta_lrt,3)}</td>
                <td class="num">${$(C.pct_signal_explained,1)}%</td>
              </tr>`).join("")}
        </tbody>
      </table>
    `}a.innerHTML=`
    <div class="inspector-card">
      <div class="inspector-head">
        <div class="inspector-title">
          <span class="mono">${h(t.formula)}</span>
          ${Fe(t.verdict)}
          ${t.sectorId?`<span class="badge badge-info">Sector S${t.sectorId}</span>`:""}
          ${t.changed?`<span class="badge badge-warn">\u0394 tuned (was ${t.defaultVerdict})</span>`:""}
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button id="btn-inspect-dms" class="btn btn-sm" type="button" title="Run 19-mutant in silico Deep Mutational Scanning via ONNX WASM">
            ${d?"\u2713 DMS Cached":"Run Digital DMS"}
          </button>
          <button id="btn-inspect-cf" class="btn btn-sm" type="button" title="Run taxon-masking counterfactual leave-one-out attribution via ONNX WASM">
            ${y?"\u2713 Counterfactual Cached":"Audit Taxa (CF)"}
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
          <span class="scorecard-math">${A}</span>
          <span class="badge ${t.gates.g1?"badge-pass":"badge-basal"}">${t.gates.g1?"PASS \u2713":"INV \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G2 \xB7 Episodic Selection</span>
          <span class="scorecard-math">${p}</span>
          <span class="badge ${t.gates.g2?"badge-pass":"badge-basal"}">${t.gates.g2?"PASS \u2713":"FAIL \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G3 \xB7 Multiple Testing</span>
          <span class="scorecard-math">${s}</span>
          <span class="badge ${t.gates.g3?"badge-pass":t.gates.g2?"badge-warn":"badge-basal"}">${t.gates.g3?"PASS \u2713":t.gates.g2?"WARN ~":"FAIL \xB7"}</span>
        </div>
        <div class="scorecard-row">
          <span class="scorecard-name">G4 \xB7 Artifact Patch QC</span>
          <span class="scorecard-math">${m}</span>
          <span class="badge ${t.gates.g4?"badge-pass":"badge-fail"}">${t.gates.g4?"PASS \u2713":"FAIL \u2717"}</span>
        </div>
      </div>
    </div>

    <!-- 2. Coordinate-Aligned 4-Track Visual Evidence Canvas -->
    <div class="inspector-card">
      <div class="coord-readout" id="coord-readout">
        <span>Coord: <strong>c.${t.site}</strong></span>
        <span>AA: <strong>${h(t.consensusAa)}</strong> (${t.distinctAas} states)</span>
        <span>LRT: <strong>${$(t.lrt,2)}</strong></span>
        <span>p: <strong>${k(t.pVal)}</strong></span>
        <span>q: <strong>${k(t.qVal)}</strong></span>
        <span>Sector: <strong>${t.sectorId?"S"+t.sectorId:"\u2014"}</strong></span>
        <span>Attn Conc: <strong>${$(t.attnConcentration,3)}</strong></span>
      </div>
      <div class="tracks-wrap">${v}</div>
    </div>

    <!-- 3. Driving Lineages, Co-Selection Partners, Digital DMS & Counterfactual Proof -->
    <div class="inspector-card">
      ${g}
      ${b}
      <div class="inspector-section-title">
        <span>Top Attention-Attributed Taxa at Codon ${t.site}</span>
        <span class="mono">Root Attention Weight \xB7 State</span>
      </div>
      <table class="mini-table">
        <thead>
          <tr><th>Taxon</th><th>Codon / AA</th><th>State</th><th class="num">Root Attention</th></tr>
        </thead>
        <tbody>
          ${(t.topTaxa||[]).slice(0,6).map(f=>`<tr>
                <td class="mono" style="max-width:190px;overflow:hidden;text-overflow:ellipsis;" title="${h(f.taxon)}">${h(f.taxon)}</td>
                <td class="mono">${h(f.codon)} / <strong>${h(f.aa)}</strong></td>
                <td><span class="badge ${f.isNonCons?"badge-warn":"badge-basal"}">${f.isNonCons?"DERIVED":"CONSENSUS"}</span></td>
                <td class="num">${$(f.attn,5)}</td>
              </tr>`).join("")}
        </tbody>
      </table>

      ${o.length>0?`<div class="inspector-section-title">
              <span>Co-Selected Epistatic Partners (Click to Jump)</span>
              <span class="mono">${o.length} shown</span>
            </div>
            <table class="mini-table">
              <thead><tr><th>Partner</th><th class="num">CESI</th><th class="num">Cosine</th><th class="num">Shared</th><th class="num">FDR q</th></tr></thead>
              <tbody>
                ${o.map(f=>{let x=f.source===t.site?f.target:f.source,C=f.source===t.site?f.refV:f.refU;return`<tr style="cursor:pointer;" data-jump-site="${x}">
                      <td class="mono" style="color:var(--accent-primary);font-weight:600;">c.${x} (${h(C)}) \u2192</td>
                      <td class="num"><strong>${$(f.cesi,2)}</strong></td>
                      <td class="num">${$(f.similarity,3)}</td>
                      <td class="num">${f.sharedTaxa}</td>
                      <td class="num">${k(f.qFdr)}</td>
                    </tr>`}).join("")}
              </tbody>
            </table>`:""}
    </div>
  `,dt(a)}function dt(a){let n=a.querySelector("#inspector-tracks-svg"),t=a.querySelector("#track-crosshair"),r=a.querySelector("#coord-readout");if(!n||!t||!r||!e.trackLayout||!e.result)return;let{W:i,padL:c,plotW:d,L:y}=e.trackLayout;function v(A){let p=n.getBoundingClientRect(),s=(A-p.left)/Math.max(1,p.width)*i,m=Math.max(0,Math.min(1,(s-c)/d)),o=Math.max(1,Math.min(y,Math.round(m*(y-1)+1))),g=c+(o-.5)/Math.max(1,y)*d;return{site1:o,snappedX:g}}function T(A){let p=e.result.rows[A-1];p&&(r.innerHTML=`
      <span>Coord: <strong>c.${p.site}</strong></span>
      <span>AA: <strong>${h(p.consensusAa)}</strong> (${p.distinctAas} states)</span>
      <span>LRT: <strong>${$(p.lrt,2)}</strong></span>
      <span>p: <strong>${k(p.pVal)}</strong></span>
      <span>q: <strong>${k(p.qVal)}</strong></span>
      <span>Sector: <strong>${p.sectorId?"S"+p.sectorId:"\u2014"}</strong></span>
      <span>Attn Conc: <strong>${$(p.attnConcentration,3)}</strong></span>
    `)}n.addEventListener("mousemove",A=>{let{site1:p,snappedX:s}=v(A.clientX);t.setAttribute("x1",s.toFixed(1)),t.setAttribute("x2",s.toFixed(1)),t.setAttribute("opacity","0.85"),T(p)}),n.addEventListener("mouseleave",()=>{t.setAttribute("opacity","0"),T(e.activeSite)}),n.addEventListener("click",A=>{let{site1:p}=v(A.clientX);Y(p,!0)})}function Y(a,n=!1){if(!e.result)return;let t=Math.max(1,Math.min(e.result.rows.length,Number(a)||1));e.activeSite=t,e.mode==="pro"?(document.querySelectorAll("#cohort-tbody tr").forEach(r=>{let i=Number(r.dataset.site)===t;r.classList.toggle("selected",i),i&&n&&r.scrollIntoView({block:"nearest"})}),pe(l("pro-inspector-slot"))):(document.querySelectorAll(".guided-card[data-select-site]").forEach(r=>{r.classList.toggle("active",Number(r.dataset.selectSite)===t)}),pe(l("guided-inspector-slot")))}function Ue(a){if(!e.result)return;let n=Array.from(document.querySelectorAll("#cohort-tbody tr[data-site]"));if(e.mode==="pro"&&n.length>0){let t=n.map(i=>Number(i.dataset.site)),r=t.indexOf(e.activeSite);r===-1?r=0:r=Math.max(0,Math.min(t.length-1,r+a)),Y(t[r],!0)}else{let t=X();if(t.length===0)return;let r=t.findIndex(i=>i.site===e.activeSite);r===-1?r=0:r=Math.max(0,Math.min(t.length-1,r+a)),Y(t[r].site,!0)}}async function we(a){if(!(!e.result||e.busy)){_(!0,`Running Digital DMS (19 AA mutants \xD7 ${a.length} site${a.length===1?"":"s"})...`);try{let n=await re("run_dms",{sites:a});e.result.dmsRecords=n.dmsRecords;for(let t of n.dmsRecords){let r=e.result.rows[t.site-1];r&&(r.hasDms=!0)}_(!1),O(),F(`Digital DMS complete for ${a.length} codon${a.length===1?"":"s"}`)}catch(n){_(!1),F(`DMS error: ${n.message}`)}}}async function pt(a){if(!(!e.result||e.busy)){_(!0,`Running taxon counterfactual attribution at codon ${a}...`);try{let n=await re("audit_site",{site:a});e.result.cfRecords[String(a)]=n.record;let t=e.result.rows[a-1];t&&(t.hasCf=!0),_(!1),O(),F(`Counterfactual attribution complete for c.${a}`)}catch(n){_(!1),F(`Counterfactual error: ${n.message}`)}}}function Ae(a,n,t){let r=new Blob([n],{type:t}),i=URL.createObjectURL(r),c=document.createElement("a");c.href=i,c.download=a,document.body.appendChild(c),c.click(),c.remove(),setTimeout(()=>URL.revokeObjectURL(i),1e3)}function Oe(a,n){if(!e.result)return;let t=X(),i=[["site","verdict","changed_vs_default","consensus_aa","distinct_aas","lrt","p_value","q_value","attn_concentration","sector_id","qc_patch","formula"].join(a)];for(let d of t)i.push([d.site,d.verdict,d.changed?1:0,d.consensusAa,d.distinctAas,d.lrt,d.pVal,d.qVal,d.attnConcentration,d.sectorId??"",d.patch?`QC#${d.patch.id}`:"",`"${d.formula}"`].join(a));let c=(e.result.meta.alignmentName||"hyphaeon").replace(/\.[^.]+$/,"");Ae(`${c}_hyphaeon_cohort.${n}`,i.join(`
`)+`
`,a==="	"?"text/tab-separated-values":"text/csv"),F(`Exported ${t.length} rows as .${n}`)}function mt(a){if(!e.result)return;let n=(e.result.meta.alignmentName||"hyphaeon").replace(/\.[^.]+$/,"");if(a==="tsv")return Oe("	","tsv");if(a==="csv")return Oe(",","csv");if(a==="json"){Ae(`${n}_hyphaeon_session.json`,JSON.stringify(e.result,null,2),"application/json"),F("Exported complete JSON session record");return}if(a==="svg"){let t=document.querySelector("#inspector-tracks-svg");if(!t)return F("No Inspector SVG active");let r=`<?xml version="1.0" encoding="UTF-8"?>
${t.outerHTML}`;Ae(`${n}_codon${e.activeSite}_tracks.svg`,r,"image/svg+xml"),F(`Exported vector SVG for codon c.${e.activeSite}`);return}if(a==="cli"){let t=ve({module:e.module,meta:e.result.meta,params:e.params});navigator.clipboard?.writeText(t).then(()=>F("Copied reproducible hyphaeon CLI command"),()=>F(t))}}function qe(){if(!e.result)return;let a=e.result.rows[e.activeSite-1];if(!a)return;let n=JSON.stringify({site:a.site,formula:a.formula,verdict:a.verdict,lrt:a.lrt,p_value:a.pVal,q_value:a.qVal,gates:a.gates,sector:a.sectorId?`S${a.sectorId}`:null});navigator.clipboard?.writeText(n).then(()=>F(`Copied ${a.formula} (${a.verdict})`),()=>F(`Active: ${a.formula}`))}function ut(){let a=l("pack-select");a.innerHTML=D.map(s=>`<option value="${h(s.id)}">${h(s.name)}</option>`).join(""),a.addEventListener("change",()=>We(a.value)),l("btn-mode-guided").addEventListener("click",()=>ae("guided")),l("btn-mode-pro").addEventListener("click",()=>ae("pro")),document.querySelectorAll(".module-tab").forEach(s=>{s.addEventListener("click",()=>nt(s.dataset.module))}),l("btn-toggle-advanced").addEventListener("click",()=>{e.advancedOpen=!e.advancedOpen,document.body.classList.toggle("show-advanced",e.advancedOpen),l("btn-toggle-advanced").textContent=e.advancedOpen?"Advanced Parameters \u25B4":"Advanced Parameters \u25BE"}),l("param-model").addEventListener("change",()=>{let s=l("param-model").value;s===e.modelVariant||!e.cachedAlignmentText||(e.modelVariant=s,ne({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:s,maxSpecies:e.maxSpecies,params:e.params}))}),l("param-maxspecies").addEventListener("change",()=>{let s=Number(l("param-maxspecies").value)||256;s===e.maxSpecies||!e.cachedAlignmentText||(e.maxSpecies=s,U(),ne({packId:e.packId,alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:e.cachedAlignmentText,treeText:e.cachedTreeText,modelVariant:e.modelVariant,maxSpecies:s,params:e.params}))});for(let s of ze){let m=l(s.id);m&&m.addEventListener("input",()=>{let o=s.parse(m.value);Number.isFinite(o)&&(e.params[s.key]=o,e.activePreset="",U(),se())})}document.addEventListener("click",s=>{let m=s.target.closest("[data-preset]");if(m){ot(m.dataset.preset);return}let o=s.target.closest("[data-facet]");if(o){e.filterFacet=o.dataset.facet;let L=X();L.length>0&&!L.some(M=>M.site===e.activeSite)&&(e.activeSite=L[0].site),O();return}let g=s.target.closest("th[data-sort]");if(g){let L=g.dataset.sort;e.sortCol===L?e.sortDir=e.sortDir==="asc"?"desc":"asc":(e.sortCol=L,e.sortDir=L==="site"||L==="pVal"||L==="qVal"?"asc":"desc"),de();return}let b=s.target.closest(".copy-formula[data-copy]");if(b){s.stopPropagation(),navigator.clipboard?.writeText(b.dataset.copy).catch(()=>{}),F(`Copied ${b.dataset.copy}`);return}let f=s.target.closest("#cohort-tbody tr[data-site]");if(f){Y(Number(f.dataset.site),!1);return}let x=s.target.closest(".guided-card[data-select-site]");if(x){Y(Number(x.dataset.selectSite),!1);return}let C=s.target.closest("tr[data-jump-site]");if(C){Y(Number(C.dataset.jumpSite),!0);return}if(s.target.closest("#btn-inspect-dms")){we([e.activeSite]);return}if(s.target.closest("#btn-inspect-cf")){pt(e.activeSite);return}if(s.target.closest("#btn-inspect-copy")){qe();return}if(s.target.closest("#btn-dms-active")){we([e.activeSite]);return}if(s.target.closest("#btn-dms-top8")){let L=[...e.result.rows].filter(M=>!M.gates||M.gates.g1).sort((M,R)=>R.lrt-M.lrt).slice(0,8).map(M=>M.site);we(L);return}if(s.target.closest("#btn-run-pheno")){e.params.phenoPreset=l("pheno-preset-sel")?.value||"",e.params.phenoForeground=l("pheno-fg-input")?.value?.trim()||"",se();return}if(s.target.closest("#btn-run-temp")){e.params.temporalSweepMode=l("temp-mode-sel")?.value||"auto",e.params.temporalBandwidth=Number(l("temp-bw-in")?.value||0),se();return}s.target.closest(".dropdown")||(l("export-dropdown").classList.add("hidden"),l("btn-export-menu").setAttribute("aria-expanded","false"))}),l("delta-pill").addEventListener("click",()=>{!e.result||!e.result.summary.deltaChanged||(e.filterFacet=e.filterFacet==="CHANGED"?"all":"CHANGED",O())}),l("btn-reset-params").addEventListener("click",Be),l("pro-search").addEventListener("input",s=>{e.searchQuery=s.target.value,de()}),l("btn-export-menu").addEventListener("click",()=>{let m=l("export-dropdown").classList.toggle("hidden");l("btn-export-menu").setAttribute("aria-expanded",String(!m))}),document.querySelectorAll("[data-export]").forEach(s=>{s.addEventListener("click",()=>{l("export-dropdown").classList.add("hidden"),mt(s.dataset.export)})});let n=l("upload-use-relay"),t=l("upload-relay-url");if(n&&(n.checked=xe(),n.addEventListener("change",()=>be(n.checked))),t){let s=j();t.value=s===J?"":s,t.addEventListener("change",()=>le(t.value)),t.addEventListener("blur",()=>le(t.value))}let r=(s,m="")=>{let o=l("upload-url-status");if(o){if(!s){o.classList.add("hidden"),o.textContent="",o.className="url-status hidden";return}o.textContent=s,o.className=`url-status ${m}`.trim()}},i=(s=null)=>{let m=l("upload-cors-helper");if(!m)return;if(!s){m.classList.add("hidden"),m.innerHTML="";return}let o=s.canonicalUrl||s.originalUrl,g=s.origin||o,b=ce(j()),f=`curl -fsSL ${_e(o)} | pbcopy`,x=s.relayAttempted&&s.relayError?`<div class="cors-helper-sub" style="color:var(--fail-ink);">Relay (${h(b)}) error: ${h(s.relayError)}</div>`:"";m.classList.remove("hidden"),m.innerHTML=`
      <div><strong>CORS Blocked by ${h(g)}</strong></div>
      <div class="cors-helper-sub">
        The remote HTTPS server did not send <code>Access-Control-Allow-Origin</code> headers, so the browser blocked direct cross-origin reads from this static client-side app.
      </div>
      ${x}
      <div class="cors-helper-actions">
        <button id="btn-retry-cors-relay" class="btn btn-sm btn-primary" type="button">
          Retry via Opt-In CORS Relay (${h(b)})
        </button>
        <a id="btn-open-download" class="btn btn-sm" href="${h(o)}" target="_blank" rel="noopener noreferrer">
          Open / Download File \u2197
        </a>
        <button id="btn-copy-curl" class="btn btn-sm" type="button" data-curl="${h(f)}">
          Copy curl | pbcopy
        </button>
        <button id="btn-focus-paste" class="btn btn-sm" type="button">
          Focus Paste Box
        </button>
      </div>
      <div class="cors-curl-code">${h(f)}</div>
    `},c=s=>{let m=l("pack-select");if(!m)return;let o=m.querySelector('option[value="custom"]');o||(o=document.createElement("option"),o.value="custom",m.appendChild(o)),o.textContent=`Custom: ${s}`,m.value="custom"},d=async({forceRelay:s=!1}={})=>{let m=l("upload-fasta-url")?.value.trim()||"",o=l("upload-tree-url")?.value.trim()||"";if(!m&&!o)return i(null),r("Enter an Alignment URL (and optional Tree URL) to fetch.","err"),!1;t&&le(t.value);let g=s||!!n?.checked,b=j(),f=l("btn-fetch-urls");f&&(f.disabled=!0),i(null),r(g?`Fetching directly first (opt-in fallback: ${ce(b)})...`:"Fetching directly from remote HTTPS endpoint...");try{let x=[],C=new Set,L=!1;if(m){let R=await Se(m,{allowRelay:g,relayTemplate:b});if(!R.text.trim())throw new Error("Fetched alignment file is empty");l("upload-fasta").value=R.text,e.cachedAlignmentName=R.filename||"remote.fasta",x.push(`${e.cachedAlignmentName} (${(R.bytes/1024).toFixed(1)} KB${R.gunzipped?", gunzipped":""})`),R.viaRelay&&C.add(R.viaRelay),R.rewrittenFrom&&(L=!0)}if(o){let R=await Se(o,{allowRelay:g,relayTemplate:b});l("upload-tree").value=R.text,e.cachedTreeName=R.filename||"remote.nwk",x.push(`${e.cachedTreeName} (${(R.bytes/1024).toFixed(1)} KB${R.gunzipped?", gunzipped":""})`),R.viaRelay&&C.add(R.viaRelay),R.rewrittenFrom&&(L=!0)}let M=C.size>0?` via opt-in relay (${Array.from(C).join(", ")})`:L?" (direct CORS raw endpoint)":" (direct CORS)";return r(`\u2713 Fetched ${x.join(" + ")}${M}`,"ok"),F(`Fetched ${x.join(" + ")}${M}`),!0}catch(x){return x instanceof K||x?.isCorsBlocked?(r(x.message,"err"),i(x)):(i(null),r(`Fetch failed: ${x?.message||String(x)}`,"err")),F(x?.isCorsBlocked?"CORS blocked direct fetch \u2014 see recovery options":`Fetch failed: ${x?.message||x}`),!1}finally{f&&(f.disabled=!1)}},y=()=>{r(""),i(null),n&&(n.checked=xe()),l("upload-modal").classList.remove("hidden")},v=()=>l("upload-modal").classList.add("hidden");l("btn-upload").addEventListener("click",y),l("btn-close-upload").addEventListener("click",v),l("btn-cancel-upload").addEventListener("click",v),l("btn-fetch-urls")?.addEventListener("click",()=>{d()}),l("upload-cors-helper")?.addEventListener("click",s=>{if(s.target.closest("#btn-retry-cors-relay")){be(!0),n&&(n.checked=!0),d({forceRelay:!0});return}let m=s.target.closest("#btn-copy-curl");if(m){let o=m.dataset.curl||"";navigator.clipboard?.writeText(o).then(()=>F("Copied curl | pbcopy command to clipboard"),()=>F(o));return}if(s.target.closest("#btn-focus-paste")){let o=l("upload-fasta");o&&(o.scrollIntoView({block:"center",behavior:"smooth"}),o.focus())}}),window.addEventListener("dragover",s=>{s.dataTransfer?.types?.includes("Files")&&s.preventDefault()}),window.addEventListener("drop",s=>{s.dataTransfer?.files?.length&&(s.target?.closest?.("#dropzone")||(s.preventDefault(),y(),Ce(s.dataTransfer.files)))});for(let s of["upload-fasta-url","upload-tree-url"])l(s)?.addEventListener("keydown",m=>{m.key==="Enter"&&(m.preventDefault(),d())});let T=l("dropzone"),A=l("file-input");T.addEventListener("click",()=>A.click()),T.addEventListener("dragover",s=>{s.preventDefault(),T.classList.add("dragover")}),T.addEventListener("dragleave",()=>T.classList.remove("dragover")),T.addEventListener("drop",s=>{s.preventDefault(),T.classList.remove("dragover"),Ce(s.dataTransfer.files)}),A.addEventListener("change",()=>Ce(A.files)),l("btn-run-upload").addEventListener("click",async()=>{let s=l("upload-fasta").value.trim(),m=!!l("upload-fasta-url")?.value.trim(),o=!!l("upload-tree-url")?.value.trim();if(!s&&m||o&&!l("upload-tree").value.trim()){if(!await d())return;s=l("upload-fasta").value.trim()}if(!s)return F("Please paste, drop, or fetch a codon FASTA alignment URL");let g=l("upload-tree").value.trim()||null,b=l("upload-fg").value.trim(),f=l("upload-model").value,x=Number(l("upload-maxspecies")?.value)||e.maxSpecies;v(),e.packId="custom",e.modelVariant=f,e.maxSpecies=x,U(),e.cachedAlignmentText=s,e.cachedTreeText=g,e.cachedAlignmentName=e.cachedAlignmentName||"custom.fasta",e.cachedTreeName=g?e.cachedTreeName||"custom.nwk":null,c(e.cachedAlignmentName),e.params={...e.params,phenoForeground:b,phenoPreset:""},ne({packId:"custom",alignmentName:e.cachedAlignmentName,treeName:e.cachedTreeName,alignmentText:s,treeText:g,modelVariant:f,maxSpecies:x,params:e.params})});let p=()=>{let s=l("shortcuts-modal");s.classList.contains("hidden")&&e.result&&(l("modal-cli-preview").textContent=ve({module:e.module,meta:e.result.meta,params:e.params})),s.classList.toggle("hidden")};l("btn-shortcuts").addEventListener("click",p),l("btn-close-shortcuts").addEventListener("click",()=>l("shortcuts-modal").classList.add("hidden")),window.addEventListener("keydown",s=>{let m=s.target?.tagName,o=m==="INPUT"||m==="TEXTAREA"||m==="SELECT";if(s.key==="Escape"){l("upload-modal").classList.add("hidden"),l("shortcuts-modal").classList.add("hidden"),l("export-dropdown").classList.add("hidden"),o&&(s.target===l("pro-search")&&(l("pro-search").value="",e.searchQuery="",de()),s.target.blur());return}o||s.metaKey||s.ctrlKey||s.altKey||(s.key==="m"||s.key==="M"?(s.preventDefault(),ae(e.mode==="guided"?"pro":"guided")):s.key==="j"||s.key==="ArrowDown"?(s.preventDefault(),Ue(1)):s.key==="k"||s.key==="ArrowUp"?(s.preventDefault(),Ue(-1)):s.key==="/"?(s.preventDefault(),e.mode!=="pro"&&ae("pro"),l("pro-search").focus(),l("pro-search").select()):s.key==="r"||s.key==="R"?(s.preventDefault(),Be()):s.key==="c"||s.key==="C"?(s.preventDefault(),qe()):s.key==="?"&&(s.preventDefault(),p()))})}async function Ce(a){for(let n of Array.from(a||[])){let t=await n.text(),r=n.name.toLowerCase();r.endsWith(".nwk")||r.endsWith(".tree")||r.endsWith(".tre")?(l("upload-tree").value=t,e.cachedTreeName=n.name,F(`Loaded tree: ${n.name}`)):(l("upload-fasta").value=t,e.cachedAlignmentName=n.name,F(`Loaded alignment: ${n.name}`))}}async function ht(){ut(),ae(st(),!1);try{let a=await re("init");e.manifest=a.manifest,e.phenoPresets=a.presets||[];let n=new URL(window.location.href).searchParams.get("pack"),t=D.some(r=>r.id===n)?n:D[0].id;await We(t)}catch(a){_(!1),F(`Init failed: ${a.message}`)}}ht();
