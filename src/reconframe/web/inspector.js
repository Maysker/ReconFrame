// Pipeline Inspector (Advanced, read-only): what the open run stored for each stage, with the source of every value.
// Uses helpers from app.js (request, textNode, definitionList, format*, openLog), which are global by call time.
(function () {
  const el = (tag, className, text) => { const node=document.createElement(tag); if (className) node.className=className; if (text!=null) node.textContent=text; return node; };
  const when = value => value ? new Date(value).toLocaleString() : '—';
  const stateLabel = state => (state || 'pending').replaceAll('_', ' ');
  const capital = text => text ? text.charAt(0).toUpperCase() + text.slice(1) : text;
  let selected = 'run', overview = null;

  function formatValue(item) {
    if (item.stored_null) return 'none (stored as null)';
    const value = item.value;
    if (typeof value === 'boolean') return value ? 'yes' : 'no';
    if (item.unit === 'bytes') return `${formatFileSize(value)} (${formatNumber(value)} B)`;
    if (item.unit === 's' && typeof value === 'number') return `${formatSeconds(value)} (${value.toFixed(2)} s)`;
    if (typeof value === 'number') return `${Number.isInteger(value) ? formatNumber(value) : Number(value.toPrecision(6))}${item.unit ? ` ${item.unit}` : ''}`;
    if (typeof value === 'object') return JSON.stringify(value);
    return `${value}${item.unit ? ` ${item.unit}` : ''}`;
  }
  function section(title, note) {
    const node=el('section','insp-section'); node.append(el('h3','',title)); if (note) node.append(el('p','insp-note',note)); return node;
  }
  function table(columns, rows, className='') {
    const wrap=el('div',`insp-table-wrap ${className}`), t=el('table','insp-table'), head=el('tr');
    columns.forEach(c=>head.append(el('th','',c))); t.append(el('thead')); t.tHead.append(head);
    const body=el('tbody'); rows.forEach(row=>{ const tr=el('tr'); row.forEach(cell=>{ const td=el('td'); if (cell instanceof Node) td.append(cell); else td.textContent=cell==null ? '—' : String(cell); tr.append(td); }); body.append(tr); });
    t.append(body); wrap.append(t); return wrap;
  }
  const source = text => el('code','insp-source',text);
  const sourceLine = text => { const line=el('p','insp-note','Source: '); line.append(source(text)); return line; };

  function artifactRows(items) {
    return items.map(a => [a.path ? source(a.path) : el('span','muted',`(no path recorded for ${a.artifact_key})`), a.purpose,
      a.exists ? a.kind : 'missing', a.exists ? formatFileSize(a.size_bytes) : '—',
      a.file_count==null ? '—' : `${formatNumber(a.file_count)}${a.truncated ? '+' : ''}`, a.exists ? when(a.modified_at) : '—']);
  }

  function renderRun(container) {
    const o=overview, p=o.pipeline || {};
    const head=section('Run', 'Read-only. Values come from the files stored in this run; each value names its source. A completed stage is not a quality judgement, and there is no overall quality score.');
    head.append(definitionList([
      ['Folder', o.run_directory], ['Created', when(o.created_at)], ['Photo folder', o.source_root || '—'],
      ['Preset', o.preset ? `${o.preset.name}${o.preset.version ? ` v${o.preset.version}` : ''} · ${stateLabel(o.preset.validation_status)}` : 'not recorded (legacy run)'],
      ['Pipeline', o.pipeline ? `${stateLabel(p.status)} · ${p.message || ''}` : 'not recorded (no state/pipeline.json)'],
      ['Started / finished', `${when(p.started_at)} → ${when(p.finished_at)}`], ['Recorded elapsed', formatSeconds(p.elapsed_seconds)],
      ['Command record', o.commands_recorded ? 'logs/commands.json' : 'not recorded in this run'],
    ]));
    if (p.error) head.append(el('pre','insp-pre',p.error));
    container.append(head);
    const colmap=section('COLMAP and environment', 'From config/runtime-resolved.json and environment.json.');
    colmap.append(definitionList(o.colmap ? [['Banner',o.colmap.banner],['Executable',o.colmap.executable],['SHA-256',o.colmap.sha256],['Source',o.colmap.source]] : [['COLMAP','not recorded']]));
    if (o.environment) {
      colmap.append(definitionList([['Platform',o.environment.platform],['Python',o.environment.python],['ReconFrame',o.environment.reconframe],['Captured',when(o.environment.captured_at)]]));
      const packages=Object.entries(o.environment.packages || {}); if (packages.length) colmap.append(table(['Package','Version'], packages));
    }
    container.append(colmap);
    const stages=section('Stages', 'Status as shown on Reconstruct, timing from the stage records.');
    stages.append(table(['Stage','Status','Attempt','Started','Duration','Diagnostics','Commands'],
      o.stages.map(s=>[s.label, stateLabel(s.state), s.attempt || '—', when(s.started_at), formatSeconds(s.elapsed_seconds),
        s.diagnostics ? 'stored' : '—', s.commands==null ? '—' : s.commands])));
    container.append(stages);
  }

  function renderStage(container, d) {
    const s=d.status;
    const top=section(d.label); top.classList.add('insp-head');
    // The full stored error is shown below; the heading keeps the state and the short explanation only.
    let short=s.error_report?.title || (s.error ? null : s.message);
    if (short && short.toLowerCase().startsWith(`${stateLabel(s.state)}:`)) short=short.slice(stateLabel(s.state).length + 1).trim();
    const heading=stateLabel(s.state); top.append(el('p',`insp-state ${s.state}`,`${capital(heading)}${short && short.toLowerCase()!==heading ? ` — ${short}` : ''}`));
    top.append(definitionList([
      ['Stored status', s.stored_status || 'no stage record'], ['Attempt', s.attempt || '—'],
      ['Started', when(s.started_at)], ['Finished', when(s.finished_at)], ['Duration', formatSeconds(s.duration_seconds)],
    ]));
    if (s.source) top.append(sourceLine(s.source));
    if (s.error) { top.append(el('h4','','Stored error')); top.append(el('pre','insp-pre',s.error)); }
    if (s.error_report?.advice) top.append(el('p','insp-note',s.error_report.advice));
    if (d.attempts.history.length) top.append(el('h4','','Earlier attempts'), table(['Attempt','Status','Started','Duration','Error'],
      d.attempts.history.map(a=>[a.attempt, stateLabel(a.status), when(a.started_at), formatSeconds(a.duration_seconds), a.error || '—'])));
    if (d.attempts.missing_history) top.append(el('p','insp-note',`${d.attempts.missing_history} earlier attempt record(s) were not stored by the ReconFrame version that made this run.`));
    container.append(top);

    const warnings=section('Diagnostic warnings', 'Facts derived from stored values, each with its source. No warning does not mean good quality.');
    if (d.warnings.length) warnings.append(table(['Warning','Source'], d.warnings.map(w=>[w.message, source(w.source)]), 'warn'));
    else warnings.append(el('p','muted','No warnings derived from the stored values.'));
    container.append(warnings);

    const m=d.measurements, measured=section('Measured values', m.note);
    if (m.values.length) measured.append(table(['Value','Measured','Source'], m.values.map(v=>[v.label, formatValue(v),
      v.derived ? el('span','insp-derived',`derived: ${v.derived} · ${v.source}`) : source(`${v.source}${v.key ? `#${v.key}` : ''}`)])));
    else if (!m.note) measured.append(el('p','muted','No measured values stored for this stage.'));
    m.tables.forEach(t=>{ const box=el('details','insp-details'); box.open=t.rows.length<=12; box.append(el('summary','',`${t.title} (${formatNumber(t.rows.length)})`));
      box.append(sourceLine(t.source), table(t.columns, t.rows, 'scroll')); if (t.note) box.append(el('p','insp-note',t.note)); measured.append(box); });
    container.append(measured);
    if (d.database) renderDatabase(container, d.stage, d.database);
    if (d.reconstruction) renderReconstruction(container, d.reconstruction);

    const unknown=section('Unknown or not recorded');
    if (m.not_recorded.length) { unknown.append(el('h4','','Expected in the stored files but absent in this run')); unknown.append(table(['Value','Looked for'], m.not_recorded.map(n=>[n.label, source(`${n.source}${n.key ? `#${n.key}` : ''}`)]))); }
    if (d.not_collected.length) { unknown.append(el('h4','','Not collected by the pipeline')); const list=el('ul','insp-list'); d.not_collected.forEach(t=>list.append(el('li','',t))); unknown.append(list); }
    if (!m.not_recorded.length && !d.not_collected.length) unknown.append(el('p','muted','Nothing listed for this stage.'));
    container.append(unknown);

    const settings=section('Resolved settings', d.settings.source ? null : 'No resolved configuration stored.');
    const entries=Object.entries(d.settings.values || {});
    if (entries.length) settings.append(sourceLine(d.settings.source), table(['Section','Setting','Value'], entries.flatMap(([sectionName, values])=>Object.entries(values || {}).map(([k,v])=>[sectionName,k,typeof v==='object' ? JSON.stringify(v) : String(v)]))));
    else if (d.settings.source) settings.append(el('p','muted','This stage has no settings section in the resolved configuration.'));
    container.append(settings);

    const commands=section('COLMAP commands', d.commands.note);
    d.commands.items.forEach(c=>{ const box=el('div','insp-command');
      box.append(definitionList([['Command',`${c.name} · attempt ${c.attempt}`],['Exit status',c.exit_status==null ? 'not recorded' : String(c.exit_status)],['Started',when(c.started_at)],['Duration',formatSeconds(c.duration_seconds)],['Working directory',c.working_directory || '—']]));
      box.append(el('pre','insp-pre argv',c.shell_escaped || (c.argv || []).join(' ')));
      if (c.log) { const button=el('button','',`Open log: ${c.log.split('/').pop()}`); button.onclick=()=>openLog(c.log); box.append(button); }
      box.append(sourceLine(c.source));
      commands.append(box); });
    if (!d.commands.items.length && d.commands.recorded) commands.append(el('p','muted','No command of this stage is recorded.'));
    container.append(commands);

    const logs=section('Logs', 'Warning (W), error (E) and fatal (F) lines as stored by COLMAP; the full text opens in the log viewer.');
    d.logs.forEach(l=>{ const box=el('div','insp-log'); box.append(el('strong','',l.path));
      if (!l.available) { box.append(el('p','muted','Log file not available.')); logs.append(box); return; }
      box.append(el('p','insp-note',`${formatFileSize(l.size_bytes)} · W ${l.counts.W} · E ${l.counts.E} · F ${l.counts.F}`));
      if (l.lines.length) box.append(el('pre','insp-pre',l.lines.map(x=>x.text).join('\n') + (l.lines_truncated ? '\n…' : '')));
      const button=el('button','','Open full log'); button.onclick=()=>openLog(l.path); box.append(button); logs.append(box); });
    if (!d.logs.length) logs.append(el('p','muted','No log recorded for this stage.'));
    container.append(logs);

    const artifacts=section('Artifacts', 'Type, size and location only; files are not opened or changed.');
    [['Inputs',d.inputs],['Outputs',d.outputs],['Intermediate and attempt files',d.intermediate]].forEach(([title, items])=>{
      if (!items.length) return; artifacts.append(el('h4','',title)); artifacts.append(table(['Path','Purpose','Type','Size','Files','Modified'], artifactRows(items), 'scroll')); });
    container.append(artifacts);
  }

  // ---- COLMAP database diagnostics (features and matching) ----
  const fmt = value => value==null ? '—' : typeof value==='number' ? (Number.isInteger(value) ? formatNumber(value) : Number(value.toPrecision(6))) : String(value);
  function countRows(rows, src) { return table(['Value','Measured','Source'], rows.map(([label, value, column])=>[label, fmt(value), source(`${src}: ${column}`)])); }
  function hypothesisTable(items) {
    return table(['Hypothesis','Method','Result','Source'], items.map(h=>[h.label, h.method,
      !h.computed ? `not computed: ${h.reason}` : h.pairs ? (h.pairs.length ? h.pairs.map(p=>`${p.images.join(' – ')} (${fmt(p.verified_inliers)}, ${p.configuration})`).join('; ') : 'no pair below the fence')
        : (h.images.length ? h.images.join(', ') : 'no image below the fence'), source(h.source)]));
  }
  function renderDatabase(container, stage, db) {
    const box=section(stage==='features' ? 'COLMAP database: keypoints and descriptors' : 'COLMAP database: matches and image graph',
      db.available ? null : db.note);
    if (!db.available) { container.append(box); return; }
    box.append(sourceLine(`${db.source} (${formatFileSize(db.size_bytes)}, opened read-only; only row counts and ids are read)`));
    if (db.note) box.append(el('p','insp-note',db.note));
    if (stage==='features') renderFeatures(box, db); else renderMatching(box, db);
    container.append(box);
  }
  function renderFeatures(box, db) {
    const f=db.features, dist=f.keypoints_distribution || {};
    box.append(countRows([['Images (images table)', f.image_count, 'count of images'], ['Total keypoints', f.total_keypoints, 'sum of keypoints.rows'],
      ['Keypoints per image: min / Q1 / median / Q3 / max', dist.count ? `${fmt(dist.min)} / ${fmt(dist.q1)} / ${fmt(dist.median)} / ${fmt(dist.q3)} / ${fmt(dist.max)}` : null, 'keypoints.rows'],
      ['Images without a keypoints record', f.images_without_keypoint_record.length, 'images − keypoints'], ['Images with zero keypoints', f.images_with_zero_keypoints.length, 'keypoints.rows = 0'],
      ['Images without a descriptors record', f.images_without_descriptor_record.length, 'images − descriptors'], ['Keypoint / descriptor count mismatch', f.keypoint_descriptor_count_mismatch.length, 'keypoints.rows ≠ descriptors.rows']], db.source));
    box.append(el('h4','','Diagnostic hypotheses (relative to this run, not quality judgements)'), hypothesisTable(db.hypotheses));
    const details=el('details','insp-details'); details.append(el('summary','',`Keypoints and descriptors per image (${formatNumber(f.per_image.length)})`));
    details.append(table(['Image','Camera','Keypoints (keypoints.rows)','Descriptors (descriptors.rows)'], f.per_image, 'scroll')); box.append(details);
  }
  function renderMatching(box, db) {
    const m=db.matching, g=db.graph;
    box.append(el('p','insp-note',`COLMAP writes one matches and one two_view_geometries record per processed pair. A record with rows = 0 means fewer than min_num_inliers = ${m.min_num_inliers.value} (${m.min_num_inliers.origin}); a pair without records was not processed or not kept — that is not evidence of zero correspondences.`));
    box.append(countRows([['Possible image pairs', m.possible_pairs, 'n·(n−1)/2 over images'], ['Pairs with a matches record (processed)', m.pairs_with_match_record, 'matches'],
      ['Pairs with raw matches', m.pairs_with_raw_matches, 'matches.rows > 0'], [`Pairs stored empty: raw matches below ${m.min_num_inliers.value}`, m.pairs_with_raw_matches_below_threshold, 'matches.rows = 0'],
      ['Geometrically verified pairs', m.pairs_geometrically_verified, 'two_view_geometries.rows > 0'], [`Pairs without verified geometry (below ${m.min_num_inliers.value} inliers or degenerate)`, m.pairs_with_geometry_below_threshold, 'two_view_geometries.rows = 0'],
      ['Pairs without any record', m.pairs_without_records, 'possible − recorded'], ['Raw correspondences', m.total_raw_correspondences, 'sum of matches.rows'],
      ['Verified inlier correspondences', m.total_verified_inliers, 'sum of two_view_geometries.rows'], ['Records with invalid image ids', m.invalid_pair_records, 'pair_id decoding']], db.source));
    box.append(el('h4','','Two-view configuration'), table(['Configuration','All geometry records','Verified (rows > 0)'],
      Object.keys(m.configurations_all_records).map(k=>[k, fmt(m.configurations_all_records[k]), fmt(m.configurations_verified[k] || 0)])));
    if (db.consistency) box.append(el('h4','','Database vs stored diagnostics/matching.json'), table(['Value','Stored','Database','Equal'],
      db.consistency.map(c=>[c.label, fmt(c.stored), fmt(c.database), c.equal==null ? '—' : c.equal ? 'yes' : `no${c.differing_images?.length ? `: ${c.differing_images.join(', ')}` : ''}`])));
    box.append(el('h4','','Verified image graph'), countRows([['Connected components', g.component_count, 'components of the verified-pair graph'],
      ['Images without any verified pair', g.isolated_images.length, 'degree 0'], ['Of these, images without any pair record', g.isolated_without_records.length, 'no matches record'],
      ['Bridges (single pairs whose loss splits the graph)', g.bridges.length, 'Tarjan bridge search']], db.source));
    if (g.component_count > 1) box.append(table(['Component','Images','Members'], g.components.map(c=>[c.rank, c.size, c.images.join(', ')]), 'scroll'));
    if (g.bridges.length) { const det=el('details','insp-details'); det.open=g.bridges.length<=12; det.append(el('summary','',`Bridges, weakest first (${g.bridges.length})`));
      det.append(table(['Pair','Verified inliers','Raw matches','Configuration','Images on each side'], g.bridges.map(b=>[b.images.join(' – '), fmt(b.verified_inliers), fmt(b.raw_matches), b.configuration, b.sides.join(' / ')]), 'scroll')); box.append(det); }
    box.append(el('h4','','Diagnostic hypotheses (relative to this run, not quality judgements)'), hypothesisTable(db.hypotheses));
    if (db.matrix) box.append(matrixView(db.matrix));
    else box.append(el('p','insp-note','Connectivity matrix not drawn: more than 400 images.'));
    const perImage=el('details','insp-details'); perImage.open=g.per_image.length<=12;
    perImage.append(el('summary','',`Image graph per image, from the database (${formatNumber(g.per_image.length)}) — select an image to list its pairs`));
    const rows=g.per_image.map(r=>{ const link=el('button','insp-link',r[0]); link.type='button'; link.onclick=()=>pairs.load({image:r[0], offset:0}); return [link, ...r.slice(1).map(fmt)]; });
    perImage.append(table(['Image','Component','Pair records','Images with raw matches','Verified pairs','Raw correspondences','Verified inliers'], rows, 'scroll')); box.append(perImage);
    const pairs=pairBrowser(); box.append(pairs.node); pairs.load({});
  }
  function matrixView(matrix) {
    const n=matrix.images.length, wrap=el('div','insp-matrix'), size=Math.max(2, Math.floor(Math.min(520, window.innerWidth-120)/Math.max(n,1)));
    wrap.append(el('h4','','Connectivity matrix (images in name order)'));
    wrap.append(el('p','insp-note','Colour: verified inliers (log scale). Grey: record stored with no verified geometry. Empty: no record (not processed or not kept). Hover a cell for its values.'));
    const canvas=el('canvas'); canvas.width=canvas.height=n*size; canvas.setAttribute('aria-label','Image connectivity matrix'); const ctx=canvas.getContext('2d');
    const css=getComputedStyle(document.documentElement), accent=css.getPropertyValue('--accent').trim() || '#3cc8b4', grey=css.getPropertyValue('--border-strong').trim() || '#555', base=css.getPropertyValue('--input').trim() || '#000';
    ctx.fillStyle=base; ctx.fillRect(0,0,canvas.width,canvas.height);
    const maxInliers=Math.max(1, ...matrix.cells.map(c=>c[3] || 0)), lookup=new Map();
    matrix.cells.forEach(c=>{ const [i,j,raw,verified,config]=c; lookup.set(`${i},${j}`,c); lookup.set(`${j},${i}`,c);
      if (verified>0) { ctx.globalAlpha=0.25+0.75*Math.log1p(verified)/Math.log1p(maxInliers); ctx.fillStyle=accent; } else { ctx.globalAlpha=1; ctx.fillStyle=grey; }
      ctx.fillRect(j*size,i*size,size,size); ctx.fillRect(i*size,j*size,size,size); });
    ctx.globalAlpha=1; const info=el('p','insp-note','—');
    canvas.onmousemove=event=>{ const r=canvas.getBoundingClientRect(), x=Math.floor((event.clientX-r.left)/(r.width/n)), y=Math.floor((event.clientY-r.top)/(r.height/n));
      if (x<0||y<0||x>=n||y>=n) return; const c=lookup.get(`${y},${x}`);
      info.textContent=x===y ? matrix.images[x] : `${matrix.images[y]} – ${matrix.images[x]}: ${c ? `raw ${fmt(c[2])} · verified ${fmt(c[3])} · ${configName(c[4])}` : 'no record'}`; };
    const scroller=el('div','insp-matrix-canvas'); scroller.append(canvas); wrap.append(scroller, info); return wrap;
  }
  const CONFIGS=['UNDEFINED','DEGENERATE','CALIBRATED','UNCALIBRATED','PLANAR','PANORAMIC','PLANAR_OR_PANORAMIC','WATERMARK','MULTIPLE','CALIBRATED_RIG'];
  const configName = value => value==null ? 'no geometry record' : CONFIGS[value] || `config ${value}`;
  function pairBrowser() {
    const node=el('div','insp-pairs'), state={offset:0, limit:50, sort:'verified_asc', image:null};
    const title=el('h4','','Image pairs'), controls=el('div','insp-pair-controls'), sort=el('select'), clear=el('button','','Show all pairs'), prev=el('button','','Previous'), next=el('button','','Next'), count=el('span','insp-note','');
    [['verified_asc','Verified inliers, lowest first'],['verified_desc','Verified inliers, highest first'],['raw_desc','Raw matches, highest first'],['name','Image names']].forEach(([v,t])=>{ const o=el('option','',t); o.value=v; sort.append(o); });
    sort.setAttribute('aria-label','Sort pairs'); clear.type=prev.type=next.type='button';
    controls.append(sort, clear, prev, next, count); const body=el('div'); node.append(title, controls, body);
    async function load(change) {
      Object.assign(state, change); clear.hidden=!state.image;
      const query=new URLSearchParams({offset:state.offset, limit:state.limit, sort:state.sort}); if (state.image) query.set('image', state.image);
      try { const page=await request(`/api/inspector/pairs?${query}`);
        title.textContent=state.image ? `Pairs of ${state.image}` : 'Image pairs';
        count.textContent=page.total ? `${page.offset+1}–${Math.min(page.offset+page.limit, page.total)} of ${formatNumber(page.total)} recorded pairs` : 'No recorded pairs';
        prev.disabled=page.offset===0; next.disabled=page.offset+page.limit>=page.total;
        body.replaceChildren(sourceLine(page.source), table(page.columns, page.rows.map(r=>r.map(fmt)), 'scroll'));
        if (change.image) node.scrollIntoView({block:'nearest'});
      } catch (error) { body.replaceChildren(el('p','insp-error',`Pairs could not be read: ${error.message}`)); }
    }
    sort.onchange=()=>load({sort:sort.value, offset:0}); clear.onclick=()=>load({image:null, offset:0});
    prev.onclick=()=>load({offset:Math.max(0, state.offset-state.limit)}); next.onclick=()=>load({offset:state.offset+state.limit});
    return {node, load};
  }

  // ---- Sparse reconstruction (COLMAP model files and mapper log) ----
  const px = value => value==null ? '—' : `${Number(value.toPrecision(4))} px`;
  const deg = value => value==null ? '—' : `${Number(value.toPrecision(4))}°`;
  const distText = (d, unit) => d ? ['min','q1','median','q3','max'].map(k=>unit(d[k])).join(' / ') : '—';
  function histogramView(h, title) {
    // Single series, equal-width bins; hover a bar for its range and count. The bin table is the text view.
    const wrap=el('div','insp-hist'); wrap.append(el('h4','',title));
    if (!h) { wrap.append(el('p','muted','No values.')); return wrap; }
    const counts=h.counts, n=counts.length, max=Math.max(1, ...counts, h.above || 0), W=480, H=110, gap=2, bw=(W-gap*n)/(n+(h.above ? 1 : 0));
    const ns='http://www.w3.org/2000/svg', svg=document.createElementNS(ns,'svg'); svg.setAttribute('viewBox',`0 0 ${W} ${H+18}`); svg.setAttribute('role','img'); svg.setAttribute('aria-label',title);
    const bar=(i, count, label)=>{ const r=document.createElementNS(ns,'rect'), height=count ? Math.max(1, H*count/max) : 0;
      r.setAttribute('x', i*(bw+gap)); r.setAttribute('y', H-height); r.setAttribute('width', bw); r.setAttribute('height', height); r.setAttribute('rx', Math.min(2, bw/2)); r.setAttribute('class','insp-hist-bar');
      const t=document.createElementNS(ns,'title'); t.textContent=`${label}: ${formatNumber(count)}`; r.append(t); svg.append(r);
      const hit=document.createElementNS(ns,'rect'); hit.setAttribute('x', i*(bw+gap)); hit.setAttribute('y',0); hit.setAttribute('width', bw+gap); hit.setAttribute('height', H); hit.setAttribute('fill','transparent'); hit.append(t.cloneNode(true)); svg.append(hit); };
    const range=i=>`${Number(h.edges[i].toPrecision(3))}–${Number(h.edges[i+1].toPrecision(3))} ${h.unit}`;
    counts.forEach((c,i)=>bar(i, c, range(i)));
    if (h.above) bar(n, h.above, h.above_label);
    const axis=(x, text, anchor)=>{ const t=document.createElementNS(ns,'text'); t.setAttribute('x',x); t.setAttribute('y',H+14); t.setAttribute('text-anchor',anchor); t.setAttribute('class','insp-hist-axis'); t.textContent=text; svg.append(t); };
    axis(0, `0 ${h.unit}`, 'start'); axis(n*(bw+gap)-gap, `${Number(h.edges[n].toPrecision(3))} ${h.unit}`, 'end');
    wrap.append(svg);
    const det=el('details','insp-details'); det.append(el('summary','','Bins as a table'));
    det.append(table(['Range','Count'], [...counts.map((c,i)=>[range(i), formatNumber(c)]), ...(h.above ? [[h.above_label, formatNumber(h.above)]] : [])], 'scroll'));
    wrap.append(det); return wrap;
  }
  function renderReconstruction(container, r) {
    const box=section('COLMAP sparse models', r.available ? null : r.note);
    if (r.available) {
      box.append(sourceLine(`${r.source}/<model>/cameras.bin, images.bin, points3D.bin (memory-mapped read-only)`));
      box.append(el('p','insp-note','Low reprojection error shows that a model agrees with its own observations. It is not evidence that the object geometry is accurate: a consistent but wrong scale, shape or match set can still reproject well.'));
      box.append(table(['Model','Registered','3D points','Observations','Mean track length','Mean error per point (COLMAP)','Mean error per observation','Median triangulation angle','SHA-256'],
        r.models.map(s=>[`${s.model_id}${s.model_id===r.selected_model ? ' (selected)' : ''}`, fmt(s.registered_images), fmt(s.points3D), fmt(s.observations), s.mean_track_length==null ? '—' : Number(s.mean_track_length.toPrecision(4)), px(s.colmap_mean_error_px), px(s.observation_mean_error_px), deg(s.median_triangulation_angle), el('code','insp-source insp-sha',s.sha256.slice(0,8))])));
      box.append(el('p','insp-note','“Per point” is COLMAP’s Reconstruction::ComputeMeanReprojectionError: the mean of points3D.error. “Per observation” weights each point by its track length; it is the value stored in diagnostics/sparse.json.'));
      const facts=[[`Images registered in at least one model`, r.input_image_count!=null ? `${fmt(r.registered_in_any_model)} of ${fmt(r.input_image_count)} input images` : fmt(r.registered_in_any_model)]];
      if (r.identical_models.length) facts.push(['Byte-identical model folders', r.identical_models.map(ids=>ids.join(' = ')).join('; ')]);
      r.overlap.forEach(o=>facts.push([`Images shared by models ${o.models.join(' and ')}`, `${o.shared_images} (${o.examples.join(', ')}${o.shared_images>o.examples.length ? ', …' : ''})`]));
      box.append(definitionList(facts));
      if (r.consistency.length) box.append(el('h4','','Model files vs stored diagnostics/sparse.json'), table(['Model','Value','Stored','Model files','Equal'],
        r.consistency.map(c=>[c.model_id, c.label, fmt(c.stored), fmt(c.files), c.equal==null ? '—' : c.equal ? 'yes' : 'no'])));
      r.failures.forEach(f=>box.append(el('p','insp-error',`Model ${f.model_id}: ${f.error}`)));
      const holder=el('div','insp-model');
      if (r.models.length>1) {
        const pick=el('select'); pick.setAttribute('aria-label','Sparse model');
        r.models.forEach(s=>{ const o=el('option','',`Model ${s.model_id} · ${s.registered_images} images · ${formatNumber(s.points3D)} points`); o.value=s.model_id; o.selected=s.model_id===r.default_model; pick.append(o); });
        pick.onchange=async()=>{ holder.replaceChildren(el('p','muted','Loading…'));
          try { renderModel(holder, await request(`/api/inspector/sparse/model?model=${encodeURIComponent(pick.value)}`)); } catch (error) { holder.replaceChildren(el('p','insp-error',`Model could not be read: ${error.message}`)); } };
        const row=el('div','insp-pair-controls'); row.append(el('span','insp-note','Show model'), pick); box.append(row);
      }
      renderModel(holder, r.detail); box.append(holder);
    }
    container.append(box);
    if (r.log) renderMapperLog(container, r.log, r.log_matches);
  }
  function renderModel(holder, m) {
    holder.replaceChildren();
    const c=m.counts, e=m.observation_error, st=m.stored_point_error, tri=m.triangulation_angle;
    holder.append(el('h4','',`Model ${m.model_id} (${m.path}, ${m.format})`));
    holder.append(table(['Value','Measured','Source'], [
      ['Registered images', fmt(c.registered_images), source(`${m.path}/images.bin`)], ['Cameras', fmt(c.cameras), source(`${m.path}/cameras.bin`)],
      ['3D points', fmt(c.points3D), source(`${m.path}/points3D.bin`)], ['Observations (sum of track lengths)', fmt(c.observations), source(`${m.path}/points3D.bin: track`)],
      ['2D points in registered images', fmt(c.points2D_in_registered_images), source(`${m.path}/images.bin`)],
      ['Observation references in images (point3D_id ≠ −1)', fmt(c.observation_references_in_images), source(`${m.path}/images.bin`)],
      ['References to missing 3D points', fmt(c.references_to_missing_points), el('span','insp-derived','derived: images.bin ids not in points3D.bin')],
      ['Points whose track length differs from the image references', fmt(c.points_whose_track_length_differs_from_image_references), el('span','insp-derived','derived: points3D.bin track vs images.bin')]]));
    holder.append(el('h4','','Reprojection error'));
    holder.append(table(['Value','Measured','Source'], [
      ['Stored per point: min / Q1 / median / Q3 / max', distText(st.distribution, px), source(st.source)],
      ['Mean per point (COLMAP definition)', px(st.distribution?.mean), source(st.source)],
      ['Mean per observation (track-length weighted)', px(st.weighted_mean_px), source(st.source)],
      ['Computed per observation: min / Q1 / median / Q3 / max', e.computed ? distText(e.distribution, px) : `not computed: no projection for ${e.unsupported_camera_models.join(', ')}`, el('span','insp-derived','computed (method below)')],
      ['Computed per observation: p95 / RMS', e.computed ? `${px(e.distribution?.p95)} / ${px(e.rms_px)}` : '—', el('span','insp-derived','computed')],
      ['Observations that cannot be projected (behind the camera)', fmt(e.not_projectable), el('span','insp-derived','computed')],
      ['Computed per-point mean vs stored points3D.error: max |difference|', e.stored_vs_computed ? `${Number((e.stored_vs_computed.max_abs_difference_px ?? 0).toPrecision(3))} px over ${fmt(e.stored_vs_computed.points_compared)} points` : '—', el('span','insp-derived','computed vs stored')]]));
    holder.append(el('p','insp-note',`Method: ${e.method}`));
    if (e.computed) holder.append(histogramView(e.histogram, 'Reprojection error per observation (computed)'));
    holder.append(el('h4','','Track length'), table(['Value','Measured','Source'], [
      ['Images per point: min / Q1 / median / Q3 / max', distText(m.track_length.distribution, fmt), source(m.track_length.source)],
      ['Mean', m.track_length.distribution ? Number(m.track_length.distribution.mean.toPrecision(4)) : '—', source(m.track_length.source)]]));
    const tracks=el('details','insp-details'); tracks.append(el('summary','',`Points per track length (${m.track_length.histogram.length} lengths)`));
    tracks.append(table(['Track length (images)','Points'], m.track_length.histogram.map(([l,n])=>[l, formatNumber(n)]), 'scroll')); holder.append(tracks);
    holder.append(el('h4','','Triangulation angle'), table(['Value','Measured','Source'], [
      ['Per point: min / Q1 / median / Q3 / max', distText(tri.distribution, deg), el('span','insp-derived','computed (method below)')],
      [`Points below Mapper.filter_min_tri_angle = ${tri.filter_min_tri_angle.value}° (${tri.filter_min_tri_angle.origin})`, fmt(tri.below_filter), el('span','insp-derived','computed; COLMAP’s own filter value, not a quality threshold')]]));
    holder.append(el('p','insp-note',`Method: ${tri.method}`), histogramView(tri.histogram, 'Triangulation angle per point (computed)'));
    holder.append(el('h4','','Cameras: refined (model) and initial (database)'));
    holder.append(table(['Camera','Model','Size','Images','Parameters','Refined','Initial'], m.cameras.map(cam=>[cam.camera_id, cam.model, `${cam.width}×${cam.height}`, cam.images, cam.parameter_names || '—',
      cam.params.map(v=>Number(v.toPrecision(6))).join(', '), cam.initial ? `${cam.initial.params.map(v=>Number(v.toPrecision(6))).join(', ')}${cam.initial.prior_focal_length ? ' (prior focal length)' : ''}` : 'not available'])));
    holder.append(sourceLine(`${m.path}/cameras.bin${m.initial_cameras_source ? `; ${m.initial_cameras_source}` : ''}`));
    holder.append(el('h4','','Diagnostic hypotheses (relative to this model, not quality judgements)'), hypothesisTable(m.hypotheses));
    const detail=el('div','insp-image');
    const per=el('details','insp-details'); per.open=m.per_image.length<=12;
    per.append(el('summary','',`Registered images (${formatNumber(m.per_image.length)}) — select an image for its detail`));
    per.append(table(m.per_image_columns, m.per_image.map(row=>{ const link=el('button','insp-link',row[0]); link.type='button';
      link.onclick=()=>loadImage(detail, m.model_id, row[0]); return [link, ...row.slice(1).map(v=>typeof v==='number' && !Number.isInteger(v) ? Number(v.toPrecision(4)) : fmt(v))]; }), 'scroll'));
    if (m.log_match) per.append(el('p','insp-note', m.log_match.reconstructions.length===1 ? `Registration order from mapper log reconstruction #${m.log_match.reconstructions[0]} (matched by image ids).` : 'Registration order not shown: no single log reconstruction matches this model.'));
    holder.append(per, detail);
  }
  async function loadImage(holder, model, image) {
    holder.replaceChildren(el('p','muted','Loading…'));
    try {
      const d=await request(`/api/inspector/sparse/image?model=${encodeURIComponent(model)}&image=${encodeURIComponent(image)}`);
      const box=el('div','insp-command'); box.append(el('h4','',`${d.image} · model ${d.model_id} · image id ${d.image_id}`));
      box.append(definitionList([['Camera', `${d.camera.camera_id} · ${d.camera.model} · ${d.camera.width}×${d.camera.height}`],
        ['Refined parameters', `${d.parameter_names || ''}: ${d.camera.params.map(v=>Number(v.toPrecision(6))).join(', ')}`],
        ['Pose (qvec; tvec)', `${d.pose.qvec.map(v=>v.toFixed(6)).join(', ')}; ${d.pose.tvec.map(v=>v.toFixed(4)).join(', ')}`],
        ['Projection centre (model units)', d.pose.centre.map(v=>v.toFixed(4)).join(', ')], ['Convention', d.pose.convention],
        ['2D points / observations', `${formatNumber(d.points2D)} / ${formatNumber(d.observations)}`], ['Not projectable', fmt(d.not_projectable)],
        ['Reprojection error: min / Q1 / median / Q3 / max', distText(d.error.distribution, px)], ['Mean / p95', `${px(d.error.distribution?.mean)} / ${px(d.error.distribution?.p95)}`],
        ['Triangulation angle of its points: min / Q1 / median / Q3 / max', distText(d.triangulation_angle, deg)],
        ['Mapper log', d.registration ? d.registration.map(x=>`reconstruction #${x.reconstruction}: ${x.success ? 'registered' : 'could not register'} with ${x.registered_frames_before} frames registered before; saw ${x.visible_points} / ${x.observations} points`).join('; ') : 'no registration line for this image id (initial-pair images have none)']]));
      box.append(histogramView(d.error.histogram, 'Reprojection error per observation of this image'));
      box.append(el('h4','','Observations and mean error per image region'), el('p','insp-note',d.grid.note),
        table(['Row', ...Array.from({length:d.grid.columns},(_,i)=>`Column ${i+1}`)], d.grid.cells.map((line,i)=>[`Row ${i+1}`, ...line.map(c=>c.observations ? `${formatNumber(c.observations)} · ${px(c.mean_error_px)}` : '0')])));
      box.append(el('h4','','Track length of its points'), table(['Track length','Observations'], d.track_length.map(([l,n])=>[l, formatNumber(n)]), 'scroll'));
      box.append(el('p','insp-note',`Method: ${d.error.method}`), sourceLine(d.source));
      holder.replaceChildren(box); box.scrollIntoView({block:'nearest'});
    } catch (error) { holder.replaceChildren(el('p','insp-error',`Image could not be read: ${error.message}`)); }
  }
  function renderMapperLog(container, log, matches) {
    const box=section('COLMAP mapper log, structured', 'Only lines that COLMAP printed are reported. Image ids are COLMAP database ids; names come from the source below.');
    box.append(sourceLine(`${log.source} (attempt ${log.attempt ?? '—'}); names: ${log.names_source || 'not available'}`));
    const ic=log.initial_constraints;
    box.append(definitionList([['Reconstruction attempts in the log', fmt(log.reconstructions.length)], ['Kept', fmt(log.kept_count)],
      ['Initial constraints', `init_min_num_inliers ${ic.init_min_num_inliers.value} (${ic.init_min_num_inliers.origin}); init_min_tri_angle ${ic.init_min_tri_angle.value}° (${ic.init_min_tri_angle.origin})`],
      ['Relaxations of the initialization constraints', log.relaxations.length ? log.relaxations.map(x=>x.constraint ? `${x.constraint} halved` : 'constraint not identifiable').join(' → ') : 'none'],
      ['Elapsed (COLMAP timer)', log.elapsed_minutes==null ? '—' : `${log.elapsed_minutes} min`]]));
    if (!log.relaxation_constraints_known) box.append(el('p','insp-note','Which constraint each relaxation halves is identified from COLMAP 4.2.0 source lines only; this run does not record COLMAP 4.2.0, so constraints are not shown.'));
    box.append(table(['#','Constraints in effect','Initial pair','Images registered','Failed registrations','Global BA','Retriangulation + global BA','Outcome','Duration'],
      log.reconstructions.map(a=>[a.index, a.constraints ? `${a.constraints.init_min_num_inliers} inliers · ${a.constraints.init_min_tri_angle}°` : '—',
        a.initial_pair ? a.initial_pair.images.map((n,i)=>n || `#${a.initial_pair.image_ids[i]}`).join(' – ') : (a.initial_pair_search ? 'none found' : '—'),
        a.registered_image_ids.length, a.failed_registrations, a.global_ba, a.retriangulation_global_ba, a.outcome || 'not finished in the log', formatSeconds(a.duration_seconds)]), 'scroll'));
    if (matches) box.append(el('h4','','Model folders matched to kept reconstructions (by registered image ids)'), table(['Model','Log reconstruction','Image ids registered in the log but absent from the model'],
      matches.map(x=>[x.model_id, x.reconstructions.length ? x.reconstructions.map(i=>`#${i}`).join(', ') : 'none', x.registered_in_log_but_not_in_model.length ? x.registered_in_log_but_not_in_model.join(', ') : 'none'])));
    if (log.warnings.length) box.append(el('h4','','Warning and error lines'), el('pre','insp-pre',log.warnings.map(w=>`${w.line}: ${w.level} ${w.text}`).join('\n')));
    box.append(el('h4','','Not in the log'));
    const list=el('ul','insp-list'); log.not_recorded.forEach(t=>list.append(el('li','',t))); box.append(list);
    container.append(box);
  }

  async function show(name) {
    selected=name;
    document.querySelectorAll('#inspectorStages button').forEach(b=>b.classList.toggle('active', b.dataset.stage===name));
    const container=$('inspectorDetail'); container.replaceChildren(el('p','muted','Loading…')); container.scrollTop=0;
    try {
      const content=document.createDocumentFragment();
      if (name==='run') renderRun(content); else renderStage(content, await request(`/api/inspector/stage/${encodeURIComponent(name)}`));
      container.replaceChildren(content);
    } catch (error) { container.replaceChildren(el('p','insp-error',`Could not read this stage: ${error.message}`)); }
  }

  async function open(stage) {
    try { overview=await request('/api/inspector'); } catch (error) { showError(`The Pipeline Inspector could not open the run. ${error.message}`); return; }
    $('inspectorRun').textContent=overview.run_directory;
    const nav=$('inspectorStages'); nav.replaceChildren();
    [{name:'run', label:'Run overview', state:''}, ...overview.stages].forEach(s=>{
      const button=el('button',`insp-nav ${s.state}`); button.dataset.stage=s.name; button.type='button';
      button.append(el('span','dot'), el('span','insp-nav-label',s.label));
      if (s.state) button.append(el('span','insp-nav-state',stateLabel(s.state)));
      button.onclick=()=>show(s.name); nav.append(button);
    });
    if (!$('inspector').open) $('inspector').showModal();
    await show(stage && overview.stages.some(s=>s.name===stage) ? stage : 'run');
  }

  window.ReconFrameInspector = { open };
})();
