const $ = (id) => document.getElementById(id);
const labels = {audit:'Photo audit', features:'Feature extraction', matching:'Feature matching', sparse:'Sparse reconstruction', dense_preparation:'Dense preparation', patchmatch:'PatchMatch stereo', fusion:'Stereo fusion', metric:'Metric calibration'};
let presets = [], selectedPreset = 'Balanced', currentConfiguration = null, customWorkingConfiguration = null;
let currentConfigurationPreset = null, customBasePreset = null, customBaseConfiguration = null;
let reviewSignature = null, sparseReview = null, inspectedSparseModel = null, sparseViewer = null;
let resultSignature = null, resultLoading = false, cloudViewer = null;
let auditSignature = null, auditLoading = null, setupUnlocked = false;
// Workspace navigation. mode: null (nothing open), 'new' (preparing a new reconstruction) or 'run' (a run is open).
const Nav = window.ReconFrameNavigation;
const Inspector = window.ReconFrameInspector;
let view = 'home', section = 'photos', mode = null, lastStatus = null, lastPipelineStatus = null;
let newAuditActive = false, auditReady = false, resultAvailable = null, resultPromise = null;
let pendingInitial = false, autoResult = false, previewed = false;
let startPending = false, previewGeneration = 0;
let uiError = null;
// File and folder setup: suggested locations for a new reconstruction, and whether the user changed them.
let colmapAvailable = null, colmapCuda = null, gpuAvailable = null, runtimeStatus = null, configurationValid = null, runPathValid = null, pipelineErrorSignature = null;
let locations = null, locationsFor = null, auditPathCustom = false, runPathCustom = false;
let locationRequestSerial = 0, auditGeneration = 0, automaticAudit = null;
function showError(message) { uiError=message; $('current').textContent=message; $('current').classList.add('error'); }
function clearError() { uiError=null; $('current').classList.remove('error'); }
document.addEventListener('click', event=>{ if (event.target.closest('button')) clearError(); }, true);

async function request(path, body) {
  const response = await fetch(path, {method: body === undefined ? 'GET' : 'POST', headers:{'Content-Type':'application/json'}, body: body === undefined ? undefined : JSON.stringify(body)});
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || `Request failed (${response.status})`);
  return value;
}
const formatBytes = (value) => value == null ? '—' : `${(value / 1073741824).toFixed(value >= 10737418240 ? 0 : 1)} GiB`;
const formatFileSize = value => value == null ? '—' : value >= 1073741824 ? `${(value/1073741824).toFixed(2)} GiB` : `${(value/1048576).toFixed(1)} MiB`;
const formatNumber = value => value == null ? '—' : Number(value).toLocaleString();
const formatSeconds = value => value == null ? '—' : value < 60 ? `${value.toFixed(1)}s` : `${Math.floor(value/60)}m ${Math.round(value%60)}s`;
// Readable labels for stored audit/result status codes (the codes themselves are unchanged).
const statusText = value => ({complete:'Complete', source_changed:'Photos changed', missing:'Missing', invalid:'Invalid', failed:'Failed',
  cancelled:'Cancelled', not_started:'Not started', running:'Running', unavailable:'Unavailable'})[value] || String(value || '').replaceAll('_',' ');
// Long paths: compact in Standard (full path in the tooltip), complete in Advanced.
function compactPath(path) {
  const value=String(path || ''); if (value.length<=56) return value;
  const parts=value.split('/').filter(Boolean); return `…/${parts.slice(-3).join('/')}`;
}
function pathNodes(path) {
  const short=document.createElement('span'); short.className='standard-only'; short.textContent=compactPath(path); short.title=path || '';
  const full=document.createElement('span'); full.className='advanced-only'; full.textContent=path || '';
  return [short, full];
}
const textNode = (tag, className, value) => { const element=document.createElement(tag); if(className) element.className=className; element.textContent=value; return element; };
function definitionList(rows) { const list=document.createElement('dl'); rows.forEach(([name,value])=>{ list.append(textNode('dt','',name),textNode('dd','',value ?? '—')); }); return list; }
function pathValue(object, path) { return path.split('.').reduce((value, key) => value?.[key], object); }
function assignPath(object, path, value) { const keys=path.split('.'); const last=keys.pop(); const parent=keys.reduce((item,key)=>item[key],object); parent[last]=value; }
function populateSettings(configuration) {
  currentConfiguration = structuredClone(configuration);
  document.querySelectorAll('[data-config]').forEach(input => {
    const value = pathValue(configuration, input.dataset.config);
    if (input.type === 'checkbox') input.checked = Boolean(value); else input.value = value ?? '';
  });
}
function customConfiguration() {
  const value = structuredClone(currentConfiguration);
  document.querySelectorAll('[data-config]').forEach(input => {
    let next = input.type === 'checkbox' ? input.checked : input.value;
    if (input.type === 'number') next = Number(next);
    assignPath(value, input.dataset.config, next);
  });
  return value;
}
function preserveCustomConfiguration() {
  if (selectedPreset==='Custom' && currentConfiguration) customWorkingConfiguration=customConfiguration();
}
function resolvedConfigurationReady(preset=selectedPreset) {
  return Boolean(currentConfiguration && currentConfigurationPreset===preset && configurationValid===true);
}
function initializeCustomFromPreset(sourcePreset) {
  if (mode!=='new' || sourcePreset==='Custom' || !resolvedConfigurationReady(sourcePreset)) return false;
  customBasePreset=sourcePreset; customBaseConfiguration=structuredClone(currentConfiguration);
  customWorkingConfiguration=structuredClone(customBaseConfiguration);
  return true;
}
function renderConfigurationMode() {
  const frozen=mode==='run', custom=selectedPreset==='Custom';
  document.querySelectorAll('#advanced fieldset').forEach(fieldset=>{ fieldset.disabled=frozen || !custom; });
  $('customizeSettings').hidden=frozen || custom;
  $('customizeSettings').disabled=!custom && !resolvedConfigurationReady(selectedPreset);
  $('resetSettings').hidden=!custom;
  $('resetSettings').disabled=frozen || !custom || !customBaseConfiguration;
  $('advanced').classList.toggle('setup-configuration-readonly', frozen || !custom);
  if (frozen) {
    $('advancedSummary').textContent=`${presetDisplayName(selectedPreset)} settings (read-only)`;
    $('configurationHelp').textContent='This run stores a frozen configuration and cannot be edited.';
  } else if (custom) {
    $('advancedSummary').textContent='Advanced settings (Custom)';
    const base=customBasePreset ? ` Based on ${presetDisplayName(customBasePreset)}.` : '';
    $('configurationHelp').textContent=`Custom / User defined.${base} Changes apply only to this working configuration.`;
  } else {
    $('advancedSummary').textContent=`${presetDisplayName(selectedPreset)} effective settings (read-only)`;
    $('configurationHelp').textContent='These parameters come from the selected predefined profile and cannot be edited in place.';
  }
}
function runtimeConfiguration() { return {schema_version:1,colmap:{executable:$('colmapExecutable').value.trim() || null}}; }
// User-facing preset names; the stored technical identifiers (Fast, Balanced, Custom, High) never change.
const PRESET_DISPLAY = {Fast: 'Fast', Balanced: 'Quality', Custom: 'Custom', High: 'High'};
const presetDisplayName = name => PRESET_DISPLAY[name] || name || 'Custom';
const presetTechnical = preset => preset ? `${preset.name}${preset.version ? ` v${preset.version}` : ''}${preset.validation_status ? ` · ${preset.validation_status.replaceAll('_',' ')}` : ''}` : '—';
function renderPresets() {
  $('presetChoices').replaceChildren(...presets.map(preset => {
    const button=document.createElement('button'); button.className=`preset ${preset.name===selectedPreset?'selected':''}`;
    button.disabled=mode==='run' || (preset.name==='Custom' && selectedPreset!=='Custom' && !customWorkingConfiguration && !resolvedConfigurationReady(selectedPreset));
    // Custom (full manual control) belongs to Advanced, unless it is the current selection.
    if (preset.name==='Custom' && selectedPreset!=='Custom') button.classList.add('advanced-only');
    button.append(textNode('strong','',presetDisplayName(preset.name)), textNode('small','',preset.guidance), textNode('small','preset-id advanced-only',presetTechnical(preset)));
    button.onclick=async()=>{ try { await selectPreset(preset.name); } catch(error) { showError(error.message); } };
    return button;
  }));
  if (selectedPreset && !presets.some(preset => preset.name===selectedPreset)) {
    // An opened run may use a preset that is no longer offered for new reconstructions; show it, read-only.
    const label=document.createElement('button'); label.className='preset selected'; label.disabled=true;
    label.title='Preset of the opened run; not offered for new reconstructions.';
    label.append(textNode('strong','',presetDisplayName(selectedPreset)), textNode('small','','Opened run · not offered for new runs'), textNode('small','preset-id advanced-only',presetTechnical(lastStatus?.preset)));
    $('presetChoices').append(label);
  }
  renderConfigurationMode();
}
async function selectPreset(name) {
  if (mode==='run') return false;
  const sourcePreset=selectedPreset;
  preserveCustomConfiguration();
  if (name==='Custom') {
    if (!customWorkingConfiguration && !initializeCustomFromPreset(sourcePreset)) return false;
    selectedPreset='Custom'; currentConfigurationPreset='Custom';
    populateSettings(customWorkingConfiguration); renderPresets(); await preview(); return true;
  }
  selectedPreset=name; renderPresets(); await preview(); return true;
}
async function customizeSelectedPreset() {
  const sourcePreset=selectedPreset;
  if (!initializeCustomFromPreset(sourcePreset)) return false;
  selectedPreset='Custom'; currentConfigurationPreset='Custom';
  populateSettings(customWorkingConfiguration); renderPresets(); await preview(); return true;
}
async function resetCustomSettings() {
  if (mode!=='new' || selectedPreset!=='Custom' || !customBaseConfiguration) return false;
  customWorkingConfiguration=structuredClone(customBaseConfiguration); currentConfigurationPreset='Custom';
  populateSettings(customWorkingConfiguration); renderPresets(); await preview(); return true;
}
function applyPreviewConfiguration(value) {
  selectedPreset=value.preset.name;
  populateSettings(selectedPreset==='Custom' ? value.requested_configuration : value.resolved_configuration);
  currentConfigurationPreset=selectedPreset;
  if (selectedPreset==='Custom') customWorkingConfiguration=structuredClone(value.requested_configuration);
  renderPresets();
}
function renderPreview(value) {
  // Named profiles are immutable, so their inspection view shows the exact effective
  // configuration. Custom keeps the requested working copy editable.
  applyPreviewConfiguration(value);
  $('colmapExecutable').value=value.requested_runtime_configuration?.colmap?.executable || '';
  $('presetStatus').textContent=value.preset.validation_status.replaceAll('_',' ');
  const data=value.dataset, effective=value.effective, gpu=value.resources.gpu.gpus[0], runtime=value.resources.runtime;
  const resolution=data.resolutions.map(item=>item.join('×')).join(', ') || '—';
  $('datasetSummary').innerHTML=`<div><strong>${data.image_count}</strong><span>images</span></div><div><strong>${resolution}</strong><span>source resolution</span></div><div><strong>${data.camera_group_count}</strong><span>camera groups</span></div>`;
  $('cameraInfo').textContent=data.detected_cameras.join(', ') || 'No camera identity found in EXIF.';
  $('denseSummary').textContent=effective.dense_working_resolution; $('matchingSummary').textContent=effective.matching_strategy; $('patchSummary').textContent=effective.patchmatch_consistency_mode;
  const deviceStatus=runtime.requested_cuda_device.status;
  const deviceLabel=deviceStatus==='verified' ? 'requested CUDA device verified' : deviceStatus==='unavailable' ? 'requested CUDA device unavailable' : 'requested CUDA device not verified';
  $('gpuSummary').textContent=gpu ? `${gpu.name} detected · ${deviceLabel}` : `${value.resources.gpu.message || 'NVIDIA hardware not verified'} · ${deviceLabel}`; $('vramSummary').textContent=gpu ? formatBytes(gpu.free_vram_mib*1048576) : '—'; $('diskSummary').textContent=formatBytes(value.resources.disk.free_bytes);
  const colmap=value.resources.colmap; $('colmapSummary').textContent=colmap.available ? `${colmap.version || 'Unknown version'} · ${colmap.cuda ? 'CUDA build' : 'no CUDA'}` : 'Not found'; $('colmapPath').textContent=colmap.available ? `${colmap.executable} · ${colmap.source}` : colmap.message;
  colmapAvailable=Boolean(colmap.available); colmapCuda=colmap.available ? colmap.cuda!==false : null; gpuAvailable=value.resources.gpu.available; runtimeStatus=runtime.status;
  $('colmapWarning').hidden=colmapAvailable; $('colmapWarningDetail').textContent=colmap.message || '';
  // Hardware detection verifies runtime basics only; it cannot predict dataset-specific resource sufficiency.
  const details=runtime.status==='blocked' ? runtime.blocking_reasons : runtime.warnings;
  $('readiness').textContent=runtime.status==='ready'
    ? `Runtime checks passed · requested CUDA device verified · COLMAP ${colmap.version}. Dataset-specific resource sufficiency is unknown.`
    : runtime.status==='uncertain'
      ? `Runtime checks completed with uncertainty · ${deviceLabel}: ${details.join(' ')} Dataset-specific resource sufficiency is unknown.`
      : `Runtime checks failed: ${details.join(' ')}`;
  $('readiness').classList.toggle('warning', runtime.status!=='ready');
  updateStartAvailability();
  $('storageNote').textContent=`Input: ${formatBytes(data.source_bytes)}. Raw depth/normal data scale: ${formatBytes(value.resources.raw_depth_normal_data_scale_bytes)}. ${value.resources.storage_note}`;
}
async function preview() {
  const generation=++previewGeneration;
  const custom = selectedPreset==='Custom' ? customConfiguration() : undefined;
  configurationValid=null; updateStartAvailability();
  try {
    const value=await request('/api/setup/preview',{run_directory:$('runPath').value,preset:selectedPreset,custom_configuration:custom,runtime_configuration:runtimeConfiguration()});
    if (generation!==previewGeneration) return null;
    configurationValid=true; renderPreview(value); return value;
  } catch(error) {
    if (generation!==previewGeneration) return null;
    configurationValid=false; updateStartAvailability(); throw error;
  }
}
function render(status) {
  lastStatus = status;
  $('runLabel').textContent = status.run_directory || 'No run open'; $('cancel').hidden = !status.active_job;
  // A reported error stays visible until the next user action; otherwise show live activity, or the open run's state.
  const runningPipeline = status.active_job && status.active_job.stage!=='audit';
  if (!uiError) $('current').textContent = (runningPipeline ? progressSummary(status) : status.active_job?.latest_event?.message)
    || (mode==='run' ? (status.pipeline_error ? `${status.pipeline_error.title}. Details are shown in Reconstruct.` : pipelineLine(status.pipeline)) : mode==='new' && !newAuditActive ? 'Choose the photo folder to begin.' : status.latest_job?.latest_event?.message) || 'Idle';
  const pipeline=status.pipeline;
  renderStageHero(status); $('resumeNote').textContent=resumeNote(status);
  // While a task runs the stage panel says everything; raw stage identifiers are not repeated below it.
  $('pipelineMessage').textContent=status.pipeline_error || status.active_job || pipeline.status==='completed' ? '' : pipeline.message; renderPipelineError(status.pipeline_error);
  renderBusyState(status);
  renderRegistrationNotice($('registrationNotice'), status.registration?.registered, status.registration?.total);
  $('resumeReconstruction').textContent=pipeline.status==='idle' ? 'Start reconstruction' : 'Resume reconstruction';
  $('openInspector').hidden=!status.run_directory || mode!=='run'; $('openOutput').hidden=!status.output_artifact; $('modelReview').hidden=pipeline.status!=='review_required';
  const savedSelection=status.registration?.model_id!=null;
  $('continueReconstruction').disabled=!(pipeline.review_resolved || savedSelection) || !!status.active_job;
  if (pipeline.status==='review_required') loadModelReview(status.run_directory); else reviewSignature=null;
  if (mode==='run' && status.run_directory && status.preset) {
    selectedPreset=status.preset.name; $('presetStatus').textContent=status.preset.validation_status?.replaceAll('_',' ') || 'legacy';
    if (status.resolved_configuration) populateSettings(status.resolved_configuration); renderPresets();
    $('colmapExecutable').value=status.requested_runtime_configuration?.colmap?.executable || '';
  }
  $('stages').replaceChildren(...status.stages.map(stage => {
    const item = document.createElement('li'); item.className = stage.state;
    // A failed stage shows the short explanation; the full technical text is in the error card above.
    // A running stage shows the same measured counter as the stage panel instead of raw COLMAP log lines.
    const running=stage.state==='running' ? progressText(Nav.progressView(status)) : '';
    const message=stage.error_report ? stage.error_report.title : stage.state==='running' ? (running && !running.startsWith('Working') ? running : 'Running') : stage.message;
    const body=textNode('div','',''); body.append(textNode('div','stage-name',labels[stage.name]), textNode('div','stage-message',message));
    item.append(textNode('span','dot',''), body);
    if (mode==='run' && status.run_directory) {                   // Advanced: open this stage in the Inspector
      const inspect=textNode('button','stage-inspect advanced-only','Inspect'); inspect.onclick=()=>Inspector.open(stage.name); item.append(inspect);
    }
    return item;
  }));
  $('manualStages').replaceChildren(...status.stages.filter(stage=>stage.name!=='audit').map(stage=>{ const b=document.createElement('button'); b.textContent=labels[stage.name]; b.disabled=!status.run_directory || !!status.active_job || stage.state==='completed'; b.onclick=()=>act(`/api/stage/${stage.name}/start`,{}); return b; }));
  $('events').replaceChildren(...status.recent_events.slice(-12).reverse().map(event => { const p=document.createElement('div'); p.textContent=event.message; return p; }));
  renderAuditState(status);
  if (mode==='run' && lastPipelineStatus && lastPipelineStatus!=='completed' && pipeline.status==='completed') autoResult=true;
  lastPipelineStatus = mode==='run' ? pipeline.status : null;
  if (mode==='run' && pipeline.status==='completed' && status.run_directory) {
    loadResult(status.run_directory);
  } else {
    resultSignature=null; resultAvailable=null;
  }
  if (pendingInitial && mode==='run' && status.run_directory) { pendingInitial=false; chooseInitialSection(status); }
  applyMode(status); renderSteps(status); renderHome(status);
}

// ---- Display level: Standard / Advanced (presentation only; never touches settings or jobs) ----
const DISPLAY_KEY='reconframe.displayMode';
function storedDisplayMode() { try { return localStorage.getItem(DISPLAY_KEY)==='advanced' ? 'advanced' : 'standard'; } catch(_error) { return 'standard'; } }
function applyDisplayMode(value) {
  document.body.classList.toggle('display-advanced', value==='advanced');
  document.querySelectorAll('#displayMode button').forEach(button=>{ const active=button.dataset.mode===value; button.classList.toggle('active', active); button.setAttribute('aria-pressed', String(active)); });
  if (value==='advanced') requestAnimationFrame(()=>{ cloudViewer?.draw(); sparseViewer?.draw(); });
}
document.querySelectorAll('#displayMode button').forEach(button=>{ button.onclick=()=>{
  const value=button.dataset.mode; try { localStorage.setItem(DISPLAY_KEY, value); } catch(_error) { /* preference is optional */ }
  applyDisplayMode(value);
}; });
applyDisplayMode(storedDisplayMode());

// ---- Error cards and logs ----
function errorCard(report) {
  const card=document.createDocumentFragment();
  card.append(textNode('h3','',report.title));
  if (report.advice) card.append(textNode('p','',report.advice));
  if (report.note) card.append(textNode('p','note',report.note));
  if (report.logs?.length) {
    const actions=textNode('div','actions','');
    report.logs.forEach(path=>{ const button=textNode('button','',report.logs.length>1 ? `Open log: ${path.split('/').pop()}` : 'Open log'); button.onclick=()=>openLog(path); actions.append(button); });
    card.append(actions);
  }
  const details=document.createElement('details'); details.append(textNode('summary','','Technical details'), textNode('pre','',report.technical));
  card.append(details); return card;
}
// Non-blocking notice when the selected sparse model registered only part of the photos (actual counts only).
function renderRegistrationNotice(element, registered, total) {
  const partial=Number.isFinite(registered) && Number.isFinite(total) && registered<total;
  element.hidden=!partial; if (!partial) return;
  const missing=total-registered;
  element.querySelector('h3').textContent=`Only ${registered} of ${total} photos were registered`;
  element.querySelector('p').textContent=`${missing} photo${missing===1 ? ' was' : 's were'} not placed in the sparse model, so the point cloud uses only the ${registered} registered photos.`;
}
function renderPipelineError(report) {
  const signature=report ? JSON.stringify([report.title, report.technical, report.logs]) : null;
  if (signature===pipelineErrorSignature) return;                // keep an opened "Technical details" open
  pipelineErrorSignature=signature; $('pipelineError').hidden=!report;
  $('pipelineError').replaceChildren(...(report ? [errorCard(report)] : []));
}
async function openLog(path) {
  try {
    const value=await request(`/api/log?path=${encodeURIComponent(path)}`);
    $('logPath').textContent=`${value.path} · ${formatFileSize(value.size_bytes)}`;
    $('logNote').textContent=value.truncated ? `Showing the last ${formatFileSize(value.text.length)} of the log. Download it to see everything.` : '';
    $('logText').textContent=value.text; $('logDownload').href=`/api/log/download?path=${encodeURIComponent(path)}`;
    $('logViewer').showModal(); $('logText').scrollTop=$('logText').scrollHeight;
  } catch(error) { showError(`The log could not be opened. ${error.message}`); }
}
$('closeLog').onclick=()=>$('logViewer').close();
$('openInspector').onclick=()=>Inspector.open(); $('closeInspector').onclick=()=>$('inspector').close();

// ---- Long-running job: current stage, progress, one task at a time, Cancel/Resume ----
const stageLabel = stage => labels[stage] || (stage ? stage.replaceAll('_',' ') : '—');
function progressText(progress) {
  // The phase is shown only when it adds information (e.g. "Photometric consistency"), not when it repeats the stage.
  const phase = progress.phase && progress.phase.toLowerCase()!==stageLabel(progress.stage).toLowerCase() ? `${progress.phase}: ` : '';
  if (progress.kind==='measured') return `${phase}${progress.current} / ${progress.total} images (${progress.percent}%)`;
  if (progress.kind==='count') return `${phase}${progress.current} images registered so far`;
  if (progress.kind==='activity') return 'Working… this stage does not report measurable progress.';
  return '';
}
function progressSummary(status) {
  const progress=Nav.progressView(status);
  return `${Nav.stateLabel(status)}: ${stageLabel(status.pipeline.current_stage)}${progress.kind==='measured' || progress.kind==='count' ? ` — ${progressText(progress)}` : ''}`;
}
function renderStageHero(status) {
  const pipeline=status.pipeline, progress=Nav.progressView(status);
  $('pipelineStage').textContent = pipeline.status==='completed' ? 'All stages completed' : stageLabel(pipeline.current_stage || pipeline.next_stage);
  $('pipelineStatus').textContent=Nav.stateLabel(status);
  $('stageHero').dataset.state = status.active_job ? 'running' : pipeline.status;
  const record=status.stages.find(item=>item.name===pipeline.current_stage);
  $('stageElapsed').textContent = record && pipeline.current_stage ? Nav.formatDuration(record.elapsed_seconds) : '—';
  $('pipelineElapsed').textContent=Nav.formatDuration(pipeline.total_elapsed_seconds || 0);
  $('stageProgress').hidden = progress.kind==='none';
  $('stageProgress').dataset.kind = progress.kind;
  $('stageProgressFill').style.width = progress.kind==='measured' ? `${progress.percent}%` : '';
  $('stageProgressText').textContent=progressText(progress);
}
function resumeNote(status) {
  const pipeline=status.pipeline;
  if (!status.run_directory || status.active_job) return '';
  const started=(status.stages || []).some(stage=>stage.name!=='audit' && stage.state!=='pending');
  if (['failed','cancelled'].includes(pipeline.status))
    return `Resume checks the completed stages again without recomputing them and restarts ${stageLabel(pipeline.current_stage || pipeline.next_stage)} from its beginning.`;
  if (pipeline.status==='idle')
    return started ? 'Resume checks the completed stages again and continues with the remaining ones.' : 'Start runs all stages in order; depending on the photos and preset this can take a long time.';
  return '';
}
function renderBusyState(status) {
  const guard=Nav.jobGuard(status);
  $('startAudit').disabled=guard.busy;
  $('auditBlocked').textContent = guard.busy && status.active_job.stage!=='audit' ? guard.message : '';
  $('continueWorkspace').textContent = guard.busy ? 'Return to the running task' : 'Return to workspace';
  if (mode==='new') updateStartAvailability();
}
$('cancel').onclick=()=>{
  const stage=stageLabel(lastStatus?.pipeline?.current_stage);
  $('cancelText').textContent=`${stage} stops now and its COLMAP process is terminated. Stages that already completed are kept. `
    + 'The interrupted stage\'s partial output and log are kept for diagnosis but are not reused: Resume starts that stage again from its beginning.';
  $('cancelDialog').showModal();
};
$('keepRunning').onclick=()=>$('cancelDialog').close();
$('confirmCancel').onclick=()=>{ $('cancelDialog').close(); act('/api/job/cancel',{}); };

// ---- Home and workspace navigation ----
// One-line summary for the status bar; full messages stay in the Reconstruct section.
function pipelineLine(pipeline) {
  const stage=(pipeline?.current_stage || pipeline?.next_stage || '').replaceAll('_',' ');
  if (pipeline?.status==='failed') return `Reconstruction failed${stage ? ` at ${stage}` : ''}. Details are shown in Reconstruct.`;
  if (pipeline?.status==='cancelled') return `Reconstruction cancelled${stage ? ` at ${stage}` : ''}; it can be resumed.`;
  return pipeline?.message || 'Idle';
}
function allowedSections(status) { return Nav.availability(status || {}, {mode, auditReady, resultAvailable}); }
function runName(status) {
  // Suggested runs live in <project>/run; the project folder is the meaningful name.
  const parts=String(status?.run_directory || '').split('/').filter(Boolean), last=parts.pop();
  return last==='run' && parts.length ? parts.pop() : (last || null);
}
function workspaceTitle(status) { return mode==='run' ? (runName(status) || 'Reconstruction') : mode==='new' ? 'New reconstruction' : '—'; }
function showView(name) {
  view=name; $('home').hidden=name!=='home'; $('workspaceView').hidden=name!=='workspace'; $('workspaceHeader').hidden=name!=='workspace';
  if (lastStatus) { renderHome(lastStatus); renderSteps(lastStatus); }
}
function renderHome(status) {
  const active=Boolean(status?.active_job);
  $('homeContinue').hidden=mode===null; $('homeContinueLabel').textContent=workspaceTitle(status);
  $('newReconstruction').disabled=active; $('openRun').disabled=active;
  if (active) $('homeMessage').textContent=`${Nav.jobGuard(status).message} Opening or starting another reconstruction is unavailable until then.`;
  else if ($('homeMessage').dataset.kind!=='error') $('homeMessage').textContent='';
  $('workspaceTitle').textContent=workspaceTitle(status); $('workspaceTitle').title=status?.run_directory || '';
}
function renderSteps(status) {
  const allowed=allowedSections(status);
  section=Nav.resolveSection(section, allowed) || 'photos';
  document.querySelectorAll('#steps .step').forEach(button=>{ button.disabled=!allowed[button.dataset.section]; button.classList.toggle('active', button.dataset.section===section); });
  document.querySelectorAll('[data-panel]').forEach(panel=>{ panel.hidden=panel.dataset.panel!==section; });
  $('continueSetup').hidden=mode!=='new' || section!=='photos';
  $('startReconstruction').hidden=mode!=='new' || section!=='quality';
  $('frozenContinue').hidden=mode!=='run' || section!=='quality';
  const resumable=Boolean(status?.run_directory) && !status?.active_job && ['idle','failed','cancelled'].includes(status?.pipeline?.status);
  $('resumeReconstruction').hidden=section!=='reconstruct' || !resumable;
  $('viewResult').hidden=section!=='reconstruct' || !allowed.result;
  $('openResultFolder').hidden=section!=='result' || !allowed.result;
}
async function goTo(name) {
  if (!allowedSections(lastStatus)[name]) return;
  section=name; renderSteps(lastStatus); document.querySelector('main').scrollTo({top:0});
  if (name==='quality' && mode==='new' && !previewed) {
    try { await preview(); previewed=true; } catch(error) { showError(error.message); }
  }
  if (name==='quality' && mode==='new') checkRunPath();
  if (name==='result') requestAnimationFrame(()=>cloudViewer?.draw());
}
async function chooseInitialSection(status) {
  const available = status.pipeline.status==='completed' ? await loadResult(status.run_directory, true) : null;
  section=Nav.initialSection(lastStatus || status, available); renderSteps(lastStatus || status);
  if (section==='result') requestAnimationFrame(()=>cloudViewer?.draw());
}
function applyMode(status) {
  const frozen=mode==='run';
  $('photoInputs').hidden=frozen; $('photoRunNote').hidden=!frozen;
  $('frozenNote').hidden=!frozen;
  document.querySelectorAll('.new-run-only').forEach(element=>{ element.hidden=frozen; });
  $('colmapExecutable').disabled=frozen;
  $('setupSubtitle').textContent=frozen ? 'Quality profile used by this reconstruction.' : 'Choose a quality profile before processing begins.';
  if (frozen && status?.resolved_configuration) {
    const configuration=status.resolved_configuration;
    $('denseSummary').textContent=configuration.dense?.max_image_size ?? '—';
    $('matchingSummary').textContent=configuration.matching?.strategy ?? '—';
    $('patchSummary').textContent=configuration.patch_match?.consistency_mode ?? '—';
  }
  renderConfigurationMode();
}

function auditStat(label,value) { const item=textNode('div','audit-stat',''); item.append(textNode('strong','',value),textNode('span','',label)); return item; }
function distribution(value,suffix='') {
  if (!value || value.median==null) return 'No recorded data';
  const number=item=>`${Number(item).toFixed(2)}${suffix}`;
  return `min ${number(value.minimum)} · median ${number(value.median)} · max ${number(value.maximum)}`;
}
function coverage(value) { return value ? `${value.images} / ${value.decoded_images} decoded images` : '—'; }
function renderAuditProblem(status) {
  auditReady=false; $('auditResults').hidden=false; $('auditBadge').textContent=statusText(status.status); $('auditMessage').textContent=status.message;
  $('auditSummary').replaceChildren(auditStat('Audit status','Unavailable'));
  ['auditMetadata','auditDiagnostics','auditWarnings','cameraGroups','duplicateGroups','auditGallery'].forEach(id=>$(id).replaceChildren());
  $('continueSetup').disabled=true; $('startAudit').hidden=mode!=='new';
}
function renderAuditPending(message='Preparing the automatic photo audit…') {
  auditReady=false; $('auditResults').hidden=false; $('auditBadge').textContent='Pending'; $('auditMessage').textContent=message;
  $('auditSummary').replaceChildren(auditStat('Audit status','Pending…'));
  ['auditMetadata','auditDiagnostics','auditWarnings','cameraGroups','duplicateGroups','auditGallery'].forEach(id=>$(id).replaceChildren());
  $('continueSetup').disabled=true; $('startAudit').hidden=true;
}
function renderAuditState(status) {
  const audit=status.audit || {available:false,status:'not_started',message:'Run a photo audit to continue'};
  if (mode==='new' && automaticAudit && ['locating','waiting','starting'].includes(automaticAudit.state)) {
    renderAuditPending(automaticAudit.state==='starting' ? 'Starting the automatic photo audit…' : 'The selected photos are queued for audit…'); return;
  }
  if (mode==='new' && !newAuditActive) { $('auditResults').hidden=true; auditReady=false; return; }
  if (audit.available) {
    if (automaticAudit?.state==='running') automaticAudit.state='complete';
    $('auditResults').hidden=false; $('startAudit').hidden=true;
    loadAudit(auditRequestIdentity(status, audit));
  } else if (audit.status==='running') {
    $('auditResults').hidden=false; $('auditBadge').textContent='Running'; $('auditMessage').textContent=audit.message; $('startAudit').hidden=true;
    $('auditSummary').replaceChildren(auditStat('Audit status','Running…')); $('continueSetup').disabled=true; auditReady=false;
  } else if (status.run_directory || ['failed','cancelled','invalid'].includes(audit.status)) {
    renderAuditProblem(audit);
  } else {
    $('auditResults').hidden=true; auditReady=false;
  }
}
function auditRequestIdentity(status, audit) {
  const sourceRoot=String(audit.source_root || '');
  const selection=mode==='new' ? $('images').value.trim() : String(status.source_root || sourceRoot);
  const record=mode==='new' ? automaticAudit : null;
  const identity={mode,generation:auditGeneration,sourceRoot,selection,runDirectory:String(status.run_directory || ''),record};
  identity.key=JSON.stringify([identity.mode,identity.generation,identity.sourceRoot,identity.selection,identity.runDirectory]);
  return identity;
}
function auditResponseIsCurrent(identity, value) {
  if (identity.mode!==mode || identity.generation!==auditGeneration || String(value.source_root || '')!==identity.sourceRoot) return false;
  if (identity.mode==='new') {
    return $('images').value.trim()===identity.selection && (!identity.record || automaticAudit===identity.record);
  }
  return String(lastStatus?.run_directory || '')===identity.runDirectory;
}
async function loadAudit(identity) {
  if (!identity.sourceRoot || auditSignature===identity.key || auditLoading===identity.key) return false;
  auditLoading=identity.key; $('auditMessage').textContent='Loading structured audit results…';
  try {
    const value=await request('/api/audit');
    if (!auditResponseIsCurrent(identity, value)) return false;
    renderAudit(value); auditSignature=identity.key; return true;
  } catch(error) {
    if (!auditResponseIsCurrent(identity, {source_root:identity.sourceRoot})) return false;
    auditSignature=null; renderAuditProblem({status:'invalid',message:error.message}); return false;
  } finally {
    if (auditLoading===identity.key) auditLoading=null;
  }
}
function renderAudit(value) {
  const counts=value.counts, summary=value.summary;
  const groupLabels=new Map(value.camera_groups.map((group,index)=>[group.group_id,`Camera group ${index+1}`]));
  $('auditBadge').textContent=statusText(value.status); $('auditMessage').textContent=value.message;
  const reason=counts.decode_failures>0 ? ' Reconstruction requires every audited image to decode successfully.'
    : value.verification?.status==='failed' ? ' Source files must match the audit before reconstruction can start.'
    : counts.decoded_images<2 ? ' Reconstruction requires at least two usable photographs.' : '';
  const unsafe=Boolean(reason);
  $('continueSetup').disabled=unsafe; auditReady=!unsafe;
  if(unsafe) $('auditMessage').textContent+=reason;
  $('auditSummary').replaceChildren(
    auditStat('Discovered',formatNumber(counts.discovered_images)), auditStat('Decoded',formatNumber(counts.decoded_images)),
    auditStat('Unreadable',formatNumber(counts.decode_failures)), auditStat('Resolutions',formatNumber(summary.resolutions.length)),
    auditStat('Duplicate groups',formatNumber(counts.exact_duplicate_groups)), auditStat('Camera groups',formatNumber(counts.proposed_camera_groups))
  );
  const resolutions=summary.resolutions.map(item=>`${item.width}×${item.height} (${item.image_count})`).join(', ') || 'No decoded dimensions';
  const cameras=summary.cameras.map(item=>`${item.name} (${item.image_count})`).join(', ') || 'No camera make/model recorded';
  const focals=summary.focal_lengths_mm.map(value=>`${value} mm`).join(', ') || 'No focal length recorded';
  const metadataList=definitionList([
    ['Resolutions',resolutions],['Cameras',cameras],['Focal lengths',focals],['GPS',coverage(summary.gps_coverage)],
    ['Timestamps',coverage(summary.timestamp_coverage)],['Orientation EXIF',coverage(summary.orientation_metadata)],['Physical aliases',formatNumber(counts.physical_aliases)],
    ['Source verification',value.verification?.status==='verified'?`${value.verification.verified_images} images verified`:value.verification?.status?.replaceAll('_',' ')||'—']
  ]); metadataList.id='auditMetadata'; $('auditMetadata').replaceWith(metadataList);
  $('auditAdvisory').textContent=value.advisory_note;
  const diagnosticsList=definitionList([
    ['Focus variance',distribution(summary.diagnostics.focus_variance_of_laplacian)],
    ['Dark clipped',distribution(summary.diagnostics.dark_clipped_percent,'%')],
    ['Highlights clipped',distribution(summary.diagnostics.highlight_clipped_percent,'%')],
    ['Mean luminance',distribution(summary.diagnostics.mean_luminance)]
  ]); diagnosticsList.id='auditDiagnostics'; $('auditDiagnostics').replaceWith(diagnosticsList);
  $('auditWarningsBlock').hidden=value.warnings.length===0;
  $('auditWarnings').replaceChildren(...value.warnings.map(warning=>{ const item=textNode('div','audit-warning',''); item.append(textNode('strong','',`${warning.title} · ${warning.count}`),textNode('p','',warning.detail)); return item; }));
  $('cameraPolicy').textContent=value.camera_group_policy || 'Camera grouping evidence was not recorded.';
  $('cameraGroups').replaceChildren(...value.camera_groups.map(group=>{
    const evidence=group.evidence || {}, camera=[evidence.camera_make,evidence.camera_model].filter(Boolean).join(' / ') || 'Camera identity unavailable';
    const lens=[evidence.lens_make,evidence.lens_model].filter(Boolean).join(' / ') || 'Lens unavailable';
    const resolution=Array.isArray(evidence.stored_resolution)?evidence.stored_resolution.join('×'):'—';
    const focals=(evidence.focal_lengths_mm || []).map(item=>`${item} mm`).join(', ') || 'unavailable';
    const item=textNode('div','camera-group',''); item.append(textNode('strong','',`${camera} · ${group.image_count} image${group.image_count===1?'':'s'}`),textNode('p','',`Lens: ${lens} · Resolution: ${resolution} · Focal: ${focals}`),textNode('span','confidence',group.confidence || 'unknown'));
    if(group.warnings.length){ const list=document.createElement('ul'); group.warnings.forEach(warning=>list.append(textNode('li','',warning))); item.append(list); } return item;
  }));
  $('duplicateBlock').hidden=value.exact_duplicate_groups.length===0;
  $('duplicateGroups').replaceChildren(...value.exact_duplicate_groups.map(group=>{ const item=textNode('div','duplicate-group',''); item.append(textNode('strong','',`${group.image_count} byte-identical images`)); const list=document.createElement('ul'); group.images.forEach(path=>list.append(textNode('li','',path))); item.append(list); return item; }));
  $('galleryCount').textContent=`${value.images.length} images`;
  $('auditGallery').replaceChildren(...value.images.map(image=>{
    const card=document.createElement('button'); card.className=`audit-card ${!image.decode_success?'problem':image.warnings.length||image.exact_duplicate_group?'warning':''}`; card.type='button';
    if(image.thumbnail_url){ const thumbnail=document.createElement('img'); thumbnail.loading='lazy'; thumbnail.src=image.thumbnail_url; thumbnail.alt=`Thumbnail of ${image.relative_path}`; card.append(thumbnail); }
    else card.append(textNode('span','missing-thumbnail',image.decode_success?'Thumbnail unavailable':'Decode failed'));
    const body=textNode('span','audit-card-body',''), dimensions=image.display_dimensions.every(value=>value!=null)?image.display_dimensions.join('×'):'Unknown dimensions';
    body.append(textNode('strong','',image.filename || image.relative_path),textNode('span','',`${dimensions} · ${groupLabels.get(image.camera_group) || 'No camera group'}`));
    if(image.exif.focal_length_mm!=null) body.append(textNode('span','',`${image.exif.focal_length_mm} mm focal length`));
    if(image.diagnostics) body.append(textNode('span','advanced-only',`Focus ${image.diagnostics.focus_variance_of_laplacian.toFixed(2)} · dark ${image.diagnostics.dark_clipped_percent.toFixed(2)}% · highlights ${image.diagnostics.highlight_clipped_percent.toFixed(2)}%`));
    if(!image.decode_success) body.append(textNode('span','',image.decode_error || 'Unreadable image'));
    card.append(body); card.onclick=()=>showImageDetail(image.index); return card;
  }));
}
async function showImageDetail(index) {
  try {
    const value=await request(`/api/audit/image/${index}`), image=value.image, exif=image.exif, diagnostics=image.diagnostics;
    $('detailTitle').textContent=image.filename || 'Image details'; $('detailPath').textContent=image.relative_path;
    $('detailThumbnail').hidden=!image.thumbnail_url; if(image.thumbnail_url) $('detailThumbnail').src=image.thumbnail_url;
    const capture=definitionList([['Dimensions',image.display_dimensions.every(v=>v!=null)?image.display_dimensions.join('×'):'—'],['Format',image.image_format],['Orientation',exif.orientation],['Captured',exif.capture_datetime],['GPS',exif.gps_latitude!=null&&exif.gps_longitude!=null?`${exif.gps_latitude}, ${exif.gps_longitude}${exif.gps_altitude_m!=null?` · ${exif.gps_altitude_m} m`:''}`:'Not recorded']]);
    const camera=definitionList([['Camera',[exif.camera_make,exif.camera_model].filter(Boolean).join(' / ')||'—'],['Camera serial',exif.camera_serial_number],['Lens',[exif.lens_make,exif.lens_model].filter(Boolean).join(' / ')||'—'],['Lens serial',exif.lens_serial],['Focal length',exif.focal_length_mm!=null?`${exif.focal_length_mm} mm`:'—'],['35 mm equivalent',exif.focal_length_35mm_equivalent_mm!=null?`${exif.focal_length_35mm_equivalent_mm} mm`:'—']]);
    const quality=definitionList(diagnostics?[['Focus variance',diagnostics.focus_variance_of_laplacian.toFixed(3)],['Mean luminance',diagnostics.mean_luminance.toFixed(3)],['Dark clipped',`${diagnostics.dark_clipped_percent.toFixed(3)}%`],['Highlights clipped',`${diagnostics.highlight_clipped_percent.toFixed(3)}%`]]:[['Diagnostics','Unavailable']]);
    const grouping=definitionList([['Camera group',image.camera_group],['Confidence',image.camera_group_confidence],['Duplicate group',image.exact_duplicate_group],['Physical aliases',image.physical_aliases.join(', ')||'None'],['Warnings',image.warnings.join(' · ')||'None']]);
    $('detailContent').replaceChildren(textNode('div','',''),textNode('div','',''),textNode('div','',''),textNode('div','','')); const panes=$('detailContent').children; panes[0].append(textNode('h3','','Capture'),capture); panes[1].append(textNode('h3','','Camera and lens'),camera); panes[2].append(textNode('h3','','Advisory diagnostics'),quality); panes[3].append(textNode('h3','','Grouping and issues'),grouping);
    const technical=definitionList([['SHA-256',image.sha256],['Stored dimensions',image.stored_dimensions.every(v=>v!=null)?image.stored_dimensions.join('×'):'—'],['File size',formatFileSize(image.file_size_bytes)],['Mode / channels',`${image.mode || '—'} / ${image.channels ?? '—'}`]]); technical.id='detailTechnical'; $('detailTechnical').replaceWith(technical);
    $('detailAdvisory').textContent=value.advisory_note; $('imageDetail').showModal();
  } catch(error) { showError(error.message); }
}

function resultStat(label, value, technical=false) {
  const item=document.createElement('div'); item.className=technical ? 'result-stat advanced-only' : 'result-stat';
  const name=document.createElement('span'), strong=document.createElement('strong'); name.textContent=label; strong.textContent=value;
  item.append(name,strong); return item;
}
async function loadPreview(preview) {
  if (!cloudViewer) cloudViewer=new window.ReconFramePointCloudViewer($('cloudCanvas'));
  $('viewerMessage').textContent=`Loading ${formatNumber(preview.preview_point_count)} preview points…`;
  await cloudViewer.load(preview); $('viewerMessage').hidden=true;
}
function loadResult(runDirectory, force=false) {
  if (resultLoading) return resultPromise;
  if (resultSignature===runDirectory && !force) return Promise.resolve(resultAvailable);
  resultPromise=fetchResult(runDirectory); return resultPromise;
}
async function fetchResult(runDirectory) {
  resultSignature=runDirectory; resultLoading=true; $('resultMessage').textContent='Validating final point cloud…';
  try {
    const value=await request('/api/result');
    $('resultBadge').textContent=statusText(value.status);
    resultAvailable=Boolean(value.available);
    if (lastStatus) renderSteps(lastStatus);
    if (resultAvailable && autoResult) { autoResult=false; goTo('result'); }
    if (!value.available) {
      $('resultBadge').textContent='Unavailable'; $('resultMessage').textContent=value.message;
      $('resultSummary').replaceChildren(resultStat('Final output','Unavailable'));
      $('cloudBounds').textContent='—'; $('cloudPath').textContent='—'; $('viewerMessage').hidden=false;
      $('viewerMessage').textContent=value.error || value.message; return resultAvailable;
    }
    const cloud=value.cloud, reconstruction=value.reconstruction, runtimes=reconstruction.runtimes_seconds || {};
    $('resultMessage').textContent='Validated standard PLY output ready for use.'; $('resultBadge').textContent='Complete';
    renderRegistrationNotice($('resultRegistrationNotice'), reconstruction.registered_images, reconstruction.total_audited_images);
    $('resultSummary').replaceChildren(
      resultStat('Points',formatNumber(cloud.point_count)),
      resultStat('Photos used',`${formatNumber(reconstruction.registered_images)} / ${formatNumber(reconstruction.total_audited_images)}`),
      resultStat('Quality profile',presetDisplayName(reconstruction.preset?.name)),
      resultStat('Metric scale',({unscaled:'Unscaled (COLMAP units)',metric_estimated:'Estimated from photo GPS (not validated)',metric_validated:'Validated with control distances',metric_conflict:'Conflict — do not measure'})[value.metric?.status] || 'Unscaled (COLMAP units)'),
      resultStat('File size',formatFileSize(cloud.file_size_bytes)),
      resultStat('Preset identifier',presetTechnical(reconstruction.preset),true),
      resultStat('PLY format',cloud.format.replaceAll('_',' '),true), resultStat('Attributes',[cloud.rgb_available?'RGB':null,cloud.normals_available?'normals':null].filter(Boolean).join(' + ') || 'XYZ',true),
      resultStat('Sparse points',formatNumber(reconstruction.sparse_point_count),true),
      resultStat('Mean track length',reconstruction.mean_track_length==null?'—':reconstruction.mean_track_length.toFixed(2),true), resultStat('Reprojection error',reconstruction.mean_reprojection_error==null?'—':`${reconstruction.mean_reprojection_error.toFixed(3)} px`,true),
      resultStat('PatchMatch mode',reconstruction.patchmatch_mode || '—',true),
      resultStat('PatchMatch runtime',formatSeconds(runtimes.patchmatch),true), resultStat('Fusion runtime',formatSeconds(runtimes.fusion),true)
    );
    $('cloudBounds').textContent=`min [${cloud.bounds.min.map(v=>v.toPrecision(6)).join(', ')}]\nmax [${cloud.bounds.max.map(v=>v.toPrecision(6)).join(', ')}]`;
    $('cloudPath').textContent=cloud.path;
    let preview=value.preview;
    if (!preview.available) {
      $('viewerMessage').hidden=false; $('viewerMessage').textContent='Generating deterministic preview…';
      preview=await request('/api/result/preview',{});
    }
    await loadPreview(preview);
    return resultAvailable;
  } catch(error) {
    resultSignature=null; $('resultBadge').textContent='Error'; $('resultMessage').textContent='Result could not be loaded.';
    $('viewerMessage').hidden=false; $('viewerMessage').textContent=error.message;
    if (resultAvailable===null) resultAvailable=false;
    return resultAvailable;
  } finally { resultLoading=false; }
}
async function loadModelReview(runDirectory) {
  if (reviewSignature===runDirectory) return; reviewSignature=runDirectory;
  try {
    sparseReview=await request('/api/sparse');
    $('sparseReviewMessage').textContent=sparseReview.message;
    $('sparseReviewBadge').textContent=sparseReview.selected_model==null?'Paused':'Model selected';
    renderSparseModelCards();
    const initial=inspectedSparseModel && sparseReview.models.some(model=>String(model.model_id)===String(inspectedSparseModel)) ? inspectedSparseModel : sparseReview.models[0]?.model_id;
    if(initial!=null) await inspectSparseModel(String(initial));
    setTimeout(()=>$('modelReview').scrollIntoView({behavior:'smooth',block:'start'}),0);
  } catch(error) { showError(error.message); reviewSignature=null; }
}
function renderSparseModelCards() {
  $('modelChoices').replaceChildren(...sparseReview.models.map(model=>{
    const button=document.createElement('button'); button.type='button';
    button.className=`model-card ${String(model.model_id)===String(inspectedSparseModel)?'inspected':''} ${String(model.model_id)===String(sparseReview.selected_model)?'selected':''}`;
    button.append(textNode('strong','',`Model ${model.model_id}`),textNode('span','',`${model.registered_image_count} / ${sparseReview.input_image_count} images (${model.registration_percent.toFixed(1)}%)`),textNode('small','',`${formatNumber(model.sparse_point_count)} points · ${model.camera_count} cameras · ${model.camera_models.join(', ')}`));
    if(String(model.model_id)===String(sparseReview.selected_model)) button.append(textNode('small','', 'Selected for reconstruction'));
    button.onclick=()=>inspectSparseModel(String(model.model_id)); return button;
  }));
}
function renderSparseImages(images) {
  const filter=$('sparseImageFilter').value;
  $('sparseImages').replaceChildren(...images.filter(image=>filter==='all' || (filter==='registered')===image.registered).map(image=>{
    const item=textNode('div',`sparse-image ${image.registered?'registered':'unregistered'}`,'');
    if(image.thumbnail_url){const thumbnail=document.createElement('img');thumbnail.loading='lazy';thumbnail.src=image.thumbnail_url;thumbnail.alt='';item.append(thumbnail);}
    item.append(textNode('span','',`${image.registered?'Registered':'Not registered'} · ${image.relative_path}`)); return item;
  }));
}
async function inspectSparseModel(modelId) {
  inspectedSparseModel=String(modelId); renderSparseModelCards();
  $('sparseViewerMessage').hidden=false; $('sparseViewerMessage').textContent=`Loading model ${modelId}…`;
  try {
    const detail=await request(`/api/sparse/model/${encodeURIComponent(modelId)}`), model=detail.model;
    $('inspectedModelTitle').textContent=`Inspecting Model ${model.model_id}${detail.selected?' · selected':''}`;
    $('sparseModelSummary').replaceChildren(
      resultStat('Registered images',`${model.registered_image_count} / ${sparseReview.input_image_count} (${model.registration_percent.toFixed(1)}%)`),resultStat('Unregistered',formatNumber(model.unregistered_image_count)),
      resultStat('Sparse points',formatNumber(model.sparse_point_count)),resultStat('Observations',formatNumber(model.total_observations)),
      resultStat('Mean track length',model.mean_track_length.toFixed(2)),resultStat('Reprojection error',`${model.mean_reprojection_error.toFixed(3)} px`),
      resultStat('Cameras',formatNumber(model.camera_count)),resultStat('Camera models',model.camera_models.join(', '))
    );
    $('sparseImages').dataset.model=JSON.stringify(detail.images); renderSparseImages(detail.images);
    $('selectSparseModel').disabled=detail.selection_locked; $('selectSparseModel').dataset.model=model.model_id;
    $('selectSparseModel').textContent=detail.selected?'Selected Model':detail.selection_locked?'Selection already locked':'Select Model for Reconstruction';
    $('sparseSelectionConfirmation').textContent=detail.selected?`Model ${model.model_id} is selected. Continue Reconstruction is now available.`:'Inspection does not select this model.';
    let preview=detail.preview;
    if(!preview.available) preview=await request(`/api/sparse/model/${encodeURIComponent(modelId)}/preview`,{});
    if(!sparseViewer) sparseViewer=new window.ReconFramePointCloudViewer($('sparseCanvas'));
    sparseViewer.setPointSize($('sparsePointSize').value); sparseViewer.setCameraVisibility($('showSparseCameras').checked);
    await sparseViewer.load(preview); $('sparseViewerMessage').hidden=true;
  } catch(error) { $('sparseViewerMessage').hidden=false; $('sparseViewerMessage').textContent=error.message; }
}
async function refresh() {
  try { const status=await request('/api/status'); render(status); continueAutomaticAudit(status); }
  catch (error) {
    // fetch() rejects with a TypeError when the local server cannot be reached at all.
    showError(error instanceof TypeError
      ? 'The local ReconFrame server is not responding. Processing does not continue without it; start ReconFrame again and reopen the reconstruction.'
      : error.message);
  }
}
async function act(path, body) { try { await request(path, body); await refresh(); } catch(error) { showError(error.message); } }
// ---- File and folder setup ----
// Only the desktop app (PyWebView) can show a native folder dialog that returns a real path. In a web browser the
// path is typed or pasted: browsers do not expose absolute local paths, so no browser picker is offered.
const desktopDialog = () => Boolean(window.pywebview?.api?.choose_directory);
function renderDesktopMode() {
  const desktop=desktopDialog();
  document.querySelectorAll('.desktop-only').forEach(element=>{ element.hidden=!desktop; });
  document.querySelectorAll('.browser-only').forEach(element=>{ element.hidden=desktop; });
}
async function chooseDirectory() { return desktopDialog() ? await window.pywebview.api.choose_directory() : null; }
const baseName = path => String(path || '').replace(/[\\/]+$/,'').split(/[\\/]/).pop();
const joinPath = (parent, name) => `${String(parent).replace(/[\\/]+$/,'')}/${name}`;
function showLocationSummary(projectDirectory, error) {
  const element=$('locationSummary'); element.classList.toggle('error', Boolean(error));
  if (error) { element.textContent=error; element.hidden=false; return; }
  if (!projectDirectory) { element.replaceChildren(); element.hidden=true; return; }
  const code=document.createElement('code'); code.append(...pathNodes(projectDirectory));
  element.replaceChildren(document.createTextNode('Audit and reconstruction files will be saved in a new folder: '), code);
  element.hidden=false;
}
function renderRunPath() { const value=$('runPath').value.trim(); $('runPathDisplay').replaceChildren(...(value ? pathNodes(value) : [document.createTextNode('—')])); }
function setRunMessage(message, error) { $('runPathMessage').textContent=message || ''; $('runPathMessage').classList.toggle('error', Boolean(error)); }
function suggestLocations() { return fetchLocations(); }
async function fetchLocations() {
  const images=$('images').value.trim();
  const requestSerial=++locationRequestSerial;
  locations=null; locationsFor=images;
  if (!images) { showLocationSummary(null); return null; }
  try {
    const value=await request('/api/locations/suggest',{image_directory:images});
    if (requestSerial!==locationRequestSerial || $('images').value.trim()!==images) return null;
    locations=value;
    if (!auditPathCustom) $('auditOutput').value=locations.audit_output;
    if (!runPathCustom) $('runPath').value=locations.run_directory;
    renderRunPath(); runPathValid=locations.writable ? null : false; updateStartAvailability(); showLocationSummary(locations.project_directory, locations.writable ? null : locations.message);
    if (locations.writable) clearError();
    return locations;
  } catch(error) {
    if (requestSerial!==locationRequestSerial || $('images').value.trim()!==images) return null;
    showLocationSummary(null, error.message); return null;
  }
}
async function startAutomaticAudit(record) {
  if (automaticAudit!==record || record.state!=='waiting') return;
  record.state='starting'; renderAuditPending('Starting the automatic photo audit…');
  try {
    await request('/api/stage/audit/start',{image_directory:record.source,output_directory:record.output});
    if (automaticAudit===record) { record.state='running'; await refresh(); }
  } catch(error) {
    if (automaticAudit!==record) return;
    // A previous audit may still be winding down after the photo selection changed. Keep the
    // newest selection queued; refresh() starts it as soon as the single job slot is idle.
    if (lastStatus?.active_job) { record.state='waiting'; renderAuditPending('Waiting for the current photo audit to finish…'); return; }
    record.state='failed'; renderAuditProblem({status:'failed',message:error.message});
  }
}
function continueAutomaticAudit(status) {
  const record=automaticAudit;
  if (!record || record.state!=='waiting' || status?.active_job) return;
  startAutomaticAudit(record);
}
async function queueAutomaticAudit(freshLocation=false) {
  const source=$('images').value.trim(), generation=++auditGeneration;
  auditSignature=null; setupUnlocked=false; previewed=false; auditReady=false;
  if (!source) { automaticAudit=null; newAuditActive=false; $('auditResults').hidden=true; showLocationSummary(null); return; }
  // Location suggestion is asynchronous. Do not expose this record to the job-slot refresher as
  // runnable until it has a concrete output path.
  newAuditActive=true; automaticAudit={generation,source,output:null,state:'locating'}; renderAuditPending();
  if (freshLocation) { auditPathCustom=false; locations=null; }
  const value=await suggestLocations();
  if (!automaticAudit || automaticAudit.generation!==generation || $('images').value.trim()!==source) return;
  if (!value || !value.writable) {
    automaticAudit.state='failed'; renderAuditProblem({status:'failed',message:value?.message || 'No safe audit output folder is available.'}); return;
  }
  automaticAudit.output=$('auditOutput').value.trim();
  if (!automaticAudit.output) {
    automaticAudit.state='failed'; renderAuditProblem({status:'failed',message:'No safe audit output folder is available.'}); return;
  }
  automaticAudit.state='waiting';
  continueAutomaticAudit(lastStatus || {active_job:null});
}
async function checkRunPath() {
  renderRunPath();
  const images=$('images').value.trim(), run=$('runPath').value.trim();
  if (!images || !run) { runPathValid=run ? null : false; setRunMessage(run ? '' : 'Choose a results folder.', !run); updateStartAvailability(); return; }
  try {
    const value=await request('/api/locations/check',{run_directory:run,image_directory:images});
    if ($('runPath').value.trim()!==run) return;                 // a newer value is being checked
    runPathValid=value.ok; setRunMessage(value.ok ? '' : value.message, !value.ok);
  } catch(error) { runPathValid=false; setRunMessage(error.message, true); }
  updateStartAvailability();
}
// Start is only offered when no known problem blocks it; the backend still validates everything on create.
function updateStartAvailability() {
  const reasons=[], guard=Nav.jobGuard(lastStatus);
  let pending=false;
  // The COLMAP path is a runtime detail shown in Advanced, but it must be reachable whenever COLMAP is missing.
  $('colmapField').classList.toggle('advanced-only', colmapAvailable!==false && colmapCuda!==false);
  if (guard.busy) reasons.push(guard.message);
  if (startPending) pending=true;
  if (configurationValid===null) pending=true;
  else if (configurationValid===false) reasons.push('Fix the invalid configuration.');
  if (runtimeStatus===null) pending=true;
  else if (runtimeStatus==='blocked') reasons.push('Runtime compatibility checks failed; review the readiness message.');
  if (!$('runPath').value.trim()) reasons.push('Choose a results folder.');
  else if (runPathValid===false) reasons.push('Fix the results folder first.');
  else if (runPathValid!==true) pending=true;
  $('startReconstruction').disabled=pending || reasons.length>0;
  $('startBlocked').textContent=reasons.length ? `Start is unavailable: ${reasons.join(' ')}` : '';
  if (lastStatus) renderSteps(lastStatus);
}
function photoFolderChanged() {
  // Blur fires 'change' again for an unchanged value; only a different folder gets new locations.
  if ($('images').value.trim()===locationsFor) return;
  auditPathCustom=false; runPathCustom=false; $('runPathEditor').hidden=true; setRunMessage(''); queueAutomaticAudit(); }
$('images').addEventListener('change', photoFolderChanged);
$('chooseImages').onclick=async()=>{ const value=await chooseDirectory(); if (value) { $('images').value=value; photoFolderChanged(); } };
$('browseRun').onclick=async()=>{ const value=await chooseDirectory(); if (value) $('openRunPath').value=value; };
$('auditOutput').addEventListener('input', ()=>{ auditPathCustom=true; });
let runPathTimer=null;
$('runPath').addEventListener('input', ()=>{ runPathCustom=true; runPathValid=null; renderRunPath(); updateStartAvailability(); clearTimeout(runPathTimer); runPathTimer=setTimeout(checkRunPath, 400); });
$('runPath').addEventListener('change', checkRunPath);
$('changeRunPath').onclick=async()=>{
  if (desktopDialog()) {
    const parent=await chooseDirectory(); if (!parent) return;
    $('runPath').value=joinPath(parent, baseName(locations?.project_directory) || 'reconframe-run'); runPathCustom=true; await checkRunPath();
  } else { $('runPathEditor').hidden=false; $('runPath').focus(); }
};
window.addEventListener('pywebviewready', renderDesktopMode);
function resetWorkspaceState() {
  setupUnlocked=false; auditSignature=null; resultSignature=null; resultAvailable=null;
  reviewSignature=null; previewed=false; autoResult=false; lastPipelineStatus=null; startPending=false;
  currentConfigurationPreset=null; customWorkingConfiguration=null; customBasePreset=null; customBaseConfiguration=null; $('homeMessage').dataset.kind=''; $('homeMessage').classList.remove('home-error');
  $('registrationNotice').hidden=true; $('resultRegistrationNotice').hidden=true;
  pipelineErrorSignature=undefined; renderPipelineError(null);       // force-hide the previous run's card
  automaticAudit=null; auditGeneration+=1; locationRequestSerial+=1; previewGeneration+=1;
  if ($('logViewer').open) $('logViewer').close(); if ($('inspector').open) $('inspector').close(); clearError(); runPathValid=null; colmapAvailable=null; colmapCuda=null; gpuAvailable=null; runtimeStatus=null; configurationValid=null;
}
$('newReconstruction').onclick=()=>{
  resetWorkspaceState(); mode='new'; newAuditActive=false; auditReady=false; selectedPreset='Balanced'; section='photos';
  ['images','auditOutput','runPath'].forEach(id=>{ $(id).value=''; }); locations=null; locationsFor=null;
  auditPathCustom=false; runPathCustom=false; $('runPathEditor').hidden=true; setRunMessage(''); showLocationSummary(null); renderRunPath();
  $('current').textContent='Choose the photo folder to begin.'; showView('workspace'); refresh();
};
$('openRun').onclick=async()=>{
  try {
    await request('/api/run/open',{run_directory:$('openRunPath').value});
    resetWorkspaceState(); mode='run'; newAuditActive=false; pendingInitial=true; section='reconstruct';
    $('homeMessage').textContent=''; showView('workspace'); await refresh();
  } catch(error) { $('homeMessage').dataset.kind='error'; $('homeMessage').classList.add('home-error'); $('homeMessage').textContent=`Could not open the reconstruction. ${error.message}`; }
};
$('goHome').onclick=()=>showView('home'); $('continueWorkspace').onclick=()=>showView('workspace');
document.querySelectorAll('#steps .step').forEach(button=>{ button.onclick=()=>goTo(button.dataset.section); });
$('viewResult').onclick=()=>goTo('result'); $('frozenContinue').onclick=()=>goTo('reconstruct');
$('startAudit').onclick=()=>queueAutomaticAudit(true);
$('reviewSetup').onclick=async()=>{ try { auditGeneration+=1; auditSignature=null; setupUnlocked=false; previewed=false; await request('/api/audit/open',{audit_path:`${$('auditOutput').value.replace(/\/$/,'')}/audit.json`}); newAuditActive=true; await refresh(); } catch(error) { showError(error.message); } };
$('continueSetup').onclick=async()=>{ setupUnlocked=true; if (lastStatus) renderSteps(lastStatus); await goTo('quality'); };
$('startReconstruction').onclick=async()=>{
  if (startPending || $('startReconstruction').disabled) return;
  startPending=true; updateStartAvailability();
  try {
    if (selectedPreset==='Custom' && currentConfigurationPreset!=='Custom') throw new Error('Wait for the Custom configuration to finish loading.');
    const configuration=selectedPreset==='Custom' ? customConfiguration() : undefined;
    if (configuration) await request('/api/config/validate',{configuration});
    await request('/api/run/create',{image_directory:$('images').value,run_directory:$('runPath').value,preset:selectedPreset,custom_configuration:configuration,runtime_configuration:runtimeConfiguration()});
    mode='run'; newAuditActive=false; resultAvailable=null; lastPipelineStatus=null;
    await request('/api/reconstruction/start',{}); await refresh(); await goTo('reconstruct');
  } catch(error) { showError(error.message); }
  finally { startPending=false; updateStartAvailability(); }
};
$('resumeReconstruction').onclick=()=>act('/api/reconstruction/resume',{}); $('continueReconstruction').onclick=()=>act('/api/reconstruction/resume',{}); $('openOutput').onclick=()=>act('/api/output/open',{});
$('openResultFolder').onclick=()=>act('/api/output/open',{}); $('fitCloud').onclick=()=>cloudViewer?.reset(); $('pointSize').oninput=event=>cloudViewer?.setPointSize(event.target.value);
$('fitSparse').onclick=()=>sparseViewer?.reset(); $('sparsePointSize').oninput=event=>sparseViewer?.setPointSize(event.target.value); $('showSparseCameras').onchange=event=>sparseViewer?.setCameraVisibility(event.target.checked);
$('sparseImageFilter').onchange=()=>{ try { renderSparseImages(JSON.parse($('sparseImages').dataset.model || '[]')); } catch(_error) { $('sparseImages').replaceChildren(); } };
$('selectSparseModel').onclick=async()=>{ try { const modelId=$('selectSparseModel').dataset.model; await request('/api/model/select',{model_id:modelId}); $('sparseSelectionConfirmation').textContent=`Model ${modelId} selected for reconstruction.`; reviewSignature=null; await refresh(); } catch(error) { showError(error.message); } };
$('regeneratePreview').onclick=async()=>{ try { $('viewerMessage').hidden=false; $('viewerMessage').textContent='Regenerating deterministic preview…'; const preview=await request('/api/result/preview',{force:true}); await loadPreview(preview); } catch(error) { $('viewerMessage').hidden=false; $('viewerMessage').textContent=error.message; } };
$('closeImageDetail').onclick=()=>$('imageDetail').close();
$('customizeSettings').onclick=async()=>{
  try { await customizeSelectedPreset(); } catch(error) { showError(error.message); }
};
$('resetSettings').onclick=async()=>{
  try { await resetCustomSettings(); } catch(error) { showError(error.message); }
};
$('advanced').addEventListener('change',async()=>{
  if (selectedPreset!=='Custom' || mode!=='new') return;
  customWorkingConfiguration=customConfiguration(); $('presetStatus').textContent='user defined'; renderPresets();
  try { await preview(); } catch(error) { showError(error.message); }
});
$('colmapExecutable').addEventListener('change',async()=>{ try { await preview(); } catch(error) { showError(error.message); } });
async function initialize() {
  try { const value=await request('/api/presets'); presets=value.presets; renderPresets(); } catch(error) { showError(error.message); }
  let startView='home';
  try {
    // A reload while the local server already holds a run (or an audit) offers to return to it from Home.
    const status=await request('/api/status');
    if (status.run_directory) { mode='run'; pendingInitial=true; }
    else if (status.audit?.available || status.audit?.status==='running') { mode='new'; newAuditActive=true; }
    // A task still running in the local server is shown directly instead of Home.
    if (status.active_job && mode) startView='workspace';
  } catch(_error) { /* refresh() reports connection problems */ }
  renderDesktopMode(); showView(startView); await refresh();
}
initialize(); setInterval(refresh, 750);
