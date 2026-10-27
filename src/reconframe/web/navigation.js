// Pure workspace-navigation rules (no DOM). Loaded by the browser and by the Node-based tests.
(function (root) {
  const SECTIONS = ['photos', 'quality', 'reconstruct', 'result'];

  const hasRun = status => Boolean(status && status.run_directory);
  const pipelineStatus = status => (status && status.pipeline && status.pipeline.status) || 'idle';
  const jobActive = status => Boolean(status && status.active_job);
  const anyStageStarted = status => ((status && status.stages) || [])
    .some(stage => stage.name !== 'audit' && stage.state && stage.state !== 'pending');

  // Which sections may be opened. `context` carries frontend knowledge the status does not:
  //   mode: 'new' (preparing a new reconstruction) | 'run' (an existing or just-created run is open)
  //   auditReady: the audit of the new reconstruction is complete and safe to reconstruct from
  //   resultAvailable: /api/result validated the final cloud (true), refused it (false) or was not asked (null)
  function availability(status, context) {
    const mode = context.mode;
    const run = mode === 'run' && hasRun(status);
    return {
      photos: mode === 'new' || run,
      quality: (mode === 'new' && context.auditReady === true) || run,
      reconstruct: run,
      // A completed pipeline is necessary but not sufficient: the result contract must also validate the cloud.
      result: run && pipelineStatus(status) === 'completed' && context.resultAvailable === true,
    };
  }

  // Initial section when an existing run is opened, from its actual state.
  function initialSection(status, resultAvailable) {
    if (!hasRun(status)) return 'photos';
    const state = pipelineStatus(status);
    if (state === 'completed') return resultAvailable === true ? 'result' : 'reconstruct';
    if (['running', 'failed', 'cancelled', 'review_required'].includes(state) || jobActive(status)) return 'reconstruct';
    if (anyStageStarted(status)) return 'reconstruct';            // e.g. legacy runs with completed stages
    const audit = status.audit || {};
    if (!audit.available) return 'photos';                      // the preparation step that is still open
    return 'quality';                                           // created, never started: frozen settings, then start
  }

  // Keep the requested section if it is allowed, otherwise fall back to the closest allowed earlier section.
  function resolveSection(requested, allowed) {
    if (allowed[requested]) return requested;
    for (let index = SECTIONS.indexOf(requested) - 1; index >= 0; index -= 1) {
      if (allowed[SECTIONS[index]]) return SECTIONS[index];
    }
    return SECTIONS.find(name => allowed[name]) || null;
  }

  // Progress of the current stage, only from counters the backend actually reported for that stage.
  // No overall percentage and no time estimate: stages differ too much in duration for either to be honest.
  function progressView(status) {
    const pipeline = (status && status.pipeline) || {};
    const job = status && status.active_job;
    const stage = pipeline.current_stage || null;
    if (!job) return { kind: 'none', stage };
    const event = job.latest_progress;
    if (event && stage && event.stage === stage && Number.isFinite(event.current)) {
      if (Number.isFinite(event.total) && event.total > 0) {
        const current = Math.max(0, Math.min(event.current, event.total));
        return { kind: 'measured', stage, phase: event.phase || null, current, total: event.total, percent: Math.floor((current * 100) / event.total) };
      }
      return { kind: 'count', stage, phase: event.phase || null, current: event.current };
    }
    return { kind: 'activity', stage };
  }

  function stateLabel(status) {
    const state = pipelineStatus(status);
    if (jobActive(status) || state === 'running') return 'Running';
    return ({
      review_required: 'Waiting for your decision', failed: 'Failed', cancelled: 'Cancelled', completed: 'Completed',
    })[state] || (anyStageStarted(status) ? 'Stopped — can be resumed' : 'Not started');
  }

  // ReconFrame runs one task at a time (JobController); describe the running one for disabled actions.
  function jobGuard(status) {
    const job = status && status.active_job;
    if (!job) return { busy: false, message: null };
    const name = job.stage === 'reconstruction' ? 'A reconstruction' : job.stage === 'audit' ? 'A photo audit' : `The ${String(job.stage).replace(/_/g, ' ')} stage`;
    const next = job.stage === 'audit' ? 'wait for it to finish' : 'wait for it to finish or cancel it in Reconstruct';
    return { busy: true, message: `${name} is running. ReconFrame runs one task at a time; ${next}.` };
  }

  function formatDuration(seconds) {
    if (!Number.isFinite(seconds) || seconds < 0) return '—';
    const total = Math.floor(seconds), hours = Math.floor(total / 3600), minutes = Math.floor((total % 3600) / 60), rest = total % 60;
    if (hours) return `${hours} h ${String(minutes).padStart(2, '0')} min`;
    if (minutes) return `${minutes} min ${String(rest).padStart(2, '0')} s`;
    return `${rest} s`;
  }

  const api = { SECTIONS, availability, initialSection, resolveSection, progressView, stateLabel, jobGuard, formatDuration };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.ReconFrameNavigation = api;
})(typeof window !== 'undefined' ? window : globalThis);
