/** 秒表用的时长格式：跑动时保留 1 位小数，超过 1 分钟换成 m/s，避免数字跳动太碎。 */
export function fmtElapsed(seconds) {
  // Number(null) === 0，空值必须先拦掉，否则「未开始」会显示成 0.0s
  if (seconds === null || seconds === undefined || seconds === '') return '—';
  const value = Number(seconds);
  if (!Number.isFinite(value) || value < 0) return '—';
  if (value < 60) return value.toFixed(1) + 's';
  const minutes = Math.floor(value / 60);
  const rest = Math.floor(value % 60);
  return minutes + 'm' + String(rest).padStart(2, '0') + 's';
}

/** 根据起止时间算秒数；没有结束时间就一直算到「现在」。 */
export function elapsedSince(startIso, endIso) {
  if (!startIso) return null;
  const start = Date.parse(startIso);
  if (Number.isNaN(start)) return null;
  const end = endIso ? Date.parse(endIso) : Date.now();
  if (Number.isNaN(end)) return null;
  return Math.max(0, (end - start) / 1000);
}

/**
 * 计时节点：带 data-clock-since/until，由页面上的 ticker 每 200ms 刷新文本。
 * 没有开始时间的步骤返回「—」，已结束的返回固定值（不进入 ticker）。
 */
function escAttr(v) {
  return String(v || '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

export function clockSpan(startIso, endIso, extraClass = '') {
  const cls = 'clock' + (extraClass ? ' ' + escAttr(extraClass) : '');
  const seconds = elapsedSince(startIso, endIso);
  if (seconds === null) return '<span class="' + cls + '">—</span>';
  if (endIso) return '<span class="' + cls + '">' + fmtElapsed(seconds) + '</span>';
  return '<span class="' + cls + ' is-live" data-clock-since="' + escAttr(startIso) + '">' +
    fmtElapsed(seconds) + '</span>';
}

export function summarizeRun(run, events) {  const steps = new Map((run.steps || []).map(step => [step.id, { ...step }]));
  const terminal = new Set(['succeeded', 'cached', 'skipped', 'failed', 'cancelled', 'blocked']);
  if (run.live) {
    for (const event of events) {
      const step = steps.get(event.step_id);
      const status = event.type === 'step.finished' ? event.status : event.type?.slice(5);
      if (step && event.type?.startsWith('step.') && (status === 'started' || status === 'running' || terminal.has(status))) {
        if (terminal.has(step.status)) continue;
        step.status = status === 'started' ? 'running' : status;
      }
    }
  }
  const items = [...steps.values()];
  return {
    total: items.length,
    done: items.filter(step => terminal.has(step.status)).length,
    active: items.filter(step => step.status === 'running'),
    errors: items.filter(step => step.status === 'failed'),
    cached: items.filter(step => step.status === 'cached').length,
  };
}

export function renderRunProgress(run, events, escape) {
  const { total, done, active, errors, cached } = summarizeRun(run, events);
  const activeText = active.map(step => step.name || step.id).join('、');
  const issueText = errors.map(step => step.name || step.id).join('、');
  return '<div class="progress-top"><b>执行进度</b><span class="mono">' + done + ' / ' + total + ' 步</span></div>' +
    '<progress max="' + (total || 1) + '" value="' + done + '" aria-label="已完成步骤"></progress>' +
    '<div class="progress-meta">' +
    (activeText ? '<span><i class="dot s-running"></i> 执行中 · ' + escape(activeText) + '</span>' : '') +
    (issueText ? '<span class="run-issue">失败 · ' + escape(issueText) + '</span>' : '') +
    (cached ? '<span>复用缓存 ' + cached + ' 步</span>' : '') +
    (!activeText && !issueText && !cached ? '<span>' + (run.live ? '等待步骤开始' : '本次运行已结束') + '</span>' : '') +
    '</div>';
}
