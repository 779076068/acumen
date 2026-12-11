/** 运行结果面板：把训练/评估的关键指标与图表单独拎出来，不用在步骤列表里翻。 */

/** 指标展示配置：key -> [标题, 格式化] */
const METRIC_META = {
  mAP50: ['mAP50', (v) => Number(v).toFixed(4)],
  mAP50_95: ['mAP50-95', (v) => Number(v).toFixed(4)],
  precision: ['精确率', (v) => Number(v).toFixed(3)],
  recall: ['召回率', (v) => Number(v).toFixed(3)],
  f1: ['F1', (v) => Number(v).toFixed(3)],
  best_ap: ['最佳 AP', (v) => Number(v).toFixed(4)],
  epochs: ['训练轮次', (v) => String(Math.round(Number(v)))],
  duration_s: ['耗时', (v) => (Number(v) < 0.05 ? '—'
    : Number(v) < 60 ? Number(v).toFixed(1) + 's'
      : Math.floor(Number(v) / 60) + 'm' + String(Math.floor(Number(v) % 60)).padStart(2, '0') + 's')],
  images: ['图片数', (v) => String(Math.round(Number(v)))],
  gt_boxes: ['真值框', (v) => String(Math.round(Number(v)))],
  pred_boxes: ['预测框', (v) => String(Math.round(Number(v)))],
};

/** 各步自己的计数类指标（split 的 train/val、导出的大小…）也要能看懂 */
const EXTRA_LABELS = {
  train: '训练集',
  val: '验证集',
  test: '测试集',
  boxes: '标注框',
  files: '文件数',
  classes: '类别数',
  size: '体积',
  count: '数量',
  matched: '配对成功',
  missing: '缺失',
};

/** 图表排序：先看结论，再看细节。 */
const PLOT_ORDER = ['训练曲线', '混淆矩阵', 'PR 曲线', '逐类 mAP50', '混淆矩阵（归一化）'];

const STATUS_TEXT = {
  succeeded: '成功', failed: '失败', running: '执行中', cached: '复用缓存',
  partial: '部分成功', pending: '等待', cancelled: '已取消', skipped: '跳过', blocked: '阻塞',
};

function plotRank(label) {
  const idx = PLOT_ORDER.indexOf(label);
  return idx < 0 ? PLOT_ORDER.length : idx;
}

/** 从步骤里汇总出要展示的指标（去重、跳过 0 值噪音）。 */
export function collectMetrics(run) {
  const steps = (run && run.steps) || [];
  const merged = new Map();
  for (const step of steps) {
    const metrics = step.metrics || {};
    for (const [key, value] of Object.entries(metrics)) {
      if (!(key in METRIC_META)) continue;
      const num = Number(value);
      if (!Number.isFinite(num)) continue;
      // mock 标记、0 值之类的不值得占位
      if (key === 'mock') continue;
      if (num === 0 && key !== 'mAP50' && key !== 'mAP50_95') continue;
      if (!merged.has(key)) merged.set(key, num);
    }
  }
  return [...merged.entries()].map(([key, value]) => {
    const [label, fmt] = METRIC_META[key];
    return { key, label, value, text: fmt(value) };
  }).filter((m) => m.text !== '—');
}

/** 挑出可视化图（训练曲线、混淆矩阵、PR 曲线…）。 */
export function collectPlots(artifacts) {
  const plots = (artifacts || []).filter(
    (a) => a && a.is_image && a.exists && a.url && (a.meta?.role === 'plot' || a.kind === 'image'),
  );
  return plots
    .map((a) => ({
      url: a.url,
      download: a.download_url || a.url,
      label: a.meta?.label || String(a.path || '').split('/').pop(),
      path: a.path,
      stepId: a.step_id,
    }))
    .sort((a, b) => plotRank(a.label) - plotRank(b.label) || a.label.localeCompare(b.label));
}

/** 把一步的 metrics 变成 [标签, 值] 列表：认识的用中文，不认识的按原 key 展示。 */
export function stepMetricList(step) {
  const metrics = (step && step.metrics) || {};
  const out = [];
  for (const [key, raw] of Object.entries(metrics)) {
    if (key === 'mock') continue;
    const num = Number(raw);
    if (!Number.isFinite(num)) continue;
    if (key in METRIC_META) {
      const [label, fmt] = METRIC_META[key];
      const text = fmt(num);
      if (text !== '—') out.push([label, text]);
      continue;
    }
    const label = EXTRA_LABELS[key] || key;
    out.push([label, Number.isInteger(num) ? String(num) : num.toFixed(3)]);
  }
  return out;
}

function fmtSize(bytes) {
  const n = Number(bytes) || 0;
  if (n < 1024) return n + ' B';
  if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KB';
  if (n < 1024 * 1024 * 1024) return (n / 1024 / 1024).toFixed(1) + ' MB';
  return (n / 1024 / 1024 / 1024).toFixed(2) + ' GB';
}

function metricCards(metrics, escape) {
  if (!metrics.length) return '';
  return '<div class="result-metrics">' + metrics.map((m) =>
    '<div class="result-metric"><b>' + escape(m.text) + '</b><span>' + escape(m.label) + '</span></div>',
  ).join('') + '</div>';
}

function plotGrid(plots, escape) {
  if (!plots.length) return '';
  return '<div class="result-plots">' + plots.map((p) =>
    '<figure class="result-plot">' +
      '<button type="button" class="art-thumb" data-action="preview" data-url="' + escape(p.url) +
        '" data-caption="' + escape(p.label) + '">' +
        '<img loading="lazy" src="' + escape(p.url) + '" alt="' + escape(p.label) + '"></button>' +
      '<figcaption><span class="art-name">' + escape(p.label) + '</span>' +
        '<a class="btn ghost tiny" href="' + escape(p.download) + '">下载</a></figcaption>' +
    '</figure>').join('') + '</div>';
}

/** 单个步骤的结果卡片：状态、耗时、数字、产物、提示。 */
export function stepCard(step, artifacts, escape) {
  const status = String(step.status || '');
  const name = step.name || step.id || '未命名步骤';
  const nums = stepMetricList(step);
  const own = (artifacts || []).filter((a) => String(a.step_id || '') === String(step.id || ''));

  const dotCls = status === 'succeeded' ? 'ok' : status === 'cached' ? 'cache' : status === 'failed' ? 'fail' : 'warn';
  const badgeCls = status === 'succeeded' ? 'ok' : status === 'cached' ? 'info' : status === 'failed' ? 'warn' : '';
  const head = '<div class="step-result-head">' +
    '<span class="dot ' + escape(dotCls) + '"></span>' +
    '<b>' + escape(name) + '</b>' +
    (step.skill ? '<span class="badge">' + escape(step.skill) + '</span>' : '') +
    '<span class="spacer"></span>' +
    '<span class="badge ' + badgeCls + '">' +
      escape(STATUS_TEXT[status] || status) + '</span>' +
    (step.duration_s ? '<span class="muted small">' + escape(METRIC_META.duration_s[1](Number(step.duration_s))) + '</span>' : '') +
    '</div>';

  const numsHtml = nums.length
    ? '<div class="step-nums">' + nums.map(([label, text]) =>
        '<span><b>' + escape(text) + '</b> ' + escape(label) + '</span>').join('') + '</div>'
    : '';

  const filesHtml = own.length
    ? '<ul class="step-files">' + own.map((a) => {
        const base = String(a.path || '').split('/').pop() || '(无文件名)';
        const thumb = a.is_image && a.exists && a.url
          ? '<button type="button" class="art-thumb tiny" data-action="preview" data-url="' + escape(a.url) +
            '" data-caption="' + escape(base) + '"><img loading="lazy" src="' + escape(a.url) + '" alt=""></button>'
          : '';
        return '<li class="step-file">' + thumb +
          '<span class="chip">' + escape(a.kind || 'file') + '</span>' +
          '<span class="name">' + escape(base) + '</span>' +
          '<span class="size">' + escape(fmtSize(a.size)) + '</span>' +
          (a.exists && a.download_url
            ? '<a class="btn ghost tiny" href="' + escape(a.download_url) + '">下载</a>'
            : '<span class="muted small">已缺失</span>') +
          '</li>';
      }).join('') + '</ul>'
    : '<div class="muted small">这一步没有产出文件</div>';

  const msg = step.message ? '<div class="step-message">' + escape(step.message) + '</div>' : '';
  const warns = (step.warnings || []).length
    ? '<ul class="step-warns">' + step.warnings.map((w) => '<li>⚠ ' + escape(w) + '</li>').join('') + '</ul>'
    : '';
  const err = step.error
    ? '<div class="step-error">' + escape(String(step.error).split('\n').slice(0, 6).join('\n')) + '</div>'
    : '';

  return '<section class="step-result">' + head + numsHtml + msg + filesHtml + warns + err + '</section>';
}

/** 步骤耗时瀑布：按耗时占比切一条横条，一眼看出「时间花在哪儿」。
 *  失败/跳过用不同颜色，hover 出步骤名与耗时。 */
function stepWaterfall(steps, escape) {
  const timed = steps.filter((s) => Number(s.duration_s) > 0);
  if (timed.length < 2) return '';
  const total = timed.reduce((sum, s) => sum + Number(s.duration_s), 0);
  const cls = (s) => (s.status === 'failed' ? ' is-fail'
    : s.status === 'cached' ? ' is-cache'
    : s.status === 'running' || s.status === 'pending' ? ' is-run'
    : s.status === 'skipped' || s.status === 'cancelled' ? ' is-skip' : '');
  const bars = steps.map((s) => {
    const dur = Math.max(Number(s.duration_s) || 0, 0);
    // 没耗时的步骤也占 1 份，避免整条消失
    const share = dur > 0 ? dur : 0.001;
    const pct = dur > 0 ? Math.round((dur / total) * 100) : 0;
    const label = (s.name || s.id || '步骤') + ' · ' + METRIC_META.duration_s[1](dur) + '（' + pct + '%）';
    return '<i class="' + cls(s).trim() + '" style="flex:' + share.toFixed(4) + ' 1 0" title="' + escape(label) + '"></i>';
  }).join('');
  const slowest = timed.reduce((a, b) => (Number(b.duration_s) > Number(a.duration_s) ? b : a));
  return '<div class="step-waterfall" role="img" aria-label="各步骤耗时占比">' + bars + '</div>' +
    '<div class="waterfall-legend">' +
      '<span><i></i>成功</span>' +
      (steps.some((s) => s.status === 'cached') ? '<span><i class="is-cache"></i>复用缓存</span>' : '') +
      (steps.some((s) => s.status === 'failed') ? '<span><i class="is-fail"></i>失败</span>' : '') +
      '<span><i class="is-skip"></i>跳过 / 未计时</span>' +
      '<span class="spacer"></span>' +
      '<span>最慢：' + escape(slowest.name || slowest.id || '') + ' · ' +
        escape(METRIC_META.duration_s[1](Number(slowest.duration_s))) + '</span>' +
      '<span>合计 ' + escape(METRIC_META.duration_s[1](total)) + '</span>' +
    '</div>';
}

/** 质量门禁的报警：步骤警告里带「门禁未通过」就单独顶一条红色横幅。 */
export function collectGateAlerts(steps) {
  const alerts = [];
  for (const step of steps || []) {
    for (const w of step.warnings || []) {
      if (String(w).includes('质量门禁未通过')) {
        alerts.push({ step: step.name || step.id || '', text: String(w).replace(/^⚠\s*/, '') });
      }
    }
  }
  return alerts;
}

/**
 * 渲染「结果」面板。
 * @param {object} run 运行详情
 * @param {Array} artifacts 产物列表
 * @param {Function} escape HTML 转义
 */
export function renderRunResults(run, artifacts, escape) {
  const metrics = collectMetrics(run);
  const plots = collectPlots(artifacts);
  const steps = (run?.steps || []);
  const failed = steps.filter((s) => s.status === 'failed');
  const gates = collectGateAlerts(steps);

  if (!metrics.length && !plots.length && !steps.length) {
    return '<div class="empty small">这次运行还没有可展示的结果。' +
      '<br>训练与评估会产生指标和图表（训练曲线、混淆矩阵、PR 曲线），跑完会出现在这里。</div>';
  }

  const parts = [];
  if (gates.length) {
    parts.push('<div class="gate-alert"><b>⚠ 质量门禁未通过</b>' +
      gates.map((g) => '<span>' + (g.step ? escape(g.step) + '：' : '') + escape(g.text) + '</span>').join('') +
      '</div>');
  }
  if (failed.length) {
    parts.push('<div class="warn-line">⚠ 有 ' + failed.length + ' 个步骤失败：' +
      escape(failed.map((s) => s.name || s.id).join('、')) + '，下面的数字可能不完整</div>');
  }
  if (metrics.length) {
    parts.push('<div class="panel-head"><h3>关键指标</h3></div>');
    parts.push(metricCards(metrics, escape));
  }
  if (plots.length) {
    parts.push('<div class="panel-head"><h3>可视化</h3><span class="spacer"></span>' +
      '<span class="muted small">' + plots.length + ' 张</span></div>');
    parts.push(plotGrid(plots, escape));
  }
  if (steps.length) {
    parts.push('<div class="panel-head"><h3>各步骤结果</h3><span class="spacer"></span>' +
      '<span class="muted small">' + steps.length + ' 步</span></div>');
    parts.push(stepWaterfall(steps, escape));
    parts.push('<div class="step-results">' +
      steps.map((s) => stepCard(s, artifacts, escape)).join('') + '</div>');
  }
  return parts.join('');
}

/** 渲染两次运行的指标、参数与步骤耗时对比表。 */
export function renderRunCompare(a, b, escape) {
  if (!a || !b) return '<div class="empty small">请选择两次运行进行对比。</div>';
  const ma = new Map(collectMetrics(a).map((m) => [m.key, m]));
  const mb = new Map(collectMetrics(b).map((m) => [m.key, m]));
  const mKeys = [...new Set([...ma.keys(), ...mb.keys()])];
  const metricRows = mKeys.map((key) => {
    const left = ma.get(key);
    const right = mb.get(key);
    const label = (left || right).label;
    let deltaHtml = '<span class="muted">—</span>';
    if (left && right && Number.isFinite(left.value) && Number.isFinite(right.value)) {
      const diff = right.value - left.value;
      const lowerBetter = key === 'duration_s';
      const cls = Math.abs(diff) < 1e-6 ? 'muted'
        : ((diff > 0 && !lowerBetter) || (diff < 0 && lowerBetter) ? 'delta-up' : 'delta-down');
      const sign = diff > 0 ? '+' : '';
      const fmtDiff = key === 'duration_s' ? sign + diff.toFixed(1) + 's'
        : (Math.abs(diff) < 1 ? sign + diff.toFixed(4) : sign + diff.toFixed(2));
      deltaHtml = '<span class="mono ' + cls + '">' + escape(fmtDiff) + '</span>';
    }
    return '<tr><td><b>' + escape(label) + '</b></td>' +
      '<td class="mono">' + escape(left ? left.text : '—') + '</td>' +
      '<td class="mono">' + escape(right ? right.text : '—') + '</td>' +
      '<td>' + deltaHtml + '</td></tr>';
  }).join('');

  const pa = a.params || {};
  const pb = b.params || {};
  const pKeys = [...new Set([...Object.keys(pa), ...Object.keys(pb)])].sort();
  const paramRows = pKeys.map((k) => {
    const va = k in pa ? JSON.stringify(pa[k]) : '—';
    const vb = k in pb ? JSON.stringify(pb[k]) : '—';
    const diff = va !== vb;
    return '<tr class="' + (diff ? 'is-diff' : '') + '"><td class="mono">' + escape(k) + '</td>' +
      '<td class="mono tiny">' + escape(va) + '</td><td class="mono tiny">' + escape(vb) + '</td></tr>';
  }).join('');

  const sa = new Map((a.steps || []).map((s) => [s.id, s]));
  const sb = new Map((b.steps || []).map((s) => [s.id, s]));
  const sKeys = [...new Set([...sa.keys(), ...sb.keys()])];
  const stepRows = sKeys.map((sid) => {
    const x = sa.get(sid);
    const y = sb.get(sid);
    return '<tr><td class="mono"><b>' + escape(sid) + '</b></td>' +
      '<td>' + (x ? escape((STATUS_TEXT[x.status] || x.status) + ' · ' + METRIC_META.duration_s[1](Number(x.duration_s || 0))) : '—') + '</td>' +
      '<td>' + (y ? escape((STATUS_TEXT[y.status] || y.status) + ' · ' + METRIC_META.duration_s[1](Number(y.duration_s || 0))) : '—') + '</td></tr>';
  }).join('');

  return '<div class="compare-wrap">' +
    '<div class="compare-heads">' +
      '<div class="compare-head"><span>基准 A</span><b>' + escape(a.workflow || a.run_id) + '</b><code class="tiny">' + escape(a.run_id) + '</code></div>' +
      '<div class="compare-head"><span>对比 B</span><b>' + escape(b.workflow || b.run_id) + '</b><code class="tiny">' + escape(b.run_id) + '</code></div>' +
    '</div>' +
    '<h4>关键指标对比（B − A）</h4>' +
    (metricRows
      ? '<div class="table-scroll"><table class="table"><thead><tr><th>指标</th><th>A</th><th>B</th><th>变化</th></tr></thead><tbody>' + metricRows + '</tbody></table></div>'
      : '<div class="muted small">两次运行均无数值型评估/训练指标</div>') +
    '<h4>参数差异</h4>' +
    (paramRows
      ? '<div class="table-scroll"><table class="table"><thead><tr><th>参数</th><th>A</th><th>B</th></tr></thead><tbody>' + paramRows + '</tbody></table></div>'
      : '<div class="muted small">无参数</div>') +
    '<h4>步骤耗时对比</h4>' +
    (stepRows
      ? '<div class="table-scroll"><table class="table"><thead><tr><th>步骤</th><th>A</th><th>B</th></tr></thead><tbody>' + stepRows + '</tbody></table></div>'
      : '') +
  '</div>';
}
