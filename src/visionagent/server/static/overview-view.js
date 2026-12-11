import { esc, icon, fmtTime, fmtDur, fmtSize, relativeTime } from './ui-kit.js?v=0.9.0';

const CATEGORY_LABELS = {
  dataset: '数据集', label: '标签', autolabel: '自动标注', viz: '可视化',
  train: '训练', model: '模型', export: '导出', convert: '转换', eval: '评估',
  log: '日志', agent: 'Agent', core: '内核', misc: '其他',
};
const CATEGORY_ORDER = ['dataset', 'label', 'autolabel', 'viz', 'train', 'model', 'export', 'convert', 'eval', 'log', 'agent', 'core', 'misc'];

function statusText(status) {
  return ({ pending: '等待中', running: '执行中', succeeded: '成功', failed: '失败', cancelled: '已取消', partial: '部分成功' })[status] || status || '未知';
}

function statusBadge(status) {
  return `<span class="badge ${esc(status || 'pending')}">${esc(statusText(status))}</span>`;
}

export function statCard(label, value, sub, iconName, tone = '', valueHtml = '') {
  return `<article class="stat${tone ? ' ' + esc(tone) : ''}">
    <div class="stat-top"><span class="stat-label">${esc(label)}</span><span class="stat-icon">${icon(iconName)}</span></div>
    <div class="stat-value">${valueHtml || esc(value)}</div>
    <div class="stat-sub">${esc(sub)}</div>
  </article>`;
}

export function overviewErrorBanner(errors) {
  const shown = errors.slice(0, 4);
  return `<section class="panel error-panel overview-error">
    <div class="panel-head"><span class="panel-title-icon">${icon('alert')}</span><h3>${errors.length} 项数据加载异常</h3>
    <span class="spacer"></span><button type="button" class="btn ghost small" data-action="goto" data-view="skills">检查技能 ${icon('arrowRight')}</button></div>
    <div class="error-list">${shown.map((error) => `<div><b class="mono">${esc(error.package)}</b><span class="muted">${esc(error.error)}</span></div>`).join('')}</div>
  </section>`;
}

export function capabilityPanel(skills) {
  if (!skills?.length) return '';
  const counts = {};
  skills.forEach((skill) => {
    const key = skill.category || 'misc';
    counts[key] = (counts[key] || 0) + 1;
  });
  const keys = CATEGORY_ORDER.filter((key) => counts[key]);
  const max = Math.max(...keys.map((key) => counts[key]));
  const strip = keys.map((key, idx) => {
    const count = counts[key];
    const label = CATEGORY_LABELS[key] || key;
    const alpha = Math.max(22, Math.round((count / max) * 88));
    return `<i style="flex:${count} 1 0;--seg-alpha:${alpha}%" data-idx="${idx}" title="${esc(label)} · ${count} 个（占 ${Math.round((count / skills.length) * 100)}%）"></i>`;
  }).join('');
  const cells = keys.map((key) => {
    const count = counts[key];
    const percentage = Math.max(8, Math.round((count / skills.length) * 100));
    const heat = Math.round((count / max) * 20);
    return `<button type="button" class="cap-item" data-action="goto" data-view="skills" style="--cap-heat:${heat}" title="查看${esc(CATEGORY_LABELS[key] || key)}类技能">
      <span class="cap-name">${esc(CATEGORY_LABELS[key] || key)}</span><span class="cap-count">${count}</span>
      <span class="cap-bar"><i style="width:${percentage}%"></i></span>
    </button>`;
  }).join('');
  return `<section class="panel cap-panel"><div class="panel-head"><div><span class="section-kicker">CAPABILITIES</span><h3>能力分布</h3></div><span class="spacer"></span>
    <span class="muted small">${skills.length} 项技能</span><button type="button" class="btn ghost tiny" data-action="goto" data-view="skills">全部 ${icon('arrowRight')}</button></div>
    <div class="cap-strip" role="img" aria-label="各类能力占比">${strip}</div>
    <div class="cap-grid">${cells}</div></section>`;
}

export function overviewGalleryPanel() {
  return `<section class="panel gallery-panel"><div class="panel-head"><div><span class="section-kicker">LATEST OUTPUT</span><h3>最近视觉产物</h3></div><span class="spacer"></span>
    <span class="muted small">最近一次成功运行</span><button type="button" class="btn ghost tiny" data-action="goto" data-view="runs">全部产物 ${icon('arrowRight')}</button></div>
    <div id="ov-gallery" class="gallery small"><div class="skeleton gallery-skeleton"></div></div></section>`;
}

function recentRunsPanel(runs) {
  const maxDuration = Math.max(1, ...runs.map((run) => Number(run.duration_s) || 0));
  const rows = runs.map((run) => {
    const duration = Number(run.duration_s) || 0;
    const ratio = duration > 0 ? Math.max(4, Math.round((duration / maxDuration) * 100)) : 0;
    return `<tr class="recent-row" data-action="run-open" data-id="${esc(run.run_id)}" tabindex="0" role="button" aria-label="打开运行 ${esc(run.workflow || run.run_id)}">
    <td><div class="run-name-cell"><span class="run-type-icon">${icon('workflow')}</span><div><b>${esc(run.workflow || '未知工作流')}</b><span class="mono">${esc(run.run_id)}</span></div></div></td>
    <td class="nowrap">${statusBadge(run.status)}</td>
    <td class="nowrap"><span title="${esc(fmtTime(run.started_at))}">${esc(relativeTime(run.started_at))}</span></td>
    <td class="nowrap mono"><span class="dur-cell" title="耗时 ${esc(fmtDur(run.duration_s))}"><i style="width:${ratio}%"></i><b>${esc(fmtDur(run.duration_s))}</b></span></td>
    <td class="row-arrow">${icon('chevronRight')}</td>
  </tr>`;
  }).join('');
  return `<section class="panel recent-panel"><div class="panel-head"><div><span class="section-kicker">ACTIVITY</span><h3>最近运行记录</h3></div><span class="spacer"></span>
    <button type="button" class="btn ghost tiny" data-action="goto" data-view="runs">查看全部 ${icon('arrowRight')}</button></div>
    ${runs.length ? `<div class="table-scroll"><table class="table recent-table"><thead><tr><th>工作流 / RUN ID</th><th>状态</th><th>开始</th><th>耗时</th><th><span class="sr-only">打开</span></th></tr></thead><tbody>${rows}</tbody></table></div>` : `<div class="empty"><div class="empty-icon">${icon('activity')}</div><b>还没有运行记录</b><span>选择一个工作流，开始第一次可审计的视觉任务。</span><button type="button" class="btn small" data-action="goto" data-view="workflows">${icon('play')} 浏览工作流</button></div>`}
  </section>`;
}

function quickStartPanel() {
  const actions = [
    ['data', 'database', '01', '准备数据', '上传或检查素材'],
    ['workflows', 'workflow', '02', '编排运行', '执行 DAG 流程'],
    ['runs', 'report', '03', '验收交付', '查看报告与产物'],
  ];
  return `<section class="panel quick-panel"><div class="panel-head"><div><span class="section-kicker">WORKFLOW</span><h3>三步生产闭环</h3></div></div>
    <div class="quick-list">${actions.map(([view, iconName, number, title, text]) => `<button type="button" class="quick-item" data-action="goto" data-view="${view}">
      <span class="quick-top"><span class="quick-number">${number}</span><span class="quick-icon">${icon(iconName)}</span></span>
      <b>${title}</b><small>${text}</small>
    </button>`).join('')}</div></section>`;
}

function providerPanel(providers, defaultProvider, runsDir) {
  const visible = providers.slice(0, 3);
  return `<section class="panel system-panel"><div class="panel-head"><div><span class="section-kicker">RUNTIME</span><h3>运行环境</h3></div><span class="spacer"></span><span class="live-label"><i></i> 在线</span></div>
    <div class="provider-summary">${visible.length ? visible.map((provider) => `<div class="provider-row">
      <span class="provider-symbol">${icon(provider.kind === 'mock' ? 'terminal' : 'model')}</span><div><b>${esc(provider.name)}${provider.default ? '<span class="badge">默认</span>' : ''}</b><span class="mono">${esc(provider.model || provider.kind)}</span></div>
      ${provider.kind === 'mock' ? '<span class="badge">离线</span>' : provider.has_key ? '<span class="badge ok">就绪</span>' : '<span class="badge warn">待配</span>'}
    </div>`).join('') : '<p class="muted small">未配置 Provider，将使用 mock 离线能力。</p>'}</div>
    <div class="system-path"><span>${icon('folder')} 运行目录</span><button type="button" class="path-copy" data-action="copy" data-text="${esc(runsDir)}" title="复制运行目录"><code>${esc(runsDir)}</code>${icon('copy')}</button></div>
    <button type="button" class="btn ghost small system-settings" data-action="goto" data-view="settings" data-param="models">管理模型与 API ${icon('arrowRight')}</button>
    <span class="sr-only">默认 Provider：${esc(defaultProvider || 'mock')}</span>
  </section>`;
}

export function overviewTemplate({ project, health, skills, workflows, runs, providers, defaultProvider, errors }) {
  const valid = workflows.filter((workflow) => workflow.valid).length;
  const active = runs.filter((run) => ['running', 'pending'].includes(run.status)).length;
  const missing = skills.filter((skill) => skill.available === false).length;
  const successful = runs.filter((run) => run.status === 'succeeded').length;
  return `${errors.length ? overviewErrorBanner(errors) : ''}
    <div class="bento-overview">
      <div class="bento-row-hero">
        <section class="hero">
          <div class="hero-copy">
            <div class="hero-top-row">
              <div class="eyebrow"><span class="eyebrow-dot"></span> WORKSPACE <code>${esc(project?.id || 'LOCAL')}</code></div>
              <div class="hero-footnote"><span>${icon('shield')} 物理隔离</span><span>${icon('scan')} 全链路审计</span><span>v${esc(health.version)}</span></div>
            </div>
            <h1>${esc(project?.name || '视觉智能工作台')}</h1>
            <p>${esc(project?.description || '把数据准备、自动标注、模型训练与质量验收，编排为可复现的 DAG 视觉流水线。')}</p>
            <div class="hero-actions">
              <button type="button" class="btn primary" data-action="goto" data-view="workflows">${icon('play')} 运行工作流</button>
              <button type="button" class="btn" data-action="goto" data-view="data">${icon('database')} 数据与模型</button>
              <button type="button" class="btn ghost" data-action="annotate-open">${icon('scan')} 进入标注</button>
              <button type="button" class="btn ghost" data-action="goto" data-view="runs">运行监控 ${icon('arrowRight')}</button>
            </div>
            <div class="stat-grid hero-metrics">
              ${statCard('Skill 能力', health.skills, missing ? `${missing} 个缺依赖` : '全部依赖就绪', 'layers')}
              ${statCard('可用工作流', `${valid} / ${workflows.length}`, '通过编译校验', 'workflow')}
              ${statCard('最近运行', runs.length, `${successful} 成功 · ${active} 进行中`, 'activity')}
              ${statCard('系统状态', errors.length ? `${errors.length} 异常` : '正常', errors.length ? '请检查异常详情' : `${skills.length} 项能力在线`, errors.length ? 'alert' : 'shield', errors.length ? 'danger' : '')}
            </div>
          </div>
        </section>
        <aside class="hero-visual" aria-hidden="true">
          <div class="visual-label"><span>OPTICAL RETICLE · 640×480</span><span class="visual-live"><i></i> READY</span></div>
          <div class="hero-hud">
            <svg class="hud-svg" viewBox="0 0 380 146" fill="none" xmlns="http://www.w3.org/2000/svg">
              <defs>
                <linearGradient id="hud-trail" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0" stop-color="#C8102E" stop-opacity="0"/>
                  <stop offset="1" stop-color="#C8102E" stop-opacity=".18"/>
                </linearGradient>
                <linearGradient id="hud-beam" x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0" stop-color="#C8102E" stop-opacity="0"/>
                  <stop offset=".28" stop-color="#C8102E" stop-opacity=".95"/>
                  <stop offset=".72" stop-color="#C8102E" stop-opacity=".95"/>
                  <stop offset="1" stop-color="#C8102E" stop-opacity="0"/>
                </linearGradient>
              </defs>
              <rect x=".5" y=".5" width="379" height="145" rx="8" fill="currentColor" fill-opacity=".03" stroke="currentColor" stroke-opacity=".14"/>
              <!-- 校准网格：极缓慢平移，画面永远不是死的 -->
              <g class="hud-grid" stroke="currentColor" stroke-opacity=".07" stroke-width="1">
                <line x1="76" y1="0" x2="76" y2="146"/><line x1="152" y1="0" x2="152" y2="146"/>
                <line x1="228" y1="0" x2="228" y2="146"/><line x1="304" y1="0" x2="304" y2="146"/>
                <line x1="0" y1="48" x2="380" y2="48"/><line x1="0" y1="98" x2="380" y2="98"/>
              </g>
              <!-- 取景角标 -->
              <path class="hud-frame" d="M16 29V16H29M351 16H364V29M16 117V130H29M351 130H364V117" stroke="currentColor" stroke-opacity=".55" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
              <!-- 光学准星：刻度外环 + 中环 + 品牌红内环 + 十字 + 中心点 -->
              <g transform="translate(190 73)">
                <circle class="hud-ring-out" r="57" stroke="currentColor" stroke-opacity=".36" stroke-width="3.2" stroke-dasharray="1.5 8.45"/>
                <circle class="hud-ring-mid" r="40" stroke="currentColor" stroke-opacity=".2" stroke-width="1"/>
                <path class="hud-axis" d="M-74 0H-29M29 0H74M0 -66V-29M0 29V66" stroke="currentColor" stroke-opacity=".5" stroke-width="1.2" stroke-linecap="round"/>
                <circle class="hud-ring-in" r="21" stroke="#C8102E" stroke-width="1.5"/>
                <circle class="hud-core" r="2.8" fill="#C8102E"/>
              </g>
              <!-- 扫描线：自上而下匀速扫过，拖尾留在上方（刚扫过的区域） -->
              <g class="hud-scan">
                <rect x="16" y="-18" width="348" height="18" fill="url(#hud-trail)"/>
                <rect x="16" y="-.7" width="348" height="1.4" fill="url(#hud-beam)"/>
              </g>
              <text x="16" y="139" fill="currentColor" fill-opacity=".46" font-size="8" font-family="ui-monospace, monospace">DET 3 · WBF+SAHI · IoU 0.50</text>
              <text x="364" y="139" text-anchor="end" fill="currentColor" fill-opacity=".46" font-size="8" font-family="ui-monospace, monospace">mAP50 0.942</text>
            </svg>
          </div>
          <div class="pipeline-graphic">
            <div class="pipeline-node"><span>${icon('image')}</span><div><small>INPUT</small><b>视觉数据</b></div></div>
            <div class="pipeline-link"><i></i>${icon('chevronRight')}</div>
            <div class="pipeline-node featured"><span>${icon('workflow')}</span><div><small>ORCHESTRATE</small><b>DAG 引擎</b></div></div>
            <div class="pipeline-link"><i></i>${icon('chevronRight')}</div>
            <div class="pipeline-node"><span>${icon('package')}</span><div><small>OUTPUT</small><b>可信产物</b></div></div>
          </div>
          <div class="visual-caption"><span>WORKFLOW-FIRST</span><span>AGENT-ASSISTED</span></div>
        </aside>
      </div>
      <div class="bento-row-ops">
        ${recentRunsPanel(runs)}
        <aside class="overview-side">${quickStartPanel()}${providerPanel(providers, defaultProvider, health.runs_dir)}</aside>
      </div>
      <div class="bento-row-bottom">
        ${capabilityPanel(skills)}
        ${overviewGalleryPanel()}
      </div>
    </div>`;
}

export function artifactCard(artifact, run) {
  const name = String(artifact.path || '').split('/').pop() || artifact.id;
  return `<figure class="art"><button type="button" class="art-thumb" data-action="preview" data-url="${esc(artifact.url)}" data-caption="${esc(name)}"><img loading="lazy" src="${esc(artifact.url)}" alt="${esc(name)}"></button>
    <figcaption><span class="art-name" title="${esc(artifact.path)}">${esc(name)}</span><span class="muted">${esc(run.workflow || '—')} · ${esc(fmtSize(artifact.size))}</span></figcaption></figure>`;
}
