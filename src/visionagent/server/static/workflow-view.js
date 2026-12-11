import { esc, icon } from './ui-kit.js?v=0.9.0';

export function stepDeps(step) {
  const raw = JSON.stringify([step.with || {}, step.params || {}, step.when || '', step.foreach || {}, step.needs || []]);
  const ids = new Set(Array.isArray(step.needs) ? step.needs : step.needs ? [step.needs] : []);
  const expression = /steps\.([a-z][a-z0-9_]*)/g;
  let match;
  while ((match = expression.exec(raw)) !== null) ids.add(match[1]);
  return Array.from(ids);
}

function skillDomain(skillId) {
  const head = String(skillId || '').split('.')[0].toLowerCase();
  if (['dataset', 'label', 'autolabel', 'viz', 'train', 'model', 'export', 'convert', 'eval', 'log', 'agent', 'core'].includes(head)) {
    return head;
  }
  return 'misc';
}

function workflowDagGraph(steps) {
  if (!steps.length) return '';
  const byId = new Map(steps.map((s) => [s.id, s]));
  const depsMap = new Map(steps.map((s) => [s.id, stepDeps(s).filter((d) => byId.has(d))]));

  // 计算拓扑层级（每层内为可并行节点）
  const level = new Map();
  const visiting = new Set();
  const getLevel = (id) => {
    if (level.has(id)) return level.get(id);
    if (visiting.has(id)) return 0;
    visiting.add(id);
    const deps = depsMap.get(id) || [];
    const lv = deps.length ? Math.max(...deps.map((d) => getLevel(d) + 1)) : 0;
    visiting.delete(id);
    level.set(id, lv);
    return lv;
  };
  steps.forEach((s) => getLevel(s.id));

  const layers = [];
  steps.forEach((s, index) => {
    const lv = level.get(s.id) || 0;
    if (!layers[lv]) layers[lv] = [];
    layers[lv].push({ step: s, index });
  });

  const nodeW = 204;
  const nodeH = 74;
  const gapX = 58;
  const gapY = 22;
  const padX = 24;
  const padY = 24;
  const maxRows = Math.max(1, ...layers.map((l) => (l ? l.length : 0)));
  const svgW = padX * 2 + layers.length * nodeW + Math.max(0, layers.length - 1) * gapX;
  const svgH = padY * 2 + maxRows * nodeH + Math.max(0, maxRows - 1) * gapY;

  const pos = new Map();
  layers.forEach((layer, col) => {
    if (!layer) return;
    const colH = layer.length * nodeH + Math.max(0, layer.length - 1) * gapY;
    const startY = padY + Math.round((svgH - padY * 2 - colH) / 2);
    const x = padX + col * (nodeW + gapX);
    layer.forEach((item, row) => {
      pos.set(item.step.id, { x, y: startY + row * (nodeH + gapY), item });
    });
  });

  const edges = [];
  steps.forEach((s) => {
    const dst = pos.get(s.id);
    if (!dst) return;
    (depsMap.get(s.id) || []).forEach((depId) => {
      const src = pos.get(depId);
      if (!src) return;
      const x1 = src.x + nodeW;
      const y1 = src.y + nodeH / 2;
      const x2 = dst.x;
      const y2 = dst.y + nodeH / 2;
      const dx = Math.max(26, (x2 - x1) * 0.48);
      const d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
      edges.push(`<path class="wf-dag-edge" d="${d}" marker-end="url(#wf-dag-arrow)" data-from="${esc(depId)}" data-to="${esc(s.id)}" />`);
    });
  });

  const nodes = steps.map((s) => {
    const p = pos.get(s.id);
    if (!p) return '';
    const dom = skillDomain(s.skill);
    const idxText = String(p.item.index + 1).padStart(2, '0');
    const flags = [];
    if (s.when) flags.push('when');
    if (s.foreach) flags.push('foreach');
    if (s.retry) flags.push(`retry×${s.retry.max_attempts || 1}`);
    if (s.continue_on_error) flags.push('容错');
    const title = `${s.id} (${s.skill})${flags.length ? ' · ' + flags.join(' / ') : ''}`;
    const skillShort = String(s.skill || '').length > 23 ? String(s.skill).slice(0, 22) + '…' : String(s.skill || '');
    const idShort = String(s.id || '').length > 18 ? String(s.id).slice(0, 17) + '…' : String(s.id || '');
    const flagStr = flags.slice(0, 2).join(' · ');
    return `<g class="wf-dag-node" transform="translate(${p.x},${p.y})" data-step="${esc(s.id)}">
      <title>${esc(title)}</title>
      <rect class="wf-dag-box" width="${nodeW}" height="${nodeH}" rx="10" ry="10" />
      <rect class="wf-dag-stripe" x="0" y="12" width="3" height="${nodeH - 24}" rx="1.5" ry="1.5" />
      <circle class="wf-dag-port" cx="${nodeW}" cy="${nodeH / 2}" r="3" />
      <circle class="wf-dag-port" cx="0" cy="${nodeH / 2}" r="3" />
      <text class="wf-dag-idx" x="14" y="24">${idxText}</text>
      <text class="wf-dag-id" x="35" y="24">${esc(idShort)}</text>
      <text class="wf-dag-skill" x="14" y="44">${esc(skillShort)}</text>
      ${flagStr ? `<text class="wf-dag-flag" x="14" y="61">${esc(flagStr)}</text>` : `<text class="wf-dag-dom" x="14" y="61">${esc(dom.toUpperCase())}</text>`}
    </g>`;
  }).join('');

  const parallelHint = maxRows > 1 ? ` · 含并行分支（共 ${layers.length} 层）` : ` · ${layers.length} 层顺序链路`;
  return `<div class="wf-dag-wrap" role="img" aria-label="工作流拓扑 DAG 图（${steps.length} 个节点${parallelHint}）">
    <div class="wf-dag-legend"><span class="muted tiny">拓扑结构：${steps.length} 节点 / ${edges.length} 条依赖边${esc(parallelHint)}</span><span class="wf-dag-badge">DAG CANVAS</span></div>
    <div class="wf-dag-scroll"><svg class="wf-dag-svg" width="${svgW}" height="${svgH}" viewBox="0 0 ${svgW} ${svgH}">
      <defs>
        <pattern id="wf-dag-dots" width="18" height="18" patternUnits="userSpaceOnUse"><circle cx="1.5" cy="1.5" r="1" class="wf-dag-dot" /></pattern>
        <marker id="wf-dag-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.2 L 10 5 L 0 8.8 z" fill="currentColor" /></marker>
      </defs>
      <rect width="${svgW}" height="${svgH}" fill="url(#wf-dag-dots)" />
      <g class="wf-dag-edges">${edges.join('')}</g>
      <g class="wf-dag-nodes">${nodes}</g>
    </svg></div>
  </div>`;
}

function workflowPipeline(steps) {
  return workflowDagGraph(steps);
}

function stepsTable(steps) {
  return `<div class="table-scroll"><table class="table wf-steps"><thead><tr><th>#</th><th>节点</th><th>Skill</th><th>依赖</th><th>条件 / 批处理</th><th>重试</th><th>超时</th><th>容错</th></tr></thead><tbody>${steps.map((step, index) => {
    const dependencies = stepDeps(step);
    const conditions = [];
    if (step.when) conditions.push(`when: ${step.when}`);
    if (step.foreach) conditions.push(`foreach: ${step.foreach.items || ''}`);
    return `<tr><td><span class="step-index">${String(index + 1).padStart(2, '0')}</span></td><td class="mono"><b>${esc(step.id)}</b></td><td class="mono skill">${esc(step.skill)}</td>
      <td class="mono tiny">${esc(dependencies.length ? dependencies.join(', ') : '—')}</td><td class="mono tiny">${esc(conditions.length ? conditions.join(' · ') : '—')}</td>
      <td class="tiny">${esc(step.retry ? `${step.retry.max_attempts || 1} 次` : '—')}</td><td class="tiny">${esc(step.timeout_s ? `${step.timeout_s}s` : '—')}</td>
      <td class="tiny">${step.continue_on_error ? '<span class="badge warn">继续</span>' : '—'}</td></tr>`;
  }).join('')}</tbody></table></div>`;
}

export function workflowDetailTemplate(detail, { inputsHtml, paramsHtml, admin }) {
  const spec = detail.spec || {};
  const steps = Array.isArray(spec.steps) ? spec.steps : [];
  const outputs = Object.entries(spec.outputs || {});
  const inputCount = Object.keys(spec.inputs || {}).length;
  const paramCount = Object.keys(spec.params || {}).length;
  return `<section class="panel wf-head">
    <div class="wf-head-top"><span class="wf-emblem">${icon('workflow')}</span><div class="wf-heading"><span class="section-kicker">WORKFLOW / ${esc(detail.name)}</span><h2>${esc(spec.title || detail.name)}</h2>
      <div class="wf-badges">${detail.valid ? '<span class="badge ok">可运行</span>' : '<span class="badge err">定义有误</span>'}${detail.builtin ? '<span class="badge">内置流程</span>' : '<span class="badge info">自定义</span>'}<span class="badge">v${esc(spec.version || '0.1.0')}</span><span class="chip mono">${steps.length} 节点 · ${inputCount} 输入 · ${paramCount} 参数 · ${outputs.length} 输出</span></div></div>
      <span class="spacer"></span><div class="wf-head-actions"><button type="button" class="btn primary" data-action="wf-run"${detail.valid ? '' : ' disabled'}>${icon('play')} 运行工作流</button>
      ${admin ? `<button type="button" class="btn ghost icon-only" data-action="wf-delete" data-name="${esc(detail.name)}" aria-label="删除工作流" title="删除工作流">${icon('trash')}</button>` : ''}</div></div>
    ${spec.description ? `<p class="desc">${esc(spec.description)}</p>` : ''}
    <div class="wf-meta"><span>${icon('code')} <code>${esc(detail.file || '')}</code></span>${(spec.tags || []).map((tag) => `<span class="chip">${esc(tag)}</span>`).join('')}</div>
    ${detail.valid ? '' : `<pre class="error-box">${esc(detail.error || '工作流未通过编译校验')}</pre>`}
    ${(detail.warnings || []).map((warning) => `<div class="warn-line">${icon('alert')} ${esc(warning)}</div>`).join('')}
  </section>
  <section class="panel wf-steps-panel"><div class="panel-head"><div><span class="section-kicker">ORCHESTRATION GRAPH</span><h3>可视化执行拓扑</h3></div><span class="spacer"></span><span class="muted small">${steps.length} 个节点 · 依赖关系与拓扑层级</span></div>
    ${workflowPipeline(steps)}
    <details class="wf-table-details"><summary>展开节点依赖与策略明细 <span class="muted tiny">${esc((detail.order || []).join(' → ') || '—')}</span></summary>${stepsTable(steps)}</details>
    ${outputs.length ? `<div class="section-title output-title">声明输出</div><div class="output-grid">${outputs.map(([name, expression]) => `<div><span>${icon('package')}</span><b class="mono">${esc(name)}</b><code>${esc(typeof expression === 'string' ? expression : JSON.stringify(expression))}</code></div>`).join('')}</div>` : ''}
  </section>
  <section class="panel wf-run-panel"><div class="panel-head"><div><span class="section-kicker">CONFIGURATION</span><h3>运行参数配置</h3></div><span class="spacer"></span><span class="muted small">按工作流契约自动生成</span></div>
    <div class="wf-config-grid">
      <div class="run-config-section"><div class="section-title"><span class="config-number">01</span>运行输入 <span class="muted">必填项就地校验</span></div><div id="wf-inputs">${inputsHtml}</div></div>
      <div class="run-config-section"><div class="section-title"><span class="config-number">02</span>运行参数 <span class="muted">留空即用默认值</span></div><div id="wf-params">${paramsHtml}</div></div>
    </div>
    <div class="form-actions"><button type="button" class="btn primary" data-action="wf-run"${detail.valid ? '' : ' disabled'}>${icon('play')} 立即提交运行</button><span class="muted small">提交后自动跳转监控面板，实时订阅 SSE 事件与产物</span></div>
  </section>
  <details class="panel wf-yaml"><summary><span>${icon('code')} YAML 源码定义</span><span class="muted tiny">${esc(detail.file || '')}</span></summary><div class="yaml-actions"><button type="button" class="btn ghost tiny" data-action="wf-copy-yaml">${icon('copy')} 复制 YAML</button></div><pre class="code">${esc(detail.yaml || '')}</pre></details>`;
}
