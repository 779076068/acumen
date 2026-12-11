import { clearFieldError, readFields, showRequestFieldErrors } from './form-fields.js?v=0.9.0';
import { mountVirtualList } from './virtual-list.js?v=0.9.0';
import { renderRunProgress, clockSpan, fmtElapsed, elapsedSince } from './run-monitor.js?v=0.9.0';
import { renderRunResults, renderRunCompare } from './run-results.js?v=0.9.0';
import { esc, icon, brandMark, fmtTime, fmtClock, fmtDur, fmtSize, fmtNum, initials, relativeTime } from './ui-kit.js?v=0.9.0';
import { overviewTemplate, artifactCard, statCard } from './overview-view.js?v=0.9.0';
import { workflowDetailTemplate } from './workflow-view.js?v=0.9.0';
import { assetCard } from './asset-view.js?v=0.9.0';

/* Acumen 控制台：原生 JS、无框架、无构建。
 * 结构：工具 → API/提示 → 路由 → 概览 → 表单 → 技能 → 工作流 → 运行 → 文件 → 事件绑定
 */
(function () {
  'use strict';

  /* ================================================================ 常量 */
  const API = '/api';
  const TERMINAL = ['succeeded', 'failed', 'cancelled', 'partial'];
  const CAT_LABELS = {
    core: '内核', dataset: '数据集', label: '标注', autolabel: '自动标注', viz: '可视化',
    train: '训练', model: '模型', export: '导出', convert: '转换', eval: '评估', log: '日志',
    agent: 'Agent', misc: '其他'
  };
  const CAT_ORDER = ['core', 'dataset', 'label', 'autolabel', 'viz', 'train', 'model', 'export', 'convert', 'eval', 'log', 'agent', 'misc'];
  const STATUS_TEXT = {
    pending: '等待中', running: '执行中', succeeded: '成功', failed: '失败', cancelled: '已取消',
    partial: '部分成功', skipped: '跳过', cached: '复用缓存', blocked: '被阻塞', unknown: '未知'
  };
  const VIEWS = {
    login: ['登录', ''],
    launcher: ['选择项目', '先选一个项目，再进入工作台'],
    overview: ['概览', '项目运行状态与快捷工作入口'],
    data: ['数据与模型', '管理项目内的数据集、模型与资产'],
    skills: ['技能目录', '浏览可组合的算法能力与端口契约'],
    workflows: ['工作流', '编排、校验并运行可复现的视觉流程'],
    runs: ['运行监控', '追踪执行进度、事件、产物与交付'],
    annotate: ['标注', 'YOLO 目标检测：拖拽画框、自动保存'],
    settings: ['设置', '外观、模型 Provider、项目、用户与关于']
  };

  const ROLE_LABELS = { admin: '管理员', operator: '操作员' };

  function isAdmin() {
    return !state.authEnabled || (state.user && state.user.role === 'admin');
  }
  // 随仓库发布的示例流程（删除需二次确认）
  const BUILTIN_WORKFLOWS = ['hello', 'quick-prelabel', 'vlm-bootstrap', 'audit-labels',
    'dataset-audit', 'train-from-labels', 'agent-plan'];
  const IMAGE_RE = /\.(jpe?g|png|bmp|webp|gif|tiff?)$/i;

  const state = {
    view: 'overview',
    health: null,
    skills: [], loadErrors: [], skillQuery: '', skillCat: '', skillInput: '', skillOutput: '',
    workflows: [], workflowDetail: null, workflowQuery: '', workflowGroup: '',
    runs: [], runFilter: '', runMode: 'runs', runTab: 'steps',
    /* 运行完成提醒：runSeen 记录「已经知道的终态运行」，runDot 是侧栏红点计数 */
    runSeen: new Set(), runBaselineDone: false, runDot: { count: 0, failed: 0 }, runLive: 0,
    runMore: false, runList: null, runListRequest: 0, runSelection: 0,
    projectVersion: 0, viewVersion: 0, pendingRoute: '', auditInput: null,
    selectedRun: null, runDetail: null, runSig: '',
    events: [], lastSeq: 0, eventToken: 0, eventError: '', eventSource: null,
    eventFilter: 'all', eventQuery: '', eventPaused: false, taskPoll: null,
    providers: [], usersCache: [],
    vlm: null,
    assetReloading: false,
    projects: [], currentProject: '', projectDetail: null,
    user: null, authEnabled: true,
    intervals: { detail: null, list: null }
  };
  const picker = { kind: 'dir', cb: null, data: null, root: null, path: '' };
  let modelRepoCache = null;
  let modelRepoProject = '';
  // 内置 mock 删不掉（内核会按需合成），但可以在界面上藏起来
  state.hideMock = (() => { try { return localStorage.getItem('va-hide-mock') === '1'; } catch (err) { return false; } })();

  /* ================================================================ 工具 */
  const el = (id) => document.getElementById(id);
  /* 虚拟列表行高必须跟着字号走：由 --fs 换算，和 CSS 里 calc(Npx * var(--fs)) 一一对应 */
  const fontScale = () => {
    const raw = getComputedStyle(document.documentElement).getPropertyValue('--fs');
    const value = parseFloat(raw);
    return Number.isFinite(value) && value > 0 ? value : 1;
  };
  const scaledRow = (base) => () => base * fontScale();
  const runRowHeight = scaledRow(84);
  const annRowHeight = scaledRow(79);
  const hasOwn = (obj, key) => Object.prototype.hasOwnProperty.call(obj || {}, key);
  function statusText(s) { return STATUS_TEXT[s] || s || '未知'; }
  function statusClass(s) {
    const safe = String(s || 'pending').replace(/[^a-z0-9_-]/gi, '');
    return 's-' + (safe || 'pending');
  }
  function statusBadge(s) { return '<span class="badge ' + esc(s || 'pending') + '">' + esc(statusText(s)) + '</span>'; }
  function isTerminal(s) { return TERMINAL.indexOf(s) >= 0; }
  function extOf(name) {
    const m = String(name || '').match(/\.([A-Za-z0-9]{1,6})$/);
    return m ? m[1].toLowerCase() : 'file';
  }
  function catLabel(c) { return CAT_LABELS[c] || c || '其他'; }
  function emptyHtml(title, hint, iconName = 'package') {
    return '<div class="empty"><div class="empty-icon">' + icon(iconName) + '</div><b>' + esc(title) + '</b>' +
      (hint ? '<span>' + esc(hint) + '</span>' : '') + '</div>';
  }
  function skeletonCards(n) {
    return new Array(n).fill('<div class="skeleton"></div>').join('');
  }

  /* ================================================================ 提示 / 弹窗 */
  let lastToast = { msg: '', at: 0 };
  function toast(msg, kind, ms) {
    const text = String(msg || '');
    const now = Date.now();
    if (text === lastToast.msg && now - lastToast.at < 900) return;
    lastToast = { msg: text, at: now };
    const box = el('toasts');
    if (!box) return;
    const node = document.createElement('div');
    node.className = 'toast ' + (kind || 'info');
    node.textContent = text;
    box.appendChild(node);
    const life = ms || (kind === 'err' ? 6000 : 3800);
    setTimeout(() => {
      node.classList.add('out');
      setTimeout(() => node.remove(), 280);
    }, life);
  }

  let modalReturnFocus = null;
  function openModal(html, opts) {
    const wide = !!(opts && opts.wide);
    const mask = el('modal-mask');
    if (mask.hidden) modalReturnFocus = document.activeElement;
    const modal = el('modal');
    modal.className = 'modal' + (wide ? ' wide' : '');
    modal.innerHTML = html;
    const title = modal.querySelector('h2');
    if (title) {
      title.id = title.id || 'modal-title';
      modal.setAttribute('aria-labelledby', title.id);
    } else {
      modal.setAttribute('aria-label', '对话框');
    }
    mask.hidden = false;
    document.body.classList.add('no-scroll');
    requestAnimationFrame(() => {
      if (mask.hidden || modal.contains(document.activeElement)) return;
      const target = modal.querySelector('.modal-body [autofocus], .modal-body input:not([disabled]), .modal-body select, .modal-body textarea, .modal-body button:not([disabled]), .modal-foot .primary, .modal-head button');
      if (target) target.focus({ preventScroll: true });
    });
  }
  function closeModal() {
    const mask = el('modal-mask');
    if (mask.hidden) return;
    mask.hidden = true;
    el('modal').innerHTML = '';
    el('modal').removeAttribute('aria-labelledby');
    if (el('picker-mask').hidden && el('lightbox').hidden) document.body.classList.remove('no-scroll');
    const target = modalReturnFocus;
    modalReturnFocus = null;
    if (target && target.isConnected && !target.closest('[hidden]')) target.focus({ preventScroll: true });
  }
  function confirmDialog(opts) {
    openModal(
      '<div class="modal-head"><div><h2>' + esc(opts.title) + '</h2></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body">' + (opts.body || '') + '</div>' +
      '<div class="modal-foot"><button type="button" class="btn ghost" data-action="modal-close">取消</button>' +
      '<button type="button" class="btn ' + (opts.danger === false ? 'primary' : 'danger') + '" id="confirm-ok">' +
      esc(opts.confirmText || '确认') + '</button></div>'
    );
    const ok = el('confirm-ok');
    if (ok) {
      ok.addEventListener('click', async () => {
        ok.disabled = true;
        try {
          await opts.onConfirm();
          closeModal();
        } catch (err) {
          ok.disabled = false;
          toast(err.message || String(err), 'err');
        }
      });
    }
  }
  let lightboxReturnFocus = null;
  function openLightbox(url, caption) {
    if (!url) return;
    lightboxReturnFocus = document.activeElement;
    const lb = el('lightbox');
    lb.querySelector('img').src = url;
    lb.querySelector('.lightbox-cap').textContent = caption || '';
    lb.hidden = false;
    document.body.classList.add('no-scroll');
    lb.querySelector('.lightbox-close').focus({ preventScroll: true });
  }
  function closeLightbox() {
    const lb = el('lightbox');
    if (lb.hidden) return;
    lb.hidden = true;
    lb.querySelector('img').src = '';
    if (el('modal-mask').hidden && el('picker-mask').hidden) document.body.classList.remove('no-scroll');
    const target = lightboxReturnFocus;
    lightboxReturnFocus = null;
    if (target && target.isConnected) target.focus({ preventScroll: true });
  }
  async function copyText(text) {
    const value = String(text || '');
    if (!value) return;
    try {
      if (navigator.clipboard && window.isSecureContext !== false) {
        await navigator.clipboard.writeText(value);
      } else {
        const ta = document.createElement('textarea');
        ta.value = value;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        ta.remove();
      }
      toast('已复制：' + value, 'ok', 2200);
    } catch (err) {
      toast('复制失败，请手动选择文本：' + value, 'warn', 5000);
    }
  }

  /* ================================================================ API */
  async function api(path, opts) {
    const options = opts || {};
    const init = { method: options.method || 'GET', headers: {}, signal: options.signal };
    if (options.body !== undefined) {
      init.headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(options.body);
    }
    let res;
    try {
      res = await fetch(path, init);
    } catch (err) {
      if (err.name === 'AbortError') throw err;
      throw new Error('无法连接服务端（请确认 va serve 仍在运行）');
    }
    const text = await res.text();
    let data = null;
    if (text) {
      try { data = JSON.parse(text); } catch (err) { data = null; }
    }
    if (!res.ok) {
      let msg = data && (data.message || data.detail);
      if (msg && typeof msg !== 'string') msg = JSON.stringify(msg);
      const error = new Error(msg || ('请求失败（HTTP ' + res.status + '）'));
      error.status = res.status;
      error.data = data;
      // 会话过期：回登录页（避免满屏 401）
      if (res.status === 401 && !/\/auth\//.test(path)) {
        state.user = null;
        if (state.view !== 'login') {
          state.pendingRoute = location.hash;
          go('login');
        }
      }
      throw error;
    }
    return data;
  }

  /* ================================================================ 轮询管理 */
  function clearTimer(name) {
    if (state.intervals[name]) {
      clearInterval(state.intervals[name]);
      state.intervals[name] = null;
    }
  }
  function stopTaskPoll() {
    if (state.taskPoll) {
      clearTimeout(state.taskPoll);
      state.taskPoll = null;
    }
  }
  function stopRunPolling() {
    state.eventController?.abort();
    state.eventController = null;
    if (state.eventSource) {
      try { state.eventSource.close(); } catch (err) { /* 忽略 */ }
      state.eventSource = null;
    }
    state.eventToken += 1;
    clearTimer('detail');
    stopTaskPoll();
  }
  function stopAllPolling() {
    stopRunPolling();
    clearTimer('list');
    stopClockTicker();
    // 注意：**不要**停 alerts。它要跨页面持续跑，否则一切页面就再也收不到完成提醒。
    // 它只在页面隐藏、切换项目和退出登录时单独处理。
  }

  /* ================================================================ 路由 */
  function go(view, param) {
    const hash = '#/' + view + (param ? '/' + encodeURIComponent(param) : '');
    if (location.hash === hash) route();
    else location.hash = hash;
  }
  function setRunHash(id) {
    try {
      history.replaceState(null, '', location.pathname + location.search + '#/runs/' + encodeURIComponent(id));
    } catch (err) { /* 忽略 */ }
  }
  function currentView(view, version) {
    return state.view === view && state.viewVersion === version;
  }

  function projectRunsUrl(limit, offset = 0) {
    const params = new URLSearchParams({ limit: String(limit), project: state.currentProject });
    if (offset) params.set('offset', String(offset));
    if (state.runMode === 'delivery' && state.view === 'runs') params.set('delivery_only', 'true');
    return API + '/runs?' + params;
  }

  /* ---------- 运行完成提醒：侧栏「运行监控」红点 ----------
     后台每 8 秒扫一次运行列表。发现"新变成终态"的运行就记一笔，
     不在运行监控页时点亮红点并弹一条提示——不用一直盯着页面等它跑完。 */
  const RUN_TERMINAL = new Set(['succeeded', 'failed', 'cancelled', 'partial']);
  const RUN_ALERT_EVERY = 8000;

  function paintRunDot() {
    const dot = el('nav-runs-dot');
    const live = el('nav-runs-live');
    if (!dot && !live) return;
    const { count, failed } = state.runDot;
    const has = count > 0;
    if (dot) {
      dot.hidden = !has;
      // 正圆里放数字：1 → "1"；超过 99 收成 "99+" 并把字号降一档
      const text = count > 99 ? '99+' : String(count);
      dot.textContent = has ? text : '';
      dot.classList.toggle('is-fail', failed > 0);
      dot.classList.toggle('is-wide', text.length >= 3);
      dot.title = has
        ? `${count} 次运行已结束${failed ? `（${failed} 次失败）` : ''}`
        : '';
    }
    // 蓝点 = 有任务正在跑。和红圆是两个信号，同时存在时并排显示。
    if (live) {
      const active = state.runLive || 0;
      live.hidden = active <= 0;
      live.title = active > 0 ? `${active} 个任务正在执行` : '';
    }
  }

  /** 刚启动一次运行：先把蓝点点上，不等下一轮轮询。 */
  function noteRunStarted() {
    state.runLive = Math.max(1, (state.runLive || 0) + 1);
    paintRunDot();
  }

  function ackRunAlerts() {
    state.runDot = { count: 0, failed: 0 };
    paintRunDot();
  }

  async function pollRunAlerts() {
    if (document.hidden || !state.currentProject) return;
    const pv = state.projectVersion;
    const pid = state.currentProject;
    let rows = [];
    try {
      const data = await api(API + '/runs?limit=20&project=' + encodeURIComponent(pid));
      rows = data.runs || [];
    } catch (err) {
      return; // 轮询失败不打扰用户
    }
    if (state.projectVersion !== pv || state.currentProject !== pid) return;

    // 第一轮只做基线：把已经结束的运行记为"看过"，避免一进页面就红
    let fresh = 0;
    let failed = 0;
    for (const run of rows) {
      if (!RUN_TERMINAL.has(String(run.status))) continue;
      if (state.runSeen.has(run.run_id)) continue;
      state.runSeen.add(run.run_id);
      if (!state.runBaselineDone) continue;
      fresh += 1;
      if (run.status === 'failed') failed += 1;
    }
    state.runBaselineDone = true;

    // 有没有正在跑的：这个信号每一轮都要更新，和生产结束提醒无关
    const active = rows.filter((r) => !RUN_TERMINAL.has(String(r.status))).length;
    if (active !== state.runLive) {
      state.runLive = active;
      paintRunDot();
    }

    if (!fresh) return;

    // 正停在运行监控页：用户已经看着了，不用红点
    if (state.view === 'runs') {
      ackRunAlerts();
      return;
    }

    state.runDot = {
      count: state.runDot.count + fresh,
      failed: state.runDot.failed + failed,
    };
    paintRunDot();
    toast(failed
      ? `${fresh} 次运行已结束，其中 ${failed} 次失败 · 点左侧「运行监控」查看`
      : `${fresh} 次运行已结束 · 点左侧「运行监控」查看`, failed ? 'err' : 'ok');
  }

  function startRunAlertPoll() {
    clearTimer('alerts');
    pollRunAlerts();
    state.intervals.alerts = setInterval(pollRunAlerts, RUN_ALERT_EVERY);
  }


  function route() {
    const raw = (location.hash || '').replace(/^#\/?/, '');
    const parts = raw.split('/');
    const viewRaw = parts[0];
    let view = VIEWS[viewRaw] ? viewRaw : 'overview';
    let param = '';
    if (parts.length > 1) {
      try { param = decodeURIComponent(parts.slice(1).join('/')); } catch (err) { param = parts.slice(1).join('/'); }
    }
    if (state.view === 'annotate' && (ann.dirty || ann.saving) && state.user) {
      const target = location.hash;
      history.replaceState(null, '', '#/' + state.annotateRoute);
      const navigation = state.annotationNavigation = (state.annotationNavigation || 0) + 1;
      flushAnnotation().then((saved) => {
        if (!saved || state.view !== 'annotate' || state.annotationNavigation !== navigation) return;
        if (location.hash === target) route();
        else location.hash = target;
      });
      return;
    }
    if (state.authEnabled && !state.user && view !== 'login') {
      if (raw && viewRaw !== 'login') state.pendingRoute = location.hash;
      view = 'login';
    }
    if (view !== 'login' && !state.currentProject && view !== 'launcher' && view !== 'settings') {
      view = 'launcher';
      if (raw !== 'launcher') {
        if (raw) state.pendingRoute = location.hash;
        try { history.replaceState(null, '', location.pathname + location.search + '#/launcher'); } catch (e) { /* 忽略 */ }
      }
    }
    if (state.currentProject && view === 'launcher' && raw === '') view = 'overview';
    state.runList?.dispose();
    state.runList = null;
    if (state.view === 'annotate') {
      annReset();
      el('view-annotate').replaceChildren();
    }
    if (view === 'launcher' || view === 'login' || view === 'annotate') chatClose();
    state.view = view;
    state.viewVersion += 1;
    state.annotateRoute = view === 'annotate' ? raw : '';
    document.body.dataset.view = view;
    document.body.classList.toggle('is-login', view === 'login');
    document.body.classList.toggle('is-launcher', view === 'launcher');
    // 离开标注页就退出最大化，避免其它页面被误隐藏导航
    if (view !== 'annotate') document.body.classList.remove('ann-max');
    document.querySelectorAll('.view').forEach((s) => s.classList.toggle('active', s.id === 'view-' + view));
    document.querySelectorAll('.nav-btn[data-view]').forEach((b) => {
      const active = b.dataset.view === view || (view === 'annotate' && b.dataset.view === 'data');
      b.classList.toggle('active', active);
      if (active) b.setAttribute('aria-current', 'page');
      else b.removeAttribute('aria-current');
    });
    // 进到运行监控页就等于"看过了"，清掉侧栏红点
    if (view === 'runs') ackRunAlerts();
    if (el('page-title')) el('page-title').textContent = VIEWS[view][0];
    if (el('page-sub')) el('page-sub').textContent = VIEWS[view][1];
    el('sidebar').classList.remove('open');
    syncNavigation();
    stopAllPolling();
    closePicker();
    closeModal();
    closeLightbox();
    if (view === 'login') renderLogin();
    else if (view === 'launcher') renderLauncher();
    else if (view === 'overview') renderOverview();
    else if (view === 'settings') renderSettingsView(param || 'appearance');
    else if (view === 'data') renderDataView(param);
    else if (view === 'skills') renderSkillsView();
    else if (view === 'workflows') renderWorkflowsView(param);
    else if (view === 'runs') {
      renderRunsView(param);
    } else if (view === 'annotate') renderAnnotateView(param);
  }

  function updateHealthBadge(health) {
    const dot = el('health-dot');
    const text = el('health-text');
    const sub = el('health-version');
    const badge = el('version-badge');
    if (health) {
      state.health = health;
      dot.className = 'dot s-succeeded';
      text.textContent = '服务正常';
      sub.textContent = health.skills + ' skills · ' + health.workflows + ' 工作流';
      badge.textContent = 'v' + health.version;
    } else {
      dot.className = 'dot s-failed';
      text.textContent = '服务不可达';
      sub.textContent = '请检查 va serve';
      badge.textContent = '离线';
    }
  }
  async function healthCheck() {
    if (document.hidden) return;
    try {
      const h = await api(API + '/health');
      updateHealthBadge(h);
      checkAssetFreshness(h);
    } catch (err) {
      updateHealthBadge(null);
    }
  }

  /* 页面加载的是哪一版脚本：从自己的 <script src> 里读 ?v=。
     和服务端 /api/health 的 assets_v 对不上，说明我改过样式/脚本而这页还没刷新，
     直接自动刷新一次——省得每次改完都让人手动强刷。 */
  function loadedAssetStamp() {
    const tag = document.querySelector('script[type="module"][src*="app.js"]');
    if (!tag) return '';
    try { return new URL(tag.src, location.href).searchParams.get('v') || ''; } catch (err) { return ''; }
  }

  function checkAssetFreshness(health) {
    const server = String((health && health.assets_v) || '');
    const mine = loadedAssetStamp();
    if (!server || !mine || server === mine) return;
    if (state.assetReloading) return;
    state.assetReloading = true;
    toast('界面已更新，正在重新加载…', 'warn');
    setTimeout(() => location.reload(), 400);
  }

  /* ================================================================ 概览 */
  async function hydrateOverviewGallery(recentRuns) {
    const box = el('ov-gallery');
    if (!box) return;
    const runs = recentRuns.filter((r) => r.status === 'succeeded').slice(0, 5);
    if (!runs.length) {
      box.innerHTML =
        '<div class="empty small">' +
          '<div class="empty-icon">' + icon('image') + '</div>' +
          '<b>还没有视觉产物</b>' +
          '<span>跑一次工作流，标注图、预览图和评估报告会出现在这里。</span>' +
          '<button type="button" class="btn small" data-action="goto" data-view="workflows">' +
            icon('play') + ' 浏览工作流</button>' +
        '</div>';
      return;
    }
    try {
      const results = await Promise.allSettled(runs.map(async (run) => {
        const data = await api(API + '/runs/' + encodeURIComponent(run.run_id) + '/artifacts');
        return { run, artifacts: data.artifacts || [] };
      }));
      if (!box.isConnected || state.view !== 'overview') return;
      for (const result of results) {
        if (result.status !== 'fulfilled') continue;
        const { run, artifacts } = result.value;
        const images = artifacts.filter((artifact) => artifact.is_image && artifact.exists && artifact.url).slice(0, 6);
        if (!images.length) continue;
        box.innerHTML = images.map((artifact) => artifactCard(artifact, run)).join('');
        return;
      }
      box.innerHTML = results.every((result) => result.status === 'rejected')
        ? '<div class="empty small">产物加载失败，请稍后重试</div>'
        : '<div class="empty small">最近几次运行都没有图片产物</div>';
    } catch (err) {
      box.innerHTML = '<div class="empty small">产物加载失败：' + esc(err.message) + '</div>';
    }
  }
  async function renderOverview() {
    const root = el('view-overview');
    const version = state.viewVersion;
    root.innerHTML = '<div class="stat-grid">' + skeletonCards(4) + '</div>' +
      '<div class="panel" style="margin-top:14px"><div class="skeleton" style="height:170px"></div></div>';
    try {
      const results = await Promise.allSettled([
        api(API + '/health'),
        api(API + '/skills'),
        api(API + '/workflows'),
        api(projectRunsUrl(6)),
        api(API + '/providers'),
      ]);
      if (!currentView('overview', version)) return;
      if (results[0].status === 'rejected') throw results[0].reason;
      const health = results[0].value;
      const skills = results[1].status === 'fulfilled' ? results[1].value : { skills: state.skills, load_errors: [] };
      const workflows = results[2].status === 'fulfilled' ? results[2].value : { workflows: state.workflows };
      const runs = results[3].status === 'fulfilled' ? results[3].value : { runs: [] };
      const providers = results[4].status === 'fulfilled' ? results[4].value : { providers: state.providers, default: state.providerDefault };
      const requestErrors = results.slice(1).map((result, index) => result.status === 'rejected' ? {
        package: ['skills', 'workflows', 'runs', 'providers'][index],
        error: result.reason?.message || '局部数据加载失败',
      } : null).filter(Boolean);
      state.skills = skills.skills || [];
      state.loadErrors = [...(skills.load_errors || []), ...requestErrors];
      state.workflows = workflows.workflows || [];
      const recentRuns = runs.runs || [];
      state.providers = providers.providers || [];
      state.providerDefault = providers.default || state.providerDefault;
      updateHealthBadge(health);

      root.innerHTML = overviewTemplate({
        project: state.projects.find((project) => project.id === state.currentProject),
        health,
        skills: state.skills,
        workflows: state.workflows,
        runs: recentRuns,
        providers: state.providers,
        defaultProvider: providers.default,
        errors: state.loadErrors,
      });
      hydrateOverviewGallery(recentRuns);
    } catch (err) {
      if (!currentView('overview', version)) return;
      updateHealthBadge(null);
      root.innerHTML = '<div class="panel error-panel"><div class="panel-head"><h3>控制台加载失败</h3></div>' +
        '<p>' + esc(err.message) + '</p>' +
        '<p class="muted small">请确认后端仍在运行（va serve），然后点刷新重试。</p>' +
        '<div class="form-actions"><button type="button" class="btn ghost small" data-action="refresh">重试</button></div></div>';
    }
  }

  /* ================================================================ 表单渲染 */
  function portHint(type) {
    const map = {
      image_dir: '图片目录，如 data/images',
      dir: '目录路径',
      file: '文件路径',
      image: '图片文件路径',
      model: '模型文件，如 yolo11n.pt',
      dataset: '数据集目录',
      label_set: '标签目录',
      report: '报告文件',
      json: 'JSON 文本',
      text: '文本'
    };
    return map[type] || '值';
  }
  /* 数据集类输入（dataset / image_set / label_set / image_dir）不该让人去翻磁盘：
     项目里现成的数据集直接选就行。选完把对应路径填进输入框，仍可手动改。 */
  const DATASETISH = ['dataset', 'image_set', 'image_dir', 'label_set', 'label_dir'];

  function projectDatasets() {
    const assets = (state.projectDetail && state.projectDetail.assets) || {};
    return (assets.datasets || []).map((a) => ({ name: a.name, path: a.path || '' }));
  }

  function datasetInputPath(type, name) {
    const base = 'projects/' + state.currentProject + '/datasets/' + name;
    if (type === 'label_set' || type === 'label_dir') return base + '/labels';
    return base;
  }

  function datasetPicker(name, type, current) {
    const list = projectDatasets();
    if (!list.length) return '';
    return '<select class="ds-pick" data-ds-for="' + esc(name) + '" data-ds-type="' + esc(type) + '" aria-label="从项目数据集选择">' +
      '<option value="">从项目数据集选择…</option>' +
      list.map((d) => '<option value="' + esc(d.name) + '">' + esc(d.name) + '</option>').join('') +
      '</select>';
  }

  /* 模型输入同理：别让人去猜路径。列出模型库 + 当前项目的模型，
     选中即填绝对路径；本地没登记过的仍然可以手填或用「上传」。 */
  function modelPicker(name, current) {
    const list = modelRepoCache || [];
    if (!list.length) return '';
    const cur = String(current || '');
    const options = list.map((m) => {
      const where = m.source === 'project' ? '项目' : '模型库';
      const wf = m.workflow ? ' · ' + m.workflow : '';
      const label = (m.display || m.name) + ' · ' + where + ' · ' + fmtSize(m.size || 0) + wf;
      const selected = cur && (cur === m.path || cur.endsWith('/' + m.name) || cur.endsWith('\\' + m.name));
      return '<option value="' + esc(m.path) + '"' + (selected ? ' selected' : '') + '>' + esc(label) + '</option>';
    }).join('');
    return '<select class="ds-pick" data-model-for="' + esc(name) + '" aria-label="从已有模型选择">' +
      '<option value="">从已有模型选择…</option>' + options + '</select>';
  }

  function portControl(name, type, value, required) {
    const t = String(type || 'any');
    const val = value === undefined || value === null ? '' : value;
    if (t === 'bool' || t === 'boolean') {
      return '<label class="check"><input type="checkbox" data-port="' + esc(name) + '" data-type="bool"' +
        (val === true || val === 'true' ? ' checked' : '') + '> ' + (required ? '必需' : '可选') + '</label>';
    }
    if (t === 'number' || t === 'integer') {
      return '<input type="number" step="any" data-port="' + esc(name) + '" data-type="number" value="' + esc(val) + '" placeholder="数字">';
    }
    if (t === 'json' || t === 'table') {
      const text = typeof val === 'object' && val !== null ? JSON.stringify(val) : val;
      return '<textarea rows="3" data-port="' + esc(name) + '" data-type="json" placeholder=\'JSON，如 {"a": 1}\'>' + esc(text) + '</textarea>';
    }
    if (t === 'model') {
      const pick = modelPicker(name, val);
      return (pick ? '<div class="ds-row">' + pick + '</div>' : '') +
        '<div class="input-with-btn"><input type="text" data-port="' + esc(name) + '" data-type="text" ' +
        'value="' + esc(val) + '" placeholder="' + esc(portHint(t)) + '" autocomplete="off">' +
        (isAdmin() ? '<button type="button" class="btn ghost small" data-action="model-upload" title="上传到固定模型库 data/models">' +
          icon('upload') + ' 上传</button>' : '') + '</div>';
    }
    const pickable = ['image_dir', 'image_set', 'dir', 'file', 'image', 'dataset', 'label_set', 'report'].indexOf(t) >= 0;
    const kind = ['file', 'image', 'report'].includes(t) ? 'file' : 'dir';
    const dsPick = DATASETISH.indexOf(t) >= 0 ? datasetPicker(name, t, val) : '';
    return (dsPick ? '<div class="ds-row">' + dsPick + '</div>' : '') +
      '<div class="input-with-btn"><input type="text" data-port="' + esc(name) + '" data-type="text" value="' + esc(val) + '" placeholder="' + esc(portHint(t)) + '">' +
      (pickable ? '<button type="button" class="btn ghost small" data-action="pick-path" data-kind="' + kind + '">浏览</button>' : '') +
      '</div>';
  }
  function renderPortFields(ports, values) {
    const entries = Object.entries(ports || {});
    if (!entries.length) return '<p class="muted small">（该步骤没有输入端口）</p>';
    return '<div class="form-grid">' + entries.map((entry) => {
      const name = entry[0];
      const p = entry[1] || {};
      let value = '';
      if (values && hasOwn(values, name)) value = values[name];
      else if (p.default !== undefined) value = p.default;
      return '<div class="field"><span class="field-label">' + esc(name) +
        ' <em>' + esc(p.type || 'any') + '</em>' + (p.required ? '<b class="req">*</b>' : '') + '</span>' +
        portControl(name, p.type, value, p.required) +
        (p.description ? '<span class="hint">' + esc(p.description) + '</span>' : '') + '</div>';
    }).join('') + '</div>';
  }
  function schemaMeta(prop) {
    let p = prop || {};
    if (p.anyOf) {
      const cand = p.anyOf.find((x) => x && x.type && x.type !== 'null') || p.anyOf[0] || {};
      p = Object.assign({}, p, cand);
    }
    let type = p.type;
    if (Array.isArray(type)) type = type.find((t) => t !== 'null') || 'string';
    let kind = 'string';
    if (p.enum) kind = 'enum';
    else if (type === 'boolean') kind = 'bool';
    else if (type === 'integer') kind = 'int';
    else if (type === 'number') kind = 'number';
    else if (type === 'array') kind = 'array';
    else if (type === 'object') kind = 'object';
    return {
      kind: kind,
      enum: p.enum,
      min: p.minimum,
      max: p.maximum,
      description: p.description || '',
      defaultVal: p.default,
      items: p.items
    };
  }
  function paramControl(name, meta, value, required) {
    const kind = meta.kind;
    const label = esc(name);
    if (kind === 'bool') {
      return '<label class="check"><input type="checkbox" data-param="' + label + '" data-type="bool"' +
        (value === true ? ' checked' : '') + '> ' + (required ? '必需' : '可选') + '</label>';
    }
    if (kind === 'enum') {
      const values = meta.enum || [];
      return '<select data-param="' + label + '" data-type="enum">' +
        (required ? '' : '<option value="">（不设置）</option>') +
        values.map((v) => '<option value="' + esc(v) + '"' + (String(v) === String(value) ? ' selected' : '') + '>' + esc(v) + '</option>').join('') +
        '</select>';
    }
    if (kind === 'int' || kind === 'number') {
      const attrs = [];
      if (meta.min !== undefined && meta.min !== null) attrs.push('min="' + esc(meta.min) + '"');
      if (meta.max !== undefined && meta.max !== null) attrs.push('max="' + esc(meta.max) + '"');
      return '<input type="number" step="' + (kind === 'int' ? '1' : 'any') + '" data-param="' + label + '" data-type="' + kind + '" value="' + esc(value) + '" ' + attrs.join(' ') + '>';
    }
    if (kind === 'array' || kind === 'object') {
      const text = value === undefined || value === null ? '' : JSON.stringify(value);
      return '<textarea rows="3" data-param="' + label + '" data-type="' + kind + '" placeholder=\'JSON，如 ' + (kind === 'array' ? '["a","b"]' : '{"k": 1}') + '\'>' + esc(text) + '</textarea>';
    }
    const pathish = /(path|dir|file|model|source|images?|dataset|labels?|output|report)/i.test(name);
    return '<div class="input-with-btn"><input type="text" data-param="' + label + '" data-type="text" value="' + esc(value) + '">' +
      (pathish ? '<button type="button" class="btn ghost small" data-action="pick-path" data-kind="' + (/file|model/i.test(name) ? 'file' : 'dir') + '">浏览</button>' : '') +
      '</div>';
  }
  function renderParamsFields(schema, values, requiredOverride) {
    const props = (schema && schema.properties) || {};
    const requiredSet = new Set((schema && schema.required) || []);
    const entries = Object.entries(props);
    if (!entries.length) return '<p class="muted small">（该 skill 没有可调参数）</p>';
    return '<div class="form-grid">' + entries.map((entry) => {
      const name = entry[0];
      const meta = schemaMeta(entry[1]);
      const required = requiredOverride === true || requiredSet.has(name);
      let value;
      if (values && hasOwn(values, name)) value = values[name];
      else if (meta.defaultVal !== undefined) value = meta.defaultVal;
      else if (meta.kind === 'bool') value = false;
      else value = '';
      return '<div class="field"><span class="field-label">' + esc(name) +
        ' <em>' + esc(meta.kind) + '</em>' + (required ? '<b class="req">*</b>' : '') + '</span>' +
        paramControl(name, meta, value, required) +
        (meta.description ? '<span class="hint">' + esc(meta.description) + '</span>' : '') + '</div>';
    }).join('') + '</div>';
  }
  function rawKind(v) {
    if (typeof v === 'boolean') return 'bool';
    if (typeof v === 'number') return Number.isInteger(v) ? 'int' : 'number';
    if (Array.isArray(v)) return 'array';
    if (v && typeof v === 'object') return 'object';
    return 'string';
  }
  function renderWorkflowParams(params) {
    const entries = Object.entries(params || {});
    if (!entries.length) return '<p class="muted small">（该工作流没有声明参数）</p>';
    return '<div class="form-grid">' + entries.map((entry) => {
      const name = entry[0];
      const value = entry[1];
      const kind = rawKind(value);
      const label = esc(name);
      let control;
      if (kind === 'bool') {
        control = '<label class="check"><input type="checkbox" data-wparam="' + label + '" data-type="bool"' + (value === true ? ' checked' : '') + '> true / false</label>';
      } else if (kind === 'int' || kind === 'number') {
        control = '<input type="number" step="' + (kind === 'int' ? '1' : 'any') + '" data-wparam="' + label + '" data-type="' + kind + '" value="' + esc(value) + '">';
      } else if (kind === 'array' || kind === 'object') {
        control = '<textarea rows="3" data-wparam="' + label + '" data-type="' + kind + '">' + esc(JSON.stringify(value, null, 2)) + '</textarea>';
      } else {
        const pathish = /(path|dir|file|model|source|image|dataset|label|output|report)/i.test(name);
        control = '<div class="input-with-btn"><input type="text" data-wparam="' + label + '" data-type="text" value="' + esc(value) + '">' +
          (pathish ? '<button type="button" class="btn ghost small" data-action="pick-path" data-kind="' + (/file|model/i.test(name) ? 'file' : 'dir') + '">浏览</button>' : '') +
          '</div>';
      }
      return '<div class="field"><span class="field-label">' + esc(name) + ' <em>' + esc(kind) + '</em></span>' + control + '</div>';
    }).join('') + '</div>';
  }
  function portsTable(ports) {
    const entries = Object.entries(ports || {});
    if (!entries.length) return '<p class="muted small">（无）</p>';
    return '<div class="table-scroll"><table class="table"><thead><tr><th>名称</th><th>类型</th><th>必填</th><th>说明</th></tr></thead><tbody>' +
      entries.map((entry) => {
        const n = entry[0];
        const p = entry[1] || {};
        return '<tr><td class="mono">' + esc(n) + '</td><td>' + esc(p.type || 'any') + '</td>' +
          '<td>' + (p.required ? '是' : '否') + '</td><td class="muted">' + esc(p.description || '') + '</td></tr>';
      }).join('') + '</tbody></table></div>';
  }
  function exampleInputs(ports) {
    const out = {};
    Object.entries(ports || {}).forEach((entry) => {
      const p = entry[1] || {};
      out[entry[0]] = p.default === undefined || p.default === null ? '' : p.default;
    });
    return out;
  }

  /* ================================================================ 技能目录 */
  async function loadSkills(reload) {
    try {
      const data = await api(API + '/skills' + (reload ? '?reload=1' : ''));
      state.skills = data.skills || [];
      state.loadErrors = data.load_errors || [];
      return data;
    } catch (err) {
      toast(err.message, 'err');
      return null;
    }
  }
  async function renderSkillsView() {
    const root = el('view-skills');
    root.innerHTML = '<div class="toolbar">' +
      '<input id="skill-search" class="search" type="search" placeholder="搜索 skill id / 名称 / 描述" value="' + esc(state.skillQuery) + '">' +
      '<select id="skill-cat" aria-label="Skill 分类"><option value="">全部分类</option></select>' +
      '<select id="skill-input-filter" aria-label="输入类型"></select>' +
      '<select id="skill-output-filter" aria-label="输出类型"></select>' +
      '<span class="grow"></span>' +
      '<span class="muted small" id="skill-total"></span>' +
      '<button type="button" class="btn ghost small" data-action="skill-reload">重新扫描</button>' +
      '</div><div id="skill-groups" class="skill-groups"><div class="skeleton" style="height:120px"></div></div>';
    await loadSkills(false);
    const cats = Array.from(new Set(state.skills.map((s) => s.category || 'misc'))).sort((a, b) => {
      const ia = CAT_ORDER.indexOf(a); const ib = CAT_ORDER.indexOf(b);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
    });
    const select = el('skill-cat');
    if (select) {
      select.innerHTML = '<option value="">全部分类</option>' +
        cats.map((c) => '<option value="' + esc(c) + '"' + (state.skillCat === c ? ' selected' : '') + '>' +
          esc(catLabel(c)) + '（' + state.skills.filter((s) => (s.category || 'misc') === c).length + '）</option>').join('');
    }
    for (const [side, label, selected] of [
      ['input', '输入', state.skillInput], ['output', '输出', state.skillOutput],
    ]) {
      const types = [...new Set(state.skills.flatMap(skill =>
        Object.values(skill[side + 's'] || {}).map(port => port.type).filter(Boolean)))].sort();
      const filter = el('skill-' + side + '-filter');
      if (filter) {
        filter.innerHTML = '<option value="">全部' + label + '类型</option>' + types.map(type =>
          '<option value="' + esc(type) + '">' + esc(type) + '</option>').join('');
        filter.value = types.includes(selected) ? selected : '';
        if (!filter.value) state[side === 'input' ? 'skillInput' : 'skillOutput'] = '';
      }
    }
    paintSkillGroups();
  }
  function paintSkillGroups() {
    const box = el('skill-groups');
    if (!box) return;
    const q = state.skillQuery.trim().toLowerCase();
    const cat = state.skillCat;
    const filtered = state.skills.filter((s) => {
      if (cat && (s.category || 'misc') !== cat) return false;
      if (state.skillInput && !Object.values(s.inputs || {}).some(port => port.type === state.skillInput)) return false;
      if (state.skillOutput && !Object.values(s.outputs || {}).some(port => port.type === state.skillOutput)) return false;
      if (!q) return true;
      return [s.id, s.name, s.summary, s.description, (s.tags || []).join(' ')].join(' ').toLowerCase().includes(q);
    });
    const total = el('skill-total');
    if (total) total.textContent = '共 ' + filtered.length + ' / ' + state.skills.length + ' 个 skill';
    if (!filtered.length) {
      box.innerHTML = emptyHtml('没有匹配的 skill', state.skills.length ? '换个关键词或分类试试。' : 'skills 目录为空；若刚加了 skill，点「重新扫描」。');
      return;
    }
    const groups = {};
    filtered.forEach((s) => {
      const c = s.category || 'misc';
      (groups[c] = groups[c] || []).push(s);
    });
    const cats = Object.keys(groups).sort((a, b) => {
      const ia = CAT_ORDER.indexOf(a); const ib = CAT_ORDER.indexOf(b);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
    });
    box.innerHTML = cats.map((c) => {
      const list = groups[c].slice().sort((a, b) => String(a.id).localeCompare(String(b.id)));
      return '<div class="skill-group"><div class="skill-group-head"><b>' + esc(catLabel(c)) + '</b><span>' + list.length + '</span><span class="mono tiny">' + esc(c) + '</span></div>' +
        '<div class="skill-grid">' + list.map(skillCard).join('') + '</div></div>';
    }).join('');
  }
  function skillCard(s) {
    const available = s.available !== false;
    return '<button type="button" class="skill-card ' + (available ? '' : 'unavailable') + '" data-action="skill-open" data-id="' + esc(s.id) + '">' +
      '<div class="skill-card-top"><div><div class="sid">' + esc(s.id) + '</div><b>' + esc(s.name) + '</b></div>' +
      (available ? '<span class="badge ok">可用</span>' : '<span class="badge warn">缺依赖</span>') + '</div>' +
      '<div class="summary">' + esc(s.summary || '（无描述）') + '</div>' +
      '<div class="skill-card-foot">' +
        (s.tags || []).slice(0, 3).map((t) => '<span class="chip">' + esc(t) + '</span>').join('') +
        (s.gpu ? '<span class="chip">GPU</span>' : '') +
        ((s.needs || []).length ? '<span class="chip">依赖 ' + esc(s.needs.join(', ')) + '</span>' : '') +
      '</div></button>';
  }
  async function openSkill(id) {
    openModal('<div class="modal-head"><div><h2>加载中…</h2><div class="sub mono">' + esc(id) + '</div></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close">✕</button></div><div class="modal-body"><div class="skeleton" style="height:180px"></div></div>');
    try {
      // 数据集/模型下拉要用到项目资产与模型清单，没加载过就先补一次
      await ensureProjectDetail();
      await loadModelRepo();
      const d = await api(API + '/skills/' + encodeURIComponent(id));
      renderSkillModal(d);
    } catch (err) {
      closeModal();
      toast(err.message, 'err');
      if (err.status === 404) renderSkillsView();
    }
  }

  async function ensureProjectDetail() {
    if (!state.currentProject) return null;
    const pid = state.projectDetail && state.projectDetail.project && state.projectDetail.project.id;
    if (pid === state.currentProject) return state.projectDetail;
    try {
      state.projectDetail = await api(API + '/projects/' + encodeURIComponent(state.currentProject));
    } catch (err) {
      return null;   // 拉不到就退化成手填路径
    }
    return state.projectDetail;
  }
  function renderSkillModal(d) {
    const available = d.available !== false;
    const missing = d.missing || [];
    openModal(
      '<div class="modal-head"><div><h2>' + esc(d.name) + '</h2>' +
        '<div class="sub mono">' + esc(d.id) + ' · v' + esc(d.version) + ' · ' + esc(catLabel(d.category)) + '</div></div>' +
        '<div class="row gap close"><span class="badge ' + (available ? 'ok' : 'warn') + '">' + (available ? '依赖就绪' : '缺依赖') + '</span>' +
        '<button type="button" class="icon-btn" data-action="modal-close">✕</button></div></div>' +
      '<div class="modal-body">' +
        (d.summary ? '<p>' + esc(d.summary) + '</p>' : '') +
        (d.description && d.description !== d.summary ? '<p class="muted small" style="white-space:pre-wrap">' + esc(d.description) + '</p>' : '') +
        (!available ? '<div class="panel error-panel small">缺少依赖：<b>' + esc((missing.length ? missing : (d.needs || [])).join(', ')) + '</b>。安装后点「重新扫描」即可。</div>' : '') +
        // 执行优先：输入与历史放前面，端口表和 schema 作为参考信息放后面
        '<div><div class="section-title">执行输入 <span class="muted">不走工作流，直接执行这一个能力</span></div>' +
          '<div id="skill-inputs">' + renderPortFields(d.inputs, exampleInputs(d.inputs)) + '</div></div>' +
        '<div><div class="section-title">参数 <span class="muted">按 JSON Schema 自动渲染</span></div>' +
          '<div id="skill-params">' + renderParamsFields(d.params_schema, d.example_params) + '</div></div>' +
        '<div><div class="section-title">最近执行 <span class="muted">同一技能的历史单步执行</span></div>' +
          '<div id="skill-runs" class="skill-runs"><div class="skeleton" style="height:44px"></div></div></div>' +
        '<div class="cols-2">' +
          '<div><div class="section-title">输入端口</div>' + portsTable(d.inputs) + '</div>' +
          '<div><div class="section-title">输出端口</div>' + portsTable(d.outputs) + '</div>' +
        '</div>' +
        '<details class="panel"><summary>params_schema（JSON Schema）</summary><pre class="code">' +
          esc(JSON.stringify(d.params_schema || {}, null, 2)) + '</pre></details>' +
      '</div>' +
      '<div class="modal-foot"><span class="left muted small">' + (d.deterministic ? '确定性执行' : '非确定性') + (d.gpu ? ' · 需要 GPU' : '') + '</span>' +
        '<button type="button" class="btn ghost" data-action="modal-close">关闭</button>' +
        '<button type="button" class="btn primary" data-action="skill-run"' + (available ? '' : ' disabled') + '>' + icon('play') + '单步执行</button>' +
      '</div>', { wide: true });
    state.skillDetail = d;
    paintSkillRuns(d.id);
  }

  /* 技能的历次单步执行：可直接看运行详情，或用那次参数再执行一次 */
  async function paintSkillRuns(skillId) {
    const box = el('skill-runs');
    if (!box) return;
    let runs = [];
    try {
      const q = new URLSearchParams({ limit: '6', skill: skillId });
      if (state.currentProject) q.set('project', state.currentProject);
      runs = (await api(API + '/runs?' + q.toString())).runs || [];
    } catch (err) {
      box.innerHTML = '<div class="muted small">执行记录读取失败：' + esc(err.message) + '</div>';
      return;
    }
    if (!runs.length) {
      box.innerHTML = '<div class="muted small">这个技能还没有单步执行记录。</div>';
      return;
    }
    box.innerHTML = runs.map((r) =>
      '<div class="skill-run-row">' +
        '<span class="dot ' + statusClass(r.status) + '"></span>' +
        '<b>' + esc(statusText(r.status)) + '</b>' +
        '<span class="mono muted">' + esc(fmtDur(r.duration_s)) + '</span>' +
        '<span class="muted">' + esc(relativeTime(r.started_at)) + '</span>' +
        '<span class="spacer"></span>' +
        '<button type="button" class="btn ghost tiny" data-action="skill-rerun" data-run="' + esc(r.run_id) + '">用这次参数再执行</button>' +
        '<button type="button" class="btn ghost tiny" data-action="skill-open-run" data-run="' + esc(r.run_id) + '">查看</button>' +
      '</div>'
    ).join('');
  }

  async function skillRerun(runId) {
    const d = state.skillDetail;
    if (!d || !runId) return;
    try {
      const detail = await api(API + '/runs/' + encodeURIComponent(runId));
      const step = (detail.steps || [])[0] || {};
      const res = await api(API + '/runs/' + encodeURIComponent(runId) + '/rerun', { method: 'POST' });
      noteRunStarted();
      toast('已按上次输入与参数再执行：' + res.run_id, 'ok');
      closeModal();
      state.runMode = 'runs';
      go('runs', res.run_id);
      void step;
    } catch (err) {
      toast(err.message, 'err');
    }
  }
  async function runSkillFromModal() {
    const d = state.skillDetail;
    if (!d) return;
    const modal = el('modal');
    const schema = d.params_schema || {};
    const required = new Set(schema.required || []);
    const definitions = Object.fromEntries(Object.entries(schema.properties || {}).map(([name, value]) =>
      [name, { ...schemaMeta(value), required: required.has(name) }]));
    const inputs = readFields(modal.querySelector('#skill-inputs'), 'port', d.inputs);
    const params = readFields(modal.querySelector('#skill-params'), 'param', definitions);
    const invalid = inputs.invalid || params.invalid;
    if (invalid) { invalid.focus(); return; }
    const version = state.viewVersion;
    const btn = modal.querySelector('[data-action="skill-run"]');
    if (btn) btn.disabled = true;
    try {
      const res = await api(API + '/skills/' + encodeURIComponent(d.id) + '/run', { method: 'POST', body: { inputs: inputs.values, params: params.values, project: state.currentProject } });
      if (state.viewVersion !== version) return;
      closeModal();
      noteRunStarted();
      toast('已提交执行：' + res.run_id, 'ok');
      state.runMode = 'runs';
      go('runs', res.run_id);
    } catch (err) {
      if (state.viewVersion !== version) return;
      if (!showRequestFieldErrors(modal, err)) toast(err.message, 'err');
      if (btn) btn.disabled = false;
    }
  }

  /* ================================================================ 工作流 */
  async function loadWorkflows() {
    try {
      const data = await api(API + '/workflows');
      state.workflows = data.workflows || [];
      return data;
    } catch (err) {
      toast(err.message, 'err');
      return null;
    }
  }
  async function renderWorkflowsView(selectName) {
    const root = el('view-workflows');
    const version = state.viewVersion;
    root.innerHTML = '<div class="wf-layout">' +
      '<aside class="panel wf-list-panel"><div class="panel-head"><div><span class="section-kicker">LIBRARY</span><h3>工作流</h3></div><span class="spacer"></span>' +
        '<span class="muted small" id="wf-count"></span><button type="button" class="btn ghost icon-only small" data-action="wf-reload" aria-label="重新扫描工作流" title="重新扫描">' + icon('refresh') + '</button></div>' +
        '<div class="wf-list-tools"><input id="wf-filter" type="search" aria-label="搜索工作流" placeholder="搜索名称、分组或标签" value="' + esc(state.workflowQuery) + '"></div>' +
        '<div id="wf-groups" class="wf-groups" role="group" aria-label="按任务分组筛选"></div>' +
        '<div id="wf-list" class="wf-list"><div class="skeleton" style="height:80px"></div></div></aside>' +
      '<section id="wf-detail" class="wf-detail"><div class="panel"><div class="skeleton" style="height:220px"></div></div></section>' +
      '</div>';
    await loadWorkflows();
    if (!currentView('workflows', version)) return;
    paintWorkflowList();
    if (!state.workflows.length) {
      el('wf-detail').innerHTML = emptyHtml('还没有工作流', '把 YAML 放进 ' + 'config/workflows/' + ' 后点「重新扫描」。');
      return;
    }
    const requested = selectName && state.workflows.some((workflow) => workflow.name === selectName) ? selectName : '';
    const cached = state.workflowDetail && state.workflows.some((workflow) => workflow.name === state.workflowDetail.name) ? state.workflowDetail.name : '';
    const name = requested || cached || (state.workflows.find((w) => w.valid) || state.workflows[0]).name;
    await openWorkflow(name);
  }
  function paintWorkflowList() {
    const box = el('wf-list');
    if (!box) return;
    const query = state.workflowQuery.trim().toLowerCase();
    const group = state.workflowGroup || '';
    const list = state.workflows.filter((workflow) => {
      if (group && (workflow.group || '其他') !== group) return false;
      if (!query) return true;
      return [workflow.name, workflow.title, workflow.group, ...(workflow.tags || [])]
        .join(' ').toLowerCase().includes(query);
    });
    paintWorkflowGroups();
    const count = el('wf-count');
    if (count) count.textContent = list.length + ' / ' + state.workflows.length;
    if (!list.length) {
      box.innerHTML = emptyHtml(state.workflows.length ? '没有匹配的工作流' : '还没有工作流',
        state.workflows.length ? '换个分组或关键词试试。' : 'config/workflows/ 下没有 YAML。', 'workflow');
      return;
    }
    const current = state.workflowDetail && state.workflowDetail.name;
    const render = (w) =>
      '<button type="button" class="wf-item ' + (w.valid ? '' : 'invalid') + (w.name === current ? ' active' : '') + '" data-action="wf-open" data-name="' + esc(w.name) + '"' +
        (w.name === current ? ' aria-current="true"' : '') + '>' +
        '<div class="wf-item-top"><span class="dot ' + (w.valid ? 's-succeeded' : 's-failed') + '"></span><b title="' + esc(w.title || w.name) + '">' + esc(w.title || w.name) + '</b></div>' +
        '<div class="meta mono">' + esc(w.name) + ' · ' + (w.steps || 0) + ' 步' + (w.valid ? '' : ' · 定义有误') + '</div>' +
        ((w.tags || []).length ? '<div class="wf-tags">' + w.tags.map((t) => '<span class="chip">' + esc(t) + '</span>').join('') + '</div>' : '') +
      '</button>';
    if (group) {
      // 已选定分组时不再重复标题
      box.innerHTML = list.map(render).join('');
      return;
    }
    // 按分组归类展示，任务类型一目了然
    const buckets = new Map();
    for (const w of list) {
      const key = w.group || '其他';
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key).push(w);
    }
    box.innerHTML = [...buckets.entries()].map(([name, items]) =>
      '<div class="wf-group"><div class="wf-group-head"><span>' + esc(name) + '</span><i>' + items.length + '</i></div>' +
      items.map(render).join('') + '</div>'
    ).join('');
  }

  function paintWorkflowGroups() {
    const box = el('wf-groups');
    if (!box) return;
    const counts = new Map();
    for (const w of state.workflows) {
      const key = w.group || '其他';
      counts.set(key, (counts.get(key) || 0) + 1);
    }
    const active = state.workflowGroup || '';
    const chip = (value, label, total) =>
      '<button type="button" class="wf-group-chip' + (value === active ? ' active' : '') + '" data-action="wf-group" data-group="' + esc(value) + '"' +
      ' aria-pressed="' + (value === active) + '">' + esc(label) + '<i>' + total + '</i></button>';
    box.innerHTML = chip('', '全部', state.workflows.length) +
      [...counts.entries()].map(([name, total]) => chip(name, name, total)).join('');
  }
  async function openWorkflow(name) {
    if (!name) return;
    const detail = el('wf-detail');
    const version = state.viewVersion;
    state.workflowDetail = null;
    const request = state.workflowRequest = (state.workflowRequest || 0) + 1;
    if (state.auditInput && name !== 'audit-labels') state.auditInput = null;
    if (detail) detail.innerHTML = '<div class="panel"><div class="skeleton" style="height:220px"></div></div>';
    try {
      const [d] = await Promise.all([
        api(API + '/workflows/' + encodeURIComponent(name)),
        ensureProjectDetail(),
        loadModelRepo(),
      ]);
      if (!currentView('workflows', version) || state.workflowRequest !== request) return;
      state.workflowDetail = d;
      renderWorkflowDetail(d);
      paintWorkflowList();
    } catch (err) {
      if (!currentView('workflows', version) || state.workflowRequest !== request) return;
      toast(err.message, 'err');
      if (detail) {
        detail.innerHTML = '<div class="panel error-panel"><div class="panel-head"><h3>无法加载工作流</h3></div><p>' + esc(err.message) + '</p></div>';
      }
    }
  }
  function renderWorkflowDetail(d) {
    const box = el('wf-detail');
    if (!box) return;
    const spec = d.spec || {};
    box.innerHTML = workflowDetailTemplate(d, {
      inputsHtml: renderPortFields(spec.inputs, d.name === 'audit-labels' ? state.auditInput : null),
      paramsHtml: renderWorkflowParams(spec.params),
      admin: isAdmin(),
    });
  }
  async function runWorkflowFromForm() {
    const d = state.workflowDetail;
    if (!d) return;
    if (!d.valid) { toast('工作流定义有误，无法运行', 'err'); return; }
    const box = el('wf-detail');
    const inputs = readFields(box.querySelector('#wf-inputs'), 'port', d.spec?.inputs);
    const params = readFields(box.querySelector('#wf-params'), 'wparam');
    const invalid = inputs.invalid || params.invalid;
    if (invalid) { invalid.focus(); return; }
    const version = state.viewVersion;
    const buttons = box.querySelectorAll('[data-action="wf-run"]');
    buttons.forEach((b) => { b.disabled = true; });
    try {
      const res = await api(API + '/runs', { method: 'POST', body: { workflow: d.name, inputs: inputs.values, params: params.values, project: state.currentProject || null } });
      if (!currentView('workflows', version)) return;
      noteRunStarted();
      toast('已提交运行：' + res.run_id, 'ok');
      state.runMode = 'runs';
      go('runs', res.run_id);
    } catch (err) {
      if (!currentView('workflows', version)) return;
      if (!showRequestFieldErrors(box, err)) toast(err.message, 'err');
      buttons.forEach((b) => { b.disabled = false; });
    }
  }

  /* ================================================================ 运行监控 */
  const RUN_PAGE = 100;

  async function loadRuns(append = false) {
    const version = state.viewVersion;
    const request = ++state.runListRequest;
    const offset = append ? state.runs.length : 0;
    const limit = append ? RUN_PAGE : Math.min(500, Math.max(RUN_PAGE, state.runs.length));
    try {
      const data = await api(projectRunsUrl(limit, offset));
      if (!currentView('runs', version) || request !== state.runListRequest) return null;
      const page = data.runs || [];
      state.runs = append ? [...new Map([...state.runs, ...page].map(row => [row.run_id, row])).values()] : page;
      state.runMore = page.length === limit;
      return state.runs;
    } catch (err) {
      if (currentView('runs', version) && request === state.runListRequest) toast(err.message, 'err');
      return null;
    }
  }

  async function renderRunsView(runId) {
    const root = el('view-runs');
    const version = state.viewVersion;
    state.runList?.dispose();
    state.runList = null;
    state.runs = [];
    const mode = state.runMode;
    root.innerHTML = '<div class="runs-layout">' +
      '<aside class="panel run-list-panel"><div class="panel-head"><h3>项目运行</h3><span class="spacer"></span>' +
        '<button type="button" class="btn ghost small" data-action="runs-compare" title="对比两次运行的指标与参数">对比</button>' +
        '<button type="button" class="btn ghost small" data-action="runs-refresh">刷新</button>' +
        (isAdmin() ? '<button type="button" class="btn ghost small" data-action="runs-purge" title="批量删除已结束的运行">清理</button>' : '') + '</div>' +
        '<div class="run-switch" aria-label="记录类型">' +
        [['runs', '运行记录'], ['delivery', '交付包']].map(([id, name]) =>
          '<button type="button" class="btn ghost small" data-action="run-mode" data-mode="' + id +
          '" aria-pressed="' + (mode === id) + '">' + name + '</button>').join('') + '</div>' +
        '<input id="run-filter" type="search" aria-label="过滤运行记录" placeholder="搜索工作流或运行 ID" value="' + esc(state.runFilter) + '">' +
        '<div id="run-list" class="run-list"><div class="skeleton" style="height:90px"></div></div>' +
        '<div class="run-list-foot"><span class="muted small" id="run-count"></span>' +
        '<button type="button" class="btn ghost tiny" data-action="runs-more" hidden>加载更多</button></div></aside>' +
      '<section id="run-main" class="run-main" aria-label="运行详情">' +
        emptyHtml('选择一次运行', mode === 'delivery' ? '选择已有交付包的运行，查看生成时间或下载。' : '提交工作流后会自动跳转到对应记录。') +
        '</section></div>';
    const runs = await loadRuns();
    if (!currentView('runs', version) || mode !== state.runMode) return;
    if (!runs) {
      el('run-list').innerHTML = emptyHtml('运行列表加载失败', '点击刷新重试。');
      return;
    }
    paintRunList();
    const selected = runId || (runs.some(row => row.run_id === state.selectedRun) ? state.selectedRun : runs[0]?.run_id);
    if (mode === 'delivery') state.runTab = 'delivery';
    if (selected) await selectRun(selected);
    if (currentView('runs', version)) startRunListPoll();
  }

  function startRunListPoll() {
    clearTimer('list');
    state.intervals.list = setInterval(async () => {
      if (document.hidden || state.view !== 'runs' || state.runMode !== 'runs') return;
      if (await loadRuns()) paintRunList();
    }, 5000);
  }

  function dayLabel(day) {
    if (!day) return '';
    const today = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    const todayStr = `${today.getFullYear()}-${pad(today.getMonth() + 1)}-${pad(today.getDate())}`;
    const y = new Date(today);
    y.setDate(y.getDate() - 1);
    const yStr = `${y.getFullYear()}-${pad(y.getMonth() + 1)}-${pad(y.getDate())}`;
    if (day === todayStr) return '今天';
    if (day === yStr) return '昨天';
    return day.slice(5);   // 10-16 这种
  }

  function paintRunList(reset = false) {
    const box = el('run-list');
    if (!box || state.view !== 'runs') return;
    const q = state.runFilter.trim().toLowerCase();
    const list = state.runs.filter((r) => !q ||
      String(r.run_id || '').toLowerCase().includes(q) ||
      String(r.workflow || '').toLowerCase().includes(q));
    el('run-count').textContent = list.length + ' / ' + state.runs.length + ' 条';
    el('view-runs').querySelector('[data-action="runs-more"]').hidden = !state.runMore;
    if (!list.length) {
      state.runList?.dispose();
      state.runList = null;
      box.innerHTML = emptyHtml(
        state.runs.length ? '没有匹配的运行' : state.runMode === 'delivery' ? '还没有交付包' : '还没有运行',
        state.runs.length ? '试试其他关键词。' : '在工作流运行完成后，可以生成离线交付包。');
      return;
    }
    // 按日期分段：虚拟列表行高固定，塞不进"日期分隔行"，
    // 所以给当天第一条打一个日期角标，滚动和定位都不受影响。
    let prevDay = '';
    const rows = list.map((r) => {
      const day = String(r.started_at || '').slice(0, 10);
      const first = day && day !== prevDay;
      prevDay = day || prevDay;
      return { ...r, _dayFirst: first, _dayLabel: first ? dayLabel(day) : '' };
    });
    state.runList ||= mountVirtualList(box, { rowHeight: runRowHeight, render: (r) => {
      const running = r.status === 'running' || r.status === 'pending';
      // 行本身用 div[role=button]：里面要放「中断」按钮，button 不能嵌套 button
      return '<div role="button" tabindex="0" class="run-item' + (r.run_id === state.selectedRun ? ' active' : '') + (running ? ' is-running' : '') +
        '" data-action="run-select" data-virtual-key="' + esc(r.run_id) + '" data-id="' + esc(r.run_id) + '">' +
        (r._dayFirst && r._dayLabel ? '<span class="run-day-tag">' + esc(r._dayLabel) + '</span>' : '') +
        (running
          ? '<button type="button" class="run-kill" data-action="run-kill" data-id="' + esc(r.run_id) +
            '" title="中断这次运行" aria-label="中断 ' + esc(r.run_id) + '">✕</button>'
          : '') +
        '<div class="run-item-top"><span class="dot ' + statusClass(r.status) + '"></span><b>' + esc(r.workflow || '未知工作流') + '</b>' +
          (r.skill ? '<span class="badge">单步</span>' : '') + '</div>' +
        '<div class="meta"><span>' + esc(statusText(r.status)) + '</span>' +
          (isTerminal(r.status) ? '<span>' + esc(fmtDur(r.duration_s)) + '</span>' : clockSpan(r.started_at, '')) +
          (r.key_metrics && r.key_metrics.mAP50
            ? '<span class="run-map">mAP50 ' + esc(Number(r.key_metrics.mAP50).toFixed(4)) + '</span>'
            : '') +
          '<span>' + esc(fmtTime(r.deliverable?.updated_at || r.started_at)) + '</span></div>' +
        '<div class="rid">' + esc(r.run_id) + '</div></div>';
    } });
    state.runList.update(rows, { reset });
    startClockTicker();
  }

  async function selectRun(runId) {
    if (!runId) return;
    const selection = ++state.runSelection;
    const isCurrent = () => state.view === 'runs' && selection === state.runSelection && state.selectedRun === runId;
    const changed = state.selectedRun !== runId;
    state.selectedRun = runId;
    if (changed) {
      state.events = [];
      state.lastSeq = 0;
      state.eventError = '';
      state.runSig = '';
      state.runDetail = null;
      state.runTab = state.runMode === 'delivery' ? 'delivery' : 'results';
    }
    setRunHash(runId);
    paintRunList();
    stopRunPolling();
    const main = el('run-main');
    if (main && (changed || !state.runDetail)) main.innerHTML = '<div class="panel"><div class="skeleton" style="height:260px"></div></div>';
    const detail = await loadRunDetail(runId, true, selection);
    if (!detail || !isCurrent()) return;
    await loadInitialEvents(runId, selection);
    if (isCurrent() && detail.live) startRunPolling(runId, selection);
  }
  function detailSig(d) {
    return JSON.stringify([
      d.status, d.live, d.error, d.deliverable?.updated_at, d.task,
      d.duration_s, d.run_size, d.warnings, d.inputs, d.params, d.outputs,
      (d.steps || []).map((s) => [
        s.id, s.status, s.attempts, s.duration_s, s.error, s.message,
        s.warnings, s.skip_reason, s.artifact_count, s.metrics,
      ]),
      (d.artifacts || []).map((a) => [a.id, a.path, a.size, a.exists, a.url]),
    ]);
  }
  async function loadRunDetail(runId, force, selection = state.runSelection) {
    const version = state.viewVersion;
    const current = () => currentView('runs', version) && state.selectedRun === runId && state.runSelection === selection;
    try {
      const detail = await api(API + '/runs/' + encodeURIComponent(runId));
      if (!current()) return null;
      if (detail.project && detail.project !== state.currentProject) throw new Error('这条运行属于其他项目。');
      state.runDetail = detail;
      const sig = detailSig(detail);
      if (force || sig !== state.runSig) {
        state.runSig = sig;
        paintRunDetail();
      } else {
        paintRunProgress();
      }
      return detail;
    } catch (err) {
      if (!current()) return null;
      state.runDetail = null;
      const main = el('run-main');
      main.innerHTML = '<div class="panel error-panel"><h3>无法加载运行</h3><p>' + esc(err.message) +
        '</p><div class="form-actions"><button type="button" class="btn ghost small" data-action="run-refresh">重试</button>' +
        '<button type="button" class="btn ghost small" data-action="run-reset">返回列表</button></div></div>';
      stopRunPolling();
      return null;
    }
  }

  async function loadInitialEvents(runId, selection) {
    try {
      const data = await api(API + '/runs/' + encodeURIComponent(runId) + '/events?since=0&timeout_s=0');
      if (state.view !== 'runs' || state.runSelection !== selection || state.selectedRun !== runId) return;
      state.events = (data.events || []).slice(-1200);
      state.lastSeq = data.last_seq || 0;
      state.eventError = '';
      paintEvents(true);
      paintRunProgress();
    } catch (err) {
      if (state.runSelection !== selection) return;
      state.eventError = err.message || '事件读取失败';
      if (el('event-console')) paintEvents(false);
    }
  }

  function startRunPolling(runId, selection) {
    stopRunPolling();
    startClockTicker();
    const token = state.eventToken;
    const active = () => token === state.eventToken && selection === state.runSelection && state.view === 'runs';

    const startLongPoll = () => {
      if (!active()) return;
      const controller = state.eventController = new AbortController();
      const loop = async () => {
        if (!active() || document.hidden) return;
        try {
          const q = new URLSearchParams({ since: String(state.lastSeq), timeout_s: '8' });
          const data = await api(API + '/runs/' + encodeURIComponent(runId) + '/events?' + q, { signal: controller.signal });
          if (!active()) return;
          const events = data.events || [];
          state.lastSeq = data.last_seq || state.lastSeq;
          appendEvents(events);
          if (events.length || isTerminal(data.run_status)) {
            const detail = await loadRunDetail(runId, false, selection);
            if (!active() || (detail && !detail.live)) {
              if (active() && await loadRuns()) paintRunList();
              return;
            }
          }
          setTimeout(loop, events.length ? 30 : 250);
        } catch (err) {
          if (active()) setTimeout(loop, 2500);
        }
      };
      loop();
    };

    // 优先使用 SSE 实时事件流，不支持或断开时平滑降级到长轮询
    if (typeof window.EventSource === 'function') {
      try {
        let refreshTimer = null;
        const scheduleDetailRefresh = () => {
          if (refreshTimer) return;
          refreshTimer = setTimeout(async () => {
            refreshTimer = null;
            if (!active()) return;
            const detail = await loadRunDetail(runId, false, selection);
            if (!active() || (detail && !detail.live)) {
              stopRunPolling();
              if (active() && await loadRuns()) paintRunList();
            }
          }, 220);
        };
        const streamUrl = API + '/runs/' + encodeURIComponent(runId) + '/stream?since=' + encodeURIComponent(String(state.lastSeq || 0));
        const es = state.eventSource = new window.EventSource(streamUrl);
        es.onmessage = (msg) => {
          if (!active()) { es.close(); return; }
          try {
            const ev = JSON.parse(msg.data);
            const seq = Number(ev.seq || 0);
            if (seq > state.lastSeq) state.lastSeq = seq;
            appendEvents([ev]);
            if (String(ev.type || '').startsWith('step.') || String(ev.type || '').startsWith('run.') || ev.type === 'artifact.created') {
              scheduleDetailRefresh();
            }
          } catch (err) { /* 忽略畸形事件 */ }
        };
        es.addEventListener('done', async () => {
          es.close();
          if (state.eventSource === es) state.eventSource = null;
          if (!active()) return;
          await loadRunDetail(runId, true, selection);
          if (active() && await loadRuns()) paintRunList();
        });
        es.onerror = () => {
          es.close();
          if (state.eventSource === es) state.eventSource = null;
          if (active()) startLongPoll();
        };
        return;
      } catch (err) {
        // 降级长轮询
      }
    }
    startLongPoll();
  }

  function metricCards(d) {
    const succeeded = (d.steps || []).filter((s) => s.status === 'succeeded' || s.status === 'cached').length;
    const retries = (d.steps || []).reduce((n, s) => n + Math.max(0, (s.attempts || 1) - 1), 0);
    // 运行中：总耗时用秒表，从 run 开始时间实时累加
    const finished = isTerminal(d.status);
    const totalClock = finished
      ? esc(fmtDur(d.duration_s))
      : clockSpan(d.started_at, '', 'run-clock');
    return statCard('总耗时', fmtDur(d.duration_s), d.live ? '运行中…' : (finished ? '已结束' : '—'), 'clock', '', totalClock) +
      statCard('步骤', succeeded + ' / ' + (d.step_count || 0), '成功 / 总数', 'workflow') +
      statCard('产物', d.artifact_count || 0, '可寻址文件', 'package') +
      statCard('重试', retries, '累计额外尝试', 'refresh') +
      statCard('事件', state.events.length, '增量事件流', 'activity');
  }
  /* 步骤计时：运行中走秒表，已结束用服务端精确时长（毫秒级），没开始显示占位 */
  function stepClockHtml(s) {
    const finished = ['succeeded', 'failed', 'cancelled', 'partial', 'skipped', 'cached', 'blocked'].includes(s.status);
    if (!finished && s.started_at) return clockSpan(s.started_at, '', 'step-clock');
    if (s.duration_s > 0) return '<span class="clock step-clock">' + esc(fmtDur(s.duration_s)) + '</span>';
    const measured = s.started_at && s.finished_at ? elapsedSince(s.started_at, s.finished_at) : null;
    if (measured !== null) return '<span class="clock step-clock">' + esc(fmtDur(measured)) + '</span>';
    return '<span class="clock step-clock">—</span>';
  }

  function stepsHtml(d) {
    const steps = d.steps || [];
    if (!steps.length) return '<div class="empty small">暂无步骤（运行刚开始，稍后自动刷新）。</div>';
    return steps.map((s) => {
      const metrics = Object.entries(s.metrics || {}).slice(0, 8).map((entry) =>
        '<span class="metric">' + esc(entry[0]) + ' <b>' + esc(typeof entry[1] === 'number' ? fmtNum(entry[1]) : entry[1]) + '</b></span>'
      ).join('');
      return '<div class="step">' +
        '<span class="dot ' + statusClass(s.status) + '"></span>' +
        '<div class="step-body">' +
          '<div class="step-line"><b>' + esc(s.id) + '</b><span class="skill mono">' + esc(s.skill) + '</span>' +
            statusBadge(s.status) +
            ((s.attempts || 0) > 1 ? '<span class="badge warn">重试 ' + (s.attempts - 1) + '</span>' : '') +
            stepClockHtml(s) +
            ((s.artifact_count || 0) > 0 ? '<span class="badge cached">' + s.artifact_count + ' 产物</span>' : '') +
          '</div>' +
          (s.message ? '<div class="step-msg">' + esc(s.message) + '</div>' : '') +
          (s.skip_reason && s.status !== 'succeeded' ? '<div class="step-msg muted">' + esc(s.skip_reason) + '</div>' : '') +
          (metrics ? '<div class="metrics">' + metrics + '</div>' : '') +
          (s.error ? '<pre class="error-box">' + esc(s.error) + '</pre>' : '') +
          ((s.warnings || []).map((w) => '<div class="warn-line">⚠ ' + esc(w) + '</div>').join('')) +
        '</div></div>';
    }).join('');
  }

  /* 秒表：只改文本节点，不重绘 DOM，避免打断滚动与焦点 */
  let clockTimer = null;
  function startClockTicker() {
    if (clockTimer) return;
    clockTimer = setInterval(() => {
      const nodes = document.querySelectorAll('[data-clock-since]');
      if (!nodes.length) { stopClockTicker(); return; }
      for (const node of nodes) {
        const seconds = elapsedSince(node.dataset.clockSince, node.dataset.clockUntil || '');
        if (seconds === null) continue;
        const text = fmtElapsed(seconds);
        if (node.textContent !== text) node.textContent = text;
      }
    }, 200);
  }
  function stopClockTicker() {
    if (clockTimer) {
      clearInterval(clockTimer);
      clockTimer = null;
    }
  }
  const RUN_TABS = [
    ['results', '结果'], ['steps', '步骤'], ['events', '事件'], ['artifacts', '产物'],
    ['delivery', '交付包'], ['details', '输入与输出'],
  ];

  function paintRunProgress() {
    const progress = el('run-progress');
    if (progress && state.runDetail) progress.innerHTML = renderRunProgress(state.runDetail, state.events, esc);
  }

  function taskBanner(task) {
    if (!task) return '';
    const published = task.published || {};
    const ok = task.status === 'done';
    const running = task.status === 'running';
    const title = ok && published.name
      ? '已另存为数据集：' + published.name
      : running ? '任务后处理中…' : '任务后处理未完成';
    const meta = [];
    if (published.images != null) meta.push(published.images + ' 张图');
    if (published.classes != null) meta.push(published.classes + ' 类');
    if (task.model) meta.push(task.model);
    if (task.error) meta.push(task.error);
    return '<div class="task-banner ' + (ok ? 'ok' : running ? 'live' : 'err') + '">' +
      '<span class="task-banner-icon">' + icon(ok ? 'package' : running ? 'clock' : 'alert') + '</span>' +
      '<div class="task-banner-body"><b>' + esc(title) + '</b>' +
      (meta.length ? '<span>' + esc(meta.join(' · ')) + '</span>' : '') + '</div>' +
      '<div class="task-banner-actions">' +
      (ok ? '<button type="button" class="btn ghost small" data-action="goto" data-view="data">查看数据集</button>' : '') +
      (task.report && task.report.url
        ? '<a class="btn ghost small" href="' + esc(task.report.url) + '" target="_blank" rel="noopener">打开报告</a>' : '') +
      '</div></div>';
  }

  function paintRunDetail() {
    const main = el('run-main');
    const d = state.runDetail;
    if (!main || !d) return;
    const previousConsole = el('event-console');
    const scroll = previousConsole && previousConsole.scrollHeight - previousConsole.scrollTop - previousConsole.clientHeight > 90
      ? previousConsole.scrollTop : null;
    const focusedTab = main.contains(document.activeElement) ? document.activeElement.dataset.runTab : null;
    main.innerHTML =
      '<div class="panel run-head">' +
        '<div class="run-title"><div><h2>' + esc(d.workflow || '未知工作流') + '</h2>' + statusBadge(d.status) +
          (d.skill ? '<span class="badge" title="不走工作流，直接执行单个技能">单步执行 · ' + esc(d.skill) + '</span>' : '') + '</div>' +
          '<div class="actions">' +
            (d.live ? '<button type="button" class="btn danger small" data-action="run-cancel">取消运行</button>' :
              '<button type="button" class="btn primary small" data-action="run-deliverable">生成交付包</button>') +
            (d.live ? '' : '<button type="button" class="btn small" data-action="run-rerun" title="用同样的输入与参数再跑一次">' + icon('refresh') + '再运行</button>') +
            '<button type="button" class="btn ghost small" data-action="run-refresh">刷新详情</button>' +
            (isAdmin() && !d.live ? '<button type="button" class="btn ghost small" data-action="run-delete">删除</button>' : '') +
          '</div></div>' +
        '<div class="run-sub muted mono">' + esc(d.run_id) + ' · ' + esc(fmtTime(d.started_at)) +
          ' · ' + (isTerminal(d.status) ? esc(fmtDur(d.duration_s)) : clockSpan(d.started_at, '', 'run-clock')) +
          ' · ' + esc(fmtSize(d.run_size)) + '</div>' +
        '<div id="run-progress" class="run-progress" aria-live="polite"></div>' +
        taskBanner(d.task) +
        (d.error ? '<pre class="error-box">' + esc(d.error) + '</pre>' : '') +
        ((d.warnings || []).map((w) => '<div class="warn-line">⚠ ' + esc(w) + '</div>').join('')) +
      '</div>' +
      '<div class="panel run-inspector"><nav class="run-tabs" role="tablist" aria-label="运行详情分区">' +
        RUN_TABS.map(([id, label]) => '<button type="button" class="btn ghost small" role="tab" data-action="run-tab" data-run-tab="' + id +
          '" aria-selected="' + (state.runTab === id) + '" aria-pressed="' + (state.runTab === id) + '" aria-controls="run-tab-content">' + label +
          (id === 'artifacts' ? ' ' + (d.artifact_count || 0) : '') + '</button>').join('') +
      '</nav><div id="run-tab-content" class="run-tab-content" role="tabpanel" tabindex="0"></div></div>';
    paintRunProgress();
    paintRunTab();
    startClockTicker();
    // 运行可能已结束，但“另存数据集/报告”在后台完成后处理；保持短轮询直到任务收尾。
    stopTaskPoll();
    if (d.task && d.task.status === 'running' && state.selectedRun === d.run_id) {
      state.taskPoll = setTimeout(() => {
        if (state.view === 'runs' && state.selectedRun === d.run_id && !document.hidden) {
          loadRunDetail(d.run_id, true, state.runSelection);
        }
      }, 2500);
    }
    if (scroll !== null && el('event-console')) el('event-console').scrollTop = scroll;
    if (focusedTab) main.querySelector('[data-run-tab="' + focusedTab + '"]')?.focus({ preventScroll: true });
  }

  function paintRunTab() {
    const box = el('run-tab-content');
    const d = state.runDetail;
    if (!box || !d) return;
    document.querySelectorAll('[data-run-tab]').forEach((button) => {
      const selected = String(button.dataset.runTab === state.runTab);
      button.setAttribute('aria-pressed', selected);
      button.setAttribute('aria-selected', selected);
      button.tabIndex = selected === 'true' ? 0 : -1;
    });
    if (state.runTab === 'events') {
      const f = state.eventFilter || 'all';
      const chip = (id, label) => '<button type="button" class="btn ghost tiny" data-action="event-filter" data-filter="' + id +
        '" aria-pressed="' + (f === id) + '">' + label + '</button>';
      box.innerHTML = '<div class="panel-head"><h3>事件流</h3><span class="spacer"></span><span id="event-count" class="muted small"></span></div>' +
        '<div class="ev-tools">' +
          chip('all', '全部') + chip('step', '步骤') + chip('warn', '告警与错误') + chip('artifact', '产物') +
          '<input type="search" id="event-search" placeholder="搜索步骤/消息…" value="' + esc(state.eventQuery || '') + '" aria-label="过滤事件">' +
          '<button type="button" class="btn ghost tiny" id="event-pause" data-action="event-pause" aria-pressed="' + Boolean(state.eventPaused) + '">' +
            (state.eventPaused ? '恢复滚动' : '暂停滚动') + '</button>' +
        '</div>' +
        '<div class="event-console" id="event-console" tabindex="0"></div>';
      const searchInp = el('event-search');
      if (searchInp) {
        searchInp.addEventListener('input', () => {
          state.eventQuery = searchInp.value || '';
          paintEvents(false);
        });
      }
      paintEvents(true);
    } else if (state.runTab === 'results') {
      box.innerHTML = renderRunResults(d, (state.runDetail && state.runDetail.artifacts) || [], esc);
    } else if (state.runTab === 'artifacts') {
      box.innerHTML = '<div id="artifact-grid" class="gallery"></div>';
      paintArtifacts();
    } else if (state.runTab === 'delivery') {
      const delivery = d.deliverable;
      box.innerHTML = delivery
        ? '<div class="delivery-row"><div><h3>离线 HTML 交付包</h3><p class="muted small">' +
          esc(fmtTime(delivery.updated_at)) + ' · ' + esc(fmtSize(delivery.size)) + '</p></div>' +
          '<a class="btn primary small" href="' + esc(delivery.url) + '" download>下载交付包</a></div>'
        : emptyHtml('这次运行还没有交付包', d.live ? '运行结束后即可生成。' : '点击上方「生成交付包」，汇总步骤、产物和复现信息。');
    } else if (state.runTab === 'details') {
      box.innerHTML = '<pre class="code">' + esc(JSON.stringify({ inputs: d.inputs, params: d.params, outputs: d.outputs }, null, 2)) + '</pre>';
    } else {
      box.innerHTML = '<div class="stat-grid run-stats">' + metricCards(d) + '</div><div class="steps" id="run-steps">' + stepsHtml(d) + '</div>';
    }
  }

  function eventSummary(ev) {
    if (ev.message) return ev.message;
    switch (ev.type) {
      case 'run.started': return '工作流开始：' + (ev.workflow || '') + ' · ' + ((ev.steps || []).length) + ' 步';
      case 'run.finished': return '结束：' + statusText(ev.status) + ' · 耗时 ' + fmtDur(ev.duration_s);
      case 'step.started': return (ev.step_id || '') + ' 开始（' + (ev.skill || '') + '）';
      case 'step.finished': return (ev.step_id || '') + ' ' + statusText(ev.status) + ' · ' + fmtDur(ev.duration_s) + (ev.error ? ' · ' + ev.error : '');
      case 'step.skipped': return (ev.step_id || '') + ' 跳过：' + (ev.reason || '');
      case 'step.blocked': return (ev.step_id || '') + ' 阻塞：' + (ev.reason || '');
      case 'step.retry': return (ev.step_id || '') + ' 重试 ' + ev.attempt + '/' + ev.max_attempts;
      case 'step.cached': return (ev.step_id || '') + ' 复用缓存（' + (ev.input_hash || '') + '）';
      case 'step.foreach': return (ev.step_id || '') + ' foreach 共 ' + ev.total + ' 项，并发 ' + ev.concurrency;
      case 'step.item': return (ev.step_id || '') + ' 第 ' + (ev.done || 0) + '/' + (ev.total || 0) + ' 项完成';
      case 'artifact.created': {
        const a = ev.artifact || {};
        return '产物 ' + (a.kind || '') + '：' + (a.path || '');
      }
      case 'progress': return '进度 ' + (ev.done || 0) + '/' + (ev.total || 0) + (ev.message ? ' · ' + ev.message : '');
      case 'log': return '[' + (ev.level || 'info') + '] ' + (ev.message || '');
      default: {
        const keys = Object.keys(ev).filter((k) => ['seq', 'ts', 'type', 'run_id', 'step_id'].indexOf(k) < 0);
        const brief = {};
        keys.slice(0, 6).forEach((k) => { brief[k] = ev[k]; });
        let text;
        try { text = JSON.stringify(brief); } catch (err) { text = ''; }
        return text.length > 160 ? text.slice(0, 160) + '…' : text;
      }
    }
  }
  function eventRow(ev) {
    const type = String(ev.type || '');
    let cls = 't-other';
    if (type.indexOf('run.') === 0) cls = 't-run';
    else if (type.indexOf('step.') === 0) cls = 't-step';
    if (ev.level === 'error' || type === 'error') cls += ' t-error';
    else if (ev.level === 'warning') cls += ' t-warn';
    const step = ev.step_id ? '<span class="ev-step">[' + esc(ev.step_id) + ']</span> ' : '';
    return '<div class="ev"><span class="ev-time">' + esc(fmtClock(ev.ts)) + '</span>' +
      '<span class="ev-type ' + cls + '" title="' + esc(type) + '">' + esc(type) + '</span>' +
      '<span class="ev-msg">' + step + esc(eventSummary(ev)) + '</span></div>';
  }
  function eventMatches(ev) {
    const f = state.eventFilter || 'all';
    const type = String(ev.type || '');
    if (f === 'step' && !type.startsWith('step.') && !type.startsWith('run.')) return false;
    if (f === 'warn' && ev.level !== 'error' && ev.level !== 'warning' && type !== 'error' && ev.status !== 'failed') return false;
    if (f === 'artifact' && type !== 'artifact.created') return false;
    const q = (state.eventQuery || '').trim().toLowerCase();
    if (!q) return true;
    const hay = (type + ' ' + (ev.step_id || '') + ' ' + eventSummary(ev)).toLowerCase();
    return hay.includes(q);
  }
  function paintEvents(scrollBottom) {
    const box = el('event-console');
    if (!box) return;
    const visible = state.events.filter(eventMatches);
    box.innerHTML = state.eventError
      ? '<div class="empty small"><div class="empty-icon">' + icon('alert') + '</div><b>事件读取失败</b><span>' + esc(state.eventError) + '</span><button type="button" class="btn ghost small" data-action="event-retry">重试</button></div>'
      : visible.length
        ? visible.map(eventRow).join('')
        : '<div class="empty small">' + (state.events.length ? '当前筛选条件下没有匹配的事件。' : '暂无事件：运行提交后事件会自动出现。') + '</div>';
    if (scrollBottom !== false && !state.eventPaused) box.scrollTop = box.scrollHeight;
    const c = el('event-count');
    if (c) c.textContent = visible.length === state.events.length ? String(state.events.length) : (visible.length + ' / ' + state.events.length);
  }
  function appendEvents(list) {
    if (!list || !list.length) return;
    state.eventError = '';
    const box = el('event-console');
    const nearBottom = box ? (box.scrollHeight - box.scrollTop - box.clientHeight < 90) : true;
    state.events = state.events.concat(list);
    paintRunProgress();
    if (state.events.length > 1200) {
      state.events = state.events.slice(-900);
      paintEvents(nearBottom);
      return;
    }
    const matched = list.filter(eventMatches);
    if (box && matched.length) {
      const placeholder = box.querySelector('.empty');
      if (placeholder) placeholder.remove();
      box.insertAdjacentHTML('beforeend', matched.map(eventRow).join(''));
      if (nearBottom && !state.eventPaused) box.scrollTop = box.scrollHeight;
    }
    const c = el('event-count');
    if (c) {
      const total = state.events.length;
      const shown = (state.eventFilter === 'all' && !(state.eventQuery || '').trim())
        ? total : state.events.filter(eventMatches).length;
      c.textContent = shown === total ? String(total) : (shown + ' / ' + total);
    }
  }
  function paintArtifacts() {
    const box = el('artifact-grid');
    if (!box) return;
    const arts = (state.runDetail && state.runDetail.artifacts) || [];
    if (!arts.length) {
      box.innerHTML = '<div class="empty small">运行还没有产物；图片 / 标注 / 报告会显示在这里。</div>';
      return;
    }
    box.innerHTML = arts.map((a) => {
      const name = String(a.path || '').split('/').pop() || a.id;
      const size = fmtSize(a.size);
      if (a.is_image && a.exists && a.url) {
        return '<figure class="art"><button type="button" class="art-thumb" data-action="preview" data-url="' + esc(a.url) +
          '" data-caption="' + esc(name + ' · ' + size) + '"><img loading="lazy" src="' + esc(a.url) + '" alt="' + esc(name) + '"></button>' +
          '<figcaption><span class="art-name" title="' + esc(a.path) + '">' + esc(name) + '</span>' +
          '<span class="muted">' + esc(a.kind) + ' · ' + size + '</span>' +
          '<span class="row gap"><button type="button" class="btn ghost tiny" data-action="copy" data-text="' + esc(a.path) + '">路径</button>' +
          '<a class="btn ghost tiny" href="' + esc(a.download_url || a.url) + '">下载</a></span></figcaption></figure>';
      }
      return '<div class="art file"><div class="art-file-icon">' + esc(extOf(name)) + '</div>' +
        '<div class="art-file-body"><span class="art-name" title="' + esc(a.path) + '">' + esc(name) + '</span>' +
        '<span class="muted">' + esc(a.kind) + ' · ' + size + '</span>' +
        '<span class="row gap"><button type="button" class="btn ghost tiny" data-action="copy" data-text="' + esc(a.path) + '">路径</button>' +
        (a.is_dir ? '<a class="btn ghost tiny" ' + (a.browse_url ? 'href="' + esc(a.browse_url) + '"' : '') + '>浏览目录</a>' : (a.exists && a.download_url ? '<a class="btn ghost tiny" href="' + esc(a.download_url) + '">下载</a>' : '<span class="badge err">文件缺失</span>')) +
        (isAdmin() && /\.ya?ml$/i.test(a.path || '') && a.exists && a.url
          ? '<button type="button" class="btn ghost tiny" data-action="artifact-install" data-url="' + esc(a.url) +
            '" data-name="' + esc(String(a.path || '').split('/').pop().replace(/\.ya?ml$/i, '')) + '">安装为工作流</button>'
          : '') +
        '</span></div></div>';
    }).join('');
  }
  /* ---- 列表里直接中断：不用先点开详情 ---- */
  async function killRunFromList(btn) {
    const runId = btn.dataset.id;
    if (!runId) return;
    btn.disabled = true;
    try {
      const res = await api(API + '/runs/' + encodeURIComponent(runId) + '/cancel', { method: 'POST' });
      toast(res.message || '已中断 ' + runId, 'ok');
      await loadRuns();
      paintRunList();
      if (state.selectedRun === runId) await loadRunDetail(runId, true);
    } catch (err) {
      btn.disabled = false;
      toast('中断失败：' + err.message, 'err');
    }
  }

  async function cancelRun() {
    const d = state.runDetail;
    if (!d) return;
    try {
      const res = await api(API + '/runs/' + encodeURIComponent(d.run_id) + '/cancel', { method: 'POST' });
      toast(res.message || '已发送取消请求', 'ok');
      await loadRunDetail(d.run_id, true);
    } catch (err) {
      toast(err.message, 'err');
    }
  }
  /* ---- 再运行：沿用这次运行的输入与参数，起一个新运行 ---- */
  async function rerunRun() {
    const d = state.runDetail;
    if (!d || d.live) return;
    try {
      const res = await api(API + '/runs/' + encodeURIComponent(d.run_id) + '/rerun', { method: 'POST' });
      noteRunStarted();
      toast('已按上次的输入与参数重新运行', 'ok');
      state.runMode = 'runs';
      await loadRuns();
      paintRunList();
      await selectRun(res.run_id);
    } catch (err) {
      toast(err.message, 'err');
    }
  }

  /* ---- 运行对比：并排对比两次运行的指标、参数差异与步骤耗时 ---- */
  function openCompareRunsModal() {
    const runs = state.runs || [];
    if (runs.length < 2) {
      toast('当前项目至少需要 2 条运行记录才能对比', 'info');
      return;
    }
    const defA = runs[1].run_id;
    const defB = state.selectedRun || runs[0].run_id;
    const opts = (sel) => runs.slice(0, 40).map((r) =>
      '<option value="' + esc(r.run_id) + '"' + (r.run_id === sel ? ' selected' : '') + '>' +
      esc((r.workflow || 'run') + ' · ' + r.run_id + ' (' + statusText(r.status) + ')') + '</option>'
    ).join('');
    openModal(
      '<div class="modal-head"><div><h2>运行对比</h2>' +
        '<div class="sub">并排查看关键评估/训练指标变化、参数差异与各步骤耗时</div></div>' +
        '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body">' +
        '<div class="form-grid">' +
          '<div class="field"><span class="field-label">基准运行 A</span><select id="cmp-a">' + opts(defA === defB ? runs[0].run_id : defA) + '</select></div>' +
          '<div class="field"><span class="field-label">对比运行 B</span><select id="cmp-b">' + opts(defB) + '</select></div>' +
        '</div>' +
        '<div id="cmp-body" style="margin-top:14px"><div class="skeleton" style="height:140px"></div></div>' +
      '</div>' +
      '<div class="modal-foot"><button type="button" class="btn ghost" data-action="modal-close">关闭</button></div>'
    );
    const load = async () => {
      const aId = el('cmp-a')?.value;
      const bId = el('cmp-b')?.value;
      const box = el('cmp-body');
      if (!aId || !bId || !box) return;
      if (aId === bId) {
        box.innerHTML = '<div class="empty small">请选择两条不同的运行进行对比。</div>';
        return;
      }
      box.innerHTML = '<div class="skeleton" style="height:140px"></div>';
      try {
        const [a, b] = await Promise.all([
          api(API + '/runs/' + encodeURIComponent(aId)),
          api(API + '/runs/' + encodeURIComponent(bId)),
        ]);
        if (el('cmp-body') === box) box.innerHTML = renderRunCompare(a, b, esc);
      } catch (err) {
        if (el('cmp-body') === box) box.innerHTML = '<div class="error-box">' + esc(err.message) + '</div>';
      }
    };
    el('cmp-a')?.addEventListener('change', load);
    el('cmp-b')?.addEventListener('change', load);
    load();
  }
  /* ---- 交付包：把这次运行汇总成客户可验收的单文件 HTML ---- */
  function openDeliverableModal() {
    const d = state.runDetail;
    if (!d || d.live) return;
    const version = state.viewVersion;
    const selection = state.runSelection;
    const proj = (state.projects || []).find((p) => p.id === state.currentProject) || {};
    openModal(
      '<div class="modal-head"><div><h2>生成交付包</h2>' +
      '<div class="sub">汇总数据 / 类别 / 指标 / 配方 / 产物哈希 / 复现命令，单文件可离线打开</div></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body"><div class="form-grid">' +
        '<div class="field wide"><span class="field-label">标题</span>' +
          '<input type="text" id="dv-title" value="' + esc((d.workflow || '') + ' · 交付包') + '"></div>' +
        '<div class="field"><span class="field-label">客户</span>' +
          '<input type="text" id="dv-client" placeholder="可选，例如 XX 制造"></div>' +
        '<div class="field"><span class="field-label">项目</span>' +
          '<input type="text" id="dv-project" value="' + esc(proj.name || '') + '"></div>' +
        '<div class="field wide"><span class="field-label">交付说明 / 结论</span>' +
          '<input type="text" id="dv-note" placeholder="可选，写在首页的结论或注意事项"></div>' +
        '<div class="field"><span class="field-label">样例图</span>' +
          '<select id="dv-images"><option value="1">内嵌（离线可看）</option><option value="0">不内嵌（体积小）</option></select></div>' +
      '</div>' +
      '<p class="hint">生成后可下载单文件 HTML，同一次运行显示最新生成的版本。</p>' +
      '</div>' +
      '<div class="modal-foot"><button type="button" class="btn ghost" data-action="modal-close">取消</button>' +
      '<button type="button" class="btn primary" id="dv-ok">生成交付包</button></div>'
    );
    const ok = el('dv-ok');
    if (!ok) return;
    ok.addEventListener('click', async () => {
      ok.disabled = true;
      ok.textContent = '生成中…';
      try {
        const res = await api(API + '/runs/' + encodeURIComponent(d.run_id) + '/deliverable', {
          method: 'POST',
          body: {
            title: (el('dv-title').value || '').trim(),
            client: (el('dv-client').value || '').trim(),
            project: (el('dv-project').value || '').trim(),
            note: (el('dv-note').value || '').trim(),
            include_images: (el('dv-images').value || '1') === '1',
            max_images: 12,
          },
        });
        if (!currentView('runs', version) || selection !== state.runSelection) return;
        closeModal();
        toast(res.message || '交付包已生成', 'ok');
        state.runTab = 'delivery';
        await loadRunDetail(d.run_id, true, selection);
      } catch (err) {
        toast(err.message, 'err');
        ok.disabled = false;
        ok.textContent = '生成交付包';
      }
    });
  }

  /* ---------- 批量清理运行 ----------
     运行记录会一直攒，几十上百条之后列表又慢又难找。
     这里给两种口子：一键清空当前项目，或者按日期/状态只删一部分。 */
  const PURGE_RANGES = [
    ['all', '全部', ''],
    ['today', '今天之前', 1],
    ['7d', '7 天前', 7],
    ['30d', '30 天前', 30],
  ];
  const purgeForm = { scope: 'project', range: 'all', onlyFailed: false };

  function purgeCutoff(range) {
    const item = PURGE_RANGES.find(([id]) => id === range);
    const days = item ? item[2] : '';
    if (!days) return '';
    const d = new Date();
    d.setDate(d.getDate() - days);
    const pad = (n) => String(n).padStart(2, '0');
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  }

  function purgeQuery(dryRun) {
    const params = new URLSearchParams();
    if (purgeForm.scope === 'project' && state.currentProject) params.set('project', state.currentProject);
    const cutoff = purgeCutoff(purgeForm.range);
    if (cutoff) params.set('before', cutoff);
    if (purgeForm.onlyFailed) params.set('status', 'failed,cancelled');
    if (dryRun) params.set('dry_run', 'true');
    else params.set('confirm', 'purge');
    return params.toString();
  }

  function purgeBody(stats) {
    const rangeLabel = (PURGE_RANGES.find(([id]) => id === purgeForm.range) || [null, '全部'])[1];
    const scopeLabel = purgeForm.scope === 'project' ? '当前项目' : '全部项目';
    const size = stats ? humanBytes(stats.size || 0) : '—';
    const count = stats ? stats.count : '—';
    const skipped = stats && stats.skipped_active
      ? `<p class="muted small">${stats.skipped_active} 条正在运行的记录会保留。</p>` : '';
    return '<p>范围：<b>' + esc(scopeLabel) + '</b> · 时间：<b>' + esc(rangeLabel) + '</b>' +
      (purgeForm.onlyFailed ? ' · 只删<b>失败/取消</b>的' : ' · 删除所有<b>已结束</b>的') + '</p>' +
      '<p class="purge-count">将删除 <b>' + count + '</b> 条记录，释放约 <b>' + size + '</b>。</p>' +
      skipped +
      '<p class="muted small">正在运行的记录不会被删；删除不可恢复，但工作流定义和数据集不受影响。</p>';
  }

  async function openPurgeDialog() {
    if (!isAdmin()) { toast('只有管理员可以清理运行记录', 'warn'); return; }
    purgeForm.scope = 'project';
    purgeForm.range = 'all';
    purgeForm.onlyFailed = false;
    openModal(
      '<div class="modal-head"><div><h2>清理运行记录</h2></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div id="purge-body" class="modal-body"><p class="muted small">正在统计…</p></div>' +
      '<div class="modal-foot">' +
        '<button type="button" class="btn ghost" data-action="modal-close">取消</button>' +
        '<button type="button" class="btn danger" data-action="purge-confirm">确认删除</button>' +
      '</div>'
    );
    await paintPurgeDialog();
  }

  async function paintPurgeDialog() {
    const box = el('purge-body');
    if (!box) return;
    let stats = null;
    try {
      stats = await api(API + '/runs?' + purgeQuery(true), { method: 'DELETE' });
    } catch (err) {
      box.innerHTML = '<p class="form-error">统计失败：' + esc(err.message) + '</p>';
      return;
    }
    box.innerHTML = purgeBody(stats) +
      '<div class="purge-opts">' +
        '<div class="purge-row"><span>范围</span><div class="seg">' +
          [['project', '当前项目'], ['all', '全部项目']].map(([id, name]) =>
            '<button type="button" class="btn ghost small" data-action="purge-scope" data-scope="' + id +
            '" aria-pressed="' + (purgeForm.scope === id) + '">' + name + '</button>').join('') +
        '</div></div>' +
        '<div class="purge-row"><span>时间</span><div class="seg">' +
          PURGE_RANGES.map(([id, name]) =>
            '<button type="button" class="btn ghost small" data-action="purge-range" data-range="' + id +
            '" aria-pressed="' + (purgeForm.range === id) + '">' + name + '</button>').join('') +
        '</div></div>' +
        '<div class="purge-row"><span>状态</span><div class="seg">' +
          '<button type="button" class="btn ghost small" data-action="purge-status" data-failed="0" aria-pressed="' +
          (!purgeForm.onlyFailed) + '">全部已结束</button>' +
          '<button type="button" class="btn ghost small" data-action="purge-status" data-failed="1" aria-pressed="' +
          (purgeForm.onlyFailed) + '">只删失败</button>' +
        '</div></div>' +
      '</div>';
  }

  async function runPurge() {
    const box = el('purge-body');
    const preview = box ? box.querySelector('.purge-count b') : null;
    const count = preview ? Number(preview.textContent) : 0;
    if (!count) { toast('没有可删除的记录', 'warn'); return; }
    try {
      const res = await api(API + '/runs?' + purgeQuery(false), { method: 'DELETE' });
      toast(`已删除 ${res.deleted || 0} 条运行记录，释放 ${humanBytes(res.size || 0)}`, 'ok');
      closeModal();
      state.selectedRun = null;
      state.runDetail = null;
      await loadRuns();
      paintRunList();
      const main = el('run-main');
      if (main) main.innerHTML = emptyHtml('选择一次运行', '提交工作流后会自动跳转到对应记录。');
    } catch (err) {
      toast('清理失败：' + err.message, 'err');
    }
  }

  function humanBytes(n) {
    const v = Number(n) || 0;
    if (v < 1024) return v + ' B';
    if (v < 1024 * 1024) return (v / 1024).toFixed(1) + ' KB';
    if (v < 1024 * 1024 * 1024) return (v / 1024 / 1024).toFixed(1) + ' MB';
    return (v / 1024 / 1024 / 1024).toFixed(2) + ' GB';
  }

  function deleteRun() {
    const d = state.runDetail;
    if (!d || !isAdmin()) return;
    if (d.live) { toast('运行正在执行，请先取消', 'warn'); return; }
    confirmDialog({
      title: '删除运行目录',
      confirmText: '确认删除',
      body: '<p>将删除 <code>runs/' + esc(d.run_id) + '</code> 及其中全部事件、步骤状态与产物，<b>不可恢复</b>。</p>' +
        '<p class="muted small">仅删除本次运行的目录，不影响工作流定义。删除后同 run_id 可重新使用。</p>',
      onConfirm: async function () {
        await api(API + '/runs/' + encodeURIComponent(d.run_id) + '?confirm=' + encodeURIComponent(d.run_id), { method: 'DELETE' });
        toast('已删除运行 ' + d.run_id, 'ok');
        state.selectedRun = null;
        state.runDetail = null;
        state.events = [];
        state.runSig = '';
        try { history.replaceState(null, '', location.pathname + location.search + '#/runs'); } catch (err) { /* 忽略 */ }
        await loadRuns();
        paintRunList();
        const main = el('run-main');
        if (main) {
          if (state.runs.length) await selectRun(state.runs[0].run_id);
          else main.innerHTML = emptyHtml('还没有运行记录', '到「工作流」页选一个预设点运行。');
        }
      }
    });
  }


  /* ---------------------------------------------------------------- 目录选择器 */
  let pickerReturnFocus = null;
  function showPicker(html) {
    const mask = el('picker-mask');
    const modal = el('picker-modal');
    modal.innerHTML = html;
    const title = modal.querySelector('h2');
    if (title) {
      title.id = 'picker-title';
      modal.setAttribute('aria-labelledby', title.id);
    }
    mask.hidden = false;
    document.body.classList.add('no-scroll');
    requestAnimationFrame(() => modal.querySelector('.modal-head button, .picker-body button')?.focus({ preventScroll: true }));
  }
  function closePicker() {
    const mask = el('picker-mask');
    if (mask.hidden) return;
    mask.hidden = true;
    el('picker-modal').innerHTML = '';
    if (el('modal-mask').hidden && el('lightbox').hidden) document.body.classList.remove('no-scroll');
    const target = pickerReturnFocus;
    pickerReturnFocus = null;
    if (target && target.isConnected) target.focus({ preventScroll: true });
  }
  async function openPicker(kind, cb, startRoot) {
    pickerReturnFocus = document.activeElement;
    picker.kind = kind || 'dir';
    picker.cb = cb || null;
    picker.data = null;
    picker.root = startRoot || state.fsRoot || 'data';
    picker.path = '';
    showPicker(
      '<div class="modal-head"><div><h2>选择' + (picker.kind === 'file' ? '文件' : '目录') + '</h2>' +
        '<div class="sub" id="picker-sub"></div></div>' +
        '<button type="button" class="icon-btn close" data-action="picker-close">✕</button></div>' +
      '<div class="picker-toolbar" id="picker-toolbar"></div>' +
      '<div class="picker-body">' +
        '<div class="picker-aside"><div id="picker-dirs" class="dir-list"><div class="skeleton" style="height:80px"></div></div></div>' +
        '<div><div id="picker-gallery" class="gallery small"></div><div id="picker-files" class="file-list" style="margin-top:10px"></div></div>' +
      '</div>' +
      '<div class="modal-foot"><span class="left mono" id="picker-current"></span>' +
        '<button type="button" class="btn ghost" data-action="picker-close">取消</button>' +
        '<button type="button" class="btn primary" id="picker-choose" data-action="picker-choose"' + (picker.kind === 'file' ? ' hidden' : '') + '>选择此目录</button></div>'
    );
    await pickerLoad('', picker.root);
  }
  async function pickerLoad(path, root) {
    if (root === 'disk') return pickerLoadDisk(path);
    const q = new URLSearchParams();
    if (path) q.set('path', path);
    if (root) q.set('root', root);
    try {
      const d = await api(API + '/fs?' + q.toString());
      picker.data = d;
      picker.root = d.root;
      picker.path = d.path;
      pickerPaint();
    } catch (err) {
      toast(err.message, 'err');
    }
  }

  /* 整盘浏览：直接读本机任意目录（管理员），用于从任意位置导入模型 */
  async function pickerLoadDisk(path) {
    const q = new URLSearchParams();
    if (path) q.set('path', path);
    try {
      const raw = await api(API + '/models/browse?' + q.toString());
      const current = raw.path || '';
      picker.data = {
        root: 'disk',
        path: current,
        parent: raw.parent ? { path: raw.parent, root: 'disk' } : null,
        input_path: current || '全局',
        dirs: (raw.dirs || []).map((d) => ({ name: d.name, path: d.path })),
        files: (raw.files || []).map((f) => ({ name: f.name, path: f.path, input_path: f.path, size: f.size })),
        images: [],
      };
      picker.root = 'disk';
      picker.path = current;
      pickerPaint();
    } catch (err) {
      toast(err.message, 'err');
    }
  }

  /* 面包屑：磁盘模式是 Windows 绝对路径（反斜杠），其它模式是相对根目录的 POSIX 路径 */
  function crumbsHtml(d, actionName) {
    const action = actionName || 'picker-go';
    const disk = d.root === 'disk';
    const parts = String(d.path || '').split(disk ? /[\\/]+/ : '/').filter(Boolean);
    const rootLabel = disk ? '全局' : d.root;
    const join = (count) => {
      const slice = parts.slice(0, count);
      if (!disk) return slice.join('/');
      // 盘符自身就带尾部分隔符，例如 D:\
      if (slice.length === 1) return slice[0] + '\\';
      return slice.join('\\');
    };
    let html = '<button type="button" class="crumb' + (parts.length ? '' : ' current') + '" data-action="' + action +
      '" data-path="" data-root="' + esc(d.root) + '">' + esc(rootLabel) + '</button>';
    parts.forEach((part, i) => {
      html += '<span class="crumb-sep">/</span><button type="button" class="crumb' +
        (i === parts.length - 1 ? ' current' : '') + '" data-action="' + action +
        '" data-path="' + esc(join(i + 1)) + '" data-root="' + esc(d.root) + '">' + esc(part) + '</button>';
    });
    return html;
  }
  function pickerPaint() {
    const d = picker.data;
    if (!d) return;
    const tb = el('picker-toolbar');
    if (tb) {
      tb.innerHTML = crumbsHtml(d, 'picker-go') +
        '<button type="button" class="btn ghost small" data-action="picker-up">↑ 上一级</button>' +
        (isAdmin() ? '<span class="seg" role="group" aria-label="浏览范围">' +
          '<button type="button" class="btn ghost small' + (d.root === 'disk' ? '' : ' is-on') + '" data-action="picker-root" data-root="data">项目与数据</button>' +
          '<button type="button" class="btn ghost small' + (d.root === 'disk' ? ' is-on' : '') + '" data-action="picker-root" data-root="disk">全局</button>' +
          '</span>' : '') +
        '<span class="spacer grow"></span><span class="muted small mono">' + esc(d.input_path) + '</span>';
    }
    const dirs = el('picker-dirs');
    if (dirs) {
      dirs.innerHTML = (d.dirs || []).map((x) =>
        '<button type="button" class="dir-item" data-action="picker-go" data-path="' + esc(x.path) + '" data-root="' + esc(d.root) + '">' +
        '<span class="ico">▸</span>' + esc(x.name) + '</button>'
      ).join('') || '<div class="empty small">没有子目录</div>';
    }
    const gallery = el('picker-gallery');
    if (gallery) {
      gallery.innerHTML = (d.images || []).slice(0, 120).map((img) => {
        const action = picker.kind === 'file' ? 'picker-pick' : 'picker-preview';
        return '<figure class="art"><button type="button" class="art-thumb" data-action="' + action +
          '" data-path="' + esc(img.input_path) + '" data-url="' + esc(img.url) + '" data-caption="' + esc(img.name + ' · ' + fmtSize(img.size)) + '">' +
          '<img loading="lazy" src="' + esc(img.url) + '" alt="' + esc(img.name) + '"></button>' +
          '<figcaption class="cap"><b title="' + esc(img.name) + '">' + esc(img.name) + '</b></figcaption></figure>';
      }).join('') || '<div class="empty small">当前目录没有图片</div>';
    }
    const files = el('picker-files');
    if (files) {
      files.innerHTML = (d.files || []).slice(0, 80).map((f) =>
        '<div class="file-row"><span class="name">' + esc(f.name) + '</span><span class="size">' + esc(fmtSize(f.size)) + '</span>' +
        '<button type="button" class="btn ghost tiny" data-action="picker-pick" data-path="' + esc(f.input_path) + '">选择</button></div>'
      ).join('');
    }
    const cur = el('picker-current');
    if (cur) cur.textContent = d.input_path;
    const sub = el('picker-sub');
    if (sub) {
      sub.textContent = d.root === 'disk'
        ? '全局：可直接选择本机任意磁盘目录（导入后会复制进项目）'
        : '浏览允许根（runs / data / home / allowed_roots），可切换到「全局」';
    }
  }
  async function loadModelRepo(force = false) {
    const wantProject = state.currentProject || '';
    if (modelRepoCache && !force && modelRepoProject === wantProject) return modelRepoCache;
    const list = el('model-repo-list');
    try {
      const q = wantProject ? '?project=' + encodeURIComponent(wantProject) : '';
      const data = await api(API + '/models' + q);
      modelRepoCache = data.models || [];
      modelRepoProject = wantProject;
    } catch (err) {
      return modelRepoCache || [];
    }
    if (list) {
      list.innerHTML = modelRepoCache.map((item) =>
        '<option value="' + esc(item.path) + '" label="' + esc((item.display || item.name) + ' · ' + fmtSize(item.size)) + '"></option>'
      ).join('');
    }
    return modelRepoCache;
  }

  function uploadModel(btn) {
    const field = btn.closest('.field');
    const input = field ? field.querySelector('input[data-port]') : null;
    const chooser = document.createElement('input');
    chooser.type = 'file';
    chooser.accept = '.pt,.onnx,.engine';
    chooser.addEventListener('change', async () => {
      const file = chooser.files && chooser.files[0];
      if (!file) return;
      const label = btn.innerHTML;
      btn.disabled = true;
      btn.textContent = '上传中…';
      try {
        const form = new FormData();
        form.append('file', file);
        const res = await fetch(API + '/models/upload', { method: 'POST', body: form });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.message || data.detail || ('上传失败（HTTP ' + res.status + '）'));
        if (input) {
          input.value = data.model.path;
          clearFieldError(input);
          input.dispatchEvent(new Event('input', { bubbles: true }));
        }
        await loadModelRepo(true);
        toast(data.message || '模型已上传', 'ok');
      } catch (err) {
        toast(err.message || String(err), 'err');
      } finally {
        btn.disabled = false;
        btn.innerHTML = label;
      }
    });
    chooser.click();
  }

  function openPickerForField(btn) {
    const field = btn.closest('.field');
    const input = field ? field.querySelector('input, textarea') : null;
    openPicker(btn.dataset.kind || 'dir', function (picked) {
      if (input) {
        input.value = picked;
        clearFieldError(input);
        input.dispatchEvent(new Event('input', { bubbles: true }));
        input.focus();
        toast('已填入：' + picked, 'ok', 2600);
      }
    }, btn.dataset.root || null);
  }

  /* ================================================================ 事件绑定 */
  /* ================================================================ 模型配置 */
  const KIND_LABELS = {
    openai: 'OpenAI 兼容', ollama: 'Ollama 本地', anthropic: 'Anthropic', mock: 'Mock 离线'
  };
  const KIND_PRESETS = {
    openai: { base_url: 'https://api.deepseek.com/v1', model: 'deepseek-chat', vision_model: '', api_key_env: 'DEEPSEEK_API_KEY' },
    ollama: { base_url: 'http://127.0.0.1:11434', model: 'qwen2.5vl:7b', vision_model: 'qwen2.5vl:7b', api_key_env: 'OLLAMA_API_KEY' },
    anthropic: { base_url: 'https://api.anthropic.com', model: 'claude-sonnet-4-5', vision_model: 'claude-sonnet-4-5', api_key_env: 'ANTHROPIC_API_KEY' },
    mock: { base_url: '', model: 'mock-vlm', vision_model: 'mock-vlm', api_key_env: 'MOCK_API_KEY' }
  };

  async function loadProviders(force) {
    if (state.providers.length && !force) return state.providers;
    const data = await api(API + '/providers');
    state.providers = data.providers || [];
    state.providerDefault = data.default || '';
    return state.providers;
  }

  function keyBadge(p) {
    if (p.kind === 'mock') return '<span class="badge cached">无需密钥</span>';
    if (!p.has_key) return '<span class="badge warn">未配置</span>';
    const from = p.key_source === 'env' ? '来自环境变量' : '已保存';
    return '<span class="badge ok" title="' + esc(from) + '">已配置</span>' +
      (p.masked_key ? '<span class="mono tiny muted">' + esc(p.masked_key) + '</span>' : '');
  }

  function providerCard(p) {
    return '<div class="panel provider-card' + (p.default ? ' is-default' : '') + '" data-provider="' + esc(p.name) + '">' +
      '<div class="provider-head">' +
        '<div class="provider-title"><b>' + esc(p.name) + '</b>' +
          (p.default ? ' <span class="badge live">默认</span>' : '') +
          ' <span class="badge">' + esc(KIND_LABELS[p.kind] || p.kind) + '</span></div>' +
        '<div class="provider-key">' + keyBadge(p) + '</div>' +
      '</div>' +
      '<dl class="provider-meta">' +
        '<dt>模型</dt><dd class="mono">' + esc(p.model || '—') + '</dd>' +
        '<dt>视觉模型</dt><dd class="mono">' + esc(p.vision_model || '（同模型）') + '</dd>' +
        '<dt>接口地址</dt><dd class="mono tiny" title="' + esc(p.base_url) + '">' + esc(p.base_url || '—') + '</dd>' +
        '<dt>密钥变量</dt><dd class="mono tiny">' + esc(p.api_key_env || '—') + '</dd>' +
      '</dl>' +
      '<div class="provider-foot">' +
        '<button type="button" class="btn ghost small" data-action="provider-models" data-name="' + esc(p.name) + '">模型列表</button>' +
        (isAdmin() ?
          '<button type="button" class="btn small" data-action="provider-test" data-name="' + esc(p.name) + '">测试连接</button>' +
          (p.default ? '' : '<button type="button" class="btn ghost small" data-action="provider-default" data-name="' + esc(p.name) + '">设为默认</button>') +
          '<button type="button" class="btn ghost small" data-action="provider-edit" data-name="' + esc(p.name) + '">编辑</button>' +
          (p.kind === 'mock'
            // mock 是内置的降级 provider，删不掉（删了也会被自动补回来），但可以藏起来
            ? '<button type="button" class="btn ghost small" data-action="provider-hide-mock">隐藏</button>'
            : p.default ? '' :
              '<button type="button" class="btn danger small" data-action="provider-delete" data-name="' + esc(p.name) + '">删除</button>') : '') +
        '<span class="provider-result" data-result="' + esc(p.name) + '"></span>' +
      '</div></div>';
  }

  /* ================================================================ 设置（子页面） */
  const SETTINGS_TABS = [
    ['appearance', '外观', '主题、动效'],
    ['models', '模型与 API', 'Provider、密钥、连通性'],
    ['project', '项目', '当前项目与数据隔离'],
    ['users', '用户', '账号与角色（管理员）'],
    ['about', '关于', '版本、路径、文档']
  ];

  async function renderSettingsView(tab) {
    const root = el('view-settings');
    if (!root) return;
    const canUsers = state.authEnabled && isAdmin();
    const current = SETTINGS_TABS.some(t => t[0] === tab) && (tab !== 'users' || canUsers) ? tab : 'appearance';
    root.innerHTML =
      '<div class="settings-layout">' +
        '<nav class="settings-nav" aria-label="设置分区">' +
          SETTINGS_TABS.filter((t) => t[0] !== 'users' || canUsers).map((t) => '<button type="button" class="settings-tab' + (t[0] === current ? ' active' : '') +
            '" data-action="settings-tab" data-tab="' + t[0] + '"><b>' + t[1] + '</b><span>' + t[2] + '</span></button>').join('') +
        '</nav>' +
        '<div class="settings-panel" id="settings-body"></div>' +
      '</div>';

    const body = el('settings-body');
    if (current === 'models') { await renderModelsView('settings-body'); return; }
    if (current === 'project') { renderProjectSettings(body); return; }
    if (current === 'users') { await renderUsers(body); return; }
    if (current === 'about') { renderAbout(body); return; }
    renderAppearance(body);
  }

  /* ---- 用户管理（仅管理员） ---- */
  const ROLE_HINT = {
    admin: '全部权限：改模型配置、管项目、删工作流、管用户',
    operator: '只能看与跑：不能改配置、不能删项目/工作流、不能管用户'
  };

  async function renderUsers(body) {
    if (!state.user || state.user.role !== 'admin') {
      body.innerHTML = '<div class="panel"><div class="empty small"><div class="empty-icon">🔒</div>' +
        '<b>需要管理员权限</b><span class="muted tiny">当前账号是' +
        esc(ROLE_LABELS[(state.user || {}).role] || '未登录') + '</span></div></div>';
      return;
    }
    let users = [];
    try {
      users = (await api(API + '/users')).users || [];
      state.usersCache = users;
    } catch (err) {
      body.innerHTML = '<div class="panel error-panel"><div class="panel-head"><h3>用户列表加载失败</h3></div><p>' +
        esc(err.message) + '</p></div>';
      return;
    }
    const rows = users.map((u) => {
      const self = state.user && u.username === state.user.username;
      return '<tr>' +
        '<td><b>' + esc(u.display_name || u.username) + '</b>' +
          (self ? ' <span class="badge">当前</span>' : '') +
          '<div class="mono tiny muted">' + esc(u.username) + '</div></td>' +
        '<td><span class="badge ' + (u.role === 'admin' ? 'live' : '') + '">' +
          esc(ROLE_LABELS[u.role] || u.role) + '</span></td>' +
        '<td>' + (u.disabled ? '<span class="badge err">已禁用</span>' : '<span class="badge ok">正常</span>') + '</td>' +
        '<td class="nowrap tiny muted">' + esc(fmtTime(u.last_login) || '—') + '</td>' +
        '<td class="nowrap">' +
          '<button type="button" class="btn ghost tiny" data-action="user-edit" data-name="' + esc(u.username) + '">编辑</button>' +
          (self ? '' : '<button type="button" class="btn danger tiny" data-action="user-delete" data-name="' +
            esc(u.username) + '">删除</button>') +
        '</td></tr>';
    }).join('');

    body.innerHTML =
      '<div class="panel"><div class="panel-head"><h3>用户</h3>' +
        '<span class="muted small">两级角色：管理员 / 操作员</span><span class="spacer"></span>' +
        '<button type="button" class="btn primary small" data-action="user-new">+ 新建用户</button></div>' +
        '<div class="table-scroll"><table class="table"><thead><tr>' +
          '<th>用户</th><th>角色</th><th>状态</th><th>最近登录</th><th>操作</th></tr></thead><tbody>' +
          rows + '</tbody></table></div>' +
        '<p class="hint">密码只保存 PBKDF2 哈希（<code>config/users.json</code>，不入库）；改角色/重置密码立即生效。</p>' +
      '</div>' +
      '<div class="panel"><div class="panel-head"><h3>角色权限</h3></div>' +
        '<ul class="settings-rules">' +
          '<li><b>管理员</b>：' + esc(ROLE_HINT.admin) + '</li>' +
          '<li><b>操作员</b>：' + esc(ROLE_HINT.operator) + '</li>' +
          '<li>权限在后端强制（中间件 + 路由依赖），前端隐藏按钮只是体验优化</li>' +
        '</ul></div>';
  }

  function openUserModal(username) {
    const editing = !!username;
    const existing = editing ? (state.usersCache || []).find((u) => u.username === username) || {} : {};
    const curRole = existing.role || 'operator';
    const curDisabled = Boolean(existing.disabled);
    openModal(
      '<div class="modal-head"><div><h2>' + (editing ? '编辑用户' : '新建用户') + '</h2>' +
      '<div class="sub">' + (editing ? esc(username) : '管理员可创建操作员或管理员') + '</div></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body"><div class="form-grid">' +
        (editing ? '' :
          '<div class="field"><span class="field-label">用户名 <b class="req">*</b></span>' +
          '<input type="text" id="u-name" placeholder="operator01"></div>') +
        '<div class="field"><span class="field-label">显示名</span>' +
          '<input type="text" id="u-display" placeholder="可选" value="' + esc(existing.display_name || '') + '"></div>' +
        '<div class="field"><span class="field-label">角色</span>' +
          '<select id="u-role">' +
            '<option value="operator"' + (curRole === 'operator' ? ' selected' : '') + '>操作员（只读与运行）</option>' +
            '<option value="admin"' + (curRole === 'admin' ? ' selected' : '') + '>管理员（全权）</option>' +
          '</select></div>' +
        '<div class="field"><span class="field-label">' + (editing ? '重置密码 <em>留空不改</em>' : '密码 <b class="req">*</b>') +
          '</span><input type="password" id="u-pass" placeholder="至少 6 位" autocomplete="new-password"></div>' +
        (editing ? '<div class="field"><span class="field-label">状态</span>' +
          '<select id="u-disabled"><option value="0"' + (!curDisabled ? ' selected' : '') + '>正常</option>' +
          '<option value="1"' + (curDisabled ? ' selected' : '') + '>禁用</option></select></div>' : '') +
      '</div></div>' +
      '<div class="modal-foot"><button type="button" class="btn ghost" data-action="modal-close">取消</button>' +
      '<button type="button" class="btn primary" id="u-ok">' + (editing ? '保存' : '创建') + '</button></div>'
    );
    const ok = el('u-ok');
    if (!ok) return;
    ok.addEventListener('click', async () => {
      ok.disabled = true;
      try {
        const role = el('u-role').value;
        const pass = el('u-pass').value;
        if (editing) {
          const payload = { role: role, display_name: (el('u-display').value || '').trim() || null };
          if (pass) payload.password = pass;
          const dis = el('u-disabled');
          if (dis) payload.disabled = dis.value === '1';
          const res = await api(API + '/users/' + encodeURIComponent(username), { method: 'PATCH', body: payload });
          toast(res.message || '已更新', 'ok');
        } else {
          const res = await api(API + '/users', {
            method: 'POST',
            body: {
              username: (el('u-name').value || '').trim(),
              password: pass,
              role: role,
              display_name: (el('u-display').value || '').trim()
            }
          });
          toast(res.message || '已创建', 'ok');
        }
        closeModal();
        await renderSettingsView('users');
      } catch (err) {
        toast(err.message, 'err');
        ok.disabled = false;
      }
    });
  }

  function deleteUser(name) {
    confirmDialog({
      title: '删除用户',
      body: '<p>确认删除 <code>' + esc(name) + '</code>？</p><p class="muted small">该账号的会话会立即失效。</p>',
      confirmText: '删除',
      onConfirm: async () => {
        const res = await api(API + '/users/' + encodeURIComponent(name), { method: 'DELETE' });
        toast(res.message || '已删除', 'ok');
        await renderSettingsView('users');
      }
    });
  }

  function themeChoice(id, label, iconName) {
    return '<button type="button" class="theme-choice" role="radio" data-theme-choice="' + id + '" aria-checked="false">' +
      '<span class="theme-preview" aria-hidden="true"><span class="tp-side"></span><span class="tp-main">' +
      '<span class="tp-line"></span><span class="tp-line short"></span><span class="tp-fill"></span></span></span>' +
      '<span class="theme-choice-label">' + label + icon(iconName) + '</span></button>';
  }

  /* 字体档位：按钮上直接展示该档的相对字号，点一下立刻能看到变化 */
  function fontChoice(id, label, percent) {
    return '<button type="button" class="seg-btn" role="radio" data-font-choice="' + id + '" aria-checked="false">' +
      '<span style="font-size:' + Math.round(percent * 0.9) + '%">' + label + '</span>' +
      '<i class="mono">' + percent + '%</i></button>';
  }

  function renderAppearance(body) {
    body.innerHTML =
      '<section class="panel"><div class="appearance-intro"><span>' + icon('palette') + '</span><div><h3>让工作台适合你的环境</h3>' +
        '<p>外观与动效偏好只保存在本浏览器，不影响项目数据。当前：<span data-theme-label>跟随系统</span></p></div></div>' +
        '<div class="setting-row"><div class="setting-text"><b>界面主题</b><span>明暗界面使用同一套组件与状态语义</span></div></div>' +
        '<div class="theme-choice-grid" role="radiogroup" aria-label="界面主题">' +
          themeChoice('light', '明亮', 'sun') + themeChoice('dark', '暗黑', 'moon') + themeChoice('auto', '跟随系统', 'settings') +
        '</div>' +
        '<div class="setting-row"><div class="setting-text"><b>字体大小</b><span>整体缩放界面字号，间距与控件高度保持不变；偏好只存本浏览器</span></div>' +
          '<span class="muted small mono" data-font-label>100%</span></div>' +
        '<div class="seg" role="radiogroup" aria-label="字体大小" data-font-group>' +
          fontChoice('small', '紧凑', 92) + fontChoice('normal', '标准', 100) +
          fontChoice('large', '大', 108) + fontChoice('xlarge', '特大', 116) +
        '</div>' +
        '<div class="preference-list">' +
          '<div class="setting-row"><div class="setting-text"><b>界面动效</b><span>关闭后移除过渡、平滑滚动和循环动画</span></div>' +
            '<button type="button" class="switch" role="switch" aria-checked="true" aria-label="界面动效" data-motion-switch></button></div>' +
        '</div>' +
      '</section>' +
      '<section class="panel"><div class="panel-head"><div><span class="section-kicker">PRODUCTIVITY</span><h3>快捷键</h3></div><span class="spacer"></span><span class="muted small">减少重复操作</span></div>' +
        '<div class="shortcut-grid"><div><span>聚焦智能助手</span><kbd>Ctrl K</kbd></div><div><span>发送消息</span><kbd>Enter</kbd></div>' +
        '<div><span>消息换行</span><kbd>Shift Enter</kbd></div><div><span>关闭浮层</span><kbd>Esc</kbd></div></div>' +
      '</section>' +
      '<section class="panel"><div class="panel-head"><span class="panel-title-icon">' + icon('book') + '</span><div><h3>使用说明</h3><span class="muted small">功能导览、命令参考、任务菜谱与故障排查</span></div><span class="spacer"></span>' +
        '<a class="btn primary small" href="/static/manual.html" target="_blank" rel="noopener">打开说明书 ' + icon('external') + '</a></div></section>';
    if (window.VATheme && window.VATheme.sync) window.VATheme.sync();
  }

  function renderProjectSettings(body) {
    const p = (state.projectDetail || {}).project || (state.projects || []).find((x) => x.id === state.currentProject) || {};
    body.innerHTML =
      '<div class="panel"><div class="panel-head"><h3>当前项目</h3>' +
        '<span class="muted small">数据集与模型按此项目隔离</span></div>' +
        '<div class="settings-project"><div><b>' + esc(p.name || '未选择') + '</b>' +
          '<span class="badge info">' + esc(p.id || '—') + '</span></div>' +
          (p.description ? '<div class="muted small">' + esc(p.description) + '</div>' : '') +
          '<div class="muted tiny mono">' + esc(((state.projectDetail || {}).path) || '') + '</div></div>' +
        '<div class="form-actions">' +
          '<button type="button" class="btn primary" data-action="launcher">切换 / 新建项目</button>' +
          '<button type="button" class="btn ghost" data-action="goto" data-view="data">管理数据集与模型</button>' +
          (isAdmin() ? '<button type="button" class="btn ghost" data-action="project-edit">重命名</button>' +
          '<button type="button" class="btn danger" data-action="project-delete">删除项目</button>' : '') +
        '</div></div>' +
      '<div class="panel"><div class="panel-head"><h3>隔离规则</h3></div>' +
        '<ul class="settings-rules">' +
          '<li><b>数据集 / 模型</b>：物理隔离在 <code>projects/&lt;id&gt;/</code>，不同项目互不可见</li>' +
          '<li><b>运行记录</b>：全局 <code>runs/</code>，但带 <code>project</code> 字段，可归属与过滤</li>' +
          '<li><b>工作流</b>：平台共享（流程是资产，不是数据）</li>' +
          '<li><b>模型 Provider</b>：平台共享，一处配置全项目通用</li>' +
        '</ul></div>';
  }

  function renderAbout(body) {
    const h = state.health || {};
    body.innerHTML =
      '<div class="panel"><div class="panel-head"><h3>关于 Acumen</h3>' +
        '<span class="badge ok">v' + esc(h.version || '—') + '</span></div>' +
        '<dl class="about-list">' +
          '<dt>服务</dt><dd>' + (h.status === 'ok' || h.ok ? '正常' : '不可达') + ' · ' + esc(h.skills || 0) + ' 个 Skill · ' + esc(h.workflows || 0) + ' 个工作流</dd>' +
          '<dt>运行目录</dt><dd class="mono tiny">' + esc(h.runs_dir || '—') + '</dd>' +
          '<dt>项目目录</dt><dd class="mono tiny">' + esc(h.projects_dir || 'projects/') + '</dd>' +
          '<dt>配置</dt><dd><code>config/providers.yaml</code>（连接） + <code>config/local.yaml</code>（密钥，gitignore）</dd>' +
          '<dt>文档</dt><dd><a href="/static/manual.html" target="_blank" rel="noopener">使用说明书</a> · <a href="/api/docs" target="_blank" rel="noopener">API 文档</a></dd>' +
        '</dl></div>' +
      '<div class="panel"><div class="panel-head"><h3>设计约定</h3></div>' +
        '<ul class="settings-rules">' +
          '<li>工作流优先、Agent 为辅：所有真实计算都在工作流里，可审计、可回放</li>' +
          '<li>Skill 是唯一真相源：一份 manifest 同时驱动校验、表单、Agent 工具与文档</li>' +
          '<li>离线优先：无网络/无 GPU/无密钥也能跑通主流程，有则自动用真模型</li>' +
          '<li>本机安全边界：默认只监听 <code>127.0.0.1</code>，支持鉴权与管理员 / 操作员角色</li>' +
        '</ul></div>';
  }

  async function renderModelsView(target) {
    const root = el(target || 'settings-body');
    if (!root) return;
    root.innerHTML = '<div class="skeleton" style="height:120px"></div>';
    let data;
    try {
      const [providers, vlm] = await Promise.all([
        api(API + '/providers'),
        api(API + '/vlm').catch(() => null),
      ]);
      data = providers;
      state.providers = data.providers || [];
      state.providerDefault = data.default || '';
      state.vlm = (vlm && vlm.vlm) || null;
    } catch (err) {
      root.innerHTML = '<div class="panel error-panel"><div class="panel-head"><h3>模型配置加载失败</h3></div>' +
        '<p>' + esc(err.message) + '</p></div>';
      return;
    }
    const rows = (state.providers || []).filter((p) => !(state.hideMock && p.kind === 'mock'));
    const def = rows.find((p) => p.default);
    root.innerHTML =
      '<div class="panel models-hero">' +
        '<div class="models-hero-text">' +
          '<h2>模型与 API</h2>' +
          '<p>平台里所有需要大模型的地方（VLM 批量标注、Agent 规划/审阅、失败解释）都用这里的配置。' +
          '密钥只保存在本机 <code>config/local.yaml</code>（已在 .gitignore），接口与日志都不会回传密钥。</p>' +
          '<div class="models-hero-meta">' +
            '<span class="chip">默认：' + esc(def ? def.name + ' · ' + (def.model || '') : 'mock') + '</span>' +
            '<span class="chip">密钥来源：控制台保存 或 环境变量</span>' +
          '</div>' +
        '</div>' +
        '<div class="models-hero-actions">' +
          (state.hideMock
            ? '<button type="button" class="btn ghost small" data-action="provider-hide-mock" title="内置 mock 一直存在，只是不显示">显示内置 mock</button>'
            : '') +
          (isAdmin() ? '<button type="button" class="btn primary" data-action="provider-new">+ 新增 Provider</button>' : '') +
        '</div>' +
      '</div>' +
      '<div class="provider-grid">' + rows.map(providerCard).join('') + '</div>' +
      vlmCard() +
      '<p class="hint models-hint">提示：DeepSeek 官方接口是 <code>https://api.deepseek.com/v1</code>，模型 <code>deepseek-chat</code>（视觉任务需用支持图片的模型或兼容网关）。' +
      '修改后立即生效，无需重启服务。</p>';
  }

  /* 托管 VLM（Ultralytics Platform）：零样本标注用的云端模型 */
  function vlmCard() {
    const v = state.vlm || {};
    const src = v.key_source === 'env' ? '环境变量 ULTRALYTICS_API_KEY'
      : v.key_source === 'local' ? '本机配置' : '未配置';
    return '<div class="panel vlm-card">' +
      '<div class="panel-head"><h3>托管 VLM</h3>' +
        '<span class="badge ' + (v.has_key ? 'ok' : 'warn') + '">' +
          (v.has_key ? '密钥' + esc(src) : '未配置密钥') + '</span></div>' +
      '<p class="sub">用于 <code>autolabel.ultralytics</code> 的零样本标注：不用训练，直接把图片发给云端 VLM 出框。' +
      '密钥保存在本机 <code>config/local.yaml</code>，接口只回传掩码。</p>' +
      '<div class="vlm-grid">' +
        '<div class="field"><label class="field-label">托管模型</label>' +
          '<select id="vlm-model"' + (isAdmin() ? '' : ' disabled') + '>' +
            ((v.models || ['vlm-2b', 'vlm-4b']).map((m) =>
              '<option value="' + esc(m) + '"' + (v.model === m ? ' selected' : '') + '>' + esc(m) + '</option>').join('')) +
          '</select></div>' +
        '<div class="field wide"><label class="field-label">推理地址 endpoint <em>一般不用改</em></label>' +
          '<input type="text" id="vlm-endpoint" value="' + esc(v.endpoint || '') + '"' +
            (isAdmin() ? '' : ' disabled') + ' placeholder="https://api.ultralytics.com/v1/predict"></div>' +
        '<div class="field wide"><label class="field-label">API Key <em>留空则不修改</em></label>' +
          '<input type="password" id="vlm-key" autocomplete="off"' + (isAdmin() ? '' : ' disabled') +
            ' placeholder="' + esc(v.has_key ? '已配置 ' + (v.masked_key || '') + '，留空保持不变' : '粘贴 ul_... 开头的密钥') + '"></div>' +
      '</div>' +
      '<div class="form-actions">' +
        (isAdmin()
          ? '<button type="button" class="btn primary" data-action="vlm-save">保存</button>' +
            '<button type="button" class="btn ghost" data-action="vlm-test">测试连通</button>' +
            (v.has_key ? '<button type="button" class="btn danger" data-action="vlm-clear">清除密钥</button>' : '')
          : '<span class="muted small">仅管理员可修改</span>') +
        '<span class="muted small vlm-status" id="vlm-status">' +
          esc(v.has_key ? '当前模型 ' + (v.model || '') : '填好密钥后点「测试连通」验证') + '</span>' +
      '</div></div>';
  }

  function providerForm(p) {
    const isNew = !p;
    const name = p ? p.name : '';
    return '<div class="modal-head"><div><h2>' + (isNew ? '新增 Provider' : '编辑 ' + esc(name)) + '</h2>' +
      '<div class="sub">连接信息写入 config/providers.yaml；密钥写入 config/local.yaml</div></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body"><div class="form-grid">' +
        '<div class="field"><label class="field-label">标识 name <em>小写字母/数字/_/-</em></label>' +
          '<input type="text" id="pf-name" value="' + esc(name) + '"' + (isNew ? '' : ' disabled') + ' placeholder="deepseek"></div>' +
        '<div class="field"><label class="field-label">类型 kind</label>' +
          '<select id="pf-kind">' + Object.keys(KIND_LABELS).map((k) =>
            '<option value="' + k + '"' + ((p && p.kind === k) || (!p && k === 'openai') ? ' selected' : '') + '>' +
            esc(KIND_LABELS[k]) + '</option>').join('') + '</select></div>' +
        '<div class="field wide"><label class="field-label">接口地址 base_url</label>' +
          '<input type="text" id="pf-base" value="' + esc(p ? p.base_url : KIND_PRESETS.openai.base_url) + '" placeholder="https://api.deepseek.com/v1"></div>' +
        '<div class="field"><label class="field-label">模型 model</label>' +
          '<input type="text" id="pf-model" value="' + esc(p ? p.model : KIND_PRESETS.openai.model) + '"></div>' +
        '<div class="field"><label class="field-label">视觉模型 vision_model <em>可空</em></label>' +
          '<input type="text" id="pf-vmodel" value="' + esc(p && p.vision_model ? p.vision_model : '') + '" placeholder="留空=与 model 相同"></div>' +
        '<div class="field"><label class="field-label">密钥环境变量 api_key_env</label>' +
          '<input type="text" id="pf-env" value="' + esc(p ? p.api_key_env : KIND_PRESETS.openai.api_key_env) + '"></div>' +
        '<div class="field wide"><label class="field-label">API Key <em>留空则不修改</em></label>' +
          '<input type="password" id="pf-key" autocomplete="off" placeholder="' +
            esc(p && p.has_key ? '已配置 ' + (p.masked_key || '') + '，留空保持不变' : '粘贴 sk-... 或本机网关的 key') + '"></div>' +
        '<div class="field"><label class="field-label">temperature</label>' +
          '<input type="number" id="pf-temp" step="0.1" min="0" max="2" value="' + esc(p ? p.temperature : 0) + '"></div>' +
        '<div class="field"><label class="field-label">max_tokens</label>' +
          '<input type="number" id="pf-max" step="1" min="16" value="' + esc(p ? p.max_tokens : 2048) + '"></div>' +
        '<div class="field"><label class="field-label">超时 timeout_s</label>' +
          '<input type="number" id="pf-timeout" step="5" min="5" value="' + esc(p ? p.timeout_s : 120) + '"></div>' +
        '<div class="field"><label class="field-label">重试 max_retries</label>' +
          '<input type="number" id="pf-retries" step="1" min="0" max="5" value="' + esc(p ? p.max_retries : 2) + '"></div>' +
        '<div class="field wide"><label class="check"><input type="checkbox" id="pf-default"' +
          ((p && p.default) ? ' checked disabled' : '') + '> 设为默认 provider</label></div>' +
      '</div>' +
      '<p class="hint">常用：DeepSeek 官方 <code>https://api.deepseek.com/v1</code> + <code>deepseek-chat</code>；' +
      '本地 Ollama <code>http://127.0.0.1:11434</code> + <code>qwen2.5vl:7b</code>；任意 OpenAI 兼容网关填其 <code>/v1</code> 地址。</p>' +
      '</div>' +
      '<div class="modal-foot"><span class="left muted tiny">保存后立即生效</span>' +
      '<button type="button" class="btn ghost" data-action="modal-close">取消</button>' +
      '<button type="button" class="btn primary" data-action="provider-save" data-name="' + esc(name) + '">保存</button></div>';
  }

  function openProviderEditor(name) {
    const p = name ? (state.providers || []).find((x) => x.name === name) : null;
    openModal(providerForm(p));
    const kind = el('pf-kind');
    if (kind) {
      let previousKind = kind.value;
      kind.addEventListener('change', () => {
        const preset = KIND_PRESETS[kind.value];
        const previous = KIND_PRESETS[previousKind];
        if (!preset) return;
        const base = el('pf-base');
        const currentBase = base ? base.value.trim() : '';
        if (base && (!currentBase || (previous && currentBase === previous.base_url))) base.value = preset.base_url;
        if (el('pf-model')) el('pf-model').value = preset.model;
        if (el('pf-vmodel')) el('pf-vmodel').value = preset.vision_model || '';
        if (el('pf-env')) el('pf-env').value = preset.api_key_env;
        previousKind = kind.value;
      });
    }
    const first = el('pf-name');
    if (first && !first.disabled) first.focus();
  }

  async function saveProviderForm() {
    const name = (el('pf-name').value || '').trim();
    if (!name) { toast('请填写 provider 标识', 'err'); return; }
    const body = {
      name: name,
      kind: el('pf-kind').value,
      base_url: (el('pf-base').value || '').trim(),
      model: (el('pf-model').value || '').trim(),
      vision_model: (el('pf-vmodel').value || '').trim() || null,
      api_key_env: (el('pf-env').value || '').trim() || 'OPENAI_API_KEY',
      temperature: Number(el('pf-temp').value || 0),
      max_tokens: Number(el('pf-max').value || 2048),
      timeout_s: Number(el('pf-timeout').value || 120),
      max_retries: Number(el('pf-retries').value || 2),
      set_default: !!(el('pf-default') && el('pf-default').checked && !el('pf-default').disabled)
    };
    const key = (el('pf-key').value || '').trim();
    if (key) body.api_key = key;
    const btn = document.querySelector('[data-action="provider-save"]');
    if (btn) { btn.disabled = true; btn.textContent = '保存中…'; }
    try {
      const res = await api(API + '/providers', { method: 'POST', body: body });
      await loadProviders(true);
      await renderModelsView();
      if (key) {
        // 保存后立即验证一次，避免"配了但不可用"
        const out = await api(API + '/providers/' + encodeURIComponent(name) + '/test', { method: 'POST' });
        toast(out.ok ? '已保存并连接成功（' + out.latency_ms + 'ms）' : '已保存，但连接失败：' + (out.message || ''), out.ok ? 'ok' : 'warn', 6000);
      } else {
        toast(res.message || '已保存', 'ok');
      }
      closeModal();
    } catch (err) {
      toast(err.message || String(err), 'err');
      if (btn) { btn.disabled = false; btn.textContent = '保存'; }
    }
  }

  async function testProvider(name, btn) {
    const slot = document.querySelector('[data-result="' + name + '"]');
    const label = btn ? btn.textContent : '';
    if (btn) { btn.disabled = true; btn.textContent = '测试中…'; }
    if (slot) slot.textContent = '';
    try {
      const out = await api(API + '/providers/' + encodeURIComponent(name) + '/test', { method: 'POST' });
      if (slot) {
        slot.className = 'provider-result ' + (out.ok ? 'ok' : 'err');
        slot.textContent = out.ok
          ? ('✓ ' + (out.latency_ms || 0) + 'ms · ' + (out.model || '') + (out.reply ? ' · ' + out.reply.slice(0, 24) : ''))
          : ('✗ ' + (out.message || out.error || '失败'));
      }
      toast(out.ok ? ('连接正常（' + (out.latency_ms || 0) + 'ms）') : ('连接失败：' + (out.message || '')), out.ok ? 'ok' : 'err', 6000);
    } catch (err) {
      if (slot) { slot.className = 'provider-result err'; slot.textContent = '✗ ' + err.message; }
      toast(err.message || String(err), 'err');
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = label || '测试连接'; }
    }
  }

  async function showProviderModels(name) {
    try {
      const out = await api(API + '/providers/' + encodeURIComponent(name) + '/models');
      const models = out.models || [];
      openModal(
        '<div class="modal-head"><div><h2>' + esc(name) + ' 可用模型</h2>' +
        '<div class="sub">' + esc(out.ok ? (models.length + ' 个模型，来自 ' + (out.source || 'provider')) : (out.message || '拉取失败')) + '</div></div>' +
        '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
        '<div class="modal-body">' +
          (models.length
            ? '<div class="model-chips">' + models.map((m) => '<button type="button" class="chip model-chip" data-action="copy" data-text="' +
                esc(m) + '">' + esc(m) + '</button>').join('') + '</div>' +
              '<p class="hint">点击可复制模型 id，粘贴到「编辑」里的 model / vision_model。</p>'
            : '<div class="empty small">没有拿到模型列表：' + esc(out.error || out.message || '') + '</div>') +
        '</div>' +
        '<div class="modal-foot"><button type="button" class="btn ghost" data-action="modal-close">关闭</button></div>'
      );
    } catch (err) {
      toast(err.message || String(err), 'err');
    }
  }

  /* ---------------- 托管 VLM ---------------- */
  function vlmStatus(text, kind) {
    const node = el('vlm-status');
    if (!node) return;
    node.textContent = text || '';
    node.className = 'muted small vlm-status' + (kind ? ' ' + kind : '');
  }

  async function saveVlm() {
    const model = (el('vlm-model') || {}).value || '';
    const endpoint = ((el('vlm-endpoint') || {}).value || '').trim();
    const keyInput = el('vlm-key');
    const apiKey = keyInput ? keyInput.value.trim() : '';
    vlmStatus('保存中…');
    try {
      const body = { model: model, endpoint: endpoint };
      if (apiKey) body.api_key = apiKey;
      const out = await api(API + '/vlm', { method: 'PUT', body: body });
      state.vlm = out.vlm || state.vlm;
      if (keyInput) keyInput.value = '';
      await renderModelsView();
      toast('托管 VLM 配置已保存', 'ok');
    } catch (err) {
      vlmStatus('保存失败：' + (err.message || err), 'err');
      toast(err.message || String(err), 'err');
    }
  }

  async function testVlm() {
    vlmStatus('测试中…');
    try {
      const out = await api(API + '/vlm/test', { method: 'POST' });
      vlmStatus((out.message || (out.ok ? '连通正常' : '未通过')) +
        (out.elapsed_ms ? '（' + out.elapsed_ms + ' ms）' : ''), out.ok ? 'ok' : 'err');
      toast(out.message || (out.ok ? '连通正常' : '测试未通过'), out.ok ? 'ok' : 'err');
    } catch (err) {
      vlmStatus('测试失败：' + (err.message || err), 'err');
      toast(err.message || String(err), 'err');
    }
  }

  function clearVlmKey() {
    confirmDialog({
      title: '清除托管 VLM 密钥',
      body: '<p>将从 <code>config/local.yaml</code> 删除已保存的 Ultralytics API Key。</p>' +
        '<p class="muted small">已有的运行记录和标注结果不受影响；清除后无法再调用云端 VLM 标注。</p>',
      confirmText: '清除密钥',
      onConfirm: async () => {
        const out = await api(API + '/vlm', { method: 'PUT', body: { clear_key: true } });
        state.vlm = out.vlm || null;
        await renderModelsView();
        toast('密钥已清除', 'ok');
      },
    });
  }

  async function makeDefaultProvider(name) {
    try {
      const out = await api(API + '/providers/' + encodeURIComponent(name) + '/default', { method: 'POST' });
      await loadProviders(true);
      await renderModelsView();
      toast(out.message || '已切换默认 provider', 'ok');
    } catch (err) {
      toast(err.message || String(err), 'err');
    }
  }

  function toggleHideMock() {
    state.hideMock = !state.hideMock;
    try { localStorage.setItem('va-hide-mock', state.hideMock ? '1' : '0'); } catch (err) { /* 忽略 */ }
    renderModelsView();
    toast(state.hideMock ? '已隐藏内置 mock（它仍然存在，需要时随时显示回来）' : '已显示内置 mock', 'ok');
  }

  function deleteProviderRow(name) {
    const p = (state.providers || []).find((x) => x.name === name);
    confirmDialog({
      title: '删除 provider',
      body: '<p>确认删除 <code>' + esc(name) + '</code>？</p>' +
        '<p class="muted small">将移除 config/providers.yaml 中的连接信息与 config/local.yaml 中保存的密钥；不影响已有的运行记录。</p>' +
        (p && p.default ? '<p class="warn-line">这是当前默认 provider，请先把其他 provider 设为默认。</p>' : ''),
      confirmText: '删除',
      onConfirm: async () => {
        const out = await api(API + '/providers/' + encodeURIComponent(name), { method: 'DELETE' });
        await loadProviders(true);
        await renderModelsView();
        toast(out.message || '已删除', 'ok');
      }
    });
  }

  async function installArtifact(url, fallbackName) {
    try {
      const r = await fetch(url);
      if (!r.ok) throw new Error('读取产物失败（HTTP ' + r.status + '）');
      const text = await r.text();
      const m = /name:\s*([a-z0-9][a-z0-9_-]*)/i.exec(text);
      const name = (m ? m[1] : fallbackName || 'imported').toLowerCase();
      const res = await api(API + '/workflows', { method: 'POST', body: { name: name, yaml: text } });
      await loadWorkflows();
      toast(res.message || ('已安装 ' + name), 'ok');
      if (state.view === 'workflows') renderWorkflowsView(name);
    } catch (err) {
      toast(err.message || String(err), 'err');
    }
  }

  async function deleteWorkflow(name) {
    const metadata = state.workflows.find((workflow) => workflow.name === name);
    const builtin = metadata ? !!metadata.builtin : BUILTIN_WORKFLOWS.indexOf(name) >= 0;
    confirmDialog({
      title: '删除工作流',
      body: '<p>确认删除 <code>' + esc(name) + '</code>？</p>' +
        '<p class="muted small">会删除 <code>config/workflows/' + esc(name) + '.yaml</code>，不影响已有的运行记录与产物。</p>' +
        (builtin ? '<p class="warn-line">这是内置示例工作流；删除后可执行 <code>git checkout config/workflows/</code> 恢复。</p>' : ''),
      confirmText: '删除',
      onConfirm: async () => {
        const url = API + '/workflows/' + encodeURIComponent(name) + (builtin ? '?force=true' : '');
        const res = await api(url, { method: 'DELETE' });
        state.workflowDetail = null;
        await loadWorkflows();
        paintWorkflowList();
        const next = state.workflows.find((w) => w.valid) || state.workflows[0];
        if (next) {
          go('workflows', next.name);
        } else {
          history.replaceState(null, '', location.pathname + location.search + '#/workflows');
          const detail = el('wf-detail');
          if (detail) detail.innerHTML = emptyHtml('还没有工作流', '把 YAML 放进 config/workflows/ 后点「重新扫描」。', 'workflow');
        }
        toast(res.message || ('已删除 ' + name), 'ok');
      }
    });
  }

  /* ---- 聊天里生成的草案：优先按点击的卡片定位，回退到最后一条 ---- */
  function pickChatPlan(btn) {
    if (btn && btn.dataset && btn.dataset.msgIdx !== undefined) {
      const m = state.chat[Number(btn.dataset.msgIdx)];
      const a = m && (m.actions || [])[Number(btn.dataset.actionIdx || 0)];
      if (a && a.type === 'plan' && a.data) return a;
    }
    const plans = [];
    state.chat.forEach((m) => (m.actions || []).forEach((a) => { if (a.type === 'plan' && a.data) plans.push(a); }));
    return plans[plans.length - 1] || null;
  }

  function guessPathFromChat() {
    const text = state.chat.filter((m) => m.role === 'user').map((m) => m.content).join('\n');
    const m = /[A-Za-z]:[\\/][^\s"'，,。；;）)]+/.exec(text);
    return m ? m[0].replace(/[\\/]+$/, '') : '';
  }

  function runChatPlan(btn) {
    const plan = pickChatPlan(btn);
    if (!plan) { toast('还没有可运行的草案', 'info'); return; }
    const spec = plan.data.spec || {};
    const inputs = spec.inputs || {};
    const guessed = guessPathFromChat();
    const preset = {};
    // 只有一个图片/标签类输入时，用聊天里出现的路径自动填
    Object.entries(inputs).forEach(([name, port]) => {
      if (!guessed) return;
      const t = (port || {}).type;
      if (t === 'image_dir' || t === 'label_set' || t === 'dataset' || t === 'dir') preset[name] = guessed;
    });

    openModal(
      '<div class="modal-head"><div><h2>运行草案：' + esc(spec.title || spec.name || '未命名') + '</h2>' +
      '<div class="sub">不会写进「工作流」列表；只跑这一次</div></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body">' +
        '<div class="section-title">运行输入</div><div id="plan-inputs">' + renderPortFields(inputs, preset) + '</div>' +
        (Object.keys(spec.params || {}).length
          ? '<div class="section-title" style="margin-top:14px">运行参数</div><div id="plan-params">' +
            renderWorkflowParams(spec.params) + '</div>'
          : '<div id="plan-params"></div>') +
        '<p class="hint">缺路径就填绝对路径；也可以直接在底部聊天框补一句"图片在 D:\\..."。</p>' +
      '</div>' +
      '<div class="modal-foot"><button type="button" class="btn ghost" data-action="modal-close">取消</button>' +
      '<button type="button" class="btn primary" id="plan-run-ok">开始运行</button></div>'
    );
    const ok = el('plan-run-ok');
    if (!ok) return;
    ok.addEventListener('click', async () => {
      const ins = readFields(el('plan-inputs'), 'port', inputs);
      const ps = readFields(el('plan-params'), 'wparam');
      const invalid = ins.invalid || ps.invalid;
      if (invalid) { invalid.focus(); return; }
      const version = state.viewVersion;
      ok.disabled = true;
      try {
        const res = await api(API + '/runs', { method: 'POST', body: { workflow: plan.data.yaml, inputs: ins.values, params: ps.values, project: state.currentProject || null } });
        if (state.viewVersion !== version) return;
        closeModal();
        chatClose();
        toast('已启动运行：' + res.run_id, 'ok');
        state.runMode = 'runs';
        go('runs', res.run_id);
      } catch (err) {
        if (state.viewVersion !== version) return;
        if (!showRequestFieldErrors(el('modal'), err)) toast(err.message, 'err');
        ok.disabled = false;
      }
    });
  }

  const actions = {
    'nav': function (btn) { go(btn.dataset.view); },
    'goto': function (btn) { go(btn.dataset.view, btn.dataset.param); },
    'refresh': function () { route(); },
    'modal-close': function () { closeModal(); },
    'lightbox-close': function () { closeLightbox(); },
    'run-open': function (btn) {
      if (btn.dataset.project && btn.dataset.project !== state.currentProject) {
        return openProject(btn.dataset.project, btn.dataset.id);
      }
      go('runs', btn.dataset.id);
    },
    'data-tab': function (btn) { go('data', btn.dataset.tab); },
    'asset-audit': function (btn) {
      const prefix = btn.dataset.path;
      state.auditInput = { images: prefix + '/images', labels: prefix + '/labels' };
      go('workflows', 'audit-labels');
    },
    'ds-edit': function (btn) { openDatasetEdit(btn.dataset.name); },
    'model-download': function (btn) { downloadModelWeights(btn.dataset.name, btn); },
    'ds-export': function (btn) { exportDatasetBundle(btn.dataset.name); },
    'ds-export-go': function (btn) { downloadDatasetBundle(btn.dataset.name, btn); },
    'ds-snapshot': function () { snapshotDataset(); },
    'ds-add-images': function (btn) { appendDatasetImages(btn); },
    'ds-del-images': function (btn) { deleteDatasetImages(btn); },
    'ds-restore': function (btn) { restoreDatasetVersion(btn.dataset.name); },
    'ds-pick': function (btn) { pickDatasetPath(btn); },
    'ds-select-all': function (btn) {
      const boxes = [...document.querySelectorAll('#ds-del-grid input[type="checkbox"]')];
      const on = btn.dataset.on !== '1';
      boxes.forEach((b) => { b.checked = on; });
      btn.dataset.on = on ? '1' : '0';
      btn.textContent = on ? '取消全选' : '全选';
    },
    'skill-open': function (btn) { openSkill(btn.dataset.id); },
    'skill-run': function () { runSkillFromModal(); },
    'skill-rerun': function (btn) { skillRerun(btn.dataset.run); },
    'skill-open-run': function (btn) {
      closeModal();
      state.runMode = 'runs';
      go('runs', btn.dataset.run);
    },
    'skill-reload': async function () {
      await loadSkills(true);
      await renderSkillsView();
      toast('已重新扫描 skills', 'ok');
    },
    'wf-open': function (btn) { go('workflows', btn.dataset.name); },
    'wf-group': function (btn) {
      state.workflowGroup = btn.dataset.group || '';
      paintWorkflowList();
    },
    'wf-run': function () { runWorkflowFromForm(); },
    'wf-reload': async function () {
      await renderWorkflowsView(state.workflowDetail && state.workflowDetail.name);
      toast('已重新扫描工作流', 'ok');
    },
    'wf-copy-yaml': function () { copyText(state.workflowDetail && state.workflowDetail.yaml); },
    'run-select': function (btn) { return selectRun(btn.dataset.id); },
    'run-tab': function (btn) { state.runTab = btn.dataset.runTab; paintRunTab(); },
    'run-mode': function (btn) {
      if (state.runMode === btn.dataset.mode) return;
      stopAllPolling();
      state.runMode = btn.dataset.mode;
      state.selectedRun = null;
      state.runDetail = null;
      state.runFilter = '';
      history.replaceState(null, '', '#/runs');
      route();
    },
    'run-reset': function () { state.selectedRun = null; go('runs'); },
    'runs-more': async function (btn) {
      btn.disabled = true;
      try { if (await loadRuns(true)) paintRunList(); } finally { btn.disabled = false; }
    },
    'run-cancel': function () { cancelRun(); },
    'run-kill': function (btn) { killRunFromList(btn); },
    'run-delete': function () { deleteRun(); },
    'run-deliverable': function () { openDeliverableModal(); },
    'run-refresh': function () { if (state.selectedRun) selectRun(state.selectedRun); },
    'run-rerun': function () { rerunRun(); },
    'event-retry': function () { if (state.selectedRun) loadInitialEvents(state.selectedRun, state.runSelection); },
    'event-filter': function (btn) {
      state.eventFilter = btn.dataset.filter || 'all';
      document.querySelectorAll('[data-action="event-filter"]').forEach((b) =>
        b.setAttribute('aria-pressed', String(b.dataset.filter === state.eventFilter)));
      paintEvents(false);
    },
    'event-pause': function (btn) {
      state.eventPaused = !state.eventPaused;
      btn.setAttribute('aria-pressed', String(state.eventPaused));
      btn.textContent = state.eventPaused ? '恢复滚动' : '暂停滚动';
      if (!state.eventPaused) paintEvents(true);
    },
    'runs-compare': function () { openCompareRunsModal(); },
    'runs-refresh': function () { route(); },
    'runs-purge': function () { openPurgeDialog(); },
    'purge-scope': function (btn) {
      purgeForm.scope = btn.dataset.scope;
      paintPurgeDialog();
    },
    'purge-range': function (btn) {
      purgeForm.range = btn.dataset.range;
      paintPurgeDialog();
    },
    'purge-status': function (btn) {
      purgeForm.onlyFailed = btn.dataset.failed === '1';
      paintPurgeDialog();
    },
    'purge-confirm': function () { runPurge(); },
    'copy': function (btn) { copyText(btn.dataset.text); },
    'preview': function (btn) { openLightbox(btn.dataset.url, btn.dataset.caption); },
    'pick-path': function (btn) { openPickerForField(btn); },
    'model-upload': function (btn) { uploadModel(btn); },
    'picker-go': function (btn) { pickerLoad(btn.dataset.path || '', btn.dataset.root || picker.root); },
    'picker-root': function (btn) {
      const root = btn.dataset.root || 'data';
      pickerLoad('', root);
    },
    'picker-up': function () {
      const d = picker.data;
      if (d && d.parent) pickerLoad(d.parent.path, d.parent.root);
      else toast('已经在根目录', 'info', 1800);
    },
    'picker-pick': function (btn) {
      const cb = picker.cb;
      const value = btn.dataset.path;
      closePicker();
      if (cb) cb(value);
    },
    'picker-preview': function (btn) { openLightbox(btn.dataset.url, btn.dataset.caption); },
    'picker-close': function () { closePicker(); },
    'picker-choose': function () {
      const d = picker.data;
      if (!d) return;
      const cb = picker.cb;
      closePicker();
      if (cb) cb(d.input_path);
    },
    'provider-new': function () { openProviderEditor(null); },
    'provider-edit': function (btn) { openProviderEditor(btn.dataset.name); },
    'provider-save': function () { saveProviderForm(); },
    'provider-test': function (btn) { testProvider(btn.dataset.name, btn); },
    'provider-models': function (btn) { showProviderModels(btn.dataset.name); },
    'provider-default': function (btn) { makeDefaultProvider(btn.dataset.name); },
    'provider-delete': function (btn) { deleteProviderRow(btn.dataset.name); },
    'provider-hide-mock': function () { toggleHideMock(); },
    'vlm-save': function () { saveVlm(); },
    'vlm-test': function () { testVlm(); },
    'vlm-clear': function () { clearVlmKey(); },
    'chat-open': function () { if (chatOpen()) el('composer-input').focus(); },
    'chat-send': function () { const i = el('composer-input'); if (i) return sendChat(i.value); },
    'chat-hint': function (btn) { const i = el('composer-input'); if (i) i.value = btn.dataset.text || ''; sendChat(btn.dataset.text || ''); },
    'chat-close': function () { chatClose(true); },
    'chat-clear': function () {
      state.chatRequest += 1;
      state.chat = [];
      state.chatBusy = false;
      el('composer-send').disabled = false;
      el('chat-provider').textContent = '';
      chatSave();
      renderChat();
      toast('已清空对话', 'ok');
    },
    'chat-run-open': function (btn) { chatClose(); state.runMode = 'runs'; go('runs', btn.dataset.id); },
    'chat-plan-save': function (btn) { if (isAdmin()) return saveChatPlan(btn); },
    'artifact-install': function (btn) { installArtifact(btn.dataset.url, btn.dataset.name); },
    'wf-delete': function (btn) { deleteWorkflow(btn.dataset.name); },
    'chat-plan-run': function (btn) { runChatPlan(btn); },
    'project-select': function (btn) { return setProject(btn.dataset.id); },
    'project-open': function (btn) { return openProject(btn.dataset.id); },
    'launcher': function () { go('launcher'); },
    'settings-tab': function (btn) { go('settings', btn.dataset.tab); },
    'user-menu': function () { userMenu(); },
    'logout': function () { logout(); },
    'user-new': function () { openUserModal(null); },
    'user-edit': function (btn) { openUserModal(btn.dataset.name); },
    'user-delete': function (btn) { deleteUser(btn.dataset.name); },
    'annotate-open': function (btn) { go('annotate', btn.dataset.name); },
    'ann-undo': function () { annUndo(); },
    'ann-redo': function () { annRedo(); },
    'ann-copy': function () { annCopy(false); },
    'ann-paste': function () { annPaste(); },
    'ann-duplicate': function () { annCopy(true); },
    'ann-del': function () { annDeleteSelected(); },
    'ann-del-all': function () { annDeleteAll(); },
    'ann-zoom': function (btn) { annSetZoom(ann.zoom + Number(btn.dataset.delta || 0)); },
    'ann-zoom-reset': function () { annSetZoom(1); },
    'ann-help': function () { openAnnHelp(); },
    'ann-max': function () { annToggleMax(); },
    'ann-toggle-labels': function (btn) {
      ann.showLabels = !ann.showLabels;
      if (btn) btn.setAttribute('aria-pressed', String(ann.showLabels));
      drawAnn();
    },
    'ann-class-vis': function (btn) {
      const idx = Number(btn.dataset.idx);
      if (ann.hiddenClasses.has(idx)) ann.hiddenClasses.delete(idx);
      else ann.hiddenClasses.add(idx);
      renderAnnClasses();
      drawAnn();
    },
    'ann-ai-prelabel': function () { openAnnAiPrelabel(); },
    'ann-set-class': function (btn) {
      const idx = Number(btn.dataset.idx);
      const cls = Number(btn.dataset.cls);
      if (ann.boxes[idx]) {
        pushAnnHistory();
        ann.boxes[idx].cls = cls;
        ann.curClass = cls;
        closeModal();
        annSetDirty(true);
        scheduleAnnSave();
        renderAnnBoxes();
        renderAnnClasses();
        drawAnn();
      }
    },
    'ann-goto': function (btn) { annGoto(Number(btn.dataset.idx)); },
    'ann-class': function (btn) { ann.curClass = Number(btn.dataset.idx); renderAnnClasses(); drawAnn(); },
    'ann-del-class': function (btn) { delAnnClass(Number(btn.dataset.idx)); },
    'ann-add-class': function () { addAnnClass(); },
    'ann-select': function (btn) {
      ann.selected = Number(btn.dataset.idx);
      renderAnnBoxes();
      drawAnn();
      annSyncToolbar();
    },
    'ann-del-box': function (btn) {
      const idx = Number(btn.dataset.idx);
      pushAnnHistory();
      ann.boxes.splice(idx, 1);
      ann.selected = -1;
      annCommit();
    },
    'ann-prev': function () { return annGoto(ann.index - 1); },
    'ann-next': function () { return annGoto(ann.index + 1); },
    'ann-filter': async function (btn) {
      const epoch = ann.epoch;
      const filter = btn.dataset.filter || 'all';
      if (filter === ann.filter || !await flushAnnotation() || epoch !== ann.epoch) return;
      ann.filter = filter;
      document.querySelectorAll('[data-action="ann-filter"]').forEach(button =>
        button.setAttribute('aria-pressed', String(button.dataset.filter === filter)));
      await loadAnnImages(true);
      if (epoch !== ann.epoch || ann.filter !== filter) return;
      if (ann.images.length) await annGoto(0);
      else showAnnMessage('此筛选下暂无图片');
    },
    'ds-upload': function () { openUploadModal(); },
    'ds-merge': function () { openMergeModal(); },
    'ds-merge-do': function (btn) { doMerge(btn.dataset.dry === '1'); },
    'project-new': function () { openProjectModal(null); },
    'project-edit': function () { openProjectModal((state.projectDetail || {}).project); },
    'project-delete': function () { deleteProject(); },
    'asset-import': function (btn) { openAssetModal(btn.dataset.kind); },
    'asset-delete': function (btn) { deleteAsset(btn.dataset.kind, btn.dataset.name); },
    'trash-restore': function (btn) { restoreTrash(btn.dataset.name); },
    'trash-purge': function (btn) { purgeTrash(btn.dataset.name, btn.dataset.label); }
  };

  const ANNOTATION_EDITS = new Set([
    'ann-undo', 'ann-redo', 'ann-copy', 'ann-paste', 'ann-duplicate', 'ann-del', 'ann-del-all',
    'ann-add-class', 'ann-del-class', 'ann-class', 'ann-set-class', 'ann-del-box',
  ]);

  function isMobileNavigation() {
    return window.matchMedia('(max-width: 960px)').matches;
  }
  function syncNavigation() {
    const sidebar = el('sidebar');
    const toggle = el('sidebar-toggle');
    const mobile = isMobileNavigation();
    const open = mobile && sidebar.classList.contains('open');
    sidebar.inert = mobile && !open;
    sidebar.setAttribute('aria-hidden', String(mobile && !open));
    document.body.classList.toggle('nav-open', open);
    toggle.setAttribute('aria-expanded', String(mobile ? open : !document.body.classList.contains('sidebar-collapsed')));
    const label = mobile ? (open ? '关闭导航' : '打开导航') : (document.body.classList.contains('sidebar-collapsed') ? '展开导航' : '收起导航');
    toggle.setAttribute('aria-label', label);
    toggle.title = label;
  }
  function toggleNavigation() {
    const sidebar = el('sidebar');
    if (isMobileNavigation()) {
      const open = sidebar.classList.toggle('open');
      syncNavigation();
      if (open) sidebar.querySelector('.nav-btn.active, .nav-btn')?.focus({ preventScroll: true });
      else el('sidebar-toggle').focus({ preventScroll: true });
      return;
    }
    const collapsed = document.body.classList.toggle('sidebar-collapsed');
    try { localStorage.setItem('va-sidebar', collapsed ? 'collapsed' : 'expanded'); } catch { /* 本地偏好不可用时忽略 */ }
    syncNavigation();
  }
  function closeMobileNavigation() {
    el('sidebar').classList.remove('open');
    syncNavigation();
    el('sidebar-toggle').focus({ preventScroll: true });
  }
  function initNavigation() {
    try {
      document.body.classList.toggle('sidebar-collapsed', localStorage.getItem('va-sidebar') === 'collapsed');
    } catch { /* 使用默认展开状态 */ }
    document.querySelectorAll('.nav-btn[data-view]').forEach((button) => { button.title = button.textContent.trim(); });
    syncNavigation();
    window.matchMedia('(max-width: 960px)').addEventListener('change', syncNavigation);
  }

  function trapFocus(ev, container) {
    if (ev.key !== 'Tab' || !container) return;
    const focusable = Array.from(container.querySelectorAll('button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'))
      .filter((node) => node.getClientRects().length && !node.closest('[hidden]'));
    if (!focusable.length) { ev.preventDefault(); container.focus(); return; }
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (ev.shiftKey && document.activeElement === first) { ev.preventDefault(); last.focus(); }
    else if (!ev.shiftKey && document.activeElement === last) { ev.preventDefault(); first.focus(); }
    else if (!container.contains(document.activeElement)) { ev.preventDefault(); first.focus(); }
  }

  function bindEvents() {
    document.addEventListener('click', function (ev) {
      const target = ev.target.closest('[data-action]');
      if (!target) return;
      const action = target.dataset.action;
      const fn = actions[action];
      if (!fn || target.disabled || (ANNOTATION_EDITS.has(action) && (!isAdmin() || ann.imageLoading))) return;
      ev.preventDefault();
      try {
        const ret = fn(target);
        if (ret && typeof ret.catch === 'function') ret.catch((err) => toast(err.message || String(err), 'err'));
      } catch (err) {
        toast(err.message || String(err), 'err');
      }
    });

    document.addEventListener('input', function (ev) {
      const t = ev.target;
      if (t.matches('[data-port], [data-param], [data-wparam]')) clearFieldError(t);
      if (t.id === 'skill-search') {
        state.skillQuery = t.value;
        paintSkillGroups();
      } else if (t.id === 'run-filter') {
        state.runFilter = t.value;
        paintRunList(true);
      } else if (t.id === 'wf-filter') {
        state.workflowQuery = t.value;
        paintWorkflowList();
      }
    });

    document.addEventListener('change', function (ev) {
      const t = ev.target;
      const dsFor = t.dataset ? t.dataset.dsFor : '';
      const modelFor = t.dataset ? t.dataset.modelFor : '';
      if (modelFor) {
        // 选了已有模型：把绝对路径填进输入框
        const box = t.closest('.field');
        const input = box ? box.querySelector('input[data-port="' + modelFor + '"]') : null;
        if (input && t.value) input.value = t.value;
        return;
      }
      if (dsFor) {
        // 选了项目里现成的数据集：把路径填进同一行的输入框
        const box = t.closest('.field');
        const input = box ? box.querySelector('input[data-port="' + dsFor + '"]') : null;
        if (input && t.value) {
          input.value = datasetInputPath(t.dataset.dsType || 'dataset', t.value);
          input.dispatchEvent(new Event('input', { bubbles: true }));
        }
        return;
      }
      if (t.id === 'skill-cat') {
        state.skillCat = t.value;
        paintSkillGroups();
      } else if (t.id === 'skill-input-filter' || t.id === 'skill-output-filter') {
        state[t.id === 'skill-input-filter' ? 'skillInput' : 'skillOutput'] = t.value;
        paintSkillGroups();
      }
    });

    const mask = el('modal-mask');
    mask.addEventListener('click', function (ev) {
      if (ev.target === mask) closeModal();
    });
    const pickerMask = el('picker-mask');
    pickerMask.addEventListener('click', function (ev) {
      if (ev.target === pickerMask) closePicker();
    });
    const lb = el('lightbox');
    lb.addEventListener('click', function (ev) {
      if (ev.target === lb || ev.target.classList.contains('lightbox-cap')) closeLightbox();
    });
    document.addEventListener('keydown', function (ev) {
      // div[role=button]（运行列表的行）没有原生按钮语义，补上 Enter / 空格；忽略嵌套原生交互控件
      const nativeControl = ev.target.closest && ev.target.closest('button, a, input, select, textarea');
      const fake = !nativeControl && ev.target.closest && ev.target.closest('[role="button"][data-action]');
      if (fake && (ev.key === 'Enter' || ev.key === ' ')) {
        ev.preventDefault();
        fake.click();
        return;
      }
      const tab = ev.target.closest && ev.target.closest('[role="tab"][data-run-tab], [role="tab"][data-tab]');
      if (tab && ['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(ev.key)) {
        const tabs = Array.from(tab.closest('[role="tablist"]').querySelectorAll('[role="tab"]'));
        let index = tabs.indexOf(tab);
        if (ev.key === 'Home') index = 0;
        else if (ev.key === 'End') index = tabs.length - 1;
        else index = (index + (ev.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
        ev.preventDefault();
        tabs[index].focus();
        tabs[index].click();
        return;
      }
      const row = ev.target.closest && ev.target.closest('tr[data-action]');
      if (row && (ev.key === 'Enter' || ev.key === ' ')) {
        ev.preventDefault();
        row.click();
        return;
      }
      if (ev.key === 'Tab') {
        const overlay = !el('lightbox').hidden ? el('lightbox') : !el('picker-mask').hidden ? el('picker-modal') : !el('modal-mask').hidden ? el('modal') : null;
        if (overlay) trapFocus(ev, overlay);
        return;
      }
      if (ev.key !== 'Escape') return;
      if (!el('lightbox').hidden) closeLightbox();
      else if (!el('picker-mask').hidden) closePicker();
      else if (!el('modal-mask').hidden) closeModal();
      else if (el('sidebar').classList.contains('open')) closeMobileNavigation();
    });

    document.addEventListener('visibilitychange', function () {
      if (document.hidden) {
        stopAllPolling();
        clearTimer('alerts');   // 后台标签页不必轮询，回来时补一次
        return;
      }
      // 回到页面先补一次提醒检查（后台标签页里跑完的运行也要能看到）
      startRunAlertPoll();
      if (state.view === 'runs') {
        loadRuns().then(rows => { if (rows) paintRunList(); });
        if (state.selectedRun) selectRun(state.selectedRun);
        startRunListPoll();
      } else if (state.view === 'overview') {
        renderOverview();
      }
    });

    el('sidebar-toggle').addEventListener('click', toggleNavigation);
    el('sidebar-backdrop').addEventListener('click', closeMobileNavigation);

    window.addEventListener('hashchange', route);
    window.addEventListener('beforeunload', (event) => {
      if (state.view === 'annotate' && (ann.dirty || ann.saving)) event.preventDefault();
    });
    window.addEventListener('unhandledrejection', function (ev) {
      const reason = ev.reason;
      toast((reason && reason.message) || '发生未处理的错误', 'err');
    });
  }

  /* ================================================================ 项目 */
  const PROJECT_KEY = 'va-project-v1';

  function projectChip() {
    const chip = el('project-chip');
    if (!chip) return;
    const p = (state.projects || []).find((x) => x.id === state.currentProject);
    chip.innerHTML = '<span class="chip-dot"></span><span class="project-chip-label">' +
      esc(p ? p.name : '未选择项目') + '</span>' + icon('chevronDown');
    chip.setAttribute('aria-label', p ? '当前项目：' + p.name + '，点击切换' : '请选择项目');
    chip.classList.toggle('on', !!p);
  }

  async function loadProjects(force) {
    try {
      const data = await api(API + '/projects');
      state.projects = data.projects || [];
    } catch (err) {
      state.projects = state.projects || [];
      toast('项目列表加载失败：' + err.message, 'err');
    }
    const saved = state.currentProject || (function () {
      try { return localStorage.getItem(PROJECT_KEY) || ''; } catch (e) { return ''; }
    })();
    activateProject(saved && state.projects.some(p => p.id === saved) ? saved : '');
    projectChip();
    return state.projects;
  }

  function activateProject(pid) {
    if (state.currentProject === pid) return;
    stopAllPolling();
    clearTimer('alerts');
    modelRepoCache = null;
    modelRepoProject = '';
    state.currentProject = pid;
    Object.assign(state, {
      projectDetail: null, workflowDetail: null, skillDetail: null, auditInput: null,
      runs: [], runFilter: '', runMode: 'runs', runTab: 'steps', selectedRun: null,
      runDetail: null, runSig: '', events: [], lastSeq: 0, eventError: '', fsRoot: null,
      // 换项目要重置提醒基线，否则上一个项目的运行会被当成"新的"
      runSeen: new Set(), runBaselineDone: false, runDot: { count: 0, failed: 0 }, runLive: 0,
    });
    paintRunDot();
    state.projectVersion += 1;
    state.runSelection += 1;
    try {
      if (pid) localStorage.setItem(PROJECT_KEY, pid);
      else localStorage.removeItem(PROJECT_KEY);
    } catch { /* 浏览器禁用本地存储时仍可切换 */ }
    projectChip();
    resetChat();
    // 换项目后重新盯运行（基线已重置，不会把旧运行算成"新的"）
    if (pid) startRunAlertPoll();
  }

  function resumeWorkspace() {
    if (!state.currentProject) { go('launcher'); return; }
    const target = state.pendingRoute;
    state.pendingRoute = '';
    if (target && target !== '#/login' && target !== '#/launcher') {
      if (target === location.hash) route();
      else location.hash = target;
    } else {
      go('overview');
    }
  }

  function setProject(pid) {
    return openProject(pid);
  }

  async function openProject(pid, runId = '') {
    if (!pid || !await flushAnnotation()) return;
    activateProject(pid);
    const project = state.projects.find(item => item.id === pid);
    toast('已进入项目：' + (project?.name || pid), 'ok', 2000);
    if (runId) {
      state.pendingRoute = '';
      go('runs', runId);
    } else {
      resumeWorkspace();
    }
  }

  function refreshProjectViews() {
    if (state.view === 'data') renderDataView(state.dataTab);
    else if (state.view === 'launcher') renderLauncher();
    else if (state.view === 'settings') renderSettingsView('project');
    else if (state.view === 'overview') renderOverview();
  }

  function projectCard(p) {
    const on = p.id === state.currentProject;
    return '<button type="button" class="project-item' + (on ? ' active' : '') + '" data-action="project-select" data-id="' + esc(p.id) + '">' +
      '<div class="pi-top"><span class="pi-dot"></span>' +
      '<b>' + esc(p.name) + '</b>' + (p.archived ? ' <span class="badge">已归档</span>' : '') + '</div>' +
      (p.description ? '<div class="pi-desc">' + esc(p.description) + '</div>' : '') +
      '<div class="pi-meta"><span>数据集 ' + (p.datasets || 0) + '</span><span>模型 ' + (p.models || 0) + '</span>' +
      '<span class="mono tiny">' + esc(p.id) + '</span></div></button>';
  }

  /* ================================================================ 登录（第 0 层） */
  function renderLogin() {
    const root = el('view-login');
    if (!root) return;
    root.innerHTML =
      '<div class="login-split">' +
        '<section class="login-showcase">' +
          '<div class="login-showcase-head">' + brandMark('big') +
            '<div><span class="section-kicker">ACUMEN · VISION STUDIO</span>' +
            '<h2>视觉智能生产工作台</h2>' +
            '<p>数据准备、自动标注、训练与验收，编排成可复现的 DAG 流水线。</p></div>' +
          '</div>' +
          '<div class="login-art" aria-hidden="true">' +
            '<svg viewBox="0 0 360 360" preserveAspectRatio="xMidYMid meet" fill="none" xmlns="http://www.w3.org/2000/svg">' +
              '<defs>' +
                '<linearGradient id="lg-trail" x1="0" y1="0" x2="0" y2="1">' +
                  '<stop offset="0" stop-color="#C8102E" stop-opacity="0"/>' +
                  '<stop offset="1" stop-color="#C8102E" stop-opacity=".16"/>' +
                '</linearGradient>' +
                '<linearGradient id="lg-beam" x1="0" y1="0" x2="1" y2="0">' +
                  '<stop offset="0" stop-color="#C8102E" stop-opacity="0"/>' +
                  '<stop offset=".3" stop-color="#C8102E" stop-opacity=".9"/>' +
                  '<stop offset=".7" stop-color="#C8102E" stop-opacity=".9"/>' +
                  '<stop offset="1" stop-color="#C8102E" stop-opacity="0"/>' +
                '</linearGradient>' +
              '</defs>' +
              '<g class="lg-grid" stroke="currentColor" stroke-opacity=".06" stroke-width="1">' +
                '<line x1="60" y1="0" x2="60" y2="360"/><line x1="120" y1="0" x2="120" y2="360"/>' +
                '<line x1="180" y1="0" x2="180" y2="360"/><line x1="240" y1="0" x2="240" y2="360"/>' +
                '<line x1="300" y1="0" x2="300" y2="360"/>' +
                '<line x1="0" y1="60" x2="360" y2="60"/><line x1="0" y1="120" x2="360" y2="120"/>' +
                '<line x1="0" y1="180" x2="360" y2="180"/><line x1="0" y1="240" x2="360" y2="240"/>' +
                '<line x1="0" y1="300" x2="360" y2="300"/>' +
              '</g>' +
              '<path class="lg-frame" d="M22 52V22H52M308 22H338V52M22 308V338H52M308 338H338V308" stroke="currentColor" stroke-opacity=".5" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>' +
              '<g transform="translate(180 180)">' +
                '<circle class="lg-ring-out" r="136" stroke="currentColor" stroke-opacity=".42" stroke-width="4.4" stroke-dasharray="1.8 9.86"/>' +
                '<circle class="lg-ring-mid" r="98" stroke="currentColor" stroke-opacity=".2" stroke-width="1"/>' +
                '<path class="lg-axis" d="M-168 0H-56M56 0H168M0 -168V-56M0 56V168" stroke="currentColor" stroke-opacity=".46" stroke-width="1.3" stroke-linecap="round"/>' +
                '<circle class="lg-ring-in" r="48" stroke="#C8102E" stroke-width="1.6"/>' +
                '<circle class="lg-core" r="4.2" fill="#C8102E"/>' +
              '</g>' +
              '<g class="lg-scan">' +
                '<rect x="22" y="-26" width="316" height="26" fill="url(#lg-trail)"/>' +
                '<rect x="22" y="-.8" width="316" height="1.6" fill="url(#lg-beam)"/>' +
              '</g>' +
            '</svg>' +
          '</div>' +
          '<ul class="login-pillars">' +
            '<li><i>01</i><div><b>DAG 编排</b><span>可复现流水线</span></div></li>' +
            '<li><i>02</i><div><b>物理隔离</b><span>数据留在本机</span></div></li>' +
            '<li><i>03</i><div><b>AI 辅助</b><span>规划与审阅</span></div></li>' +
          '</ul>' +
        '</section>' +
        '<div class="login-shell">' +
          '<section class="panel login-card">' +
            '<div class="login-card-head">' +
              '<span class="section-kicker">SIGN IN</span>' +
              '<h1>登录工作台</h1>' +
              '<p class="muted small">使用你的工作台账号继续</p>' +
            '</div>' +
            '<div class="login-fields">' +
              '<div class="login-field"><label for="login-user">用户名</label><input type="text" id="login-user" autocomplete="username" placeholder="admin"></div>' +
              '<div class="login-field"><label for="login-pass">密码</label><input type="password" id="login-pass" autocomplete="current-password" placeholder="请输入密码"></div>' +
            '</div>' +
            '<div class="login-error" id="login-error" role="alert"></div>' +
            '<button type="button" class="btn primary" id="login-submit"><span>进入工作台</span></button>' +
            '<p class="login-note">本地部署 · 数据不出本机</p>' +
          '</section>' +
        '</div>' +
      '</div>';
    const submit = el('login-submit');
    const user = el('login-user');
    const pass = el('login-pass');
    if (user) user.focus();
    const doLogin = async () => {
      const err = el('login-error');
      err.textContent = '';
      submit.disabled = true;
      try {
        const res = await api(API + '/auth/login', {
          method: 'POST',
          body: { username: (user.value || '').trim(), password: pass.value || '' }
        });
        state.user = res.user;
        toast('欢迎回来，' + (res.user.display_name || res.user.username), 'ok');
        paintUser();
        await loadProjects();
        resetChat();
        resumeWorkspace();
      } catch (e) {
        err.textContent = e.message || '登录失败';
      } finally {
        submit.disabled = false;
      }
    };
    submit.addEventListener('click', doLogin);
    [user, pass].forEach((inp) => inp && inp.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.isComposing && e.keyCode !== 229) doLogin();
    }));
  }

  async function initAuth() {
    try {
      const me = await api(API + '/auth/me');
      state.authEnabled = !!me.auth_enabled;
      state.user = me.user || null;
    } catch (e) {
      state.authEnabled = true;
      state.user = null;
    }
    paintUser();
    return state.user;
  }

  function paintUser() {
    const chip = el('user-chip');
    if (chip) {
      if (state.user) {
        const role = ROLE_LABELS[state.user.role] || state.user.role;
        const name = state.user.display_name || state.user.username;
        chip.innerHTML = '<span class="user-avatar">' + esc(initials(name)) + '</span>' +
          '<span class="user-meta"><b>' + esc(name === role ? '当前账号' : name) + '</b><small>' + esc(role) + '</small></span>' + icon('chevronDown');
        chip.setAttribute('aria-label', name + '，' + role + '，打开账号菜单');
        chip.hidden = false;
      } else {
        chip.hidden = true;
      }
    }
  }

  function userMenu() {
    const u = state.user;
    if (!u) { go('login'); return; }
    openModal(
      '<div class="modal-head"><div><h2>' + esc(u.display_name || u.username) + '</h2>' +
      '<div class="sub">' + esc(ROLE_LABELS[u.role] || u.role) + ' · ' + esc(u.username) + '</div></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body"><div class="form-actions" style="flex-direction:column;align-items:stretch;gap:8px">' +
        (u.role === 'admin'
          ? '<button type="button" class="btn ghost" data-action="goto" data-view="settings" data-param="users">用户管理</button>'
          : '') +
        '<button type="button" class="btn ghost" data-action="goto" data-view="settings" data-param="appearance">设置</button>' +
        '<button type="button" class="btn danger" data-action="logout">退出登录</button>' +
      '</div></div>'
    );
  }

  async function logout() {
    if (!await flushAnnotation()) return;
    stopAllPolling();
    clearTimer('alerts');
    try { await api(API + '/auth/logout', { method: 'POST' }); } catch (e) { /* 忽略 */ }
    state.user = null;
    state.usersCache = [];
    modelRepoCache = null;
    modelRepoProject = '';
    activateProject('');
    paintUser();
    resetChat();
    closeModal();
    go('login');
  }

  /* ================================================================ 启动器（第一层） */
  async function renderLauncher() {
    const root = el('view-launcher');
    const version = state.viewVersion;
    if (!root) return;
    root.innerHTML = '<div class="skeleton" style="height:220px"></div>';
    await loadProjects();
    let recent = [];
    try {
      const r = await api(API + '/runs?limit=6');
      recent = r.runs || [];
    } catch (err) { recent = []; }

    if (!currentView('launcher', version)) return;
    // 运行记录里只有 p-xxxx 这种 ID，界面上要显示人看得懂的项目名
    const projectName = (pid) => {
      if (!pid) return '未归属';
      const hit = (state.projects || []).find((p) => p.id === pid);
      return (hit && hit.name) || pid;
    };
    const cards = state.projects.map((p) => {
      const pRuns = recent.filter((r) => (r.project || '') === p.id);
      const last = pRuns[0];
      return '<button type="button" class="launch-card" data-action="project-open" data-id="' + esc(p.id) + '">' +
        '<div class="lc-cover" aria-hidden="true"><span class="lc-cover-id mono">' + esc(p.id) + '</span><span class="lc-cover-go">' + icon('arrowUpRight') + '</span></div>' +
        '<div class="lc-body">' +
          '<div class="lc-top"><span class="pi-dot"></span><b>' + esc(p.name) + '</b>' + (p.archived ? '<span class="badge">归档</span>' : '') + '</div>' +
          (p.description ? '<div class="lc-desc">' + esc(p.description) + '</div>' : '<div class="lc-desc muted-2">本地隔离视觉项目空间</div>') +
          '<div class="lc-meta"><span>' + icon('database') + ' <b>' + (p.datasets || 0) + '</b> 数据集</span><span>' + icon('model') + ' <b>' + (p.models || 0) + '</b> 模型</span></div>' +
          '<div class="lc-foot">' + (last
            ? '<span class="dot ' + statusClass(last.status) + '"></span><span class="tiny muted lc-last" title="' +
              esc(last.workflow + ' · ' + fmtTime(last.started_at)) + '">' + esc(last.workflow) +
              ' · ' + esc(relativeTime(last.started_at)) + '</span>'
            : '<span class="tiny muted">暂无运行记录</span>') +
            '<span class="spacer"></span><span class="lc-go">进入 ' + icon('arrowRight') + '</span></div>' +
        '</div>' +
        '</button>';
    }).join('');

    root.innerHTML =
      '<div class="launcher-wrap">' +
        '<div class="launcher-head">' +
          '<div class="launcher-brand">' + brandMark('big') +
            '<div><span class="section-kicker">ACUMEN · VISION STUDIO OS</span><h1>选择工作空间</h1><p class="muted">每个项目独立管理数据集、权重模型与可审计的 DAG 运行记录</p></div></div>' +
          '<div class="launcher-actions">' +
            (isAdmin() ? '<button type="button" class="btn primary" data-action="project-new">' + icon('plus') + ' 新建项目</button>' : '') +
            '<button type="button" class="btn ghost small" data-action="theme-toggle" title="切换明暗主题">' + icon('palette') + ' 主题</button>' +
            '<button type="button" class="btn ghost small" data-action="goto" data-view="settings">' + icon('settings') + ' 设置</button>' +
            '<a class="btn ghost small" href="/static/manual.html" target="_blank" rel="noopener">' + icon('book') + ' 说明书</a>' +
          '</div>' +
        '</div>' +
        '<div class="launcher-section-title"><b>全部项目</b><span class="chip mono">' + state.projects.length + '</span><span class="muted small">点击卡片立即进入对应工作台</span></div>' +
        (state.projects.length
          ? '<div class="launch-grid">' + cards +
            (isAdmin() ? '<button type="button" class="launch-card new" data-action="project-new"><span class="asset-add-icon">' + icon('plus') + '</span><b>新建项目空间</b><span class="muted small">创建独立隔离的数据集与模型目录</span></button>' : '') +
            '</div>'
          : '<div class="panel"><div class="empty"><div class="empty-icon">' + icon('folder') + '</div>' +
            '<b>还没有项目</b><span class="muted small">先创建一个项目空间，开始上传数据或编排流水线。</span>' +
            (isAdmin() ? '<div class="form-actions"><button type="button" class="btn primary" data-action="project-new">' + icon('plus') + ' 新建项目</button></div>' :
              '<p class="muted small">请联系管理员创建项目。</p>') + '</div></div>') +
        '<div class="launcher-lower">' +
          '<div class="launcher-recent">' +
            '<div class="launcher-section-title"><b>跨项目最近运行</b><span class="muted small">点击直达运行监控</span></div>' +
            (recent.length
              ? '<div class="panel panel-flush"><div class="table-scroll"><table class="table"><thead><tr><th>状态</th><th>项目</th><th>工作流</th><th>开始</th><th>耗时</th></tr></thead><tbody>' +
                recent.map((r) => '<tr class="recent-row" data-action="run-open" data-project="' + esc(r.project || '') + '" data-id="' + esc(r.run_id) + '">' +
                  '<td class="nowrap"><span class="dot ' + statusClass(r.status) + '"></span> ' + esc(statusText(r.status)) + '</td>' +
                  '<td title="' + esc(r.project || '') + '">' + esc(projectName(r.project)) + '</td><td>' + esc(r.workflow || '') + '</td>' +
                  '<td class="nowrap">' + esc(fmtTime(r.started_at)) + '</td><td class="nowrap mono">' + esc(fmtDur(r.duration_s)) + '</td></tr>').join('') +
                '</tbody></table></div></div>'
              : '<div class="panel panel-flush"><p class="muted small" style="margin:0">还没有运行记录。选个项目进去，从工作流或 AI 副驾驶开始。</p></div>') +
          '</div>' +
          '<div class="launcher-foot">' +
            '<div><span class="lf-icon">' + icon('workflow') + '</span><div><b>工作流优先</b><span>核心计算全部交给 DAG 与 Skill，AI 负责规划、审阅与排障。</span></div></div>' +
            '<div><span class="lf-icon">' + icon('shield') + '</span><div><b>可复现 · 可审计</b><span>输入、参数与产物全程落盘，支持断点续跑与双运行对比。</span></div></div>' +
            '<div><span class="lf-icon">' + icon('database') + '</span><div><b>数据不出本机</b><span>项目目录物理隔离，支持离线标注、训练与一键交付包。</span></div></div>' +
          '</div>' +
        '</div>' +
        '<div class="launcher-sign"><span>ACUMEN · VISION STUDIO OS</span><span>WORKFLOW-FIRST · AGENT-ASSISTED</span></div>' +
      '</div>';
  }

  /* ================================================================ 数据与模型（项目内） */
  function addAssetTile(kind) {
    const dataset = kind === 'dataset';
    return '<button type="button" class="asset-card asset-add" data-action="' + (dataset ? 'ds-upload' : 'asset-import') + '"' +
      (dataset ? '' : ' data-kind="model"') + '>' +
      '<span class="asset-add-icon">' + icon('plus') + '</span><b>' + (dataset ? '上传数据集' : '导入模型') + '</b>' +
      '<span>' + (dataset ? '图片或 ZIP，自动建立 images / labels 目录' : '导入 .pt / .onnx 权重到当前项目') + '</span></button>';
  }

  async function renderDataView(tab = state.dataTab || 'datasets') {
    const root = el('view-data');
    const version = state.viewVersion;
    state.dataTab = tab === 'models' ? 'models' : 'datasets';
    if (!root) return;
    root.innerHTML = '<div class="skeleton" style="height:160px"></div>';
    if (!state.currentProject) { go('launcher'); return; }
    let detail = null;
    try {
      detail = await api(API + '/projects/' + encodeURIComponent(state.currentProject));
      if (!currentView('data', version)) return;
    } catch (err) {
      if (!currentView('data', version)) return;
      root.innerHTML = '<div class="panel error-panel"><div class="panel-head"><h3>项目详情加载失败</h3></div><p>' + esc(err.message) + '</p></div>';
      return;
    }
    state.projectDetail = detail;
    const p = detail.project || {};
    const assets = detail.assets || { datasets: [], models: [] };
    const runs = detail.runs || [];

    const admin = isAdmin();
    const head = '<div class="panel project-head project-command">' +
      '<div class="ph-top"><span class="project-emblem">' + icon('database') + '</span>' +
        '<div class="project-heading"><span class="section-kicker">PROJECT ASSETS</span><h2>' + esc(p.name) + '</h2></div>' +
        '<span class="badge mono">' + esc(p.id) + '</span>' +
        '<div class="ph-pills"><span class="chip"><b>' + assets.datasets.length + '</b> 数据集</span><span class="chip"><b>' + assets.models.length + '</b> 模型</span><span class="chip"><b>' + (detail.run_count || 0) + '</b> 运行</span></div>' +
        '<span class="spacer"></span>' +
        '<button type="button" class="btn ghost small" data-action="launcher">' + icon('layers') + ' 切换项目</button>' +
        (admin ? '<button type="button" class="btn ghost small" data-action="project-edit">' + icon('edit') + ' 编辑</button>' +
        '<button type="button" class="btn ghost icon-only small danger-ghost" data-action="project-delete" aria-label="删除项目" title="删除项目">' + icon('trash') + '</button>' : '') + '</div>' +
      '<div class="project-subline">' +
        (p.description ? '<span class="project-description">' + esc(p.description) + '</span>' : '') +
        '<span class="project-path"><span>' + icon('folder') + '</span><code>' + esc(detail.path || '') + '</code>' +
        '<button type="button" class="icon-btn" data-action="copy" data-text="' + esc(detail.path || '') + '" aria-label="复制项目路径">' + icon('copy') + '</button></span>' +
        '<span class="project-isolation">' + icon('shield') + ' 物理隔离</span>' +
      '</div></div>';

    const datasets = '<div class="asset-stage">' +
      (assets.datasets.length
        ? '<div class="asset-grid">' + assets.datasets.map((a) => assetCard(a, 'dataset', { admin })).join('') + (admin ? addAssetTile('dataset') : '') + '</div>'
        : '<div class="panel"><div class="empty small"><div class="empty-icon">' + icon('database') + '</div><b>还没有数据集</b>' +
          '<span class="muted tiny">直接上传图片或 ZIP 压缩包，或从服务器目录导入</span>' +
          (admin ? '<div class="form-actions"><button type="button" class="btn primary small" data-action="ds-upload">' + icon('upload') + ' 上传数据集</button></div>' : '') +
          '</div></div>') +
      '</div>';

    const models = '<div class="asset-stage">' +
      (assets.models.length
        ? '<div class="asset-grid">' + assets.models.map((a) => assetCard(a, 'model', { admin })).join('') + (admin ? addAssetTile('model') : '') + '</div>'
        : '<div class="panel"><div class="empty small"><div class="empty-icon">' + icon('model') + '</div><b>还没有模型权重</b><span class="muted tiny">导入 .pt / .onnx 权重，或在训练完成后自动归入本项目</span></div></div>') +
      '</div>';

    const runRows = runs.slice(0, 6).map((r) =>
      '<button type="button" class="mini-run" data-action="run-open" data-id="' + esc(r.run_id) + '">' +
      '<span class="dot ' + statusClass(r.status) + '"></span>' +
      '<span class="mini-run-main"><b>' + esc(r.workflow || '未知工作流') + '</b><small>' +
        esc(relativeTime(r.started_at)) + ' · ' + esc(fmtDur(r.duration_s)) + '</small></span>' +
      statusBadge(r.status) + '</button>').join('');
    const runsPanel = '<div class="panel"><div class="panel-head"><div><span class="section-kicker">PROJECT ACTIVITY</span><h3>项目最近运行</h3></div><span class="spacer"></span>' +
      '<button type="button" class="btn ghost tiny" data-action="goto" data-view="runs">全部运行 ' + icon('arrowRight') + '</button></div>' +
      (runs.length
        ? '<div class="mini-run-strip">' + runRows + '</div>'
        : '<div class="empty small"><div class="empty-icon">' + icon('activity') + '</div><b>这个项目还没有运行</b><span class="muted tiny">前往工作流提交任务后，记录会自动归档在此</span></div>') +
      '</div>';

    const trashItems = admin ? await loadTrash() : [];
    if (!currentView('data', version)) return;
    const tabs = '<nav class="data-tabs" role="tablist" aria-label="项目资产">' +
      [['datasets', '数据集'], ['models', '模型权重']].map(([id, label]) =>
        '<button type="button" class="btn ghost" role="tab" data-action="data-tab" data-tab="' + id +
        '" aria-selected="' + (state.dataTab === id) + '" aria-pressed="' + (state.dataTab === id) + '" tabindex="' + (state.dataTab === id ? '0' : '-1') + '">' + label + ' <span class="mono">' + assets[id].length + '</span></button>').join('') + '</nav>';
    const toolbarActions = state.dataTab === 'models'
      ? (admin ? '<button type="button" class="btn primary small" data-action="asset-import" data-kind="model">' + icon('upload') + ' 导入模型</button>' : '')
      : (admin ? '<button type="button" class="btn primary small" data-action="ds-upload">' + icon('upload') + ' 上传数据集</button>' +
          '<button type="button" class="btn ghost small" data-action="asset-import" data-kind="dataset">服务器导入</button>' : '') +
        (admin && assets.datasets.length >= 2
          ? '<button type="button" class="btn ghost small" data-action="ds-merge" title="合并多个数据集（类别并集）">合并数据集</button>' : '') +
        '<button type="button" class="btn ghost small" data-action="annotate-open">' + icon('scan') + ' 打开标注台</button>';
    root.innerHTML = '<div class="project-main">' + head +
      '<div class="data-toolbar">' + tabs + '<span class="spacer"></span><div class="data-toolbar-actions">' + toolbarActions + '</div></div>' +
      (state.dataTab === 'models' ? models : datasets) +
      runsPanel + trashPanel(trashItems) + '</div>';
  }

  function openProjectModal(existing) {
    if (!isAdmin()) return;
    const p = existing || {};
    openModal(
      '<div class="modal-head"><div><h2>' + (existing ? '编辑项目' : '新建项目') + '</h2>' +
      '<div class="sub">每个项目有独立的数据集与模型目录</div></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body"><div class="form-grid">' +
        '<div class="field wide"><span class="field-label">项目名</span>' +
          '<input type="text" id="pj-name" value="' + esc(p.name || '') + '" placeholder="例如：风机叶片巡检"></div>' +
        '<div class="field wide"><span class="field-label">描述</span>' +
          '<input type="text" id="pj-desc" value="' + esc(p.description || '') + '" placeholder="可选，一句话说明"></div>' +
      '</div></div>' +
      '<div class="modal-foot"><button type="button" class="btn ghost" data-action="modal-close">取消</button>' +
      '<button type="button" class="btn primary" id="pj-ok">' + (existing ? '保存' : '创建') + '</button></div>'
    );
    const ok = el('pj-ok');
    if (!ok) return;
    ok.addEventListener('click', async () => {
      const name = (el('pj-name').value || '').trim();
      if (!name) { toast('请填写项目名', 'err'); return; }
      ok.disabled = true;
      try {
        if (existing) {
          const res = await api(API + '/projects/' + encodeURIComponent(existing.id), {
            method: 'PATCH', body: { name: name, description: (el('pj-desc').value || '').trim() }
          });
          const updated = res.project || Object.assign({}, existing, { name: name, description: (el('pj-desc').value || '').trim() });
          state.projects = state.projects.map((project) => project.id === updated.id ? Object.assign({}, project, updated) : project);
          if (state.projectDetail && state.projectDetail.project) state.projectDetail.project = Object.assign({}, state.projectDetail.project, updated);
          toast('已保存', 'ok');
        } else {
          const res = await api(API + '/projects', {
            method: 'POST', body: { name: name, description: (el('pj-desc').value || '').trim() }
          });
          await loadProjects();
          closeModal();
          await openProject(res.project.id);
          return;
        }
        closeModal();
        refreshProjectViews();
        projectChip();
      } catch (err) {
        toast(err.message, 'err');
        ok.disabled = false;
      }
    });
  }

  function deleteProject() {
    const p = (state.projectDetail || {}).project;
    if (!p) return;
    openModal(
      '<div class="modal-head"><div><h2>删除项目</h2><div class="sub">' + esc(p.name) + '</div></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body"><p>会删除项目目录（含全部数据集与模型），<b>不可恢复</b>；运行记录会保留。</p>' +
      '<div class="field"><span class="field-label">输入项目名 <b class="req">*</b></span>' +
      '<input type="text" id="pj-confirm" placeholder="' + esc(p.name) + '"></div></div>' +
      '<div class="modal-foot"><button type="button" class="btn ghost" data-action="modal-close">取消</button>' +
      '<button type="button" class="btn danger" id="pj-del-ok">确认删除</button></div>'
    );
    const ok = el('pj-del-ok');
    if (!ok) return;
    ok.addEventListener('click', async () => {
      const typed = (el('pj-confirm').value || '').trim();
      if (typed !== p.name) { toast('请输入完整项目名以确认', 'err'); return; }
      ok.disabled = true;
      try {
        const res = await api(API + '/projects/' + encodeURIComponent(p.id) + '?confirm=' + encodeURIComponent(typed), { method: 'DELETE' });
        toast(res.message || '已删除', 'ok');
        closeModal();
        activateProject('');
        go('launcher');
      } catch (err) {
        toast(err.message, 'err');
        ok.disabled = false;
      }
    });
  }

  function openAssetModal(kind) {
    const isDataset = kind === 'dataset';
    openModal(
      '<div class="modal-head"><div><h2>导入' + (isDataset ? '数据集' : '模型') + '</h2>' +
      '<div class="sub">复制进当前项目目录，源目录不会被修改</div></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body"><div class="form-grid">' +
        '<div class="field wide"><span class="field-label">源路径 <b class="req">*</b></span>' +
          '<div class="input-with-btn"><input type="text" id="asset-src" placeholder="' +
          (isDataset ? 'D:\\data\\demo（含 images/ labels/ classes.txt）' : 'D:\\weights\\best.pt 或权重目录') + '">' +
          '<button type="button" class="btn ghost" data-action="pick-path" data-kind="' + (isDataset ? 'dir' : 'file') + '" data-root="disk">浏览</button></div>' +
          '<span class="hint">' + (isDataset
            ? '必须是本机绝对路径，可以选全局任意目录'
            : '必须是本机绝对路径，可浏览全局（盘符 / 任意文件夹）') + '</span></div>' +
        '<div class="field"><span class="field-label">名称 <em>留空用文件夹名</em></span>' +
          '<input type="text" id="asset-name" placeholder="batch-2026-11"></div>' +
        '<div class="field"><span class="field-label">备注</span>' +
          '<input type="text" id="asset-note" placeholder="可选"></div>' +
      '</div></div>' +
      '<div class="modal-foot"><button type="button" class="btn ghost" data-action="modal-close">取消</button>' +
      '<button type="button" class="btn primary" id="asset-ok">导入</button></div>'
    );
    const ok = el('asset-ok');
    if (!ok) return;
    ok.addEventListener('click', async () => {
      const src = (el('asset-src').value || '').trim();
      if (!src) { toast('请填写源路径', 'err'); return; }
      ok.disabled = true;
      ok.textContent = '导入中…';
      try {
        const res = await api(API + '/projects/' + encodeURIComponent(state.currentProject) + '/assets', {
          method: 'POST',
          body: { type: kind, source_path: src, name: (el('asset-name').value || '').trim() || null,
                  note: (el('asset-note').value || '').trim() }
        });
        toast(res.message || '已导入', 'ok');
        closeModal();
        renderDataView();
      } catch (err) {
        toast(err.message, 'err');
        ok.disabled = false;
        ok.textContent = '导入';
      }
    });
  }

  /* ---- 导出训练包：先检查结构，再给下载 ---- */
  async function exportDatasetBundle(name) {
    if (!name) return;
    const pid = state.currentProject;
    if (!pid) return toast('请先选择项目', 'err');
    const base = API + '/projects/' + encodeURIComponent(pid) + '/datasets/' + encodeURIComponent(name);
    let info;
    try {
      info = await api(base + '/export/info');
    } catch (err) {
      return toast('检查数据集失败：' + (err.message || err), 'err');
    }

    const splitText = info.has_split
      ? '已划分：' + esc((info.splits || []).join(' / '))
      : '<span class="accent">尚未划分 train/val</span>';
    const notes = (info.notes || []).map((n) => '<li>' + esc(n) + '</li>').join('');

    openModal(
      '<div class="modal-head"><div><h2>导出训练包 · ' + esc(name) + '</h2>' +
        '<div class="sub">标准 YOLO 目录，解压就能 <code>yolo train data=data.yaml</code></div></div>' +
        '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body">' +
        '<div class="export-stats">' +
          '<div><b>' + esc(info.images) + '</b><span>图片</span></div>' +
          '<div><b>' + esc(info.labels) + '</b><span>标签</span></div>' +
          '<div><b>' + esc(info.classes) + '</b><span>类别</span></div>' +
        '</div>' +
        '<p class="sub" style="margin-top:12px">' + splitText + '</p>' +
        (notes ? '<ul class="export-notes">' + notes + '</ul>' : '') +
        '<div class="field" style="margin-top:14px">' +
          '<label class="check"><input type="checkbox" id="export-unlabeled" checked>' +
          '把没有标签的图片也一起打包（当作负样本）</label>' +
        '</div>' +
        '<p class="note">包里固定包含 <code>data.yaml</code>（相对路径，换目录不用改）、' +
        '<code>classes.txt</code> 和一份带训练命令的 <code>README.md</code>。</p>' +
      '</div>' +
      '<div class="modal-foot">' +
        '<button type="button" class="btn ghost" data-action="modal-close">取消</button>' +
        '<button type="button" class="btn primary" data-action="ds-export-go" data-name="' + esc(name) + '">下载 zip</button>' +
      '</div>'
    );
  }

  function triggerBrowserDownload(url, filename) {
    const a = document.createElement('a');
    a.href = url;
    if (filename) a.download = filename;
    a.rel = 'noopener';
    a.style.display = 'none';
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  function downloadModelWeights(name, btn) {
    const pid = state.currentProject;
    if (!pid) return;
    const url = API + '/projects/' + encodeURIComponent(pid) + '/assets/model/' +
      encodeURIComponent(name) + '/download';
    triggerBrowserDownload(url, name);
    toast('已开始下载 ' + name, 'ok');
    if (btn) btn.disabled = false;
  }

  function downloadDatasetBundle(name, btn) {
    const pid = state.currentProject;
    if (!pid) return;
    const withUnlabeled = el('export-unlabeled') ? el('export-unlabeled').checked : true;
    const url = API + '/projects/' + encodeURIComponent(pid) + '/datasets/' + encodeURIComponent(name) +
      '/export?include_unlabeled=' + (withUnlabeled ? 'true' : 'false');
    triggerBrowserDownload(url, name + '-train.zip');
    closeModal();
    toast('训练包已开始下载（大数据集打包可能需要几秒）', 'ok');
    if (btn) btn.disabled = false;
  }

  /* ---- 数据集编辑：增删图片 + 历史版本（改动前自动快照） ---- */
  let dsEditName = '';

  function openDatasetEdit(name) {
    if (!name) return;
    dsEditName = name;
    openModal(
      '<div class="modal-head"><div><h2>编辑数据集 · ' + esc(name) + '</h2>' +
        '<div class="sub">每次改动前自动留一个版本（图片用硬链接，几乎不占空间），随时可回滚</div></div>' +
        '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body">' +
        '<div><div class="section-title">历史版本 <span class="muted">删除或追加之前的自动快照</span></div>' +
          '<div id="ds-versions" class="skill-runs"><div class="skeleton" style="height:44px"></div></div></div>' +
        '<div><div class="section-title">增加图片 <span class="muted">从本机目录追加，可选同时带标签</span></div>' +
          '<div class="form-grid">' +
            '<div class="field"><span class="field-label">图片目录 <b class="req">*</b></span>' +
              '<div class="input-with-btn"><input type="text" id="ds-add-source" placeholder="D:\\data\\new-batch">' +
              '<button type="button" class="btn ghost" data-action="ds-pick" data-target="ds-add-source" data-kind="dir">浏览</button></div></div>' +
            '<div class="field"><span class="field-label">标签目录 <em>可选</em></span>' +
              '<div class="input-with-btn"><input type="text" id="ds-add-labels" placeholder="留空则只加图片">' +
              '<button type="button" class="btn ghost" data-action="ds-pick" data-target="ds-add-labels" data-kind="dir">浏览</button></div></div>' +
          '</div>' +
          '<div class="form-actions"><button type="button" class="btn primary small" data-action="ds-add-images">' +
            icon('plus') + '添加到数据集</button></div></div>' +
        '<div><div class="section-title">删除图片 <span class="muted">移入 .trash 回收目录，不是物理删除</span></div>' +
          '<div class="form-actions"><button type="button" class="btn ghost tiny" data-action="ds-select-all">全选</button>' +
            '<span class="spacer grow"></span>' +
            '<button type="button" class="btn danger small" data-action="ds-del-images">删除选中</button></div>' +
          '<div id="ds-del-grid" class="ds-pick-grid"><div class="skeleton" style="height:80px"></div></div></div>' +
      '</div>' +
      '<div class="modal-foot"><span class="left muted small">改动后可用历史版本回滚</span>' +
        '<button type="button" class="btn ghost" data-action="modal-close">关闭</button>' +
        '<button type="button" class="btn small" data-action="ds-snapshot">' + icon('package') + '手动快照</button>' +
      '</div>', { wide: true });
    paintDatasetVersions();
    paintDatasetImages();
  }

  function dsBase() {
    return API + '/projects/' + encodeURIComponent(state.currentProject) +
      '/datasets/' + encodeURIComponent(dsEditName);
  }

  async function paintDatasetVersions() {
    const box = el('ds-versions');
    if (!box) return;
    try {
      const data = await api(dsBase() + '/versions');
      const versions = (data.versions || []).slice().reverse();
      box.innerHTML = versions.map((v) =>
        '<div class="skill-run-row">' +
          '<span class="badge">v' + (v.version || 1) + '</span>' +
          '<b class="mono">' + esc(v.name) + '</b>' +
          (v.current ? '<span class="badge ok">当前</span>' : '') +
          '<span class="muted">' + v.images + ' 张 · ' + v.labeled + ' 已标注 · ' + v.classes + ' 类</span>' +
          '<span class="spacer"></span>' +
          (v.current ? '' :
            '<button type="button" class="btn ghost tiny" data-action="ds-restore" data-name="' + esc(v.name) + '" ' +
            'title="以这个版本的内容新建一个版本，当前版本不受影响">回滚到此版本</button>') +
        '</div>'
      ).join('') || '<div class="muted small">还没有历史版本。</div>';
    } catch (err) {
      box.innerHTML = '<div class="muted small">版本读取失败：' + esc(err.message) + '</div>';
    }
  }

  async function paintDatasetImages() {
    const grid = el('ds-del-grid');
    if (!grid) return;
    try {
      const data = await api(dsBase() + '/images?limit=200');
      const items = data.images || [];
      if (!items.length) {
        grid.innerHTML = '<div class="muted small">数据集里还没有图片。</div>';
        return;
      }
      const pid = state.currentProject;
      grid.innerHTML = items.map((img) =>
        '<label class="ds-pick">' +
          '<input type="checkbox" value="' + esc(img.name) + '">' +
          '<img loading="lazy" src="' + API + '/projects/' + encodeURIComponent(pid) + '/datasets/' +
            encodeURIComponent(dsEditName) + '/images/' + encPath(img.name) + '?thumb=160" alt="">' +
          '<span class="ds-pick-name" title="' + esc(img.name) + '">' + esc(img.name) + '</span>' +
        '</label>'
      ).join('') + (data.total > items.length
        ? '<div class="muted small">只显示前 ' + items.length + ' 张（共 ' + data.total + ' 张）</div>' : '');
    } catch (err) {
      grid.innerHTML = '<div class="muted small">图片读取失败：' + esc(err.message) + '</div>';
    }
  }

  function pickDatasetPath(btn) {
    const target = btn.dataset.target;
    openPicker(btn.dataset.kind || 'dir', function (picked) {
      const input = el(target);
      if (input) input.value = picked;
    }, 'disk');
  }

  async function snapshotDataset() {
    try {
      const res = await api(dsBase() + '/snapshot', {
        method: 'POST', body: { reason: '控制台手动快照' },
      });
      toast(res.message || '已创建快照', 'ok');
      paintDatasetVersions();
    } catch (err) {
      toast(err.message, 'err');
    }
  }

  async function appendDatasetImages(btn) {
    const source = (el('ds-add-source')?.value || '').trim();
    const labels = (el('ds-add-labels')?.value || '').trim();
    if (!source) { toast('请先选择图片目录', 'err'); return; }
    if (btn) btn.disabled = true;
    try {
      const res = await api(dsBase() + '/append', {
        method: 'POST', body: { source, labels: labels || null, snapshot: true },
      });
      toast(res.message || '已追加', 'ok');
      paintDatasetVersions();
      paintDatasetImages();
      renderDataView();
    } catch (err) {
      toast(err.message, 'err');
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function deleteDatasetImages() {
    const names = [...document.querySelectorAll('#ds-del-grid input[type="checkbox"]:checked')]
      .map((b) => b.value);
    if (!names.length) { toast('先勾选要删除的图片', 'err'); return; }
    confirmDialog({
      title: '删除 ' + names.length + ' 张图片',
      body: '<p>会先把当前数据集快照成一个版本，再把选中的图片移到 <code>.trash/</code>。</p>' +
        '<p class="muted small">随时可以从历史版本回滚，或从回收目录取回文件。</p>',
      confirmText: '删除并留快照',
      onConfirm: async () => {
        try {
          const res = await api(dsBase() + '/images', {
            method: 'DELETE', body: { files: names, snapshot: true },
          });
          toast(res.message || '已删除', 'ok');
          paintDatasetVersions();
          paintDatasetImages();
          renderDataView();
        } catch (err) {
          toast(err.message, 'err');
        }
      },
    });
  }

  function restoreDatasetVersion(versionName) {
    if (!versionName) return;
    confirmDialog({
      title: '回滚到此版本',
      body: '<p>会以 <code>' + esc(versionName) + '</code> 的内容新建一个版本，' +
        '<b>当前版本不受影响</b>，不会丢数据。</p>',
      confirmText: '创建回滚版本',
      onConfirm: async () => {
        try {
          const res = await api(dsBase() + '/versions', {
            method: 'POST', body: { from_name: versionName, reason: '控制台回滚' },
          });
          toast(res.message || '已创建回滚版本', 'ok');
          paintDatasetVersions();
          renderDataView();
        } catch (err) {
          toast(err.message, 'err');
        }
      },
    });
  }

  function deleteAsset(kind, name) {
    const label = kind === 'dataset' ? '数据集' : '模型';
    confirmDialog({
      title: '删除' + label,
      body: '<p>把 <code>' + esc(name) + '</code> 移到<b>项目回收站</b>？</p>' +
        '<p class="muted small">数据会从列表里消失，但文件仍保留在项目的 <code>.trash/</code> 里，' +
        '随时可以恢复；要彻底从磁盘删除，去「回收站」里点「彻底删除」。</p>',
      confirmText: '移到回收站',
      onConfirm: async () => {
        const res = await api(API + '/projects/' + encodeURIComponent(state.currentProject) +
          '/assets/' + kind + '/' + encodeURIComponent(name), { method: 'DELETE' });
        toast(res.message || '已移到回收站', 'ok');
        renderDataView();
      }
    });
  }

  /* ---- 回收站：恢复 / 彻底删除 ---- */
  function trashPanel(items) {
    if (!items || !items.length) return '';
    const rows = items.map((t) =>
      '<div class="trash-row">' +
      '<span class="badge">' + (t.type === 'dataset' ? '数据集' : '模型') + '</span>' +
      '<b>' + esc(t.name) + '</b>' +
      '<span class="tiny muted">' + esc(fmtSize(t.size)) + ' · 删除于 ' +
        esc(t.deleted_at || '—') + '</span>' +
      '<span class="spacer"></span>' +
      '<button type="button" class="btn ghost tiny" data-action="trash-restore" data-name="' +
        esc(t.trash_name) + '">恢复</button>' +
      '<button type="button" class="btn danger tiny" data-action="trash-purge" data-name="' +
        esc(t.trash_name) + '" data-label="' + esc(t.name) + '">彻底删除</button>' +
      '</div>').join('');
    return '<div class="panel"><div class="panel-head"><h3>回收站</h3>' +
      '<span class="muted small">删除的数据集/模型先放这里，可恢复；彻底删除才会从磁盘抹掉</span>' +
      '<span class="spacer"></span><span class="chip">' + items.length + ' 项</span></div>' +
      '<div class="trash-list">' + rows + '</div></div>';
  }

  async function loadTrash() {
    try {
      const res = await api(API + '/projects/' + encodeURIComponent(state.currentProject) + '/trash');
      return res.items || [];
    } catch (err) {
      return [];
    }
  }

  async function restoreTrash(name) {
    try {
      const res = await api(API + '/projects/' + encodeURIComponent(state.currentProject) +
        '/trash/' + encodeURIComponent(name) + '/restore', { method: 'POST' });
      toast(res.message || '已恢复', 'ok');
      await renderDataView();
    } catch (err) {
      toast(err.message, 'err');
    }
  }

  function purgeTrash(name, label) {
    confirmDialog({
      title: '彻底删除',
      body: '<p>确认把 <code>' + esc(label || name) + '</code> <b>从磁盘永久删除</b>？</p>' +
        '<p class="muted small">不会进回收站，也无法撤销。</p>',
      confirmText: '永久删除',
      onConfirm: async () => {
        try {
          const res = await api(API + '/projects/' + encodeURIComponent(state.currentProject) +
            '/trash/' + encodeURIComponent(name), { method: 'DELETE' });
          toast(res.message || '已永久删除', 'ok');
          await renderDataView();
        } catch (err) {
          toast(err.message, 'err');
        }
      }
    });
  }

  /* ================================================================ 标注（YOLO 目标检测） */
  /* 交互对齐 LabelImg：拖拽画框、单击选中、拖框移动、8 向手柄缩放、双击改类、
     Ctrl+Z/Y 撤销重做、Ctrl+C/V/D 复制粘贴、方向键微调、A/D 切图、Ctrl+滚轮缩放。 */
  const ANN_COLORS = ['#6366f1', '#22c55e', '#f59e0b', '#ef4444', '#06b6d4',
    '#a855f7', '#84cc16', '#ec4899', '#14b8a6', '#f97316'];
  const ANN_HISTORY_MAX = 60;
  const ann = {
    pid: '', ds: '', images: [], index: 0, classes: [], boxes: [],
    selected: -1, img: null, filter: 'all', dirty: false, saving: false,
    timer: null, drawing: null, drag: null, curClass: 0,
    history: [], future: [], clipboard: null, zoom: 1, confirmDeleteAll: false,
    showLabels: true, hiddenClasses: new Set(), pan: null,
    offset: 0, total: null, labeled: null, totalBoxes: null, hasMore: false, loading: false,
    savedBoxes: 0, epoch: 0, revision: 0, imageRequest: 0, listRequest: 0,
    virtualList: null, pendingSave: null, imageLoading: false,
  };

  function annColor(i) { return ANN_COLORS[Math.abs(Math.trunc(Number(i) || 0)) % ANN_COLORS.length]; }
  /* 数据集里的文件可能是嵌套路径（划分后是 train/x.jpg）。
     encodeURIComponent 会把 / 变成 %2F，服务端路由匹配不到，所以按段编码。 */
  function encPath(name) {
    return String(name || '').split('/').map(encodeURIComponent).join('/');
  }

  function annUrl(suffix) {
    return API + '/projects/' + encodeURIComponent(ann.pid) + '/datasets/' +
      encodeURIComponent(ann.ds) + suffix;
  }
  function annSetDirty(v) {
    ann.dirty = v;
    if (v) ann.revision += 1;
    const box = el('ann-save');
    if (box) {
      box.className = 'ann-save ' + (ann.saving ? '' : v ? 'dirty' : 'saved');
      box.textContent = !isAdmin() ? '只读' : ann.saving ? '保存中…' : v ? '未保存' : '已保存';
    }
    annSyncToolbar();
  }
  function annSyncToolbar() {
    const undo = el('ann-undo');
    const redo = el('ann-redo');
    const paste = el('ann-paste');
    const del = el('ann-del');
    if (undo) undo.disabled = !ann.history.length;
    if (redo) redo.disabled = !ann.future.length;
    if (paste) paste.disabled = !ann.clipboard;
    if (del) del.disabled = ann.selected < 0;
    const zoom = el('ann-zoom-label');
    if (zoom) zoom.textContent = Math.round(ann.zoom * 100) + '%';
    const cnt = el('ann-sel-label');
    if (cnt) cnt.textContent = ann.selected >= 0 ? ('选中 #' + (ann.selected + 1)) : '';
  }
  function annReset() {
    ann.epoch += 1;
    ann.resizeObserver?.disconnect();
    ann.resizeObserver = null;
    ann.virtualList?.dispose();
    ann.virtualList = null;
    ann.pendingSave = null;
    ann.saving = false;
    ann.imageLoading = false;
    ann.curClass = 0;
    ann.filteredTotal = null;
    ann.confirmDeleteAll = false;
    if (ann.timer) clearTimeout(ann.timer);
    ann.timer = null;
    ann.images = []; ann.index = 0; ann.classes = []; ann.boxes = [];
    ann.selected = -1; ann.img = null; ann.dirty = false; ann.drawing = null; ann.drag = null;
    ann.history = []; ann.future = []; ann.clipboard = null; ann.zoom = 1;
    ann.showLabels = true; ann.hiddenClasses = new Set(); ann.pan = null;
    ann.offset = 0; ann.total = null; ann.labeled = null; ann.totalBoxes = null;
    ann.hasMore = false; ann.loading = false; ann.savedBoxes = 0;
  }

  /* ---- 撤销/重做（快照 boxes 数组） ---- */
  function annSnapshot() {
    return ann.boxes.map((b) => ({ cls: b.cls, cx: b.cx, cy: b.cy, w: b.w, h: b.h }));
  }
  function pushAnnHistory() {
    pushAnnHistorySnapshot({ boxes: annSnapshot(), sel: ann.selected });
  }
  function pushAnnHistorySnapshot(snap) {
    ann.history.push(snap);
    if (ann.history.length > ANN_HISTORY_MAX) ann.history.shift();
    ann.future = [];
  }
  function annCommit(/* 变更已发生 */) {
    annSetDirty(true);
    scheduleAnnSave();
    renderAnnBoxes();
    drawAnn();
    annSyncToolbar();
  }
  function annUndo() {
    if (!ann.history.length) return;
    const prev = ann.history.pop();
    ann.future.push({ boxes: annSnapshot(), sel: ann.selected });
    ann.boxes = prev.boxes;
    ann.selected = Math.min(prev.sel, ann.boxes.length - 1);
    annCommit();
  }
  function annRedo() {
    if (!ann.future.length) return;
    const next = ann.future.pop();
    ann.history.push({ boxes: annSnapshot(), sel: ann.selected });
    ann.boxes = next.boxes;
    ann.selected = Math.min(next.sel, ann.boxes.length - 1);
    annCommit();
  }

  /* ---- 复制/粘贴（LabelImg 的 Ctrl+D / Ctrl+C / Ctrl+V） ---- */
  function annCopy(offset) {
    const b = ann.boxes[ann.selected];
    if (!b) { toast('先选中一个框', 'info'); return; }
    ann.clipboard = { ...b };
    if (!offset) { toast('已复制框（Ctrl+V 粘贴）', 'ok', 1600); annSyncToolbar(); return; }
    pushAnnHistory();
    const dx = 10 / Math.max(1, (ann.cw || 640));
    const dy = 10 / Math.max(1, (ann.ch || 480));
    const copy = annClampBox({
      cls: b.cls,
      cx: b.cx + dx, cy: b.cy + dy,
      w: b.w, h: b.h
    });
    ann.boxes.push(copy);
    ann.selected = ann.boxes.length - 1;
    annCommit();
  }
  function annPaste() {
    if (!ann.clipboard) return;
    pushAnnHistory();
    const c = ann.clipboard;
    const dx = 10 / Math.max(1, (ann.cw || 640));
    const dy = 10 / Math.max(1, (ann.ch || 480));
    ann.boxes.push(annClampBox({
      cls: c.cls,
      cx: c.cx + dx,
      cy: c.cy + dy,
      w: c.w, h: c.h
    }));
    ann.selected = ann.boxes.length - 1;
    annCommit();
  }
  function annDeleteSelected() {
    if (ann.selected < 0) return;
    pushAnnHistory();
    ann.boxes.splice(ann.selected, 1);
    ann.selected = -1;
    annCommit();
  }
  function annDeleteAll() {
    if (!ann.boxes.length) return;
    pushAnnHistory();
    ann.boxes = [];
    ann.selected = -1;
    annCommit();
  }
  function annNudge(dx, dy) {
    const b = ann.boxes[ann.selected];
    if (!b) return;
    pushAnnHistory();
    const W = Math.max(1, ann.cw || 640);
    const H = Math.max(1, ann.ch || 480);
    ann.boxes[ann.selected] = annClampBox({
      ...b,
      cx: b.cx + dx / W,
      cy: b.cy + dy / H
    });
    annCommit();
  }
  function annSetZoom(z) {
    ann.zoom = Math.min(4, Math.max(0.5, Math.round(z * 100) / 100));
    fitAnnCanvas();
    annSyncToolbar();
  }

  /* ---- 最大化（沉浸）标注 ---- */
  function annIsMax() {
    return document.body.classList.contains('ann-max');
  }
  function annToggleMax(force) {
    const on = force === undefined ? !annIsMax() : !!force;
    document.body.classList.toggle('ann-max', on);
    ann.max = on;
    try { localStorage.setItem('va-ann-max', on ? '1' : '0'); } catch (e) { /* 忽略 */ }
    const btn = el('ann-max-btn');
    if (btn) btn.textContent = on ? '⤢ 退出最大化' : '⤢ 最大化';
    // CSS 布局变化不会触发 resize，手动重算画布
    setTimeout(fitAnnCanvas, 40);
    setTimeout(fitAnnCanvas, 180);
  }
  function annExitMax() {
    if (annIsMax()) annToggleMax(false);
  }

  async function renderAnnotateView(ds) {
    const root = el('view-annotate');
    if (!root) return;
    annReset();
    ann.pid = state.currentProject;
    ann.ds = ds || '';
    ann.filter = 'all';
    const epoch = ann.epoch;
    root.classList.toggle('ann-readonly', !isAdmin());
    root.innerHTML = '<div class="skeleton" style="height:200px"></div>';
    if (!ann.pid) { go('launcher'); return; }
    if (!ann.ds) {
      await renderAnnotatePicker(root);
      return;
    }
    root.innerHTML =
      '<div class="ann-bar">' +
        '<button type="button" class="btn ghost small" data-action="goto" data-view="data">← 数据与模型</button>' +
        '<h2>' + esc(ann.ds) + '</h2>' +
        '<span class="badge" id="ann-count">—</span>' +
        '<span class="ann-progress"><span class="bar"><i id="ann-bar" style="width:0%"></i></span>' +
        '<span class="tiny muted" id="ann-progress-text">0 / 0</span></span>' +
        '<span class="spacer"></span>' +
        '<button type="button" class="btn ghost small" data-action="ann-filter" data-filter="all" aria-pressed="true">全部</button>' +
        '<button type="button" class="btn ghost small" data-action="ann-filter" data-filter="unlabeled" aria-pressed="false">未标注</button>' +
        '<button type="button" class="btn ghost small" data-action="ann-filter" data-filter="labeled" aria-pressed="false">已标注</button>' +
        '<span class="ann-save saved" id="ann-save">' + (isAdmin() ? '已保存' : '只读') + '</span>' +
      '</div>' +
      '<div class="ann-bar ann-tools">' +
        '<button type="button" class="btn ghost small" id="ann-undo" data-action="ann-undo" title="撤销 Ctrl+Z">↶ 撤销</button>' +
        '<button type="button" class="btn ghost small" id="ann-redo" data-action="ann-redo" title="重做 Ctrl+Shift+Z">↷ 重做</button>' +
        '<span class="ann-sep"></span>' +
        '<button type="button" class="btn ghost small" id="ann-copy" data-action="ann-copy" title="复制框 Ctrl+C">复制</button>' +
        '<button type="button" class="btn ghost small" id="ann-paste" data-action="ann-paste" title="粘贴框 Ctrl+V">粘贴</button>' +
        '<button type="button" class="btn ghost small" data-action="ann-duplicate" title="原地复制一份 Ctrl+D">副本</button>' +
        '<button type="button" class="btn ghost small" id="ann-del" data-action="ann-del" title="删除选中框 Delete">删除</button>' +
        '<button type="button" class="btn ghost small" data-action="ann-del-all" title="删除本图全部框">清空</button>' +
        '<span class="ann-sep"></span>' +
        '<button type="button" class="btn ghost small" data-action="ann-zoom" data-delta="-0.15" title="缩小">－</button>' +
        '<span class="tiny muted mono" id="ann-zoom-label">100%</span>' +
        '<button type="button" class="btn ghost small" data-action="ann-zoom" data-delta="0.15" title="放大">＋</button>' +
        '<button type="button" class="btn ghost small" data-action="ann-zoom-reset" title="适应窗口 Ctrl+0">适应</button>' +
        '<button type="button" class="btn ghost small" id="ann-labels-btn" data-action="ann-toggle-labels" aria-pressed="true" title="显示/隐藏框标签 (L)">标签</button>' +
        (isAdmin() ? '<button type="button" class="btn ghost small" data-action="ann-ai-prelabel" title="用 YOLO/VLM 对当前数据集发起预标注">' + icon('sparkles') + ' AI 预标注</button>' : '') +
        '<span class="spacer"></span>' +
        '<button type="button" class="btn ghost small" data-action="ann-prev" title="上一张（A）" aria-label="上一张">←</button>' +
        '<span class="mono tiny" id="ann-image-position"></span>' +
        '<button type="button" class="btn ghost small" data-action="ann-next" title="下一张（D）" aria-label="下一张">→</button>' +
        '<span class="tiny muted" id="ann-sel-label"></span>' +
        '<button type="button" class="btn ghost small" data-action="ann-help" title="快捷键 H">? 快捷键</button>' +
        '<button type="button" class="btn ghost small" id="ann-max-btn" data-action="ann-max" title="最大化 / 退出（F）">⤢ 最大化</button>' +
      '</div>' +
      '<div class="ann-layout">' +
        '<div class="ann-panel"><div class="ann-panel-head">图片 <span class="muted" id="ann-thumb-count"></span></div>' +
          '<div class="ann-thumbs" id="ann-thumbs"></div></div>' +
        '<div class="ann-stage" id="ann-stage">' +
          '<canvas id="ann-canvas" role="img" aria-label="数据集图片和标注框"></canvas>' +
          '<div class="ann-stage-message" id="ann-stage-message" role="status">正在加载图片…</div>' +
          '<div class="ann-hint"><kbd>A</kbd> <kbd>D</kbd> 切图' +
          (isAdmin() ? ' <kbd>1–9</kbd> 换类 <kbd>Ctrl+S</kbd> 保存' : '') + ' <kbd>F</kbd> 最大化 <kbd>H</kbd> 帮助</div>' +
        '</div>' +
        '<div class="ann-side">' +
          '<div class="ann-panel ann-class-panel"><div class="ann-panel-head">类别</div>' +
            '<div class="ann-classes" id="ann-classes"></div>' +
            '<div class="ann-class-add"><input type="text" id="ann-new-class" placeholder="新类别名" />' +
            '<button type="button" class="btn small" data-action="ann-add-class">添加</button></div></div>' +
          '<div class="ann-panel ann-box-panel"><div class="ann-panel-head">本图标注 <span class="muted" id="ann-box-count"></span></div>' +
            '<div class="ann-boxes" id="ann-boxes"></div></div>' +
        '</div>' +
      '</div>';

    try {
      await loadAnnImages(true);
      if (epoch !== ann.epoch) return;
      renderAnnClasses();
      if (ann.images.length) await annGoto(0);
      else showAnnMessage('此筛选下暂无图片');
    } catch (err) {
      if (epoch === ann.epoch) showAnnMessage(err.message);
    }
    if (epoch !== ann.epoch) return;
    bindAnnCanvas();
    bindAnnClassInput();
    bindAnnScroll();
    window.__ann = ann;   // 调试用：控制台可查看当前标注状态
    if (window.VATheme) window.VATheme.sync();
  }

  async function renderAnnotatePicker(root) {
    const version = state.viewVersion;
    let assets = { datasets: [] };
    try {
      const d = await api(API + '/projects/' + encodeURIComponent(state.currentProject));
      assets = d.assets || assets;
    } catch (err) { /* 忽略 */ }
    if (!currentView('annotate', version)) return;
    const cards = (assets.datasets || []).map((a) =>
      '<button type="button" class="launch-card" data-action="annotate-open" data-name="' + esc(a.name) + '">' +
      '<div class="lc-top"><span class="pi-dot"></span><b>' + esc(a.name) + '</b></div>' +
      '<div class="lc-meta"><span>' + (a.images || 0) + ' 张图</span><span>' + (a.classes || 0) + ' 类</span></div>' +
      '<div class="lc-foot"><span class="tiny muted">进入标注</span><span class="spacer"></span><span class="lc-go">进入 →</span></div>' +
      '</button>').join('');
    root.innerHTML = '<div class="panel"><div class="panel-head"><h3>选择要标注的数据集</h3>' +
      '<span class="muted small">YOLO 目标检测 · 数据结构：images/ + labels/ + classes.txt</span></div>' +
      (cards ? '<div class="launch-grid">' + cards + '</div>'
        : '<div class="empty"><div class="empty-icon">🗂</div><b>还没有数据集</b>' +
          '<span class="muted small">先到「数据与模型」导入或上传一个数据集</span>' +
          '<div class="form-actions"><button type="button" class="btn primary" data-action="goto" data-view="data">去上传</button></div></div>') +
      '</div>';
  }

  /* 分页 + 缩略图 + 本地增量统计：大数据集（几千张）也能秒开、不卡 */
  const ANN_PAGE = 60;        // 每批加载多少张
  const ANN_THUMB = 240;      // 缩略图宽度

  function annThumbUrl(name) {
    return annUrl('/images/' + encPath(name)) + '?thumb=' + ANN_THUMB;
  }

  function annUpdateProgress() {
    const all = ann.total || 0;
    const lab = ann.labeled || 0;
    if (el('ann-progress-text')) el('ann-progress-text').textContent = lab + ' / ' + all;
    if (el('ann-bar')) el('ann-bar').style.width = (all ? Math.round(lab / all * 100) : 0) + '%';
    if (el('ann-count')) el('ann-count').textContent = (ann.totalBoxes || 0) + ' 个框';
  }

  function showAnnMessage(message) {
    const node = el('ann-stage-message');
    if (!node) return;
    node.textContent = message;
    node.hidden = !message;
  }

  async function loadAnnImages(reset) {
    if (!reset && ann.loading) return;
    const epoch = ann.epoch;
    const request = ++ann.listRequest;
    const current = () => epoch === ann.epoch && request === ann.listRequest;
    if (reset) {
      ann.offset = 0;
      ann.images = [];
      ann.index = 0;
      ann.imageRequest += 1;
      ann.imageLoading = false;
      ann.img = null;
      ann.boxes = [];
      ann.selected = -1;
      ann.history = [];
      ann.future = [];
      ann.virtualList?.update([], { reset: true });
      drawAnn();
      renderAnnBoxes();
      showAnnMessage('正在加载图片…');
    }
    ann.loading = true;
    try {
      const q = '?filter=' + ann.filter + '&offset=' + ann.offset + '&limit=' + ANN_PAGE + '&with_stats=false';
      const [data, info] = await Promise.all([
        api(annUrl('/images' + q)),
        ann.total === null ? api(annUrl('')) : null,
      ]);
      if (!current()) return;
      const fresh = data.images || [];
      const existing = new Set(ann.images.map(img => img.name));
      ann.images.push(...fresh.filter(img => !existing.has(img.name)));
      ann.offset += fresh.length;
      ann.hasMore = !!data.has_more;
      ann.filteredTotal = data.total;
      if (data.classes) ann.classes = data.classes;
      if (info) {
        ann.total = info.images || 0;
        ann.labeled = info.labeled || 0;
        ann.totalBoxes = info.boxes || 0;
      }
      annUpdateProgress();
      renderAnnThumbs();
    } finally {
      if (current()) ann.loading = false;
    }
  }

  function renderAnnThumbs() {
    const box = el('ann-thumbs');
    if (!box) return;
    el('ann-thumb-count').textContent = (ann.filteredTotal ?? ann.images.length) + ' 张';
    const position = el('ann-image-position');
    if (position) position.textContent = ann.images.length ? (ann.index + 1) + ' / ' + (ann.filteredTotal ?? ann.images.length) : '0 / 0';
    if (!ann.images.length) {
      ann.virtualList?.dispose();
      ann.virtualList = null;
      box.innerHTML = '<p class="ann-empty">没有图片</p>';
      return;
    }
    ann.virtualList ||= mountVirtualList(box, { rowHeight: annRowHeight, columnWidth: 72, gap: 6, render: (im, i) =>
      '<button type="button" class="ann-thumb' + (i === ann.index ? ' on' : '') + '" aria-label="' + esc(im.name) +
        '" aria-current="' + (i === ann.index) + '" title="' + esc(im.name) + '" data-action="ann-goto" data-virtual-key="' +
        esc(im.name) + '" data-idx="' + i + '">' +
        '<img loading="lazy" decoding="async" src="' + esc(annThumbUrl(im.name)) + '" alt="">' +
        (im.labeled ? '<span class="dot"></span>' : '') +
        '<span class="idx">' + (i + 1) + '</span></button>'
    });
    ann.virtualList.update(ann.images);
  }

  function renderAnnClasses() {
    const box = el('ann-classes');
    if (!box) return;
    box.innerHTML = ann.classes.length
      ? ann.classes.map((c, i) => {
        const hidden = ann.hiddenClasses && ann.hiddenClasses.has(i);
        return '<div class="ann-class' + (i === ann.curClass ? ' on' : '') + (hidden ? ' is-hidden-cls' : '') + '" data-action="ann-class" data-idx="' + i + '">' +
        '<button type="button" class="vis-btn" data-action="ann-class-vis" data-idx="' + i + '" title="' + (hidden ? '显示该类别框' : '隐藏该类别框') + '">' + (hidden ? '○' : '●') + '</button>' +
        '<span class="swatch" style="background:' + annColor(i) + '"></span>' +
        '<span>' + esc(c) + '</span><span class="k">' + (i < 9 ? (i + 1) : '') + '</span>' +
        '<button type="button" class="del" data-action="ann-del-class" data-idx="' + i + '" title="删除类别">✕</button></div>';
      }).join('')
      : '<p class="ann-empty">先添加类别，再画框</p>';
  }

  function openAnnAiPrelabel() {
    if (!ann.pid || !ann.ds) return;
    const dsPath = 'projects/' + ann.pid + '/datasets/' + ann.ds + '/images';
    openModal(
      '<div class="modal-head"><div><h2>AI 预标注 · ' + esc(ann.ds) + '</h2>' +
        '<div class="sub">使用已有 YOLO 权重或托管 VLM 批量生成候选框，完成后可在运行监控查看或直接合入数据集</div></div>' +
        '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body"><div class="form-grid">' +
        '<div class="field wide"><span class="field-label">预标注工作流</span>' +
          '<select id="ann-ai-wf"><option value="quick-prelabel">quick-prelabel（YOLO 权重预标注）</option>' +
          '<option value="vlm-bootstrap">vlm-bootstrap（多模态大模型冷启动伪标签）</option></select></div>' +
        '<div class="field"><span class="field-label">置信度阈值</span>' +
          '<input type="number" id="ann-ai-conf" value="0.25" min="0.05" max="0.95" step="0.05"></div>' +
        '<div class="field"><span class="field-label">后端</span>' +
          '<select id="ann-ai-backend"><option value="auto">auto（自动检测本地模型）</option><option value="mock">mock（无权重演示）</option></select></div>' +
      '</div><p class="hint">图片目录：<code>' + esc(dsPath) + '</code></p></div>' +
      '<div class="modal-foot"><button type="button" class="btn ghost" data-action="modal-close">取消</button>' +
        '<button type="button" class="btn primary" id="ann-ai-go">启动预标注</button></div>'
    );
    const goBtn = el('ann-ai-go');
    if (!goBtn) return;
    goBtn.addEventListener('click', async () => {
      goBtn.disabled = true;
      goBtn.textContent = '提交中…';
      try {
        const wf = el('ann-ai-wf').value;
        const conf = Number(el('ann-ai-conf').value || 0.25);
        const backend = el('ann-ai-backend').value || 'auto';
        const res = await api(API + '/runs', {
          method: 'POST',
          body: {
            workflow: wf,
            inputs: { images: dsPath },
            params: { conf: conf, backend: backend },
            project: ann.pid,
          },
        });
        noteRunStarted();
        closeModal();
        toast('已启动 AI 预标注运行：' + res.run_id, 'ok');
        go('runs', res.run_id);
      } catch (err) {
        toast('启动失败：' + (err.message || err), 'err');
        goBtn.disabled = false;
        goBtn.textContent = '启动预标注';
      }
    });
  }

  function renderAnnBoxes() {
    const box = el('ann-boxes');
    if (!box) return;
    if (el('ann-box-count')) el('ann-box-count').textContent = ann.boxes.length;
    annSyncToolbar();
    if (!ann.boxes.length) {
      box.innerHTML = '<p class="ann-empty">这张图还没有框<br><span class="tiny">在图片上拖拽即可</span></p>';
      return;
    }
    box.innerHTML = ann.boxes.map((b, i) =>
      '<div class="ann-box-row' + (i === ann.selected ? ' on' : '') + '" data-action="ann-select" data-idx="' + i + '">' +
      '<span class="swatch" style="background:' + annColor(b.cls) + '"></span>' +
      '<span>' + esc(ann.classes[b.cls] || ('类 ' + b.cls)) + '</span>' +
      '<span class="coord">' + Math.round(b.w * 100) + '%×' + Math.round(b.h * 100) + '%</span>' +
      '<button type="button" class="del" data-action="ann-del-box" data-idx="' + i + '" title="删除">✕</button></div>').join('');
  }

  async function loadAnnImage(index) {
    const item = ann.images[index];
    if (!item) return;
    const epoch = ann.epoch;
    const request = ++ann.imageRequest;
    const current = () => ann.epoch === epoch && ann.imageRequest === request;
    ann.imageLoading = true;
    showAnnMessage('正在加载图片…');
    const imageUrl = annUrl('/images/' + encPath(item.name));
    const labelsUrl = annUrl('/labels/' + encPath(item.name));
    try {
      const [image, labels] = await Promise.all([
        new Promise((resolve, reject) => {
          const img = new Image();
          img.onload = () => resolve(img);
          img.onerror = () => reject(new Error('无法读取图片 ' + item.name));
          img.src = imageUrl;
        }),
        api(labelsUrl),
      ]);
      if (!current()) return;
      ann.index = index;
      ann.img = image;
      ann.boxes = labels.boxes || [];
      ann.savedBoxes = ann.boxes.length;
      ann.selected = -1;
      ann.history = [];
      ann.future = [];
      ann.drag = null;
      ann.drawing = null;
      annSetDirty(false);
      showAnnMessage('');
      fitAnnCanvas();
      renderAnnBoxes();
      renderAnnThumbs();
      ann.virtualList?.reveal(index);
      annPrefetch(index);
    } catch (err) {
      if (current()) showAnnMessage(err.message);
    } finally {
      if (current()) ann.imageLoading = false;
    }
  }

  /* 预取相邻图片（只吃浏览器缓存，不占内存） */
  function annPrefetch(index) {
    [-2, -1, 1, 2].forEach((delta) => {
      const item = ann.images[index + delta];
      if (!item) return;
      const img = new Image();
      img.decoding = 'async';
      img.src = annUrl('/images/' + encPath(item.name));
    });
  }

  function fitAnnCanvas() {
    const stage = el('ann-stage');
    const cv = el('ann-canvas');
    if (!stage || !cv) return;
    if (!ann.img) {
      cv.style.display = 'none';
      if (!stage.querySelector('.empty-stage')) {
        const d = document.createElement('div');
        d.className = 'empty-stage';
        d.textContent = '没有可显示的图片';
        stage.appendChild(d);
      }
      return;
    }
    cv.style.display = 'block';
    const empty = stage.querySelector('.empty-stage');
    if (empty) empty.remove();
    const cw = stage.clientWidth - 24;
    const ch = stage.clientHeight - 24;
    const iw = ann.img.naturalWidth || 640;
    const ih = ann.img.naturalHeight || 480;
    const s = Math.min(cw / iw, ch / ih, 4) * (ann.zoom || 1);
    const w = Math.max(60, Math.round(iw * s));
    const h = Math.max(45, Math.round(ih * s));
    const dpr = window.devicePixelRatio || 1;
    cv.style.width = w + 'px';
    cv.style.height = h + 'px';
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ann.cw = w; ann.ch = h;
    drawAnn();
  }

  function drawAnn() {
    const cv = el('ann-canvas');
    if (!cv) return;
    const ctx = cv.getContext('2d');
    const w = ann.cw || cv.width;
    const h = ann.ch || cv.height;
    ctx.clearRect(0, 0, w, h);
    if (!ann.img) return;
    ctx.drawImage(ann.img, 0, 0, w, h);
    ctx.lineWidth = 2;
    ctx.font = '12px system-ui, sans-serif';
    // LabelImg 行为：选中的框最后画（置顶），避免被其它框遮住
    const order = ann.boxes.map((_, i) => i);
    if (ann.selected >= 0) {
      order.splice(order.indexOf(ann.selected), 1);
      order.push(ann.selected);
    }
    order.forEach((i) => {
      const b = ann.boxes[i];
      if (ann.hiddenClasses && ann.hiddenClasses.has(b.cls)) return;
      const x = (b.cx - b.w / 2) * w;
      const y = (b.cy - b.h / 2) * h;
      const bw = b.w * w;
      const bh = b.h * h;
      const color = annColor(b.cls);
      ctx.fillStyle = color + '22';
      ctx.fillRect(x, y, bw, bh);
      // 双色描边：无论图片明暗或类别色如何，边界都保持可辨识。
      ctx.strokeStyle = 'rgba(5, 10, 14, .88)';
      ctx.lineWidth = 4;
      ctx.strokeRect(x + 0.5, y + 0.5, bw, bh);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 0.5, y + 0.5, bw, bh);
      if (i === ann.selected) {
        ctx.strokeStyle = '#0b1114';
        ctx.lineWidth = 4;
        ctx.strokeRect(x - 2, y - 2, bw + 4, bh + 4);
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 3]);
        ctx.strokeRect(x - 2, y - 2, bw + 4, bh + 4);
        ctx.setLineDash([]);
        // 8 个缩放手柄（四角 + 四边中点），白底 + 深色外框 + 类别色内框。
        ctx.fillStyle = '#fff';
        ANN_HANDLES.forEach(([dir, fx, fy]) => {
          const hx = x + bw * fx;
          const hy = y + bh * fy;
          const s = 9;
          ctx.fillRect(hx - s / 2, hy - s / 2, s, s);
          ctx.strokeStyle = '#0b1114';
          ctx.lineWidth = 3;
          ctx.strokeRect(hx - s / 2, hy - s / 2, s, s);
          ctx.strokeStyle = color;
          ctx.lineWidth = 1;
          ctx.strokeRect(hx - s / 2, hy - s / 2, s, s);
        });
        ctx.lineWidth = 2;
      }
      if (ann.showLabels !== false) {
        const label = ann.classes[b.cls] || ('类 ' + b.cls);
        const tw = ctx.measureText(label).width + 13;
        const labelX = Math.max(0, Math.min(x, Math.max(0, w - tw)));
        const labelY = y >= 20 ? y - 18 : Math.min(h - 18, y + 2);
        ctx.fillStyle = 'rgba(5, 10, 14, .92)';
        ctx.fillRect(labelX, labelY, tw, 18);
        ctx.fillStyle = color;
        ctx.fillRect(labelX, labelY, 3, 18);
        ctx.fillStyle = '#fff';
        ctx.fillText(label, labelX + 7, labelY + 13);
      }
    });
    if (ann.drawing) {
      const d = ann.drawing;
      ctx.strokeStyle = 'rgba(5, 10, 14, .88)';
      ctx.lineWidth = 4;
      ctx.strokeRect(d.x0, d.y0, d.x1 - d.x0, d.y1 - d.y0);
      ctx.strokeStyle = annColor(ann.curClass);
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(d.x0, d.y0, d.x1 - d.x0, d.y1 - d.y0);
      ctx.setLineDash([]);
    }
  }

  function annPoint(ev) {
    const cv = el('ann-canvas');
    const rect = cv.getBoundingClientRect();
    const x = Math.min(Math.max(ev.clientX - rect.left, 0), rect.width);
    const y = Math.min(Math.max(ev.clientY - rect.top, 0), rect.height);
    return { x, y, nx: x / rect.width, ny: y / rect.height };
  }

  function annHit(p) {
    for (let i = ann.boxes.length - 1; i >= 0; i--) {
      const b = ann.boxes[i];
      if (p.nx >= b.cx - b.w / 2 && p.nx <= b.cx + b.w / 2 &&
          p.ny >= b.cy - b.h / 2 && p.ny <= b.cy + b.h / 2) return i;
    }
    return -1;
  }

  // 8 个缩放方向：四角 + 四边中点
  const ANN_HANDLES = [
    ['nw', 0, 0], ['n', 0.5, 0], ['ne', 1, 0], ['e', 1, 0.5],
    ['se', 1, 1], ['s', 0.5, 1], ['sw', 0, 1], ['w', 0, 0.5]
  ];
  const ANN_CURSORS = {
    nw: 'nwse-resize', se: 'nwse-resize', ne: 'nesw-resize', sw: 'nesw-resize',
    n: 'ns-resize', s: 'ns-resize', e: 'ew-resize', w: 'ew-resize'
  };
  const ANN_HANDLE_HIT = 8;   // 命中半径（px，手柄方块本身）
  const ANN_EDGE_HIT = 7;     // 边框热区宽度（LabelImg 里拖整条边就能改大小）
  const ANN_MIN_SIZE = 6;     // 最小框尺寸（px）

  function annHandlePoints(b, w, h) {
    const x = (b.cx - b.w / 2) * w;
    const y = (b.cy - b.h / 2) * h;
    const bw = b.w * w;
    const bh = b.h * h;
    return ANN_HANDLES.map(([dir, fx, fy]) => ({ dir, x: x + bw * fx, y: y + bh * fy }));
  }

  function annHitHandle(p) {
    if (ann.selected < 0) return null;
    const b = ann.boxes[ann.selected];
    const cv = el('ann-canvas');
    if (!b || !cv) return null;
    const rect = cv.getBoundingClientRect();
    const W = rect.width || 1;
    const H = rect.height || 1;
    const x0 = (b.cx - b.w / 2) * W;
    const y0 = (b.cy - b.h / 2) * H;
    const x1 = (b.cx + b.w / 2) * W;
    const y1 = (b.cy + b.h / 2) * H;

    // 1) 8 个手柄方块（优先，命中范围略放宽）
    for (const pt of annHandlePoints(b, W, H)) {
      if (Math.abs(p.x - pt.x) <= ANN_HANDLE_HIT && Math.abs(p.y - pt.y) <= ANN_HANDLE_HIT) {
        return pt.dir;
      }
    }

    // 2) 整条边框也是热区（LabelImg 手感：拖边就改大小，不必精确点中小方块）
    const bw = x1 - x0;
    const bh = y1 - y0;
    if (bw < ANN_EDGE_HIT * 4 || bh < ANN_EDGE_HIT * 4) return null;  // 小框保留移动
    const nearL = Math.abs(p.x - x0) <= ANN_EDGE_HIT;
    const nearR = Math.abs(p.x - x1) <= ANN_EDGE_HIT;
    const nearT = Math.abs(p.y - y0) <= ANN_EDGE_HIT;
    const nearB = Math.abs(p.y - y1) <= ANN_EDGE_HIT;
    const inX = p.x >= x0 - ANN_EDGE_HIT && p.x <= x1 + ANN_EDGE_HIT;
    const inY = p.y >= y0 - ANN_EDGE_HIT && p.y <= y1 + ANN_EDGE_HIT;
    if (nearL && nearT) return 'nw';
    if (nearR && nearT) return 'ne';
    if (nearL && nearB) return 'sw';
    if (nearR && nearB) return 'se';
    if (inY && nearL) return 'w';
    if (inY && nearR) return 'e';
    if (inX && nearT) return 'n';
    if (inX && nearB) return 's';
    return null;
  }

  // 把框夹进 [0,1]：保证 x0>=0, y0>=0, x1<=1, y1<=1（YOLO 训练不接受越界框）
  function annClampBox(b) {
    const EPS = 1e-6;
    let w = Math.min(1, Math.max(EPS, Number(b.w) || EPS));
    let h = Math.min(1, Math.max(EPS, Number(b.h) || EPS));
    let cx = Number(b.cx) || 0;
    let cy = Number(b.cy) || 0;
    // 中心必须落在 [w/2, 1-w/2]，否则框会溢出
    cx = Math.min(1 - w / 2, Math.max(w / 2, cx));
    cy = Math.min(1 - h / 2, Math.max(h / 2, cy));
    // 极端情况（w>1 已被夹）后再兜一次
    if (w > 1) w = 1;
    if (h > 1) h = 1;
    return { cls: Number.isFinite(b.cls) ? Math.max(0, Math.round(b.cls)) : 0, cx, cy, w, h };
  }

  function annClampAll() {
    ann.boxes = ann.boxes.map(annClampBox);
  }

  function annResizeTo(box, dir, p, rect) {
    const W = rect.width || 1;
    const H = rect.height || 1;
    let x0 = (box.cx - box.w / 2) * W;
    let y0 = (box.cy - box.h / 2) * H;
    let x1 = (box.cx + box.w / 2) * W;
    let y1 = (box.cy + box.h / 2) * H;
    const px = Math.max(0, Math.min(W, p.x));
    const py = Math.max(0, Math.min(H, p.y));
    if (dir.indexOf('w') >= 0) x0 = px;
    if (dir.indexOf('e') >= 0) x1 = px;
    if (dir.indexOf('n') >= 0) y0 = py;
    if (dir.indexOf('s') >= 0) y1 = py;
    // 夹回画布内（拖出边界时停在边界，而不是让框溢出去）
    x0 = Math.max(0, Math.min(W, x0));
    x1 = Math.max(0, Math.min(W, x1));
    y0 = Math.max(0, Math.min(H, y0));
    y1 = Math.max(0, Math.min(H, y1));
    if (x1 - x0 < ANN_MIN_SIZE) {
      if (dir.indexOf('w') >= 0) x0 = Math.max(0, x1 - ANN_MIN_SIZE);
      else x1 = Math.min(W, x0 + ANN_MIN_SIZE);
    }
    if (y1 - y0 < ANN_MIN_SIZE) {
      if (dir.indexOf('n') >= 0) y0 = Math.max(0, y1 - ANN_MIN_SIZE);
      else y1 = Math.min(H, y0 + ANN_MIN_SIZE);
    }
    return annClampBox({
      cls: box.cls,
      cx: (x0 + x1) / 2 / W,
      cy: (y0 + y1) / 2 / H,
      w: (x1 - x0) / W,
      h: (y1 - y0) / H
    });
  }

  function bindAnnCanvas() {
    const cv = el('ann-canvas');
    if (!cv) return;
    cv.addEventListener('mousedown', (ev) => {
      if (!ann.img || ann.imageLoading) return;
      // 中键拖拽或 Alt+左键拖拽平移放大后的画布
      if (ev.button === 1 || (ev.button === 0 && ev.altKey)) {
        const stage = el('ann-stage');
        if (stage) {
          ev.preventDefault();
          ann.pan = { x: ev.clientX, y: ev.clientY, sl: stage.scrollLeft, st: stage.scrollTop };
          cv.style.cursor = 'grabbing';
        }
        return;
      }
      if (!isAdmin()) return;
      // 点画布时把焦点从输入框收回来，否则 A/D 等快捷键会被 input 吞掉
      const active = document.activeElement;
      if (active && (active.tagName === 'INPUT' || active.tagName === 'TEXTAREA')) active.blur();
      const p = annPoint(ev);      // 1) 先判缩放手柄（仅选中框）
      const handle = annHitHandle(p);
      if (handle) {
        ann.drag = {
          mode: 'resize', dir: handle, idx: ann.selected, start: p,
          box: { ...ann.boxes[ann.selected] },
          before: { boxes: annSnapshot(), sel: ann.selected }
        };
        ann.drawing = null;
        ev.preventDefault();
        drawAnn();
        return;
      }
      // 2) 再判框内（移动）
      const hit = annHit(p);
      if (hit >= 0) {
        ann.selected = hit;
        ann.drag = {
          mode: 'move', idx: hit, start: p, box: { ...ann.boxes[hit] },
          before: { boxes: annSnapshot(), sel: ann.selected }
        };
        ann.drawing = null;
        renderAnnBoxes();
        drawAnn();
        annSyncToolbar();
        return;
      }
      // 3) 空白处新建
      ann.selected = -1;
      ann.drawing = { x0: p.x, y0: p.y, x1: p.x, y1: p.y, nx: p.nx, ny: p.ny };
      renderAnnBoxes();
      annSyncToolbar();
      drawAnn();
    });
    cv.addEventListener('mousemove', (ev) => {
      if (!ann.img) return;
      if (ann.pan) {
        const stage = el('ann-stage');
        if (stage) {
          stage.scrollLeft = ann.pan.sl - (ev.clientX - ann.pan.x);
          stage.scrollTop = ann.pan.st - (ev.clientY - ann.pan.y);
        }
        return;
      }
      if (!isAdmin()) return;
      const p = annPoint(ev);
      if (ann.drawing) {
        ann.drawing.x1 = p.x;
        ann.drawing.y1 = p.y;
        drawAnn();
        return;
      }
      if (ann.drag) {
        const rect = cv.getBoundingClientRect();
        if (ann.drag.mode === 'resize') {
          ann.boxes[ann.drag.idx] = annResizeTo(ann.drag.box, ann.drag.dir, p, rect);
        } else {
          const b = ann.drag.box;
          const dx = p.nx - ann.drag.start.nx;
          const dy = p.ny - ann.drag.start.ny;
          // 移动时保持尺寸，只夹中心 → 框不会越出图片
          ann.boxes[ann.drag.idx] = annClampBox({
            ...b,
            cx: b.cx + dx,
            cy: b.cy + dy,
          });
        }
        drawAnn();
        return;
      }
      // 悬停反馈：手柄 > 框内移动 > 画框
      const hover = annHitHandle(p);
      cv.style.cursor = hover ? ANN_CURSORS[hover] : (annHit(p) >= 0 ? 'move' : 'crosshair');
    });
    const finish = (ev) => {
      if (ann.pan) {
        ann.pan = null;
        cv.style.cursor = isAdmin() ? 'crosshair' : 'default';
      }
      if (ann.drawing) {
        const d = ann.drawing;
        const p = annPoint(ev);
        const x1 = p.x, y1 = p.y;
        const w = Math.abs(x1 - d.x0), h = Math.abs(y1 - d.y0);
        const rect = cv.getBoundingClientRect();
        if (w > 4 && h > 4 && ann.classes.length) {
          // 画框时把起止点夹进画布，保证新框不会越界
          const cxPx = Math.min(rect.width, Math.max(0, Math.min(d.x0, x1) + w / 2));
          const cyPx = Math.min(rect.height, Math.max(0, Math.min(d.y0, y1) + h / 2));
          const bwPx = Math.min(w, rect.width);
          const bhPx = Math.min(h, rect.height);
          pushAnnHistory();
          ann.boxes.push(annClampBox({
            cls: Math.min(ann.curClass, Math.max(0, ann.classes.length - 1)),
            cx: cxPx / rect.width, cy: cyPx / rect.height,
            w: bwPx / rect.width, h: bhPx / rect.height
          }));
          ann.selected = ann.boxes.length - 1;
          annSetDirty(true);
          scheduleAnnSave();
          renderAnnBoxes();
        }
        ann.drawing = null;
        drawAnn();
      }
      if (ann.drag) {
        // 只有真正改变了几何才记历史 / 标脏（点一下没拖动不该显示"未保存"）
        const changed = ann.drag.before &&
          JSON.stringify(ann.drag.before.boxes) !== JSON.stringify(annSnapshot());
        if (changed) {
          pushAnnHistorySnapshot(ann.drag.before);
          annSetDirty(true);
          scheduleAnnSave();
        }
        ann.drag = null;
      }
      if (ev && ev.type === 'mouseup') { renderAnnBoxes(); annSyncToolbar(); }
    };
    cv.addEventListener('mouseup', finish);
    cv.addEventListener('mouseleave', finish);

    // 双击框：改类别（LabelImg 里是右键/换类，这里给一个等价入口）
    cv.addEventListener('dblclick', (ev) => {
      if (!isAdmin() || ann.imageLoading) return;
      if (!ann.img) return;
      const hit = annHit(annPoint(ev));
      if (hit < 0) return;
      ann.selected = hit;
      openAnnClassPicker(hit);
    });

    // Ctrl+滚轮缩放（LabelImg 的缩放）
    cv.addEventListener('wheel', (ev) => {
      if (!ev.ctrlKey || !ann.img) return;
      ev.preventDefault();
      annSetZoom(ann.zoom + (ev.deltaY < 0 ? 0.15 : -0.15));
    }, { passive: false });
    if (!window.__annKeys) {
      window.__annKeys = true;
      document.addEventListener('keydown', (ev) => {
        if (state.view !== 'annotate') return;
        // 弹窗/选择器/图片预览打开时，不要在底层误触发标注快捷键
        if (!el('modal-mask').hidden || !el('picker-mask').hidden || !el('lightbox').hidden) return;
        const tag = (ev.target && ev.target.tagName) || '';
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
        const mod = ev.ctrlKey || ev.metaKey;
        const key = ev.key;
        if (!mod && (key === 'l' || key === 'L')) {
          ev.preventDefault();
          ann.showLabels = !ann.showLabels;
          const btn = el('ann-labels-btn');
          if (btn) btn.setAttribute('aria-pressed', String(ann.showLabels));
          drawAnn();
          return;
        }
        if (!isAdmin() || ann.imageLoading) {
          const low = key.toLowerCase();
          if (!mod && ['a', 'd', 'arrowleft', 'arrowright'].includes(low)) {
            ev.preventDefault();
            annGoto(ann.index + (low === 'a' || low === 'arrowleft' ? -1 : 1));
          } else if (low === 'h' && !mod) openAnnHelp();
          else if (low === 'f' && !mod) annToggleMax();
          else if (key === 'Escape') annExitMax();
          return;
        }

        // ---- Ctrl 组合（LabelImg 同款） ----
        if (mod) {
          const low = key.toLowerCase();
          if (low === 'z') {
            ev.preventDefault();
            if (ev.shiftKey) annRedo(); else annUndo();
            return;
          }
          if (low === 'y') { ev.preventDefault(); annRedo(); return; }
          if (low === 's') { ev.preventDefault(); saveAnn(); return; }
          if (low === 'c') { ev.preventDefault(); annCopy(false); return; }
          if (low === 'v') { ev.preventDefault(); annPaste(); return; }
          if (low === 'd') { ev.preventDefault(); annCopy(true); return; }
          if (low === 'a') {
            ev.preventDefault();
            if (ann.boxes.length) {
              ann.selected = ann.boxes.length - 1;
              renderAnnBoxes();
              drawAnn();
              annSyncToolbar();
            }
            return;
          }
          if (key === '0') { ev.preventDefault(); annSetZoom(1); return; }
          return;
        }

        // ---- 方向键：有选中框先微调（LabelImg 行为），否则左右切图 ----
        if (key.startsWith('Arrow')) {
          if (ann.selected >= 0 && (key === 'ArrowUp' || key === 'ArrowDown' ||
              key === 'ArrowLeft' || key === 'ArrowRight')) {
            const step = ev.shiftKey ? 10 : 1;
            const dx = key === 'ArrowLeft' ? -step : key === 'ArrowRight' ? step : 0;
            const dy = key === 'ArrowUp' ? -step : key === 'ArrowDown' ? step : 0;
            ev.preventDefault();
            annNudge(dx, dy);
            return;
          }
          if (key === 'ArrowRight') { ev.preventDefault(); annGoto(ann.index + 1); return; }
          if (key === 'ArrowLeft') { ev.preventDefault(); annGoto(ann.index - 1); return; }
          return;
        }
        // ---- 切图（A/D，与 LabelImg 一致） ----
        if (key === 'd' || key === 'D') { ev.preventDefault(); annGoto(ann.index + 1); return; }
        if (key === 'a' || key === 'A') { ev.preventDefault(); annGoto(ann.index - 1); return; }
        // ---- 删除 ----
        if (key === 'Delete' || key === 'Backspace') {
          if (ann.selected >= 0) { ev.preventDefault(); annDeleteSelected(); }
          return;
        }
        // ---- 换类（1-9 设当前类；有选中框则同时改它） ----
        if (/^[1-9]$/.test(key)) {
          const idx = Number(key) - 1;
          if (idx < ann.classes.length) {
            ann.curClass = idx;
            if (ann.selected >= 0) {
              pushAnnHistory();
              ann.boxes[ann.selected].cls = idx;
              annSetDirty(true);
              scheduleAnnSave();
              renderAnnBoxes();
              drawAnn();
            }
            renderAnnClasses();
            annSyncToolbar();
          }
          return;
        }
        // ---- 帮助 ----
        if (key === 'h' || key === 'H' || key === '?') {
          ev.preventDefault();
          openAnnHelp();
          return;
        }
        // ---- 最大化 / 退出（F；Esc 也能退出） ----
        if (key === 'f' || key === 'F') {
          ev.preventDefault();
          annToggleMax();
          return;
        }
        if (key === 'Escape' && annIsMax()) {
          ev.preventDefault();
          annExitMax();
          return;
        }
      });
    }
    ann.resizeObserver = new ResizeObserver(() => fitAnnCanvas());
    ann.resizeObserver.observe(el('ann-stage'));
  }

  /* ---- 缩略图滚动到底自动加载下一批 ---- */
  function bindAnnScroll() {
    const box = el('ann-thumbs');
    if (!box) return;
    box.addEventListener('scroll', () => {
      if (!ann.hasMore || ann.loading) return;
      if (box.scrollTop + box.clientHeight >= box.scrollHeight - 200) {
        loadAnnImages(false).catch(err => toast(err.message, 'err'));
      }
    });
  }

  /* ---- 类别输入框：Enter 添加、Esc 退出（退出后快捷键立刻生效） ---- */
  function bindAnnClassInput() {
    const inp = el('ann-new-class');
    if (!inp) return;
    inp.addEventListener('keydown', (ev) => {
      if (ev.isComposing || ev.keyCode === 229) return;
      if (ev.key === 'Enter') { ev.preventDefault(); addAnnClass(); }
      else if (ev.key === 'Escape') { ev.preventDefault(); inp.blur(); }
    });
  }

  /* ---- 双击框改类别 ---- */
  function openAnnClassPicker(idx) {
    const b = ann.boxes[idx];
    if (!b) return;
    const items = ann.classes.map((c, i) =>
      '<button type="button" class="ann-pick' + (i === b.cls ? ' on' : '') +
      '" data-action="ann-set-class" data-idx="' + idx + '" data-cls="' + i + '">' +
      '<span class="swatch" style="background:' + annColor(i) + '"></span>' + esc(c) + '</button>').join('');
    openModal(
      '<div class="modal-head"><div><h2>选择类别</h2>' +
      '<div class="sub">#' + (idx + 1) + ' · ' + Math.round(b.w * 100) + '%×' + Math.round(b.h * 100) + '%</div></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body"><div class="ann-pick-grid">' + items +
      (ann.classes.length ? '' : '<p class="muted small">还没有类别，先在右侧添加</p>') + '</div></div>'
    );
  }

  /* ---- 快捷键帮助 ---- */
  function openAnnHelp() {
    const rows = [
      ['拖拽画框', '在图片空白处按住左键拖出一个框（超出边界的部分会自动裁到图内）'],
      ['单击框 / 拖框内部', '选中 / 移动（框始终限制在图内）'],
      ['拖 8 个手柄或边框', '改大小：四角同时改宽高，四边只改一边'],
      ['双击框', '弹出类别选择'],
      ['1 – 9', '切换当前类别（有选中框时同时改它）'],
      ['Delete', '删除选中框'],
      ['Ctrl + Z / Ctrl + Shift + Z', '撤销 / 重做'],
      ['Ctrl + C / Ctrl + V', '复制 / 粘贴框'],
      ['Ctrl + D', '原地复制一份（偏移 10px）'],
      ['方向键 / Shift + 方向键', '微调位置 1px / 10px'],
      ['A / D 或 ← / →', '上一张 / 下一张（自动保存）'],
      ['Ctrl + 滚轮', '缩放画布；Ctrl + 0 恢复 100%'],
      ['F', '最大化 / 退出最大化（Esc 也可退出）'],
      ['Ctrl + S', '立即保存'],
      ['H 或 ?', '打开这个帮助']
    ];
    openModal(
      '<div class="modal-head"><div><h2>标注快捷键</h2>' +
      '<div class="sub">交互对齐 LabelImg</div></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body"><table class="table ann-help"><tbody>' +
      rows.map(([k, v]) => '<tr><td class="nowrap"><code>' + esc(k) + '</code></td><td class="muted">' + esc(v) + '</td></tr>').join('') +
      '</tbody></table></div>' +
      '<div class="modal-foot"><button type="button" class="btn primary" data-action="modal-close">知道了</button></div>'
    );
  }

  function scheduleAnnSave() {
    if (ann.timer) clearTimeout(ann.timer);
    // 记录目标图片：定时器触发时若已切图，丢弃这次保存
    const targetName = (ann.images[ann.index] || {}).name;
    ann.timer = setTimeout(() => {
      ann.timer = null;
      const cur = (ann.images[ann.index] || {}).name;
      if (!targetName || cur !== targetName) return;
      saveAnn();
    }, 700);
  }

  function saveAnn() {
    if (ann.pendingSave) return ann.pendingSave;
    const item = ann.images[ann.index];
    if (!item || !ann.dirty || !isAdmin()) return Promise.resolve(!ann.dirty);
    const epoch = ann.epoch;
    const revision = ann.revision;
    const boxes = annSnapshot();
    const labelUrl = annUrl('/labels/' + encPath(item.name));
    const previous = ann.savedBoxes;
    ann.saving = true;
    const box = el('ann-save');
    if (box) { box.className = 'ann-save'; box.textContent = '保存中…'; }
    ann.pendingSave = (async () => {
      try {
        await api(labelUrl, { method: 'PUT', body: { boxes } });
        if (epoch !== ann.epoch) return false;
        const wasLabeled = !!item.labeled;
        item.labeled = boxes.length > 0;
        item.boxes = boxes.length;
        if (wasLabeled !== item.labeled) {
          ann.labeled = Math.max(0, (ann.labeled || 0) + (item.labeled ? 1 : -1));
        }
        ann.totalBoxes = Math.max(0, (ann.totalBoxes || 0) - previous + boxes.length);
        ann.savedBoxes = boxes.length;
        ann.dirty = revision !== ann.revision;
        annUpdateProgress();
        renderAnnThumbs();
        return true;
      } catch (err) {
        if (epoch === ann.epoch) toast('保存失败：' + err.message, 'err');
        return false;
      } finally {
        if (epoch === ann.epoch) {
          ann.saving = false;
          ann.pendingSave = null;
          if (box) {
            box.className = 'ann-save ' + (ann.dirty ? 'dirty' : 'saved');
            box.textContent = ann.dirty ? '未保存 · Ctrl+S 重试' : '已保存';
          }
        }
      }
    })();
    return ann.pendingSave;
  }

  async function flushAnnotation() {
    if (ann.timer) { clearTimeout(ann.timer); ann.timer = null; }
    while (ann.dirty || ann.saving) {
      if (!await saveAnn()) return false;
    }
    return true;
  }

  async function refreshAnnProgress() {
    const epoch = ann.epoch;
    // 兼容旧调用：走一次轻量统计（后端有缓存）
    try {
      const info = await api(annUrl(''));
      if (epoch !== ann.epoch) return;
      ann.total = info.images;
      ann.labeled = info.labeled;
      ann.totalBoxes = info.boxes;
      ann.classes = info.classes || ann.classes;
    } catch (err) { /* 忽略 */ }
    annUpdateProgress();
    renderAnnThumbs();
  }

  async function annGoto(i) {
    const epoch = ann.epoch;
    if (!ann.images.length || !await flushAnnotation() || epoch !== ann.epoch) return;
    if (i >= ann.images.length && ann.hasMore) await loadAnnImages(false);
    if (epoch !== ann.epoch) return;
    const idx = Math.max(0, Math.min(ann.images.length - 1, i));
    if (ann.img && idx === ann.index && !ann.imageLoading) return;
    await loadAnnImage(idx);
  }

  async function addAnnClass() {
    const inp = el('ann-new-class');
    const name = (inp && inp.value || '').trim();
    if (!name) return;
    if (ann.classes.includes(name)) { toast('类别已存在', 'err'); return; }
    const next = ann.classes.concat([name]);
    try {
      await api(annUrl('/classes'), { method: 'PUT', body: { classes: next } });
      ann.classes = next;
      if (inp) { inp.value = ''; inp.blur(); }   // 交还焦点，A/D 等快捷键立刻可用
      renderAnnClasses();
      toast('已添加类别 ' + name, 'ok');
    } catch (err) { toast(err.message, 'err'); }
  }

  async function delAnnClass(idx) {
    const name = ann.classes[idx];
    if (!name) return;
    const used = ann.boxes.some((b) => b.cls >= idx);
    if (used && !window.confirm('当前图片已有框引用该类别或后续类别，删除将导致类别索引前移。确定删除「' + name + '」？')) return;
    const next = ann.classes.filter((_, i) => i !== idx);
    try {
      await api(annUrl('/classes'), { method: 'PUT', body: { classes: next } });
      ann.classes = next;
      ann.curClass = Math.min(ann.curClass, Math.max(0, next.length - 1));
      renderAnnClasses();
      renderAnnBoxes();
      drawAnn();
      toast('已删除类别 ' + name, 'ok');
    } catch (err) { toast(err.message, 'err'); }
  }

  /* ---- 合并数据集（类别并集 + 索引重映射） ---- */
  function openMergeModal() {
    const detail = state.projectDetail || {};
    const list = ((detail.assets || {}).datasets) || [];
    if (list.length < 2) {
      toast('至少要有 2 个数据集才能合并', 'info');
      return;
    }
    const rows = list.map((d) =>
      '<label class="merge-row">' +
      '<input type="checkbox" class="merge-pick" value="' + esc(d.name) + '">' +
      '<b>' + esc(d.name) + '</b>' +
      '<span class="tiny muted">' + (d.images || 0) + ' 图 · ' + (d.classes || 0) + ' 类</span>' +
      '</label>').join('');
    const total = list.reduce((a, d) => a + (d.images || 0), 0);
    openModal(
      '<div class="modal-head"><div><h2>合并数据集</h2>' +
      '<div class="sub">类别取并集并自动重映射标签索引；同名图片可加源前缀，不会互相覆盖</div></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body">' +
        '<div class="field"><span class="field-label">合并后的数据集名 <b class="req">*</b></span>' +
          '<input type="text" id="mg-name" placeholder="例如 all-2026-12"></div>' +
        '<div class="section-title" style="margin-top:14px">选择要合并的数据集（至少 2 个）' +
          '<span class="muted small"> 共 ' + list.length + ' 个 / ' + total + ' 图</span></div>' +
        '<div class="merge-list" id="mg-list">' + rows + '</div>' +
        '<div class="form-grid" style="margin-top:12px">' +
          '<div class="field"><span class="field-label">同名图片</span>' +
            '<select id="mg-conflict">' +
              '<option value="prefix">加源数据集前缀（推荐）</option>' +
              '<option value="skip">跳过重复</option>' +
            '</select></div>' +
          '<div class="field"><span class="field-label">合并方式</span>' +
            '<select id="mg-link" disabled><option>硬链接（同盘零拷贝，省空间）</option></select></div>' +
        '</div>' +
        '<p class="hint">源数据集不会被修改；合并结果是一个新数据集，可随时删除。</p>' +
        '<div id="mg-result" class="muted small"></div>' +
      '</div>' +
      '<div class="modal-foot">' +
        '<button type="button" class="btn ghost" data-action="ds-merge-do" data-dry="1">预演（不写盘）</button>' +
        '<button type="button" class="btn ghost" data-action="modal-close">取消</button>' +
        '<button type="button" class="btn primary" data-action="ds-merge-do" data-dry="0">开始合并</button>' +
      '</div>'
    );
  }

  async function doMerge(dryRun) {
    const name = (el('mg-name').value || '').trim();
    const picks = [...document.querySelectorAll('.merge-pick:checked')].map((x) => x.value);
    const out = el('mg-result');
    if (!name) { toast('请填写合并后的数据集名', 'err'); return; }
    if (picks.length < 2) { toast('至少选 2 个数据集', 'err'); return; }
    if (out) out.textContent = dryRun ? '预演中…' : '合并中：硬链接 + 标签重映射，几千张约 30–60 秒，请不要关闭页面…';
    const btns = document.querySelectorAll('[data-action="ds-merge-do"]');
    btns.forEach((b) => { b.disabled = true; });
    try {
      const res = await api(API + '/projects/' + encodeURIComponent(state.currentProject) + '/datasets/merge', {
        method: 'POST',
        body: {
          name: name,
          sources: picks,
          on_conflict: (el('mg-conflict').value || 'prefix'),
          dry_run: !!dryRun,
        },
      });
      if (dryRun) {
        if (out) {
          out.innerHTML = '预演结果：' + esc(res.message) + '<br>类别并集：<code>' +
            esc((res.classes || []).join(', ')) + '</code>';
        }
        btns.forEach((b) => { b.disabled = false; });
        return;
      }
      toast(res.message || '已合并', 'ok');
      closeModal();
      await renderDataView();
    } catch (err) {
      toast(err.message, 'err');
      if (out) out.textContent = '失败：' + err.message;
      btns.forEach((b) => { b.disabled = false; });
    }
  }

  /* ---- 上传数据集 ---- */
  function openUploadModal() {
    openModal(
      '<div class="modal-head"><div><h2>上传数据集</h2>' +
      '<div class="sub">支持图片（jpg/png/bmp/webp）或 zip 压缩包，自动建立 images/ labels/ classes.txt</div></div>' +
      '<button type="button" class="icon-btn close" data-action="modal-close" aria-label="关闭">✕</button></div>' +
      '<div class="modal-body"><div class="form-grid">' +
        '<div class="field"><span class="field-label">数据集名 <b class="req">*</b></span>' +
          '<input type="text" id="ds-name" placeholder="batch-2026-11"></div>' +
        '<div class="field"><span class="field-label">类别（逗号分隔，可稍后改）</span>' +
          '<input type="text" id="ds-classes" placeholder="cat, dog"></div>' +
        '<div class="field wide"><span class="field-label">图片 / 压缩包 <b class="req">*</b></span>' +
          '<input type="file" id="ds-files" multiple accept="image/*,.zip">' +
          '<span class="hint">单文件 ≤40MB，单次 ≤600MB；zip 里只取图片并自动去目录层级</span></div>' +
      '</div><div id="ds-upload-status" class="muted small"></div></div>' +
      '<div class="modal-foot"><button type="button" class="btn ghost" data-action="modal-close">取消</button>' +
      '<button type="button" class="btn primary" id="ds-upload-ok">创建并上传</button></div>'
    );
    const ok = el('ds-upload-ok');
    if (!ok) return;
    ok.addEventListener('click', async () => {
      const name = (el('ds-name').value || '').trim();
      const files = el('ds-files').files;
      const status = el('ds-upload-status');
      if (!name) { toast('请填写数据集名', 'err'); return; }
      if (!files || !files.length) { toast('请选择图片或 zip', 'err'); return; }
      ok.disabled = true;
      status.textContent = '创建数据集…';
      try {
        const created = await api(API + '/projects/' + encodeURIComponent(state.currentProject) + '/datasets', {
          method: 'POST', body: { name: name }
        });
        const classes = (el('ds-classes').value || '').split(/[,，\s]+/).filter(Boolean);
        if (classes.length) {
          await api(API + '/projects/' + encodeURIComponent(state.currentProject) + '/datasets/' +
            encodeURIComponent(name) + '/classes', { method: 'PUT', body: { classes: classes } });
        }
        const fd = new FormData();
        for (const f of files) fd.append('files', f);
        status.textContent = '上传中（' + files.length + ' 个文件）…';
        const res = await fetch(API + '/projects/' + encodeURIComponent(state.currentProject) +
          '/datasets/' + encodeURIComponent(name) + '/upload', { method: 'POST', body: fd });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.message || ('上传失败 HTTP ' + res.status));
        toast(data.message || '上传完成', 'ok');
        closeModal();
        if (state.view === 'data') renderDataView();
        go('annotate', name);
      } catch (err) {
        toast(err.message, 'err');
        status.textContent = '失败：' + err.message;
        ok.disabled = false;
      }
    });
  }

  /* ================================================================ 常驻助手 */
  function chatKey() {
    return 'va-chat-v2:' + (state.user?.username || 'local') + ':' + state.currentProject;
  }

  function chatLoad() {
    try {
      const raw = state.currentProject && (localStorage.getItem(chatKey()) || sessionStorage.getItem(chatKey()));
      state.chat = raw ? JSON.parse(raw) : [];
    } catch { state.chat = []; }
    if (!Array.isArray(state.chat)) state.chat = [];
  }
  function chatSave() {
    if (!state.currentProject) return;
    try {
      localStorage.setItem(chatKey(), JSON.stringify(state.chat.slice(-40)));
    } catch { /* 浏览器禁用本地存储 */ }
  }

  function resetChat() {
    state.chatRequest = (state.chatRequest || 0) + 1;
    state.chatBusy = false;
    chatClose();
    chatLoad();
    el('chat-provider').textContent = '';
    el('composer-input').value = '';
    el('composer-send').disabled = false;
    renderChat();
  }

  function chatOpen() {
    const box = el('chat-drawer');
    if (!box || !state.currentProject || ['login', 'launcher', 'annotate'].includes(state.view)) return false;
    box.hidden = false;
    el('chat-trigger').setAttribute('aria-expanded', 'true');
    chatScroll();
    return true;
  }
  function chatClose(focus = false) {
    const box = el('chat-drawer');
    if (!box || box.hidden) return;
    box.hidden = true;
    const trigger = el('chat-trigger');
    trigger.setAttribute('aria-expanded', 'false');
    if (focus) trigger.focus();
  }

  function chatScroll() {
    const body = el('chat-body');
    if (body) body.scrollTop = body.scrollHeight;
  }

  function chatMarkdown(text) {
    // 轻量安全渲染：先完整转义再替换围栏代码块、粗体、行内代码与换行
    let html = esc(String(text || ''));
    html = html.replace(/```[a-zA-Z0-9_-]*\n([\s\S]*?)```/g, '<pre class="code" style="margin:6px 0">$1</pre>');
    html = html.replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');
    html = html.replace(/`([^`\n]+)`/g, '<code>$1</code>');
    return html;
  }

  function chatActionCard(a, msgIdx, actionIdx) {
    const kind = (a && a.type) || 'answer';
    if (kind === 'answer') {
      // 以前这里直接 return ''：助手明明说了「没能启动」和原因，界面上却一片空白，
      // 看起来像「什么都没做」。必须把这句话显示出来。
      const text = String((a && a.reply) || '');
      if (!text) return '';
      const bad = /没能|失败|无法|不能|错误|缺少|没有/.test(text);
      return '<div class="chat-card' + (bad ? ' is-warn' : '') + '">' +
        '<div class="cc-head"><span class="badge ' + (bad ? 'err' : 'info') + '">' +
        (bad ? '未执行' : '说明') + '</span></div>' +
        '<div class="cc-body">' + chatMarkdown(text) + '</div>' +
        (bad ? '<div class="cc-actions"><button type="button" class="btn ghost tiny" data-action="goto" data-view="data">去数据与模型</button></div>' : '') +
        '</div>';
    }
    if (kind === 'task') {
      return '<div class="chat-card"><div class="cc-head"><span class="badge live">任务已启动</span>' +
        '<span class="cc-title">' + esc(a.workflow || '自动标注任务') + '</span></div>' +
        '<div class="kv"><span>数据集</span><b>' + esc(a.dataset || '') + '</b></div>' +
        (a.model ? '<div class="kv"><span>模型</span><b>' + esc(a.model) + '</b></div>' : '') +
        (a.save_as ? '<div class="kv"><span>另存为</span><b>' + esc(a.save_as) + '</b></div>' : '') +
        (a.run_id ? '<div class="kv"><span>run_id</span><b>' + esc(a.run_id) + '</b></div>' : '') +
        (a.saved_workflow ? '<div class="kv"><span>工作流</span><b>' + esc(a.saved_workflow.name) + '（已保存）</b></div>' : '') +
        '<div class="cc-body">完成后会自动把结果发布为项目数据集，并生成 HTML 报告。</div>' +
        '<div class="cc-actions">' +
        (a.run_id ? '<button type="button" class="btn primary tiny" data-action="chat-run-open" data-id="' +
          esc(a.run_id) + '">查看进度</button>' : '') +
        (a.saved_workflow ? '<button type="button" class="btn ghost tiny" data-action="goto" data-view="workflows" data-param="' +
          esc(a.saved_workflow.name) + '">打开工作流</button>' : '') +
        '<button type="button" class="btn ghost tiny" data-action="goto" data-view="data">数据与模型</button></div></div>';
    }
    if (kind === 'run') {
      return '<div class="chat-card"><div class="cc-head"><span class="badge live">已启动</span>' +
        '<span class="cc-title">' + esc(a.workflow || '') + '</span></div>' +
        '<div class="kv"><span>run_id</span><b>' + esc(a.run_id || '') + '</b></div>' +
        '<div class="cc-actions"><button type="button" class="btn primary tiny" data-action="chat-run-open" data-id="' +
        esc(a.run_id || '') + '">打开运行监控</button>' +
        '<button type="button" class="btn ghost tiny" data-action="copy" data-text="' + esc(a.run_id || '') + '">复制 run_id</button></div></div>';
    }
    if (kind === 'pipeline') {
      // 多步管线：以前这里没有分支，卡片直接不渲染——用户只看到一句「好的」，
      // 以为没执行。步骤链、run_id 和入口都要给出来。
      const steps = (a.steps || []).map((s) => String(s).split('.').pop()).filter(Boolean);
      return '<div class="chat-card"><div class="cc-head"><span class="badge live">已编排并启动</span>' +
        '<span class="cc-title">' + esc(a.workflow || a.name || '多步管线') + '</span>' +
        (a.saved ? '<span class="badge ok">已存为工作流</span>' : '') + '</div>' +
        (steps.length
          ? '<div class="cc-steps">' + steps.map((s) => '<span>' + esc(s) + '</span>').join('<i>→</i>') + '</div>'
          : '') +
        (a.run_id ? '<div class="kv"><span>run_id</span><b>' + esc(a.run_id) + '</b></div>' : '') +
        '<div class="cc-actions">' +
        (a.run_id ? '<button type="button" class="btn primary tiny" data-action="chat-run-open" data-id="' +
          esc(a.run_id) + '">查看进度</button>' : '') +
        '<button type="button" class="btn ghost tiny" data-action="goto" data-view="workflows" data-param="' +
        esc(a.workflow || a.name || '') + '">打开工作流</button></div></div>';
    }
    if (kind === 'plan') {
      const d = a.data || {};
      const saved = d.saved || null;
      return '<div class="chat-card"><div class="cc-head"><span class="badge info">工作流草案</span>' +
        (d.used_fallback ? '<span class="badge warn">模板降级</span>' : '<span class="badge ok">LLM 生成</span>') +
        (saved ? '<span class="badge ok">已保存 ' + esc(saved.name) + '</span>' : '') +
        '</div><details><summary class="tiny muted">查看 YAML（' + String((d.yaml || '').length) + ' 字符）</summary>' +
        '<pre class="code" style="margin-top:8px">' + esc(d.yaml || '') + '</pre></details>' +
        '<div class="cc-actions"><button type="button" class="btn primary tiny" data-action="chat-plan-run" data-msg-idx="' + msgIdx + '" data-action-idx="' + actionIdx + '">▶ 直接运行</button>' +
        (isAdmin() && !saved ? '<button type="button" class="btn ghost tiny" data-action="chat-plan-save" data-msg-idx="' + msgIdx + '" data-action-idx="' + actionIdx + '">保存为工作流</button>' : '') +
        (saved ? '<button type="button" class="btn ghost tiny" data-action="goto" data-view="workflows" data-param="' + esc(saved.name) + '">打开工作流</button>' : '') +
        '<button type="button" class="btn ghost tiny" data-action="copy" data-text="' + esc(d.yaml || '') + '">复制 YAML</button></div></div>';
    }
    if (kind === 'status') {
      const d = a.data || {};
      const failed = (d.failed || []).join(', ');
      return '<div class="chat-card"><div class="cc-head"><span class="badge ' + statusClass(a.status) + '">' +
        esc(statusText(a.status)) + '</span><span class="cc-title">' + esc(a.run_id || '') + '</span></div>' +
        '<div class="kv"><span>工作流</span><b>' + esc(d.workflow || '—') + '</b></div>' +
        '<div class="kv"><span>步骤</span><b>' + esc((d.steps_done || 0) + ' / ' + (d.steps_total || 0)) + '</b></div>' +
        (failed ? '<div class="kv"><span>失败步骤</span><b>' + esc(failed) + '</b></div>' : '') +
        '<div class="cc-actions"><button type="button" class="btn ghost tiny" data-action="chat-run-open" data-id="' +
        esc(a.run_id || '') + '">查看详情</button></div></div>';
    }
    if (kind === 'explain') {
      const d = a.data || {};
      const tips = (d.suggestions || []).map((s, i) => (i + 1) + '. ' + chatMarkdown(s)).join('<br>');
      return '<div class="chat-card"><div class="cc-head"><span class="badge err">诊断</span>' +
        '<span class="cc-title">' + esc(a.run_id || '') + '</span>' +
        (d.used_llm ? '<span class="badge info">LLM 诊断</span>' : '') + '</div>' +
        '<div class="cc-body">' + chatMarkdown(d.root_cause || d.summary || '') + '</div>' +
        (tips ? '<div class="cc-body">' + tips + '</div>' : '') +
        (a.run_id ? '<div class="cc-actions"><button type="button" class="btn ghost tiny" data-action="chat-run-open" data-id="' + esc(a.run_id) + '">查看运行</button></div>' : '') +
        '</div>';
    }
    if (kind === 'review') {
      const d = a.data || {};
      const issues = d.issues || [];
      const rows = issues.slice(0, 6).map((it) =>
        '<div class="kv"><span>' + esc(it.image || it.code || '问题') + '</span><b>' + esc(it.message || '') + '</b></div>'
      ).join('');
      const tips = (d.suggestions || []).map((s, i) => (i + 1) + '. ' + esc(s)).join('<br>');
      return '<div class="chat-card"><div class="cc-head"><span class="badge ' + (issues.length ? 'warn' : 'ok') + '">标注审阅</span>' +
        '<span class="cc-title">' + esc(d.dataset || a.dataset || '') + '</span>' +
        '<span class="muted tiny">共 ' + esc(d.total_issues || issues.length) + ' 项</span></div>' +
        (d.summary ? '<div class="cc-body">' + chatMarkdown(d.summary) + '</div>' : '') +
        rows +
        (tips ? '<div class="cc-body">' + tips + '</div>' : '') +
        (d.dataset ? '<div class="cc-actions"><button type="button" class="btn primary tiny" data-action="annotate-open" data-name="' + esc(d.dataset) + '">去标注修复</button></div>' : '') +
        '</div>';
    }
    if (kind === 'list') {
      const d = a.data || {};
      const items = d.items || [];
      let rows = '';
      if (d.what === 'workflows') {
        rows = items.map((it) => '<div class="kv"><span>' + esc(it.title || it.name) + '</span><b>' +
          esc(it.name) + '</b></div>').join('');
      } else if (d.what === 'runs') {
        rows = items.slice(0, 6).map((r) => '<div class="kv"><span>' + esc(r.workflow || '') + '</span><b>' +
          esc(statusText(r.status)) + '</b></div>').join('');
      } else {
        rows = items.slice(0, 10).map((s) => '<div class="kv"><span>' + esc(s.id) + '</span><b>' +
          esc(s.category || '') + '</b></div>').join('');
      }
      return '<div class="chat-card"><div class="cc-head"><span class="badge">列表</span>' +
        '<span class="muted tiny">共 ' + esc(d.total || items.length) + ' 项</span></div>' + rows + '</div>';
    }
    return '';
  }

  function renderChat() {
    const body = el('chat-body');
    if (!body) return;
    if (!state.chat.length) {
      body.innerHTML = '<div class="empty small"><div class="empty-icon">💬</div>' +
        '<b>有什么要做的？</b><span class="muted tiny">直接说人话，我来跑工作流或先给你出个流程草案。</span></div>';
      return;
    }
    body.innerHTML = state.chat.map((m, msgIdx) => {
      if (m.role === 'user') {
        return '<div class="msg user"><div class="bubble">' + chatMarkdown(m.content) + '</div></div>';
      }
      const cards = (m.actions || []).map((act, actionIdx) => chatActionCard(act, msgIdx, actionIdx)).join('');
      const reply = m.content ? '<div class="bubble">' + chatMarkdown(m.content) + '</div>' : '';
      const meta = [];
      if (m.error) meta.push('模型调用失败');
      else if (m.used_fallback) meta.push('已降级');
      else if (m.provider === 'rule') meta.push('规则处理');
      else if (m.provider) meta.push('模型处理 · ' + esc(m.provider));
      if (m.elapsed_ms) meta.push(m.elapsed_ms + 'ms');
      // 模型失败必须显式说出来，否则用户会把规则兜底当成模型答复
      const alert = m.error
        ? '<div class="chat-alert"><b>模型调用失败，下面的回答是规则兜底，可能不对</b><span>' +
          esc(m.error) + '</span><span class="chat-alert-hint">检查「设置 → 模型」里的服务与 Key，或换一个 provider 再试</span></div>'
        : '';
      return '<div class="msg assistant">' + (meta.length ? '<span class="who">' + meta.join(' · ') + '</span>' : '') +
        alert + reply + cards + '</div>';
    }).join('');
    chatScroll();
  }

  async function sendChat(text) {
    const message = String(text || '').trim();
    if (!message || state.chatBusy || !chatOpen()) return;
    const version = state.projectVersion;
    const request = ++state.chatRequest;
    const isCurrent = () => state.projectVersion === version && request === state.chatRequest;
    state.chatBusy = true;
    el('composer-send').disabled = true;
    state.chat.push({ role: 'user', content: message });
    renderChat();
    chatSave();
    const body = el('chat-body');
    const typing = document.createElement('div');
    typing.className = 'msg assistant';
    typing.innerHTML = '<span class="who">助手</span><div class="bubble"><span class="chat-typing"><i></i><i></i><i></i></span></div>';
    if (body) body.appendChild(typing);
    chatScroll();

    try {
      const history = state.chat.slice(-9, -1).map((m) => ({ role: m.role, content: m.content }));
      const res = await api(API + '/agent/chat', { method: 'POST', body: { message: message, history: history, project: state.currentProject || null } });
      if (!isCurrent()) return;
      // 助手这次真的起了运行：侧栏立刻点上蓝点
      if ((res.actions || []).some((a) => a && a.run_id)) noteRunStarted();
      state.chat.push({
        role: 'assistant', content: res.reply || '', actions: res.actions || [],
        provider: res.provider, used_fallback: res.used_fallback, error: res.error || '',
        elapsed_ms: res.elapsed_ms
      });
      const chip = el('chat-provider');
      if (chip) {
        chip.textContent = res.error ? '模型失败 · 已降级'
          : res.used_fallback ? '已降级' : res.provider === 'rule' ? '规则处理' : '模型处理';
        chip.classList.toggle('is-error', Boolean(res.error));
      }
      if (res.error) toast('模型调用失败，已用规则兜底：' + String(res.error).slice(0, 80), 'err');
      if (res.actions && res.actions[0] && res.actions[0].type === 'run') {
        toast('已启动 ' + (res.actions[0].workflow || '工作流'), 'ok');
      }
    } catch (err) {
      if (isCurrent()) state.chat.push({ role: 'assistant', content: '出错了：' + (err.message || String(err)) });
    } finally {
      if (isCurrent()) {
        state.chatBusy = false;
        el('composer-send').disabled = false;
        renderChat();
        chatSave();
        const input = el('composer-input');
        if (input && input.value.trim() === message) input.value = '';
      }
    }
  }

  async function saveChatPlan(btn) {
    // 把点击卡片对应（或最后一条）plan 的 YAML 保存到 config/workflows/ 并跳转
    const last = pickChatPlan(btn);
    if (!last || !last.data || !last.data.yaml) { toast('没有可保存的草案', 'info'); return; }
    const yamlText = last.data.yaml;
    let name = 'generated';
    const m = /name:\s*([a-z0-9][a-z0-9_-]*)/i.exec(yamlText);
    if (m) name = m[1];
    try {
      const res = await api(API + '/workflows', {
        method: 'POST',
        body: { name: name, yaml: yamlText, overwrite: false }
      });
      toast(res.message || '已保存工作流', 'ok');
      await loadWorkflows();
      go('workflows', res.name || name);
    } catch (err) {
      toast(err.message || String(err), 'err');
    }
  }

  function initComposer() {
    resetChat();
    const input = el('composer-input');
    if (input) {
      const grow = () => {
        input.style.height = 'auto';
        input.style.height = Math.min(148, input.scrollHeight) + 'px';
      };
      input.addEventListener('input', grow);
      input.addEventListener('keydown', function (ev) {
        if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing && ev.keyCode !== 229) {
          ev.preventDefault();
          sendChat(input.value);
        }
      });
      grow();
    }
    document.addEventListener('keydown', function (ev) {
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'k') {
        ev.preventDefault();
        if (chatOpen() && input) input.focus();
      }
      if (ev.key === 'Escape' && el('modal-mask').hidden && el('picker-mask').hidden && el('lightbox').hidden) chatClose(true);
    });
    const box = el('chat-drawer');
    if (box) box.hidden = true;
  }

  /* ================================================================ 启动 */
  function init() {
    // 同步恢复上次选中的项目，避免首帧被重定向到启动器
    try { state.currentProject = localStorage.getItem(PROJECT_KEY) || ''; } catch (e) { state.currentProject = ''; }
    initNavigation();
    bindEvents();
    loadModelRepo();
    initComposer();
    window.VAGo = go;
    // 先认证 → 再项目 → 最后路由（三层：登录 / 选项目 / 工作台）
    initAuth().then(function () {
      if (state.authEnabled && !state.user) {
        route();
        return null;
      }
      return loadProjects().then(function () {
        resetChat();
        if (!location.hash) {
          const target = state.currentProject ? '#/overview' : '#/launcher';
          try { history.replaceState(null, '', location.pathname + location.search + target); } catch (err) { location.hash = target; }
        }
        route();
      });
    }).then(function () {
      // 项目就绪后才开始盯运行；此时 currentProject 已确定
      if (state.currentProject) startRunAlertPoll();
    });
    healthCheck();
    // 定期问一次健康检查：服务端资源更新了就自动刷新，不用用户手动强刷
    setInterval(healthCheck, 60000);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();