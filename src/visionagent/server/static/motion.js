/**
 * Acumen · 动效运行时 (motion runtime)
 * ---------------------------------------------------------------------------
 * CSS 负责「怎么动」，这里负责「何时动、动到哪」。三件事：
 *
 *   1. 光标跟随  —— 把指针位置写进 --mx / --my，卡片上的高光跟着光走。
 *   2. 入场编排  —— 给同组元素写 --i，CSS 据此错峰入场（不硬编码 nth-child）。
 *   3. 数字滚动  —— 统计数字从 0 滚到终值，数字本身成为动效的主角。
 *
 * 全部是「增强」：脚本没跑、跑失败、或用户关掉了动效，页面依然是完整可用的静态版。
 * 幂等 —— 反复调用 scan() 不会重复处理同一个元素。
 */
(function () {
  'use strict';

  var root = document.documentElement;

  /** 动效是否被关闭（用户设置或系统偏好）。关闭时只做必要的类名标记，不跑动画。 */
  function motionOff() {
    if (root.dataset.motion === 'off') return true;
    try {
      return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    } catch (e) {
      return false;
    }
  }

  /* --------------------------------------------------------------- 1. 光标跟随 */
  // 只给「卡片」加光标高光。.stat / .cap-item / .step-result 的伪元素已被占用，排除在外。
  var SPOT_SELECTOR = [
    '.launch-card',
    '.skill-card',
    '.asset-card',
    '.provider-card',
    '.result-metric',
    '.chat-card',
    '.quick-item',
    '.result-plot',
    '.ds-pick',
    '.login-pillars > div',
    '.launcher-foot > div'
  ].join(',');

  var spotSeen = new WeakSet();

  function markSpots(scope) {
    var nodes = (scope || document).querySelectorAll(SPOT_SELECTOR);
    for (var i = 0; i < nodes.length; i++) {
      var node = nodes[i];
      if (spotSeen.has(node)) continue;
      spotSeen.add(node);
      node.classList.add('fx-spot');
    }
  }

  var pending = null;   // 当前待处理的卡片
  var rafId = 0;

  function flushSpot() {
    rafId = 0;
    if (!pending) return;
    var el = pending;
    pending = null;
    var r = el.getBoundingClientRect();
    if (!r.width || !r.height) return;
    el.style.setProperty('--mx', ((el._fxX - r.left) / r.width * 100).toFixed(2) + '%');
    el.style.setProperty('--my', ((el._fxY - r.top) / r.height * 100).toFixed(2) + '%');
  }

  document.addEventListener('pointermove', function (ev) {
    if (motionOff()) return;
    var t = ev.target;
    if (!t || !t.closest) return;
    var card = t.closest('.fx-spot');
    if (!card) return;
    card._fxX = ev.clientX;
    card._fxY = ev.clientY;
    pending = card;
    if (!rafId) rafId = requestAnimationFrame(flushSpot);
  }, { passive: true });

  /* --------------------------------------------------------------- 2. 入场编排 */
  // 每个容器内第 n 个子元素拿到 --i: n，CSS 用 calc(延迟基数 + --i * 步长) 错峰。
  var STAGGER_GROUPS = [
    '.stat-grid',
    '.run-stats',
    '.result-metrics',
    '.skill-grid',
    '.provider-grid',
    '.launch-grid',
    '.cap-grid',
    '.overview-side',
    '.bento-row-ops',
    '.bento-row-bottom',
    '.recent-table tbody',
    '.wf-list',
    '.run-list',
    '.quick-list',
    '.steps',
    '.step-results',
    '.dir-list',
    '.file-list',
    '.gallery',
    '.cap-strip',
    '.step-waterfall',
    '.login-pillars'
  ];

  function stagger(scope) {
    for (var g = 0; g < STAGGER_GROUPS.length; g++) {
      var groups = (scope || document).querySelectorAll(STAGGER_GROUPS[g]);
      for (var i = 0; i < groups.length; i++) {
        var kids = groups[i].children;
        // 单组最多错到 16 档，超出的合并到最后一批，避免长列表末尾等太久
        for (var k = 0; k < kids.length; k++) {
          kids[k].style.setProperty('--i', String(Math.min(k, 16)));
        }
      }
    }
  }

  /* --------------------------------------------------------------- 3. 数字滚动 */
  var countSeen = new WeakSet();

  // 只处理「纯数字」（可带千分位/小数/正负号/百分号），像 "25 / 25"、"正常" 这类原样保留。
  var NUM_RE = /^([+-]?)(\d{1,3}(?:,\d{3})*|\d+)(\.\d+)?(%|ms|s|m|h)?$/;

  function formatLike(raw, value) {
    var m = NUM_RE.exec(raw);
    if (!m) return raw;
    var sign = m[1] || '';
    var intRaw = m[2];
    var dec = m[3] || '';
    var unit = m[4] || '';
    var grouped = intRaw.indexOf(',') !== -1;
    var digits = dec ? dec.length - 1 : 0;
    var text = Math.abs(value).toFixed(digits);
    var parts = text.split('.');
    if (grouped) {
      parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ',');
    }
    return sign + parts.join('.') + unit;
  }

  function countUp(el) {
    var raw = (el.textContent || '').trim();
    if (!NUM_RE.test(raw)) return;
    var target = parseFloat(raw.replace(/,/g, ''));
    if (!isFinite(target) || target === 0) return;
    if (Math.abs(target) > 100000) return;   // 超大数字滚动没有意义，直接显示

    var start = performance.now();
    var dur = Math.min(1100, 420 + Math.log10(Math.abs(target) + 1) * 260);

    function tick(now) {
      var t = Math.min(1, (now - start) / dur);
      // ease-out-expo：起步快、收尾稳，和 CSS 的 --fx-out 是同一种性格
      var eased = t >= 1 ? 1 : 1 - Math.pow(2, -10 * t);
      el.textContent = formatLike(raw, target * eased);
      if (t < 1) {
        requestAnimationFrame(tick);
      } else {
        el.textContent = raw;   // 终值用原文，杜绝浮点误差带来的末位偏差
      }
    }
    el.textContent = formatLike(raw, 0);
    requestAnimationFrame(tick);
  }

  var COUNT_SELECTOR = '.stat-value, .metric b, .result-metric b, .step-nums b, .export-stats b';

  function runCounters(scope) {
    if (motionOff()) return;
    var nodes = (scope || document).querySelectorAll(COUNT_SELECTOR);
    for (var i = 0; i < nodes.length; i++) {
      var el = nodes[i];
      if (countSeen.has(el)) continue;
      if (el.closest('[data-no-count]')) continue;
      countSeen.add(el);
      countUp(el);
    }
  }

  /* --------------------------------------------------------------- 调度 */
  function scan(scope) {
    markSpots(scope);
    stagger(scope);
    runCounters(scope);
  }

  // 视图切换 / 列表重绘后都要重新编排。用 MutationObserver 兜底，不侵入业务代码。
  var timer = 0;
  function scheduleScan() {
    if (timer) return;
    timer = setTimeout(function () {
      timer = 0;
      scan(document);
    }, 60);
  }

  var observer = null;
  function startObserver() {
    if (observer || !window.MutationObserver) return;
    observer = new MutationObserver(function (records) {
      for (var i = 0; i < records.length; i++) {
        if (records[i].addedNodes && records[i].addedNodes.length) {
          scheduleScan();
          return;
        }
      }
    });
    observer.observe(document.body, { childList: true, subtree: true });
  }

  function boot() {
    scan(document);
    startObserver();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot, { once: true });
  } else {
    boot();
  }

  // 视图切换时重新跑一遍数字滚动 —— app.js 切视图后不需要知道这里的存在
  document.addEventListener('va:view-change', function () { scheduleScan(); });

  // 调试/验收用：外部可以主动触发一次重扫
  window.__vaMotion = { scan: function () { scan(document); }, motionOff: motionOff };
})();
