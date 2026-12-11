/* VisionAgent Console · 主题与偏好设置（独立模块，不依赖 app.js）
 *
 * - 三种外观：明亮 / 暗黑 / 跟随系统（localStorage: va-theme）
 * - 动效开关（localStorage: va-motion），关闭后等价 prefers-reduced-motion
 * - 页面加载前由 <head> 内联脚本先落 data-theme，避免闪白/闪黑
 * - 设置面板由本文件驱动，入口在顶栏（齿轮 / 日月光球）
 */
(function () {
  'use strict';

  var STORE_THEME = 'va-theme';
  var STORE_MOTION = 'va-motion';
  var STORE_FONT = 'va-font-scale';
  // 档位：值会写进 --fs，字号按比例缩放；间距与控件高度不变
  var FONT_SCALES = { small: 0.92, normal: 1, large: 1.08, xlarge: 1.16 };
  var media = window.matchMedia ? window.matchMedia('(prefers-color-scheme: light)') : null;

  function queryTheme() {
    try {
      var v = new URLSearchParams(window.location.search).get('theme');
      return v === 'light' || v === 'dark' || v === 'auto' ? v : null;
    } catch (err) {
      return null;
    }
  }

  function read(key, fallback) {
    try {
      var v = window.localStorage.getItem(key);
      return v === null || v === '' ? fallback : v;
    } catch (err) {
      return fallback;
    }
  }

  function write(key, value) {
    try {
      window.localStorage.setItem(key, value);
    } catch (err) {
      /* 隐私模式忽略 */
    }
  }

  function normalizeTheme(value) {
    return value === 'light' || value === 'dark' ? value : 'auto';
  }

  function normalizeFont(value) {
    return Object.prototype.hasOwnProperty.call(FONT_SCALES, value) ? value : 'normal';
  }

  function fontScale(value) {
    return FONT_SCALES[normalizeFont(value)];
  }

  function resolved(pref) {
    if (pref === 'light' || pref === 'dark') return pref;
    return media && media.matches ? 'light' : 'dark';
  }

  function apply(pref, motion, font) {
    var theme = normalizeTheme(pref);
    var mode = resolved(theme);
    var root = document.documentElement;
    root.dataset.theme = mode;
    root.dataset.themePref = theme;
    root.style.colorScheme = mode;
    root.dataset.motion = motion === 'off' ? 'off' : 'on';
    var scale = normalizeFont(font);
    root.dataset.font = scale;
    root.style.setProperty('--fs', String(fontScale(scale)));

    var meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) meta.setAttribute('content', theme === 'auto' ? 'light dark' : mode);

    var colorMeta = document.querySelector('meta[name="theme-color"]');
    if (colorMeta) colorMeta.setAttribute('content', mode === 'light' ? '#f1f2f4' : '#09090b');

    document.querySelectorAll('.theme-toggle').forEach(function (btn) {
      btn.setAttribute('aria-pressed', mode === 'light' ? 'true' : 'false');
      btn.setAttribute('title', mode === 'light' ? '切到暗黑模式' : '切到明亮模式');
      btn.setAttribute('aria-label', btn.getAttribute('title'));
    });
    syncSettings(theme, motion, normalizeFont(font));
  }

  function currentTheme() {
    return normalizeTheme(read(STORE_THEME, queryTheme() || 'auto'));
  }

  function currentMotion() {
    try {
      var q = new URLSearchParams(window.location.search).get('motion');
      if (q === 'off' || q === 'on') return q;
    } catch (err) { /* 忽略 */ }
    return read(STORE_MOTION, 'on') === 'off' ? 'off' : 'on';
  }

  function queryFont() {
    try {
      var q = new URLSearchParams(window.location.search).get('fs');
      return q && Object.prototype.hasOwnProperty.call(FONT_SCALES, q) ? q : null;
    } catch (err) {
      return null;
    }
  }

  function currentFont() {
    // 与主题一致：本地偏好优先，URL 参数只作首次访问的默认值
    return normalizeFont(read(STORE_FONT, queryFont() || 'normal'));
  }

  function setTheme(pref) {
    write(STORE_THEME, normalizeTheme(pref));
    apply(currentTheme(), currentMotion(), currentFont());
  }

  function toggleTheme() {
    var mode = resolved(currentTheme());
    setTheme(mode === 'light' ? 'dark' : 'light');
  }

  function setMotion(value) {
    write(STORE_MOTION, value === 'off' ? 'off' : 'on');
    apply(currentTheme(), currentMotion(), currentFont());
  }

  function setFont(value) {
    write(STORE_FONT, normalizeFont(value));
    apply(currentTheme(), currentMotion(), currentFont());
  }

  // ---------------------------------------------------------------- 设置（页面 / 弹窗共用）
  function syncSettings(pref, motion, font) {
    document.querySelectorAll('[data-theme-choice]').forEach(function (btn) {
      var on = btn.getAttribute('data-theme-choice') === pref;
      btn.classList.toggle('on', on);
      btn.setAttribute('aria-checked', on ? 'true' : 'false');
      btn.tabIndex = on ? 0 : -1;
    });
    document.querySelectorAll('[data-font-choice]').forEach(function (btn) {
      var on = btn.getAttribute('data-font-choice') === font;
      btn.classList.toggle('on', on);
      btn.setAttribute('aria-checked', on ? 'true' : 'false');
      btn.tabIndex = on ? 0 : -1;
    });
    document.querySelectorAll('[data-font-label]').forEach(function (lab) {
      lab.textContent = Math.round(fontScale(font) * 100) + '%';
    });
    document.querySelectorAll('[data-motion-switch]').forEach(function (sw) {
      sw.setAttribute('aria-checked', motion === 'off' ? 'false' : 'true');
    });
    document.querySelectorAll('[data-theme-label]').forEach(function (lab) {
      lab.textContent = pref === 'auto' ? '跟随系统' : pref === 'light' ? '明亮' : '暗黑';
    });
  }

  var lastFocus = null;

  function openSettings() {
    // 优先跳到设置页（新架构），回退到旧弹窗
    if (window.VAGo) {
      window.VAGo('settings');
      return;
    }
    var box = document.getElementById('settings-mask');
    if (!box) return;
    lastFocus = document.activeElement;
    box.hidden = false;
    document.body.classList.add('no-scroll');
    syncSettings(currentTheme(), currentMotion(), currentFont());
    var first = box.querySelector('.seg-btn.on') || box.querySelector('button');
    if (first) first.focus();
  }

  function closeSettings() {
    var box = document.getElementById('settings-mask');
    if (!box || box.hidden) return;
    box.hidden = true;
    document.body.classList.remove('no-scroll');
    if (lastFocus && lastFocus.focus) lastFocus.focus();
  }

  function isSettingsOpen() {
    var box = document.getElementById('settings-mask');
    return !!box && !box.hidden;
  }

  function wire() {
    document.addEventListener('click', function (ev) {
      var t = ev.target;
      var actionEl = t && t.closest ? t.closest('[data-action]') : null;
      var action = actionEl ? actionEl.getAttribute('data-action') : null;

      if (action === 'theme-toggle') {
        toggleTheme();
        return;
      }
      if (action === 'open-settings') {
        openSettings();
        return;
      }
      if (action === 'close-settings' || t === document.getElementById('settings-mask')) {
        closeSettings();
        return;
      }
      var choice = t && t.closest ? t.closest('[data-theme-choice]') : null;
      if (choice) {
        setTheme(choice.getAttribute('data-theme-choice'));
        return;
      }
      var fontChoice = t && t.closest ? t.closest('[data-font-choice]') : null;
      if (fontChoice) {
        setFont(fontChoice.getAttribute('data-font-choice'));
        return;
      }
      var sw = t && t.closest ? t.closest('[data-motion-switch]') : null;
      if (sw) {
        setMotion(currentMotion() === 'off' ? 'on' : 'off');
      }
    });

    document.addEventListener('keydown', function (ev) {
      var fontCurrent = ev.target && ev.target.closest ? ev.target.closest('[data-font-choice]') : null;
      if (fontCurrent && ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End'].indexOf(ev.key) >= 0) {
        var fontGroup = fontCurrent.closest('[role="radiogroup"]');
        var fontChoices = fontGroup ? Array.from(fontGroup.querySelectorAll('[data-font-choice]')) : [];
        if (fontChoices.length) {
          ev.preventDefault();
          var fi = fontChoices.indexOf(fontCurrent);
          if (ev.key === 'Home') fi = 0;
          else if (ev.key === 'End') fi = fontChoices.length - 1;
          else fi = (fi + (ev.key === 'ArrowRight' || ev.key === 'ArrowDown' ? 1 : -1) + fontChoices.length) % fontChoices.length;
          var fontNext = fontChoices[fi];
          setFont(fontNext.getAttribute('data-font-choice'));
          fontNext.focus();
        }
        return;
      }
      var current = ev.target && ev.target.closest ? ev.target.closest('[data-theme-choice]') : null;
      if (current && ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End'].indexOf(ev.key) >= 0) {
        var group = current.closest('[role="radiogroup"]');
        var choices = group ? Array.from(group.querySelectorAll('[data-theme-choice]')) : [];
        if (choices.length) {
          ev.preventDefault();
          var index = choices.indexOf(current);
          if (ev.key === 'Home') index = 0;
          else if (ev.key === 'End') index = choices.length - 1;
          else index = (index + (ev.key === 'ArrowRight' || ev.key === 'ArrowDown' ? 1 : -1) + choices.length) % choices.length;
          var next = choices[index];
          setTheme(next.getAttribute('data-theme-choice'));
          next.focus();
        }
        return;
      }
      if (ev.key === 'Escape' && isSettingsOpen()) closeSettings();
    });

    if (media) {
      var onChange = function () {
        if (currentTheme() === 'auto') apply('auto', currentMotion(), currentFont());
      };
      if (media.addEventListener) media.addEventListener('change', onChange);
      else if (media.addListener) media.addListener(onChange);
    }
  }

  // 初次应用（内联脚本已设过 data-theme，这里补齐偏好与设置态）
  apply(currentTheme(), currentMotion(), currentFont());

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function () {
      apply(currentTheme(), currentMotion(), currentFont());
      wire();
      if (new URLSearchParams(window.location.search).get('settings')) openSettings();
    });
  } else {
    wire();
    if (new URLSearchParams(window.location.search).get('settings')) openSettings();
  }

  window.VATheme = {
    set: setTheme,
    toggle: toggleTheme,
    get: currentTheme,
    resolved: function () { return resolved(currentTheme()); },
    setFont: setFont,
    font: currentFont,
    fontScales: FONT_SCALES,
    sync: function () { apply(currentTheme(), currentMotion(), currentFont()); },
    openSettings: openSettings,
    closeSettings: closeSettings
  };
})();
