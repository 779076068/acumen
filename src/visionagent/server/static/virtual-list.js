export function mountVirtualList(viewport, { rowHeight, columnWidth = 0, gap = 0, render }) {
  const space = document.createElement('div');
  const window = document.createElement('div');
  space.className = 'virtual-space';
  window.className = 'virtual-window';
  space.append(window);
  viewport.replaceChildren(space);
  viewport.classList.add('is-virtual');
  const controller = new AbortController();
  let items = [];
  let columns = 1;
  let frame = 0;
  let lastMarkup = '';
  let firstRow = -1;
  let lastRow = -1;

  /* 行高可以是数字，也可以是读取函数：字号缩放后行高会变，必须每次现取 */
  function metrics() {
    if (typeof rowHeight === 'function') {
      try {
        const value = Number(rowHeight());
        if (Number.isFinite(value) && value > 0) return value;
      } catch (err) {
        /* 读取失败就退回默认值 */
      }
      return 84;
    }
    return rowHeight;
  }

  function paint(force = false) {
    const row = metrics();
    const width = viewport.clientWidth;
    columns = columnWidth ? Math.max(1, Math.floor((width + gap) / (columnWidth + gap))) : 1;
    const rows = Math.ceil(items.length / columns);
    const start = Math.max(0, Math.floor(viewport.scrollTop / row) - 3);
    const end = Math.min(rows, Math.ceil((viewport.scrollTop + viewport.clientHeight) / row) + 3);
    space.style.height = rows * row + 'px';
    window.style.gridTemplateColumns = 'repeat(' + columns + ', minmax(0, 1fr))';
    window.style.gridAutoRows = row + 'px';
    window.style.columnGap = gap + 'px';
    window.style.transform = 'translateY(' + start * row + 'px)';
    if (!force && start === firstRow && end === lastRow) return;
    firstRow = start;
    lastRow = end;
    const offset = start * columns;
    const markup = items.slice(offset, end * columns).map((item, index) => render(item, offset + index)).join('');
    if (markup === lastMarkup) return;
    const focusKey = document.activeElement?.dataset.virtualKey;
    window.innerHTML = markup;
    lastMarkup = markup;
    if (focusKey) {
      Array.from(window.children).find(child => child.dataset.virtualKey === focusKey)?.focus({ preventScroll: true });
    }
  }

  function schedule() {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      paint(true);
    });
  }

  const observer = new ResizeObserver(schedule);
  observer.observe(viewport);
  viewport.addEventListener('scroll', schedule, { passive: true, signal: controller.signal });
  return {
    update(nextItems, { reset = false } = {}) {
      items = nextItems;
      if (reset) viewport.scrollTop = 0;
      paint(true);
    },
    reveal(index) {
      const row = metrics();
      const top = Math.floor(index / columns) * row;
      if (top < viewport.scrollTop) viewport.scrollTop = top;
      else if (top + row > viewport.scrollTop + viewport.clientHeight) {
        viewport.scrollTop = top + row - viewport.clientHeight;
      }
      paint();
    },
    dispose() {
      observer.disconnect();
      controller.abort();
      if (frame) cancelAnimationFrame(frame);
      viewport.classList.remove('is-virtual');
    },
  };
}
