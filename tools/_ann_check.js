
(async () => {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const card = document.querySelector('.launch-card[data-id]');
  if (card) { card.click(); await wait(1200); }
  location.hash = '#/annotate/yolo-demo';
  await wait(2500);

  const A = () => window.__ann;
  const st = () => ({ i: A().index, sel: A().selected, n: A().boxes.length });
  const cv = document.getElementById('ann-canvas');
  const R = () => cv.getBoundingClientRect();
  const fire = (type, fx, fy) => { const r = R(); cv.dispatchEvent(new MouseEvent(type, {
    clientX: r.left + fx * r.width, clientY: r.top + fy * r.height, bubbles: true, button: 0 })); };
  const dbl = (fx, fy) => { const r = R(); cv.dispatchEvent(new MouseEvent('dblclick', {
    clientX: r.left + fx * r.width, clientY: r.top + fy * r.height, bubbles: true, button: 0 })); };
  const key = (k, o = {}) => document.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, ...o }));
  const out = { start: st() };

  // 画框
  fire('mousedown', 0.05, 0.70); fire('mousemove', 0.17, 0.88); fire('mouseup', 0.17, 0.88);
  await wait(200);
  out.afterDraw = st();

  // 撤销 / 重做
  key('z', { ctrlKey: true }); await wait(200);
  out.afterUndo = st();
  out.undoDisabled = document.getElementById('ann-undo').disabled;
  key('Z', { ctrlKey: true, shiftKey: true }); await wait(200);
  out.afterRedo = st();
  out.redoDisabled = document.getElementById('ann-redo').disabled;

  // 选中倒数第二个框，方向键微调
  const rows0 = document.querySelectorAll('.ann-box-row');
  rows0[rows0.length - 2].click();
  await wait(150);
  const before = { ...A().boxes[rows0.length - 2] };
  key('ArrowRight', { shiftKey: true }); await wait(180);
  key('ArrowDown'); await wait(180);
  const after = { ...A().boxes[A().selected] };
  const r1 = R();
  out.nudge = {
    dcx: +((after.cx - before.cx) * r1.width).toFixed(2),
    dcy: +((after.cy - before.cy) * r1.height).toFixed(2),
    n: A().boxes.length, sel: A().selected, index: A().index
  };

  // Ctrl+D / Ctrl+C / Ctrl+V
  key('d', { ctrlKey: true }); await wait(220);
  out.afterDup = st();
  key('c', { ctrlKey: true }); await wait(90);
  key('v', { ctrlKey: true }); await wait(220);
  out.afterPaste = st();

  // 双击最后一个框 -> 类别选择
  const b = A().boxes[A().boxes.length - 1];
  dbl(b.cx, b.cy); await wait(500);
  out.picker = document.querySelectorAll('.ann-pick').length;
  const picks = document.querySelectorAll('.ann-pick');
  if (picks.length > 1) { picks[1].click(); await wait(700); }
  out.classChanged = A().boxes[A().boxes.length - 1].cls;

  // 保存并落盘校验
  key('s', { ctrlKey: true }); await wait(900);
  out.saveState = (document.getElementById('ann-save') || {}).innerText;
  const saved = await fetch('/api/projects/__PID__/datasets/yolo-demo/labels/blade-1.jpg').then((r) => r.json());
  out.savedBoxes = saved.boxes.length;
  out.savedLastCls = saved.boxes[saved.boxes.length - 1].cls;

  // A/D 切图
  const idx = () => document.querySelector('.ann-thumb.on .idx').innerText;
  out.idxStart = idx();
  key('d'); await wait(1500); out.idxAfterD = idx();
  key('a'); await wait(1500); out.idxAfterA = idx();

  // 撤销回到画框前（验证跨操作撤销链）
  out.historyLen = A().history.length;
  key('h'); await wait(400);
  out.helpRows = document.querySelectorAll('.ann-help tr').length;
  const close = document.querySelector('#modal [data-action="modal-close"]');
  if (close) close.click();
  await wait(200);

  // 缩放
  key('0', { ctrlKey: true }); await wait(200);
  const z0 = (document.getElementById('ann-zoom-label') || {}).innerText;
  document.querySelector('[data-action="ann-zoom"][data-delta="0.15"]').click();
  await wait(300);
  out.zoom = { base: z0, plus: (document.getElementById('ann-zoom-label') || {}).innerText };

  return out;
})()
