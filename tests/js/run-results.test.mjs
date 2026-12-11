/** 运行结果面板：只做纯函数，方便在 node 里测。 */

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { collectGateAlerts, collectMetrics, collectPlots, renderRunCompare, renderRunResults, stepCard } from '../../src/visionagent/server/static/run-results.js';

const escape = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

test('collectMetrics 合并多步指标并格式化', () => {
  const run = {
    steps: [
      { id: 'train', metrics: { mAP50: 0.8234, mAP50_95: 0.5112, epochs: 50, duration_s: 125.4 } },
      { id: 'eval', metrics: { mAP50: 0.9, precision: 0.871, recall: 0.79, f1: 0.828 } },
    ],
  };
  const list = collectMetrics(run);
  const byKey = Object.fromEntries(list.map((m) => [m.key, m]));

  assert.equal(byKey.mAP50.text, '0.8234', '同名指标取第一个出现值，避免步与步之间来回跳');
  assert.equal(byKey.epochs.text, '50');
  assert.equal(byKey.duration_s.text, '2m05s');
  assert.equal(byKey.precision.text, '0.871');
});

test('collectMetrics 跳过非数字与零值噪音', () => {
  const run = { steps: [{ id: 's', metrics: { mAP50: 0, precision: 0, mock: 1, weird: 'abc' } }] };
  const keys = collectMetrics(run).map((m) => m.key);
  assert.ok(keys.includes('mAP50'), 'mAP50=0 也要显示，那是真实结果');
  assert.ok(!keys.includes('precision'), '其它指标为 0 视为没测，不占位');
  assert.ok(!keys.includes('mock'));
});

test('collectMetrics 空运行返回空数组', () => {
  assert.deepEqual(collectMetrics({}), []);
  assert.deepEqual(collectMetrics(null), []);
});

test('collectPlots 只收可显示的图并按结论优先排序', () => {
  const artifacts = [
    { is_image: true, exists: true, url: '/a.png', path: 'steps/x/pr_curve.png', kind: 'image', meta: { label: 'PR 曲线' } },
    { is_image: true, exists: true, url: '/b.png', path: 'steps/x/training_curves.png', kind: 'image', meta: { label: '训练曲线' } },
    { is_image: true, exists: true, url: '/c.png', path: 'steps/x/confusion_matrix.png', kind: 'image', meta: { label: '混淆矩阵' } },
    { is_image: false, exists: true, url: '/d.txt', path: 'steps/x/log.txt', meta: {} },
    { is_image: true, exists: false, url: '/e.png', path: 'steps/x/gone.png', kind: 'image', meta: { label: '缺失' } },
  ];
  const plots = collectPlots(artifacts);
  assert.deepEqual(plots.map((p) => p.label), ['训练曲线', '混淆矩阵', 'PR 曲线']);
  assert.ok(!plots.some((p) => p.label === '缺失'), '文件不存在的图不该出现');
});

test('renderRunResults 没有数据时给出说明', () => {
  const html = renderRunResults({ steps: [] }, [], escape);
  assert.match(html, /还没有可展示的结果/);
});

test('renderRunResults 渲染指标与图表', () => {
  const run = { steps: [{ id: 'train', metrics: { mAP50: 0.8123 }, status: 'succeeded' }] };
  const artifacts = [
    { is_image: true, exists: true, url: '/p.png', download_url: '/p.png?download=1',
      path: 'steps/t/training_curves.png', kind: 'image', meta: { label: '训练曲线' } },
  ];
  const html = renderRunResults(run, artifacts, escape);

  assert.match(html, /0\.8123/);
  assert.match(html, /mAP50/);
  assert.match(html, /训练曲线/);
  assert.match(html, /data-action="preview"/, '图能点开大图');
  assert.match(html, /download=1/, '有下载链接');
});

test('renderRunResults 对失败步骤给出警告', () => {
  const run = {
    steps: [
      { id: 'train', name: '训练', status: 'succeeded', metrics: { mAP50: 0.5 } },
      { id: 'eval', name: '评估', status: 'failed' },
    ],
  };
  const html = renderRunResults(run, [], escape);
  assert.match(html, /失败/);
  assert.match(html, /评估/);
});

test('renderRunResults 转义类别名等外部文本', () => {
  const artifacts = [
    { is_image: true, exists: true, url: '/x.png', path: 'a.png', kind: 'image', meta: { label: '<img onerror=1>' } },
  ];
  const html = renderRunResults({ steps: [] }, artifacts, escape);
  assert.ok(!html.includes('<img onerror=1>'), '不能把产物名当 HTML 插入');
  assert.match(html, /&lt;img onerror=1&gt;/);
});

test('renderRunResults 把每一步的详情都摊开', () => {
  const run = {
    steps: [
      { id: 'split', name: '划分数据集', skill: 'dataset.split', status: 'succeeded',
        duration_s: 0.4, metrics: { train: 155, val: 39, test: 0, boxes: 214 },
        message: 'train=155 / val=39 / test=0', warnings: ['10 张图片没有标签'] },
      { id: 'train', name: 'YOLO 训练', skill: 'train.yolo', status: 'succeeded',
        duration_s: 51.3, metrics: { mAP50: 0.00006, epochs: 1 } },
    ],
  };
  const artifacts = [
    { step_id: 'split', kind: 'json', path: 'steps/split/out/split.json', size: 37273,
      exists: true, download_url: '/d/split.json' },
    { step_id: 'train', kind: 'model', path: 'steps/train/out/best.pt', size: 20265349,
      exists: true, download_url: '/d/best.pt' },
  ];
  const html = renderRunResults(run, artifacts, escape);

  assert.match(html, /各步骤结果/);
  assert.match(html, /划分数据集/);
  assert.match(html, /155/, 'split 的训练集数量要显示');
  assert.match(html, /214/, '标注框数量要显示');
  assert.match(html, /split\.json/, '这一步的产物要列出来');
  assert.match(html, /best\.pt/);
  assert.match(html, /36\.4 KB/, '产物大小要可读');
  assert.match(html, /10 张图片没有标签/, '步骤警告要显示');
  assert.match(html, /YOLO 训练/);
});

test('步骤卡片只列自己的产物', () => {
  const step = { id: 'split', name: '划分', status: 'succeeded', metrics: {} };
  const artifacts = [
    { step_id: 'split', kind: 'json', path: 'a/split.json', size: 10, exists: true },
    { step_id: 'train', kind: 'model', path: 'b/best.pt', size: 20, exists: true },
  ];
  const html = stepCard(step, artifacts, escape);
  assert.match(html, /split\.json/);
  assert.ok(!html.includes('best.pt'), '不能把别的步骤产物算进来');
});

test('失败的步骤会把错误写出来', () => {
  const step = {
    id: 'train', name: 'YOLO 训练', status: 'failed', metrics: {},
    error: 'RuntimeError: Dataset error\nimages not found',
  };
  const html = stepCard(step, [], escape);
  assert.match(html, /失败/);
  assert.match(html, /images not found/);
});

test('门禁未通过时结果页顶一条红色横幅', () => {
  const run = {
    steps: [
      { id: 'evaluate', name: '检测评估', status: 'succeeded',
        metrics: { mAP50: 0.42 },
        warnings: ['⚠ 质量门禁未通过：mAP50 0.4200 低于合格线 0.50（差 0.0800）'] },
    ],
  };
  const html = renderRunResults(run, [], escape);
  assert.match(html, /gate-alert/);
  assert.match(html, /质量门禁未通过/);
  assert.match(html, /低于合格线/);
  assert.match(html, /检测评估/, '要标出是哪一步没达标');
});

test('没有门禁警告就不出现横幅', () => {
  const run = { steps: [{ id: 'evaluate', status: 'succeeded', metrics: { mAP50: 0.8 }, warnings: [] }] };
  assert.ok(!renderRunResults(run, [], escape).includes('gate-alert'));
});

test('cached 步骤显示中文「复用缓存」且支持双运行对比', () => {
  const runA = {
    run_id: 'r-a', workflow: 'train-from-labels', params: { epochs: 10, conf: 0.25 },
    steps: [
      { id: 'scan', name: '扫描', status: 'cached', duration_s: 0.2, metrics: {} },
      { id: 'eval', name: '评估', status: 'succeeded', duration_s: 3.0, metrics: { mAP50: 0.72 } },
    ],
  };
  const runB = {
    run_id: 'r-b', workflow: 'train-from-labels', params: { epochs: 20, conf: 0.25 },
    steps: [
      { id: 'scan', name: '扫描', status: 'succeeded', duration_s: 0.4, metrics: {} },
      { id: 'eval', name: '评估', status: 'succeeded', duration_s: 2.5, metrics: { mAP50: 0.85 } },
    ],
  };
  const resHtml = renderRunResults(runA, [], escape);
  assert.match(resHtml, /复用缓存/);
  const cmpHtml = renderRunCompare(runA, runB, escape);
  assert.match(cmpHtml, /mAP50/);
  assert.match(cmpHtml, /\+0\.1300/);
  assert.match(cmpHtml, /is-diff/);
});
