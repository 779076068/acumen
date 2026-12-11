import { esc, icon, fmtSize } from './ui-kit.js?v=0.9.0';

export function assetCard(asset, kind, { admin }) {
  const dataset = kind === 'dataset';
  const classes = Array.isArray(asset.classes) ? asset.classes : [];
  const classCount = dataset ? (Array.isArray(asset.classes) ? asset.classes.length : asset.classes) : null;
  return `<article class="asset-card ${dataset ? 'dataset' : 'model'}">
    <div class="ac-top">
      <span class="asset-icon">${icon(dataset ? 'database' : 'model')}</span>
      <div class="asset-title"><span class="section-kicker">${dataset ? 'DATASET' : 'MODEL WEIGHTS'}</span><b title="${esc(asset.name)}">${esc(asset.name)}</b></div>
      <span class="badge">${dataset ? 'YOLO' : '权重'}</span>
      ${admin ? `<button type="button" class="btn ghost icon-only tiny danger-ghost" data-action="asset-delete" data-kind="${esc(kind)}" data-name="${esc(asset.name)}" aria-label="删除${dataset ? '数据集' : '模型'}" title="移到回收站">${icon('trash')}</button>` : ''}
    </div>
    <div class="asset-metrics">
      ${dataset && asset.images != null ? `<div><b>${esc(asset.images)}</b><span>图片</span></div>` : ''}
      ${dataset && classCount != null ? `<div><b>${esc(classCount)}</b><span>类别</span></div>` : ''}
      <div><b>${esc(asset.files)}</b><span>文件</span></div>
      <div><b>${esc(fmtSize(asset.size))}</b><span>体积</span></div>
    </div>
    ${classes.length ? `<div class="asset-classes">${classes.slice(0, 6).map((name) => `<span><i></i>${esc(name)}</span>`).join('')}${classes.length > 6 ? `<small>+${classes.length - 6}</small>` : ''}</div>` : ''}
    ${!dataset && asset.workflow ? `<div class="asset-origin" title="产出它的运行：${esc(asset.run_id || '')}"><span>来自工作流</span><code>${esc(asset.workflow)}</code></div>` : ''}
    <button type="button" class="ac-path" data-action="copy" data-text="${esc(asset.path)}" title="复制路径：${esc(asset.path)}"><code>${esc(asset.path)}</code>${icon('copy')}</button>
    <div class="ac-actions">
      ${dataset
        ? `<button type="button" class="btn primary small" data-action="annotate-open" data-name="${esc(asset.name)}">${icon('scan')} ${admin ? '进入标注' : '查看标注'}</button>
           <button type="button" class="btn ghost small" data-action="asset-audit" data-path="${esc(asset.path)}">${icon('report')} 体检</button>
           ${admin ? `<button type="button" class="btn ghost small" data-action="ds-export" data-name="${esc(asset.name)}" title="导出标准 YOLO 训练包">${icon('download')} 训练包</button>
           <button type="button" class="btn ghost small" data-action="ds-edit" data-name="${esc(asset.name)}" title="增删图片、查看历史版本">${icon('workflow')} 版本</button>` : ''}`
        : `<button type="button" class="btn primary small" data-action="model-download" data-name="${esc(asset.name)}" title="下载权重文件（.pt / .onnx）；多文件会打包成 zip">${icon('download')} 下载权重</button>`}
    </div>
  </article>`;
}
