/**
 * 验证插件宿主半：apply() 能注册路由，探测 Acumen 的结论是否正确。
 * 不起 DSH，用假 ctx 跑一遍真实探测。
 */
import { apply } from '../dsh-plugin-acumen/index.js';

const registrations = [];
const ctx = {
  logger: { debug() {}, warn() {}, info() {} },
  effect(fn) {
    const disposer = fn();
    registrations.push(disposer);
    return disposer;
  },
  connection: {
    fetch: {
      register(route) {
        registrations.push(route);
        return () => {};
      },
    },
  },
};

apply(ctx, { url: 'http://127.0.0.1:8770', statusRoute: true, probeTimeoutMs: 4000 });

const route = registrations.find((item) => item && item.path === '/api/acumen.status');
if (!route) {
  console.error('没有注册 /api/acumen.status');
  process.exit(1);
}

const response = await route.fetch(new Request('http://localhost/api/acumen.status'));
const payload = await response.json();
console.log('status:', response.status);
console.log('payload:', JSON.stringify(payload));

const ok = payload.ok === true && typeof payload.activeRuns === 'number' && payload.version;
console.log('结论:', ok ? '通过（宿主能探到 Acumen）' : '失败');
process.exit(ok ? 0 : 1);
