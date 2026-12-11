"""启动后自检：健康、登录、各主要接口、标注数据集状态。"""

import re
from pathlib import Path

import httpx

BASE = "http://127.0.0.1:8771"
ROOT = Path(__file__).resolve().parents[1]
pwd = re.search(r"密码：(.+)", (ROOT / "config" / "initial_admin_password.txt").read_text(encoding="utf-8")).group(1).strip()

with httpx.Client(timeout=30) as c:
    h = c.get(f"{BASE}/api/health").json()
    print(f"[health] v{h['version']} · {h['skills']} skills · {h['workflows']} workflows · uptime {h['uptime_s']:.0f}s")

    anon = c.get(f"{BASE}/api/projects")
    print(f"[auth] 未登录访问项目 -> HTTP {anon.status_code}（应为 401）")

    c.post(f"{BASE}/api/auth/login", json={"username": "admin", "password": pwd}).raise_for_status()
    me = c.get(f"{BASE}/api/auth/me").json()
    print(f"[login] {me['user']['username']} / {me['user']['role']}")

    projects = c.get(f"{BASE}/api/projects").json()["projects"]
    print(f"[projects] {len(projects)} 个：" + "、".join(p["name"] for p in projects))

    for p in projects:
        detail = c.get(f"{BASE}/api/projects/{p['id']}").json()
        ds = detail["assets"]["datasets"]
        print(f"  · {p['name']}（{p['id']}）数据集 {len(ds)} 个，模型 {len(detail['assets']['models'])} 个，运行 {detail['run_count']} 次")
        for d in ds:
            info = c.get(f"{BASE}/api/projects/{p['id']}/datasets/{d['name']}").json()
            print(f"      - {d['name']}: {info['images']} 图 / {info['labeled']} 已标注 / {info['boxes']} 框 / {len(info['classes'])} 类")

    wf = c.get(f"{BASE}/api/workflows").json()["workflows"]
    print(f"[workflows] {len(wf)} 个，全部有效: {all(w['valid'] for w in wf)}")
    print(f"[runs] 最近 {len(c.get(f'{BASE}/api/runs?limit=3').json()['runs'])} 条记录")
    print(f"[providers] 默认 {c.get(f'{BASE}/api/providers').json()['default']}")

print("\n服务已就绪：http://127.0.0.1:8771")
