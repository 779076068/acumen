"""运行列表里的关键指标：用来横向比对多次训练。"""

from __future__ import annotations

from visionagent.server.state import ServerState


def _key_metrics(steps):
    """直接测未绑定实例的方法（不依赖完整 ServerState）。"""
    return ServerState._key_metrics(None, steps)


def test_key_metrics_picks_map50():
    steps = [{"metrics": {"mAP50": 0.83168719, "mAP50_95": 0.615813, "precision": 0.85}}]
    out = _key_metrics(steps)
    assert out == {"mAP50": 0.8317, "mAP50_95": 0.6158}


def test_key_metrics_first_step_wins():
    steps = [{"metrics": {"mAP50": 0.5}}, {"metrics": {"mAP50": 0.9}}]
    assert _key_metrics(steps)["mAP50"] == 0.5


def test_key_metrics_skips_zero_and_garbage():
    steps = [{"metrics": {"mAP50": 0}}, {"metrics": {"mAP50": "abc"}},
             {"metrics": {"mAP50": None}}, {"metrics": "not-a-dict"}]
    assert _key_metrics(steps) == {}


def test_key_metrics_empty():
    assert _key_metrics([]) == {}
