"""Metrics probe auth + gauge-dialect support (2026-12-13).

Covers the key-file Bearer auth in adapter.make_metrics_fetcher (present,
default, missing, empty, unreadable, rotated-between-fetches, off-target
URLs) and the seppia /v1/stats JSON gauge (parse_seppia_stats + per-URL
style routing in MetricsProbe + config parsing).
"""
import json
import time

import adapter
from config import Target, load_config
from metrics import MetricsProbe, parse_seppia_stats


# -- fetcher auth ------------------------------------------------------------

class _FakeResp:
    def __init__(self, body=b"ok"):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


def _capture_urlopen(monkeypatch, sink):
    def fake_urlopen(req, timeout=None):
        sink.append((req.full_url, req.headers.get("Authorization"), timeout))
        return _FakeResp()

    monkeypatch.setattr(adapter, "urlopen", fake_urlopen)


def _target(url, **kw):
    return Target("t", 100, 100, ["http://x.test:1"], url, "", **kw)


def test_fetcher_attaches_bearer_from_target_key_file(tmp_path, monkeypatch):
    key = tmp_path / "k.key"
    key.write_text("  secret-key-value\n")
    seen = []
    _capture_urlopen(monkeypatch, seen)
    fetch = adapter.make_metrics_fetcher(
        {"t": _target("http://m.test/metrics", metrics_key_file=str(key))})
    assert fetch("http://m.test/metrics") == "ok"
    assert seen == [("http://m.test/metrics", "Bearer secret-key-value", 5.0)]


def test_fetcher_default_key_file_when_target_has_none(tmp_path, monkeypatch):
    default = tmp_path / "default.key"
    default.write_text("dv\n")
    monkeypatch.setattr(adapter, "DEFAULT_METRICS_KEY_FILE", default)
    seen = []
    _capture_urlopen(monkeypatch, seen)
    fetch = adapter.make_metrics_fetcher({"t": _target("http://m.test/metrics")})
    fetch("http://m.test/metrics")
    assert seen[0][1] == "Bearer dv"


def test_fetcher_missing_key_file_means_no_header(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter, "DEFAULT_METRICS_KEY_FILE", tmp_path / "missing.key")
    seen = []
    _capture_urlopen(monkeypatch, seen)
    fetch = adapter.make_metrics_fetcher({"t": _target("http://m.test/metrics")})
    fetch("http://m.test/metrics")
    assert seen[0][1] is None


def test_fetcher_empty_key_file_means_no_header(tmp_path, monkeypatch):
    key = tmp_path / "k.key"
    key.write_text("   \n")
    seen = []
    _capture_urlopen(monkeypatch, seen)
    fetch = adapter.make_metrics_fetcher(
        {"t": _target("http://m.test/metrics", metrics_key_file=str(key))})
    fetch("http://m.test/metrics")
    assert seen[0][1] is None


def test_fetcher_unreadable_key_file_means_no_header_and_no_raise(tmp_path, monkeypatch):
    # a directory is unreadable as text for every uid (root included)
    seen = []
    _capture_urlopen(monkeypatch, seen)
    fetch = adapter.make_metrics_fetcher(
        {"t": _target("http://m.test/metrics", metrics_key_file=str(tmp_path))})
    assert fetch("http://m.test/metrics") == "ok"
    assert seen[0][1] is None


def test_fetcher_rereads_key_each_fetch(tmp_path, monkeypatch):
    # rotation lands without a gateway restart
    key = tmp_path / "k.key"
    key.write_text("k1\n")
    seen = []
    _capture_urlopen(monkeypatch, seen)
    fetch = adapter.make_metrics_fetcher(
        {"t": _target("http://m.test/metrics", metrics_key_file=str(key))})
    url = "http://m.test/metrics"
    fetch(url)
    key.write_text("k2\n")
    fetch(url)
    assert [s[1] for s in seen] == ["Bearer k1", "Bearer k2"]


def test_fetcher_url_outside_targets_stays_bare(monkeypatch):
    seen = []
    _capture_urlopen(monkeypatch, seen)
    fetch = adapter.make_metrics_fetcher({})
    fetch("http://elsewhere.test/metrics")
    assert seen[0][1] is None


# -- seppia gauge parsing ------------------------------------------------------

def test_seppia_stats_parses_kv_ratio():
    body = json.dumps({"kv": {"format": "seal2", "bytes": 3229614080,
                              "used_tokens": 524288, "max_tokens": 1048576}})
    assert parse_seppia_stats(body) == 0.5


def test_seppia_stats_clamps_above_one():
    body = json.dumps({"kv": {"used_tokens": 30, "max_tokens": 10}})
    assert parse_seppia_stats(body) == 1.0


def test_seppia_stats_rejects_bad_shapes():
    assert parse_seppia_stats(json.dumps(
        {"kv": {"used_tokens": 1, "max_tokens": 0}})) is None
    assert parse_seppia_stats(json.dumps({"kv": {"used_tokens": 1}})) is None
    assert parse_seppia_stats(json.dumps({"kv": {}})) is None
    assert parse_seppia_stats(json.dumps({"other": 1})) is None
    assert parse_seppia_stats(json.dumps([])) is None
    assert parse_seppia_stats("not json") is None
    assert parse_seppia_stats("") is None


def test_seppia_stats_rejects_bools_and_strings():
    assert parse_seppia_stats(json.dumps(
        {"kv": {"used_tokens": True, "max_tokens": 10}})) is None
    assert parse_seppia_stats(json.dumps(
        {"kv": {"used_tokens": "5", "max_tokens": 10}})) is None


# -- probe style routing -------------------------------------------------------

def test_probe_routes_style_per_url():
    # "v" carries no metrics_style -> the default prometheus path must still work
    bodies = {
        "http://v.test/metrics":
            'vllm:gpu_cache_usage_perc{api_server="0"} 0.25\n',
        "http://s.test/v1/stats":
            json.dumps({"kv": {"used_tokens": 3, "max_tokens": 4}}),
    }
    p = MetricsProbe(lambda u: bodies[u], lambda: 0.0, authoritative=False,
                     poll_interval=0.02)
    p.start({
        "v": Target("v", 100, 100, ["http://v.test:1"], "http://v.test/metrics"),
        "s": Target("s", 100, 100, ["http://s.test:1"], "http://s.test/v1/stats",
                    "", metrics_style="seppia"),
    })
    deadline = time.time() + 5.0
    while time.time() < deadline and (
            p.cache_usage("http://v.test/metrics") is None
            or p.cache_usage("http://s.test/v1/stats") is None):
        time.sleep(0.01)
    p.stop()
    assert p.cache_usage("http://v.test/metrics") == 0.25
    assert p.cache_usage("http://s.test/v1/stats") == 0.75


# -- config parsing ------------------------------------------------------------

def test_config_parses_metrics_style_and_key_file():
    settings = {"targets": {
        "ok": {"max_model_len": 100, "kv_budget": 90, "base_urls": ["http://a"],
               "metrics_url": "http://a/metrics", "metrics_style": "seppia",
               "metrics_key_file": "/tmp/k.key"},
        "bad_style": {"max_model_len": 100, "kv_budget": 90,
                      "base_urls": ["http://b"], "metrics_style": "quantum"},
        "bad_key": {"max_model_len": 100, "kv_budget": 90,
                    "base_urls": ["http://c"], "metrics_key_file": 7},
    }}
    cfg = load_config(lambda k, d=None: settings.get(k, d))
    t = cfg.targets["ok"]
    assert (t.metrics_style, t.metrics_key_file) == ("seppia", "/tmp/k.key")
    # a bad dialect warns and keeps the target on the default
    assert cfg.targets["bad_style"].metrics_style == "prometheus"
    assert any("metrics_style" in w for w in cfg.warnings)
    # a bad key-file type skips the target (same as other invalid fields)
    assert "bad_key" not in cfg.targets
    assert any("metrics_key_file" in w for w in cfg.warnings)


def test_config_defaults_keep_old_specs_working():
    settings = {"targets": {"old": {"max_model_len": 100, "kv_budget": 90,
                                    "base_urls": ["http://a"],
                                    "metrics_url": "http://a/metrics"}}}
    cfg = load_config(lambda k, d=None: settings.get(k, d))
    t = cfg.targets["old"]
    assert (t.metrics_key_file, t.metrics_style) == ("", "prometheus")
    assert cfg.warnings == []
