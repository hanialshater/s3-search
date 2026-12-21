import json
from collections import Counter
from types import SimpleNamespace

from colab.poc import latency, live


def test_serial(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def post(url, body):
        calls.append(json.loads(body))
        return (b'{"hits":{"hits":[]}}',)

    monkeypatch.setattr(latency.matched.fb, "_post", post)
    monkeypatch.setattr(live, "complete", lambda kind, text: ("boots, boot, chair", 5))
    generate = live.live_query(Counter(boot=1, chair=20), 10)
    fit = [SimpleNamespace(query="shoe", query_id=123)]
    base = lambda q: {"query": {"multi_match": {"query": q, "fields": ["title"]}}}
    latency.measure("test", "", base, fit, True, {"shoe": "sandal"}, 2, generate)
    rows = json.loads((tmp_path / "results/poc/test-doc1-latency.json").read_text())
    assert len(calls) == 5
    assert Counter(r["mode"] for r in rows) == dict(original=2, cached=2, live=1)
    for r in rows:
        assert abs(r["total_ms"] - r["expansion_ms"] - r["search_ms"]) < 1e-8
        assert r["terms"] == dict(live="boots", cached="sandal", original="")[r["mode"]]


def test_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("SIRA_REV", "local-test")
    monkeypatch.setenv("SIRA_DOCS", "1")
    monkeypatch.setattr(live, "CACHE", tmp_path / "p.jsonl")
    monkeypatch.setattr(live.sira, "inputs", lambda ds: [("doc", "p", "red"), ("query", "q", "boots")])
    monkeypatch.setattr(live, "complete", lambda kind, text: ("shoes, sneakers", 4))
    live.proposals(None, {}, {}, True)
    monkeypatch.setattr(live, "complete", None)
    d, q = {}, {}
    live.proposals(None, d, q, True)
    assert d["p"] == q["q"] == ["shoes", "sneakers"]
