"""Small CPU checks of generation, prompt routing and resume. Requires BM25X and SIRA."""

import json
import sys
from types import SimpleNamespace
import pytest

pytest.importorskip("bm25x")
from colab import reproduce as r


def test_resume(tmp_path, monkeypatch):
    folder = tmp_path / "scripts/configs/enrich/prompts"
    folder.mkdir(parents=True)
    for k in ("doc", "query"):
        (folder / f"{k}_v06.txt").write_text("n={max_n} {doc_text}")
    (tmp_path / "fiqa-base.json").write_text('{"max_n":1}')
    monkeypatch.setattr(r, "OUT", tmp_path)
    monkeypatch.setenv("SIRA_REF", str(tmp_path))
    monkeypatch.setenv("SIRA_PROMPTS", "default")
    jobs = [("doc", "1", "money"), ("query", "1", "dollar")]
    monkeypatch.setattr(r, "work", lambda _: jobs)
    seen = []

    class Dummy:
        def __init__(self, **kw):
            assert kw["model"] == r.MODEL

        def chat(self, messages, **kw):
            assert not kw["chat_template_kwargs"]["enable_thinking"]
            seen.extend(m[0]["content"] for m in messages)
            answer = SimpleNamespace(text='{"keywords":["currency"]}', finish_reason="stop", token_ids=[1])
            return [SimpleNamespace(outputs=[answer], prompt_token_ids=[2]) for _ in messages]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Dummy, SamplingParams=dict))
    r.generate(["fiqa"])
    path = tmp_path / "fiqa.jsonl"
    with path.open("a") as f:
        f.write('{"partial"')
    r.generate(["fiqa"])
    assert seen == ["n=1 money", "n=4 dollar"]
    assert [json.loads(x)["terms"] for x in path.read_text().splitlines()] == [["currency"]] * 2
    jobs[0] = ("doc", "1", "new")
    with pytest.raises(ValueError, match="Checkpoint changed"):
        r.generate(["fiqa"])
