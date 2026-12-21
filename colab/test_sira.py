from collections import Counter

import pandas as pd

from colab.sira import candidates, ground, inputs, key
from referee import loader


def test_grounding():
    assert (
        candidates("shoes, sneakers, clogs, hats", "shoe", Counter(sneaker=2, hat=3), 2, True) == "sneakers"
    )
    assert (
        candidates("shoes, sneakers, clogs, hats", "shoe", Counter(sneaker=2, hat=3), 2, False)
        == "sneakers clogs"
    )


def test_ground_again_after_document_enrichment():
    products = pd.DataFrame(
        [["a", "cup", "", "", "", ""], ["b", "plate", "", "", "", ""]], columns=loader.PRODUCT_COLS
    )
    ds = loader.Dataset("tiny", products, {}, pd.DataFrame({"query": ["glass"]}), pd.DataFrame({"query": []}))
    cache = {
        key("llm", "v", kind, text): {"raw": "mug, kitchen" if ident != "b" else "kitchen"}
        for kind, ident, text in inputs(ds)
    }
    aliases, queries, _ = ground(ds, cache, "llm", "v", 0.5)
    assert aliases == ["mug", ""]
    assert queries == [{"glass": ""}, {"glass": "mug"}]


def test_paired_interval_and_request_isolation():
    from colab.sira_bench import paired, request

    original = {"query": {"multi_match": {"query": "shoe", "fields": ["product_title^1.0"]}}}
    import copy

    def base(text):
        return copy.deepcopy(original)

    assert request(base, "shoe", False, "", 0.3, 0.1) == original
    body = request(base, "shoe", True, "sneaker", 0.3, 0.1)
    first, second = body["query"]["bool"]["should"]
    assert first["multi_match"]["query"] == "shoe"
    assert second["multi_match"]["boost"] == 0.3
    assert second["multi_match"]["fields"][-1] == "search_aliases^0.1"
    a = {1: {"ndcg@10": 0.2}, 2: {"ndcg@10": 0.3}}
    b = {2: {"ndcg@10": 0.4}, 1: {"ndcg@10": 0.3}}
    assert abs(paired(a, b)["low"] - 0.1) < 1e-8
