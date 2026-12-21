from collections import Counter

import pandas as pd

from colab.sira import candidates, ground, inputs, key
from referee import loader


def test_grounding():
    assert candidates("shoes, sneakers, clogs, hats", "shoe", Counter(sneaker=2, hat=3), 2, True) == "sneakers"
    assert candidates("shoes, sneakers, clogs, hats", "shoe", Counter(sneaker=2, hat=3), 2, False) == "sneakers clogs"


def test_ground_again_after_document_enrichment():
    products = pd.DataFrame([["a", "cup", "", "", "", ""], ["b", "plate", "", "", "", ""]],
                            columns=loader.PRODUCT_COLS)
    ds = loader.Dataset("tiny", products, {}, pd.DataFrame({"query": ["glass"]}), pd.DataFrame({"query": []}))
    cache = {key("llm", "v", kind, text): {"raw": "mug, kitchen" if ident != "b" else "kitchen"}
             for kind, ident, text in inputs(ds)}
    aliases, queries, _ = ground(ds, cache, "llm", "v", .5)
    assert aliases == ["mug", ""]
    assert queries == [{"glass": ""}, {"glass": "mug"}]
