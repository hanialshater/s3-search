import torch
from colab.g4.retrieve import fuse
from colab.assistant.fusion import rrf


def test_fusion():
    for left, right in [
        ([], list(range(100))),
        ([2, 4, 0], [4, 2, 1]),
        (list(range(100)), list(range(50, 150))),
    ]:
        ids, s = fuse(
            torch.tensor(left, dtype=torch.long),
            torch.tensor(right),
            torch.ones(len(left)),
            torch.ones(len(right)),
        )
        assert ids[s.isfinite()].tolist() == rrf(left, right)
        _, z = fuse(
            torch.tensor(left, dtype=torch.long),
            torch.tensor(right),
            torch.ones(len(left)),
            torch.ones(len(right)),
            0.5,
        )
        assert not z.isnan().any()


def test_splits():
    from colab.g4.common import dataset

    _, terms, q, _, groups = dataset()
    keys = sum(groups.values(), [])
    assert len(keys) == len({q[k] for k in keys})
    assert set(keys) & set(terms) == set(groups["replay"])
