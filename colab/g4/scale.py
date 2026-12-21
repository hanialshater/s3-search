"""Dense scan microbenchmark. Keep synthetic capacity separate from judged search."""

from .common import *
from colab.g4.retrieve import Hybrid


@torch.inference_mode()
def run():
    _, terms, q, _, groups = dataset()
    keys = groups["replay"]
    small = torch.load(ROOT / "vectors.pt", map_location=DEV, weights_only=True)
    u = torch.load(ROOT / "query.pt", map_location="cpu", weights_only=True)
    queries = torch.stack([u[k] for k in keys]).to(DEV)
    sizes = {
        "quick": [48639, 100000],
        "standard": [48639, 100000, 1000000],
        "full": [48639, 100000, 1000000, 5000000, 10000000],
    }[MODE]
    bank = small
    if MODE == "full":
        from transformers import AutoModel, AutoTokenizer
        from colab.assistant.dense import MODELS

        path, rev, _, prefix = MODELS["denseon"]
        real = (
            loader.load_dataset("esci-us")
            .catalogue.product_title.fillna("")
            .tolist()[:1000000]
        )
        assert len(real) == 1000000
        tok = AutoTokenizer.from_pretrained(path, revision=rev)
        net = (
            AutoModel.from_pretrained(
                path, revision=rev, torch_dtype=torch.bfloat16, reference_compile=False
            )
            .eval()
            .to(DEV)
        )
        blocks = []
        for i in range(0, len(real), 50000):
            file = ROOT / f"us-{i}.pt"
            if not file.exists():
                vv = []
                for j in range(i, i + 50000, 100):
                    t = tok(
                        [prefix + s for s in real[j : j + 100]],
                        padding=True,
                        truncation=True,
                        max_length=64,
                        return_tensors="pt",
                    ).to(DEV)
                    vv.append(
                        torch.nn.functional.normalize(
                            net(**t).last_hidden_state[:, 0].float(), dim=-1
                        )
                        .half()
                        .cpu()
                    )
                torch.save(torch.cat(vv), file.with_suffix(".tmp"))
                file.with_suffix(".tmp").replace(file)
            blocks.append(torch.load(file, map_location="cpu", weights_only=True))
            print("encoded", i + 50000, flush=True)
        bank = torch.cat(blocks).to(DEV)
        del net, blocks
    torch.manual_seed(42)
    for size in sizes:
        src = small if size == len(small) else bank
        if (
            DEV == "cuda"
            and size * src.shape[1] * 2 > torch.cuda.mem_get_info()[0] * 0.75
        ):
            print("Skipped for memory", size)
            continue
        mat = torch.empty((size, src.shape[1]), device=DEV, dtype=torch.float16)
        n = min(len(src), size)
        mat[:n] = src[:n]
        for i in range(n, size, 50000):
            tail = mat[i : i + 50000]
            tail.copy_(
                src[torch.randint(len(src), (len(tail),), device=DEV)]
                + 0.001 * torch.randn_like(tail)
            )
        for batch in (1, 8, 32):

            def search(i):
                idx = (torch.arange(batch, device=DEV) + i) % len(queries)
                return (queries[idx].half() @ mat.T).topk(100)

            for i in range(5):
                search(i)
            ms = [
                timed(lambda: search(i))[1]
                for i in range(30 if MODE == "quick" else 150)
            ]
            row = dict(
                id=f"{size}_{batch}",
                size=size,
                real=n,
                synthetic=size - n,
                batch=batch,
                matrix_MiB=mat.numel() * 2 / 2**20,
                p50_ms=float(np.median(ms)),
                p99_ms=float(np.percentile(ms, 99)),
                qps=float(1000 * batch / np.mean(ms)),
            )
            append("scale", **row)
            print(row, flush=True)
        del mat
    if DEV == "cuda" and hasattr(torch, "float8_e4m3fn"):
        # FP8 storage round-trip only. Do not report BF16 matmul as FP8 compute.
        x = small.to(torch.float8_e4m3fn).float()

        def top(v):
            return (queries @ v.T).topk(100).indices

        a, b = top(small), top(x)
        overlap = (a[:, :, None] == b[:, None, :]).any(2).float().mean().item()
        print("FP8 storage recall against FP32 top100", overlap)
        (ROOT / "fp8.json").write_text(json.dumps(dict(mean_top100_overlap=overlap)))


if __name__ == "__main__":
    run()
