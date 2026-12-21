"""Frame boundaries matter even when the concatenated bytes are identical."""
import queue
import threading
from types import SimpleNamespace

import pytest

from serving import binproto, gpu, hostpath


@pytest.mark.parametrize("proto", [1, 2, 3])
@pytest.mark.parametrize("use_rust", [False, True])
def test_writer_preserves_frame_order_and_streaming(monkeypatch, proto, use_rust):
    hp = pytest.importorskip("s3_hostpath") if use_rust else None
    monkeypatch.setattr(gpu, "_HOSTPATH", [hp])
    sent = []
    conn = SimpleNamespace(
        out=queue.SimpleQueue(), lock=threading.Lock(), proto=proto,
        sock=SimpleNamespace(sendall=sent.append),
    )
    a = ("search", 1, "error", 400, {"error": "invalid"})
    b = ("search", 2, "ok", {"hits": {"total": 0, "hits": []}}, ("seg", 3), 0.125)
    conn.out.put(("multi", [a, b]))
    conn.out.put(b)
    conn.out.put(None)
    gpu._BinConn._writer(conn)
    if proto == 3:
        assert sent == [binproto.batch4([a, b]), binproto.batch4([b])]
    else:
        first, second = [hostpath.reply_frame(m, proto) for m in (a, b)]
        assert sent == ([first + second, second] if proto == 1 else [first, second, second])
