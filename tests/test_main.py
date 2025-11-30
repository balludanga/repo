import tempfile
import os
import hashlib

import pytest

from backend.app import main


def test_parse_gguf_n_ctx_ascii_prefix(tmp_path):
    # Create a fake gguf-like file containing an ASCII metadata line
    p = tmp_path / "fake.gguf"
    data = b"\x00\x01somebinary\nllama.context_length=8192\nmore" 
    p.write_bytes(data)

    val = main.parse_gguf_n_ctx(str(p))
    assert val == 8192, f"expected 8192, got {val}"


def test_truncate_and_estimate_tokens():
    # Large text -> truncated should reduce estimated tokens
    text = ("word " * 1000).strip()
    before = main.estimate_tokens(text)
    assert before >= 1000 // 2

    truncated = main.truncate_text_by_tokens(text, 50)
    after = main.estimate_tokens(truncated)
    assert after <= 50


def test_embed_text_cache_hit():
    # Ensure embed_text returns cached value when present
    txt = "__cached_embedding_test__"
    key = hashlib.sha256(txt.encode('utf-8')).hexdigest()
    # Prepare a sentinel embedding (simple list) and insert into cache
    sentinel = [0.123, 0.456, 0.789]
    with main._EMB_CACHE_LOCK:
        main._EMB_CACHE[key] = sentinel

    out = main.embed_text(txt)
    # embed_text should return the cached sentinel (list or numpy array)
    if hasattr(out, 'tolist'):
        out_list = out.tolist()
    else:
        out_list = out

    assert isinstance(out_list, list)
    assert out_list == sentinel
