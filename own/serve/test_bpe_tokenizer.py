# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Tests for own.serve.bpe_tokenizer using synthetic tokenizer packs."""
import json

import pytest

from own.serve import chat_codec
from own.serve.bpe_tokenizer import BpeTokenizer, _B2U

SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
            "<think>", "</think>", "<tool_call>", "</tool_call>"]
MERGES = [("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"), ("a", "b"), ("b", "c")]


def _vocab_list(merges=MERGES, specials=SPECIALS):
    toks = [_B2U[b] for b in range(256)]
    for a, b in merges:
        if a + b not in toks:
            toks.append(a + b)
    return toks + list(specials)


def _write_pack(d, as_dict=True, merges=MERGES, token_type=True, meta=None, specials=SPECIALS):
    toks = _vocab_list(merges, specials)
    (d / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(toks)} if as_dict else toks), encoding="utf-8")
    (d / "merges.txt").write_text("#version: 0.2\n" + "\n".join("%s %s" % m for m in merges) + "\n", encoding="utf-8")
    if token_type:
        n_base = len(toks) - len(specials)
        (d / "token_type.json").write_text(json.dumps([1] * n_base + [3] * len(specials)), encoding="utf-8")
    if meta is not None:
        (d / "tokenizer.json").write_text(json.dumps(meta), encoding="utf-8")
    return toks


@pytest.mark.parametrize("as_dict", [True, False])
@pytest.mark.parametrize("text", [
    "hello world", "Hello, World! 123", "日本語のテキスト、です。", "emoji 😀🎉 ok", "line1\nline2\r\n\n  indented\t tab",
    "  leading and trailing  ", "", "it's don't I'LL",
])
def test_roundtrip(tmp_path, as_dict, text):
    _write_pack(tmp_path, as_dict=as_dict)
    tok = BpeTokenizer.from_dir(tmp_path)
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert tok.is_fallback is False


def test_merge_applied_hello(tmp_path):
    _write_pack(tmp_path)
    tok = BpeTokenizer.from_dir(tmp_path)
    ids = tok.encode("hello")
    assert ids == [tok.vocab["hello"]]


def test_merge_rank_priority(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _write_pack(a, merges=[("a", "b"), ("b", "c")])
    _write_pack(b, merges=[("b", "c"), ("a", "b")])
    ta, tb = BpeTokenizer.from_dir(a), BpeTokenizer.from_dir(b)
    assert [ta.id_to_token[i] for i in ta.encode("abc")] == ["ab", "c"]
    assert [tb.id_to_token[i] for i in tb.encode("abc")] == ["a", "bc"]


def test_ignore_merges_whole_word(tmp_path):
    _write_pack(tmp_path, merges=[("a", "b"), ("ab", "c")], meta={"ignore_merges": True})
    tok = BpeTokenizer.from_dir(tmp_path)
    assert tok.encode("abc") == [tok.vocab["abc"]]


def test_special_tokens_parse(tmp_path):
    _write_pack(tmp_path)
    tok = BpeTokenizer.from_dir(tmp_path)
    for s in ("<|im_start|>", "<think>", "<tool_call>", "<|vision_start|>"):
        assert tok.encode(s, parse_special=True) == [tok.vocab[s]]
        plain = tok.encode(s, parse_special=False)
        assert len(plain) > 1 and tok.vocab[s] not in plain
        assert tok.decode(plain) == s
    text = "<|im_start|>user\nhi<|im_end|>"
    ids = tok.encode(text)
    assert ids[0] == tok.vocab["<|im_start|>"] and ids[-1] == tok.vocab["<|im_end|>"]
    assert tok.decode(ids) == text


def test_token_type_marks_user_defined_special(tmp_path):
    toks = _write_pack(tmp_path, token_type=False, specials=SPECIALS + ["<custom>"])
    types = [1] * (len(toks) - 1) + [4]
    (tmp_path / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    tok = BpeTokenizer.from_dir(tmp_path)
    assert tok.encode("<custom>") == [tok.vocab["<custom>"]]
    assert "<custom>" in tok.special_ids


def test_load_tokenizer_returns_bpe(tmp_path):
    meta = {"special_ids": {"tokenizer.ggml.eos_token_id": 0}}
    toks = _write_pack(tmp_path, meta=meta)
    tok = chat_codec.load_tokenizer(tmp_path)
    assert isinstance(tok, BpeTokenizer)
    assert tok.is_fallback is False
    assert tok.eos_ids == sorted({0, toks.index("<|im_end|>"), toks.index("<|endoftext|>")})


def test_load_tokenizer_eos_without_meta(tmp_path):
    toks = _write_pack(tmp_path)
    tok = chat_codec.load_tokenizer(tmp_path)
    assert tok.eos_ids == sorted([toks.index("<|im_end|>"), toks.index("<|endoftext|>")])


def test_load_tokenizer_missing_dir_falls_back(tmp_path):
    for p in (tmp_path / "nope", None):
        tok = chat_codec.load_tokenizer(p)
        assert isinstance(tok, chat_codec.ByteTokenizer)
        assert tok.is_fallback is True
