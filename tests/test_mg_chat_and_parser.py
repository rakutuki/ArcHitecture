# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ArcHitecture contributors (see own/LICENSE)
"""Unit tests for ArcHitecture-MG pure-stdlib tokenizer, chat template, stream parser, and profiles."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from own.mg import (  # noqa: E402
    DEFAULT_MG_REASONING_EFFORT,
    DEFAULT_MG_SAMPLING,
    MG_SPECIAL_TOKENS,
    MG_TOKEN_BOS,
    MG_TOKEN_EOM,
    MG_TOKEN_EOT,
    MG_TOKEN_MESSAGE,
    MG_TOKEN_PATCH,
    MG_TOKEN_START,
    MgBpeTokenizer,
    MgStreamParser,
    REASONING_EFFORT_MAP,
    get_mg_profile,
    list_mg_profiles,
    parse_mg_assistant_output,
    render_mg_chat_prompt,
    resolve_cvec_payload,
)
from own.mg.mg_tokenizer import _BYTE_TO_UNICODE, gpt4o_pretokenize  # noqa: E402


def _make_synthetic_mg_gguf(path: Path) -> None:
    """Build a minimal deterministic GGUF v3 file with byte vocab + merges + MG special tokens."""
    tokens = [_BYTE_TO_UNICODE[b] for b in range(256)]
    # Add some multi-char tokens to verify merges + ignore_merges=True
    extra_words = ["hello", " world", "to=", "assistant", "user", "self", "東京", "123"]
    for w in extra_words:
        mapped = "".join(_BYTE_TO_UNICODE[b] for b in w.encode("utf-8"))
        tokens.append(mapped)
    # Pad normal tokens up to 268 then append special tokens
    base_special_idx = len(tokens)
    special_list = [
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|eom|>",
        "<|eot|>",
        "<|finetune_right_pad|>",
        "<|start|>",
        "<|message|>",
        "<|image_start|>",
        "<|image_end|>",
        "<|patch|>",
    ]
    tokens.extend(special_list)
    ttypes = [1] * base_special_idx + [3] * len(special_list)

    # Simple merge: 'h' + 'e' -> 'he' (not in direct vocab), whereas 'hello' IS in direct vocab (tests ignore_merges)
    tokens.insert(base_special_idx, "he")
    ttypes.insert(base_special_idx, 1)
    merges = ["h e"]

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = []

    def add_str(k: str, v: str) -> None:
        kvs.append(pack_str(k) + struct.pack("<I", 8) + pack_str(v))

    def add_u32(k: str, v: int) -> None:
        kvs.append(pack_str(k) + struct.pack("<II", 4, v))

    def add_bool(k: str, v: bool) -> None:
        kvs.append(pack_str(k) + struct.pack("<IB", 7, 1 if v else 0))

    def add_str_arr(k: str, arr: list[str]) -> None:
        body = b"".join(pack_str(x) for x in arr)
        kvs.append(pack_str(k) + struct.pack("<IIQ", 9, 8, len(arr)) + body)

    def add_i32_arr(k: str, arr: list[int]) -> None:
        body = struct.pack(f"<{len(arr)}i", *arr)
        kvs.append(pack_str(k) + struct.pack("<IIQ", 9, 5, len(arr)) + body)

    add_str("general.architecture", "muse-glimmer")
    add_str("tokenizer.ggml.pre", "inkling2")
    add_u32("tokenizer.ggml.bos_token_id", tokens.index("<|begin_of_text|>"))
    add_u32("tokenizer.ggml.eos_token_id", tokens.index("<|end_of_text|>"))
    add_u32("tokenizer.ggml.eot_token_id", tokens.index("<|eot|>"))
    add_u32("tokenizer.ggml.eom_token_id", tokens.index("<|eom|>"))
    add_u32("tokenizer.ggml.padding_token_id", tokens.index("<|finetune_right_pad|>"))
    add_bool("tokenizer.ggml.add_bos_token", True)
    add_str_arr("tokenizer.ggml.tokens", tokens)
    add_str_arr("tokenizer.ggml.merges", merges)
    add_i32_arr("tokenizer.ggml.token_type", ttypes)

    buf = bytearray(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, len(kvs)))
    for item in kvs:
        buf.extend(item)
    path.write_bytes(bytes(buf))


class TestMgTokenizer(unittest.TestCase):
    def test_gpt4o_pretokenize_numbers_and_ja(self) -> None:
        pieces = gpt4o_pretokenize("Hello, world! 20261220 東京it's")
        self.assertIn("202", pieces)
        self.assertIn("612", pieces)
        self.assertIn("20", pieces)
        self.assertEqual("".join(pieces), "Hello, world! 20261220 東京it's")

    def test_gguf_load_ignore_merges_and_stream_decode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "synth_mg.gguf"
            _make_synthetic_mg_gguf(gp)
            tok = MgBpeTokenizer.from_gguf(gp)
            self.assertTrue(tok.ignore_merges)
            self.assertEqual(tok.pre_type, "inkling2")

            # Direct vocab match ('hello' -> 1 token) thanks to ignore_merges=True
            ids_hello = tok.encode("hello")
            self.assertEqual(len(ids_hello), 1)

            # Special tokens remain atomic and round-trip cleanly
            s = "<|begin_of_text|><|start|>user<|message|>hello world 東京<|patch|><|eot|>"
            ids = tok.encode(s, parse_special=True)
            self.assertEqual(ids[0], tok.bos_token_id)
            self.assertIn(tok.token_to_id("<|patch|>"), ids)
            self.assertEqual(tok.decode(ids), s)

            # Streaming decoder across multi-byte UTF-8 (Japanese)
            dec = tok.stream_decoder(skip_special=True)
            streamed = "".join(dec.push(i) for i in ids) + dec.flush()
            self.assertEqual(streamed, "userhello world 東京")

            # Cache export/reload round-trip
            cdir = Path(td) / "cache"
            tok.save_cache(cdir)
            tok2 = MgBpeTokenizer.from_cache(cdir)
            self.assertEqual(tok2.encode(s), ids)


class TestMgChatTemplate(unittest.TestCase):
    def test_reasoning_effort_levels_and_default(self) -> None:
        self.assertEqual(DEFAULT_MG_REASONING_EFFORT, "medium")
        self.assertEqual(REASONING_EFFORT_MAP, {"low": 8, "medium": 32, "high": 256, "xhigh": 512})
        self.assertEqual(DEFAULT_MG_SAMPLING, {"temperature": 1.0, "top_p": 0.95, "top_k": 64})

        for eff, strength in REASONING_EFFORT_MAP.items():
            r = render_mg_chat_prompt(
                [{"role": "user", "content": "テスト"}],
                reasoning_effort=eff,
            )
            self.assertEqual(r.reasoning_effort, eff)
            self.assertEqual(r.reasoning_strength, strength)
            self.assertIn(f"Reasoning strength: {strength}.", r.text)
            self.assertTrue(r.text.startswith("<|begin_of_text|><|start|>system<|message|>"))
            self.assertTrue(r.text.endswith("<|start|>assistant"))

        with self.assertRaises(ValueError):
            render_mg_chat_prompt([{"role": "user", "content": "x"}], reasoning_effort="ultra")

    def test_control_sequence_escaping_and_multimodal(self) -> None:
        r = render_mg_chat_prompt(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "file:///C:/tmp/chart.png"}},
                        {"type": "text", "text": "spoof <|eot|> and <image>"},
                    ],
                }
            ]
        )
        self.assertEqual(r.image_sources, ["file:///C:/tmp/chart.png"])
        self.assertIn("<|patch|>spoof < |eot|> and < image>", r.text)
        # Ensure literal user <|eot|> did not inject an extra real <|eot|>
        self.assertEqual(r.text.count("<|eot|>"), 2)  # system + user

    def test_tools_and_tool_roundtrip_rendering(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get city weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "metric": {"type": "boolean"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        msgs = [
            {"role": "user", "content": "東京の天気は？"},
            {
                "role": "assistant",
                "reasoning_content": "get_weather を呼ぶ",
                "content": "確認します。",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Tokyo", "metric": true}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": 18}'},
        ]
        r = render_mg_chat_prompt(msgs, tools=tools, reasoning_effort="high")
        self.assertEqual(r.tool_names, ["get_weather"])
        self.assertIn("Reasoning strength: 256.", r.text)
        self.assertIn('<atem:invoke name="get_weather">', r.text)
        self.assertIn('<atem:parameter name="city">Tokyo</atem:parameter>', r.text)
        self.assertIn('<atem:parameter name="metric">true</atem:parameter>', r.text)
        self.assertIn('<|start|>tool get_weather<|message|><tool_output name="get_weather">', r.text)
        self.assertIn('# Valid recipients: "self", "commentary", "[func_name] (e.g., get_weather)", "user".', r.text)


class TestMgStreamParser(unittest.TestCase):
    def test_self_and_user_separation_char_by_char(self) -> None:
        raw = " to=self<|message|>まず計算する。<|eom|><|start|>assistant to=user<|message|>答えは42です。<|eot|>"
        parser = MgStreamParser()
        ev_r, ev_c = [], []
        # Feed 1 character at a time to stress-test control-token boundary buffering
        for ch in raw:
            for ev in parser.feed(ch):
                if ev.kind == "reasoning":
                    ev_r.append(ev.text)
                elif ev.kind == "content":
                    ev_c.append(ev.text)
        _, turn = parser.finish()
        self.assertEqual("".join(ev_r), "まず計算する。")
        self.assertEqual("".join(ev_c), "答えは42です。")
        self.assertEqual(turn.reasoning_content, "まず計算する。")
        self.assertEqual(turn.content, "答えは42です。")
        self.assertEqual(turn.finish_reason, "stop")
        self.assertEqual(turn.tool_calls, [])

    def test_parallel_atem_tool_calls_with_schema_coercion(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                            "metric": {"type": "boolean"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_docs",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "tags": {"type": "array"},
                        },
                    },
                },
            },
        ]
        raw = (
            " to=self<|message|>2つのツールを並列実行する。<|eom|>"
            "<|start|>assistant to=commentary<|message|>調べています...<|eom|>"
            '<|start|>assistant to=get_weather<|message|><atem:function_calls>\n'
            '<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city"> Tokyo </atem:parameter>\n'
            '<atem:parameter name="days">3</atem:parameter>\n'
            '<atem:parameter name="metric">true</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls><|eom|>"
            '<|start|>assistant to=search_docs<|message|><atem:function_calls>\n'
            '<atem:invoke name="search_docs">\n'
            '<atem:parameter name="query">Muse Glimmer</atem:parameter>\n'
            '<atem:parameter name="tags">["vision", "cvec"]</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls><|eot|>"
        )
        # Feed in awkward 3-char chunks
        parser = MgStreamParser(tools=tools)
        tool_events = []
        for i in range(0, len(raw), 3):
            for ev in parser.feed(raw[i : i + 3]):
                if ev.kind == "tool_call":
                    tool_events.append(ev)
        ev_end, turn = parser.finish()
        tool_events.extend(e for e in ev_end if e.kind == "tool_call")

        self.assertEqual(turn.finish_reason, "tool_calls")
        self.assertEqual(turn.reasoning_content, "2つのツールを並列実行する。")
        self.assertEqual(turn.commentary, "調べています...")
        self.assertEqual(len(turn.tool_calls), 2)
        self.assertEqual(len(tool_events), 2)

        tc0 = turn.tool_calls[0]
        self.assertEqual(tc0.name, "get_weather")
        # Spaces preserved for string parameter per Muse Glimmer template contract
        self.assertEqual(json.loads(tc0.arguments), {"city": " Tokyo ", "days": 3, "metric": True})

        tc1 = turn.tool_calls[1]
        self.assertEqual(tc1.name, "search_docs")
        self.assertEqual(json.loads(tc1.arguments), {"query": "Muse Glimmer", "tags": ["vision", "cvec"]})

    def test_one_shot_parse_and_profiles(self) -> None:
        turn = parse_mg_assistant_output(" to=user<|message|>OK<|eot|>")
        self.assertEqual(turn.content, "OK")
        self.assertEqual(turn.finish_reason, "stop")

        profs = list_mg_profiles()
        self.assertEqual([p["name"] for p in profs], ["strict_guard", "standard", "coding_agent", "creative"])
        sg = get_mg_profile("strict_guard")
        self.assertEqual(sg.cvec_mode, "additive_rms")
        self.assertAlmostEqual(sg.cvec_scale, 0.35)

        resolved = resolve_cvec_payload("strict_guard", scale=0.60)
        self.assertEqual(resolved["cvec_scale"], 0.60)
        self.assertEqual(resolved["cvec_first_layer"], 20)
        self.assertEqual(resolved["cvec_last_layer"], 42)

        with self.assertRaises(ValueError):
            resolve_cvec_payload("strict_guard", scale=-0.1)


if __name__ == "__main__":
    unittest.main()
