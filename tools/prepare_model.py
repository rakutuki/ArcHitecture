# Origin: own (ArcHitecture)
# SPDX-License-Identifier: MIT
"""Download the public model, build the ArcHitecture pack and write config/architec.json.

Standard library only. Layout under --root (default: the repository root):
  data/models/<shard1>.gguf, <shard2>.gguf, mmproj-...-BF16.gguf, mmproj-...-Q8_0.gguf
  data/packs/iq3_s/            (tools/build_pack.py output)
  data/expert-profile.bin      (initial STRP profile)
  config/architec.json

Options: --check-only (diagnose and exit), --skip-download, --no-vision, --write-config-only, --root DIR,
--hf-token TOKEN (or the HF_TOKEN environment variable).
"""
import argparse
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

HF_REPO = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
SHARD1_REL = "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
SHARD2_REL = "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
MMPROJ_REL = "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
SIZES = {SHARD1_REL: 54817524224, SHARD2_REL: 28800138432, MMPROJ_REL: 907543008}
MMPROJ_Q8_NAME = "mmproj-Qwen3.8-Flash-Next-Q8_0.gguf"
GIB = 1 << 30

HERE = os.path.dirname(os.path.abspath(__file__))


def _base(rel):
    return rel.rsplit("/", 1)[-1]


def paths(root):
    m = os.path.join(root, "data", "models")
    return {
        "models": m,
        "shard1": os.path.join(m, _base(SHARD1_REL)),
        "shard2": os.path.join(m, _base(SHARD2_REL)),
        "mmproj_bf16": os.path.join(m, _base(MMPROJ_REL)),
        "mmproj_q8": os.path.join(m, MMPROJ_Q8_NAME),
        "pack": os.path.join(root, "data", "packs", "iq3_s"),
        "profile": os.path.join(root, "data", "expert-profile.bin"),
        "config": os.path.join(root, "config", "architec.json"),
    }


# ---------------------------------------------------------------- download
def download(url, dest, expected, token=None, log=print):
    """Resumable download to dest (.part file, Range requests). Skips when dest already has the expected size."""
    if os.path.isfile(dest) and os.path.getsize(dest) == expected:
        log("skip (already complete): %s" % os.path.basename(dest))
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    pos = os.path.getsize(part) if os.path.isfile(part) else 0
    if pos > expected:
        os.remove(part)
        pos = 0
    while pos < expected:
        req = urllib.request.Request(url)
        if pos:
            req.add_header("Range", "bytes=%d-" % pos)
        if token:
            req.add_header("Authorization", "Bearer " + token)
        try:
            resp = urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as e:
            if e.code == 416:
                break
            raise
        if pos and getattr(resp, "status", 206) != 206:  # server ignored Range: restart
            pos = 0
        last = time.time()
        start = time.time()
        got0 = pos
        with resp, open(part, "ab" if pos else "wb") as out:
            while True:
                b = resp.read(1 << 20)
                if not b:
                    break
                out.write(b)
                pos += len(b)
                now = time.time()
                if now - last >= 1.0:
                    rate = (pos - got0) / max(now - start, 1e-6) / 1e6
                    log("\r%s %.1f/%.1f GiB (%.0f%%) %.1f MB/s" % (
                        os.path.basename(dest), pos / GIB, expected / GIB, 100.0 * pos / expected, rate))
                    last = now
        if pos < expected:
            log("connection ended at %d of %d bytes; retrying" % (pos, expected))
            time.sleep(2)
    if os.path.getsize(part) != expected:
        raise RuntimeError("%s: size %d != expected %d" % (dest, os.path.getsize(part), expected))
    os.replace(part, dest)
    log("done: %s" % os.path.basename(dest))


def _present(path, size):
    return os.path.isfile(path) and os.path.getsize(path) == size


def status(root, vision=True):
    p = paths(root)
    items = [("shard1", p["shard1"], SIZES[SHARD1_REL]), ("shard2", p["shard2"], SIZES[SHARD2_REL])]
    if vision:
        items.append(("mmproj_bf16", p["mmproj_bf16"], SIZES[MMPROJ_REL]))
    missing = [(k, path, size) for k, path, size in items if not _present(path, size)]
    return p, items, missing


def space_report(root, missing, vision=True):
    """(free_bytes, download_bytes, total_needed_bytes) for the missing downloads plus the pack expansion."""
    probe = root
    while not os.path.isdir(probe) and os.path.dirname(probe) != probe:
        probe = os.path.dirname(probe)
    free = shutil.disk_usage(probe).free
    dl = sum(s for _, path, s in missing) - sum(
        os.path.getsize(path + ".part") for _, path, s in missing if os.path.isfile(path + ".part"))
    pack = SIZES[SHARD1_REL] + SIZES[SHARD2_REL]  # experts.bin ~ the expert tensors of both shards (upper bound)
    q8 = SIZES[MMPROJ_REL] // 2 if vision else 0
    return free, max(dl, 0), max(dl, 0) + pack + q8


# ---------------------------------------------------------------- config
def find_engine(root):
    for rel in ("bin/architec.exe", "build/architec.exe"):
        if os.path.isfile(os.path.join(root, rel)):
            return rel
    return "build/architec.exe"


def find_vision_engine(root):
    for rel in ("bin/architec-vision.exe", "build/architec-vision.exe"):
        if os.path.isfile(os.path.join(root, rel)):
            return rel
    return "build/architec-vision.exe"


def make_config(root, vision=True):
    rel = lambda p: os.path.relpath(p, root).replace(os.sep, "/")
    p = paths(root)
    cfg = {
        "exe": find_engine(root),
        "cwd": ".",
        "tokenizer": rel(p["pack"]) + "/tokenizer",
        "model_name": "Qwen3.8-Flash-Next-IQ3_S",
        "host": "127.0.0.1",
        "port": 8080,
        "keepwarm": 25,
        "prevent_sleep": False,
        "default_max_tokens": 4096,
        "reasoning_budget_tokens": 0,
        "ready_timeout_s": 900,
        "log": "data/logs/architec.log",
        "args": [
            "--pack", rel(p["pack"]),
            "--native", rel(p["shard1"]),
            "--ple-gguf", rel(p["shard2"]),
            "--expert-profile", rel(p["profile"]),
            "--expert-cache", "auto",
            "--pcie-frac", "0.00",
            "--prefill", "auto",
            "--spec", "4",
            "--max-context", "262144",
            "--kv", "int8",
        ],
        "env": {
            "ZES_ENABLE_SYSMAN": "1",
            "STRATA_SKIP_DEVICE_TUNE": "1",
            "STRATA_ARENA_NO_REGISTER": "1",
            "STRATA_ARENA_LOW_RAM": "keep",
            "STRATA_ARENA_LARGE_PAGES": "0",
            "STRATA_ROUTE_PRIOR": "1.5",
            "STRATA_KVA": "1",
            "STRATA_SERVE_SKIP_CAPTURE": "2",
            "STRATA_ROUTE_TOP10_SKIP": "1",
        },
        "expert_profile_save": "data/expert_profile_learned.bin",
        "expert_profile_save_every": 600,
        "conversation_save": "data/conversations",
        "conversation_save_compress": True,
    }
    if vision:
        cfg["vision"] = {
            "exe": find_vision_engine(root),
            "mmproj": rel(p["mmproj_q8"]),
            "model": rel(p["shard1"]),  # server.py requires vision.model
            "gpu": False,
            "max_tokens": 1024,
            "threads": 8,
            "cache_max": 64,
        }
    return cfg


def write_config(root, vision=True):
    p = paths(root)
    os.makedirs(os.path.dirname(p["config"]), exist_ok=True)
    with open(p["config"], "w", encoding="utf-8", newline="\n") as f:
        json.dump(make_config(root, vision), f, indent=2)
        f.write("\n")
    return p["config"]


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(HERE))
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--write-config-only", action="store_true")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    vision = not a.no_vision

    if a.write_config_only:
        print("wrote", write_config(root, vision))
        return 0

    p, items, missing = status(root, vision)
    free, dl, need = space_report(root, missing, vision)
    print("root: %s" % root)
    for k, path, size in items:
        print("  %-12s %s" % (k, "OK" if _present(path, size) else "MISSING (%.1f GiB)" % (size / GIB)))
    print("  pack         %s" % ("OK" if os.path.isfile(os.path.join(p["pack"], "index.txt")) else "not built"))
    print("free %.1f GiB; download %.1f GiB; download + pack ~ %.1f GiB" % (free / GIB, dl / GIB, need / GIB))
    if a.check_only:
        return 0 if not missing else 1

    if not a.skip_download:
        if free < dl:
            print("ERROR: %.1f GiB free but %.1f GiB must be downloaded" % (free / GIB, dl / GIB), file=sys.stderr)
            return 2
        if free < need:
            print("warning: free space is below the download + pack estimate; the pack step may fail")
        for rel, key in ((SHARD1_REL, "shard1"), (SHARD2_REL, "shard2"), (MMPROJ_REL, "mmproj_bf16")):
            if key == "mmproj_bf16" and not vision:
                continue
            url = "https://huggingface.co/%s/resolve/main/%s" % (HF_REPO, rel)
            download(url, p[key], SIZES[rel], a.hf_token)
    else:
        _, _, missing = status(root, vision)
        if missing:
            print("ERROR: missing: %s" % ", ".join(k for k, _, _ in missing), file=sys.stderr)
            return 2

    sys.path.insert(0, HERE)
    import build_pack
    print("building pack ...")
    print(build_pack.build_pack(p["shard1"], p["shard2"], p["pack"]))
    os.makedirs(os.path.dirname(p["profile"]), exist_ok=True)
    build_pack.write_initial_expert_profile(p["profile"])
    if vision:
        print("converting mmproj ...", build_pack.convert_mmproj_to_q8_0(p["mmproj_bf16"], p["mmproj_q8"]))
    print("wrote", write_config(root, vision))
    return 0


if __name__ == "__main__":
    sys.exit(main())
