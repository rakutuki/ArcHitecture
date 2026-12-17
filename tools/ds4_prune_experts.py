# Origin: own (ArcHitecture)
"""Multimodal-safe offline expert pruner for ArcHitecture-X (DeepSeek-V4.1-Flash pack v-DS4).

Prunes L00..L39 routed experts (e.g., 384 -> 320, -16.7%) using empirical text + vision router statistics
collected via `architec-ds4 --dump-router-stats <json>`, while strictly preserving:
  1. DSpark draft model (L40..42, 128 experts) — completely untouched.
  2. Vision & Tool protection floors — top vision-active experts, top `exp_probs_b_vl.bias` experts,
     and optional tool-active experts are protected from pruning before composite importance ranking.
  3. Original ascending expert ID order `e_0 < e_1 < ... < e_{K-1}` per layer.
  4. Strict 3-tensor synchronized slicing in `dense.bin` (4096 B aligned):
       - `blk.{L}.ffn_gate_inp.weight`  [ne0, N] -> [ne0, K]
       - `blk.{L}.exp_probs_b.bias`     [N]      -> [K]
       - `blk.{L}.exp_probs_b_vl.bias`  [N]      -> [K]
     plus synchronized 4096 B-aligned streaming slice of `experts.bin` (`native_experts.txt` v6),
     `model_config.json` (`deepseek41.expert_count = K`), and importance-ranked `expert-profile-init.bin` (STRP v1).
  5. Drive free-space guard (`--min-free-out-gib`, `--min-free-mirror-gib`) and zero modification to source pack.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import time
from pathlib import Path

DS4_ALIGN = 4096
COPY_CHUNK = 16 * 1024 * 1024  # 16 MiB streaming chunk

# GGML tensor block geometries: type_id -> (elems_per_block, bytes_per_block)
_BLOCK_GEOM = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (256, 136), # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
}


def row_bytes_for_type(ttype: int, ne0: int) -> int:
    if ttype not in _BLOCK_GEOM:
        raise ValueError(f"Unsupported GGML type {ttype}")
    be, bb = _BLOCK_GEOM[ttype]
    if ne0 % be != 0:
        raise ValueError(f"ne0={ne0} not divisible by block elems {be} for type {ttype}")
    return (ne0 // be) * bb


def align_up(v: int, a: int = DS4_ALIGN) -> int:
    return (v + a - 1) // a * a


def set_low_impact_priority() -> None:
    if os.name == "nt":
        try:
            h = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(h, 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
        except Exception:
            pass


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
    os.replace(tmp, path)


def parse_index_txt(path: Path) -> tuple[str, list[dict]]:
    """Parse pack index.txt v4 into (header_comment, entries)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].startswith("#"):
        raise ValueError(f"Invalid index.txt header in {path}")
    header = lines[0]
    entries: list[dict] = []
    for ln in lines[1:]:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        name = parts[0]
        ttype = int(parts[1])
        offset = int(parts[2])
        nbytes = int(parts[3])
        ndims = int(parts[4])
        dims = [int(x) for x in parts[5 : 5 + ndims]]
        if len(dims) != ndims:
            raise ValueError(f"Malformed dims in index.txt line: {ln}")
        entries.append({
            "name": name,
            "type": ttype,
            "offset": offset,
            "nbytes": nbytes,
            "dims": dims,
        })
    return header, entries


def parse_native_experts_txt(path: Path) -> tuple[dict, list[dict]]:
    """Parse native_experts.txt v6 into (header_meta, layer_entries)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].startswith("#"):
        raise ValueError(f"Invalid native_experts.txt header in {path}")
    hdr = lines[0]
    m_ne = re.search(r"n_expert\s+(\d+)", hdr)
    m_tot = re.search(r"total\s+(\d+)", hdr)
    m_al = re.search(r"align\s+(\d+)", hdr)
    if not m_ne:
        raise ValueError(f"Missing n_expert in native_experts.txt header: {hdr}")
    meta = {
        "n_expert": int(m_ne.group(1)),
        "total": int(m_tot.group(1)) if m_tot else 0,
        "align": int(m_al.group(1)) if m_al else DS4_ALIGN,
    }
    layers: list[dict] = []
    for ln in lines[1:]:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        layers.append({
            "layer": int(parts[0]),
            "gu_type": int(parts[1]),
            "d_type": int(parts[2]),
            "offset": int(parts[3]),
            "blob_bytes": int(parts[4]),
            "stride_bytes": int(parts[5]),
            "extra_cols": parts[6:],
        })
    layers.sort(key=lambda x: x["layer"])
    meta["n_layers"] = len(layers)
    return meta, layers


def merge_router_stats(paths: list[Path]) -> dict:
    """Load and merge one or more `--dump-router-stats` JSON files."""
    if not paths:
        raise ValueError("At least one router stats JSON is required")
    merged = None
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        nl = int(data["n_layers"])
        ne = int(data["n_expert"])
        if merged is None:
            merged = {
                "n_layers": nl,
                "n_expert": ne,
                "expert_used": int(data.get("expert_used", 6)),
                "text_tokens": int(data.get("text_tokens", 0)),
                "vis_tokens": int(data.get("vis_tokens", 0)),
                "layers": [
                    {
                        "layer": l,
                        "text_counts": [0] * ne,
                        "text_wsum": [0.0] * ne,
                        "vis_counts": [0] * ne,
                        "vis_wsum": [0.0] * ne,
                    }
                    for l in range(nl)
                ],
            }
        else:
            if nl != merged["n_layers"] or ne != merged["n_expert"]:
                raise ValueError(f"Router stats shape mismatch in {p}: ({nl},{ne}) != ({merged['n_layers']},{merged['n_expert']})")
            merged["text_tokens"] += int(data.get("text_tokens", 0))
            merged["vis_tokens"] += int(data.get("vis_tokens", 0))
        for lobj in data["layers"]:
            l = int(lobj["layer"])
            dst = merged["layers"][l]
            tc = lobj["text_counts"]
            tw = lobj["text_wsum"]
            vc = lobj["vis_counts"]
            vw = lobj["vis_wsum"]
            for e in range(ne):
                dst["text_counts"][e] += int(tc[e])
                dst["text_wsum"][e] += float(tw[e])
                dst["vis_counts"][e] += int(vc[e])
                dst["vis_wsum"][e] += float(vw[e])
    assert merged is not None
    return merged


def merge_domain_balanced_router_stats(domain_specs: list[tuple[str, float, list[Path]]]) -> dict:
    """Merge per-domain router stats into a token-count-balanced profile (Phase XT-5).

    `domain_specs` is a list of `(name, weight, paths)`. For each domain `d` the stats files are merged with
    `merge_router_stats`, `tok_d = max(1, text_tokens_d)`, and `weight` is checked positive and normalised to sum 1.
    For every layer `l` and expert `e`:
        balanced_freq[l][e] = sum_d norm_w_d * count_d[l][e] / tok_d
        balanced_wsum[l][e] = sum_d norm_w_d * wsum_d[l][e]  / tok_d
    so a domain with 10x more tokens does not drown a minority domain's hot experts.

    Returns a merged-stats-shaped dict (plain summed `text_counts`/`text_wsum`/`vis_*` for compatibility) plus
    per-layer `balanced_freq` / `balanced_wsum` and `domains`: [{name, weight, text_tokens, layers_text_counts}].
    """
    if not domain_specs:
        raise ValueError("At least one domain spec is required")
    names = [str(s[0]) for s in domain_specs]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate domain names: {names}")
    weights = [float(s[1]) for s in domain_specs]
    if any((not math.isfinite(w)) or w <= 0.0 for w in weights):
        raise ValueError(f"Domain weights must be positive finite numbers: {weights}")
    wsum_all = sum(weights)
    norm_w = [w / wsum_all for w in weights]

    per_domain = [merge_router_stats([Path(p) for p in s[2]]) for s in domain_specs]
    nl = int(per_domain[0]["n_layers"])
    ne = int(per_domain[0]["n_expert"])
    for name, st in zip(names, per_domain):
        if int(st["n_layers"]) != nl or int(st["n_expert"]) != ne:
            raise ValueError(
                f"Domain {name!r} stats shape ({st['n_layers']},{st['n_expert']}) != ({nl},{ne})")

    toks = [max(1, int(st["text_tokens"])) for st in per_domain]
    layers: list[dict] = []
    for l in range(nl):
        bf = [0.0] * ne
        bw = [0.0] * ne
        tc = [0] * ne
        tw = [0.0] * ne
        vc = [0] * ne
        vw = [0.0] * ne
        for d, st in enumerate(per_domain):
            lo = st["layers"][l]
            scale = norm_w[d] / toks[d]
            for e in range(ne):
                c = int(lo["text_counts"][e])
                w = float(lo["text_wsum"][e])
                bf[e] += scale * c
                bw[e] += scale * w
                tc[e] += c
                tw[e] += w
                vc[e] += int(lo["vis_counts"][e])
                vw[e] += float(lo["vis_wsum"][e])
        layers.append({
            "layer": l,
            "text_counts": tc, "text_wsum": tw, "vis_counts": vc, "vis_wsum": vw,
            "balanced_freq": bf, "balanced_wsum": bw,
        })
    return {
        "n_layers": nl,
        "n_expert": ne,
        "expert_used": int(per_domain[0].get("expert_used", 6)),
        "text_tokens": sum(int(st["text_tokens"]) for st in per_domain),
        "vis_tokens": sum(int(st["vis_tokens"]) for st in per_domain),
        "layers": layers,
        "domains": [
            {
                "name": names[d],
                "weight": norm_w[d],
                "text_tokens": toks[d],
                "layers_text_counts": [st["layers"][l]["text_counts"] for l in range(nl)],
            }
            for d, st in enumerate(per_domain)
        ],
    }


def parse_domain_stats_arg(spec: str) -> tuple[str, float, list[Path]]:
    """Parse `<name>:<weight>:<path>[,<path2>...]` (paths may contain drive-letter colons)."""
    parts = spec.split(":", 2)
    if len(parts) != 3 or not parts[0] or not parts[2]:
        raise ValueError(f"--domain-stats expects <name>:<weight>:<path>[,<path2>...], got {spec!r}")
    try:
        weight = float(parts[1])
    except ValueError as e:
        raise ValueError(f"--domain-stats weight is not a number in {spec!r}") from e
    paths = [Path(p) for p in parts[2].split(",") if p]
    if not paths:
        raise ValueError(f"--domain-stats has no path in {spec!r}")
    return parts[0], weight, paths


def read_vl_biases_from_pack(src_pack: Path, entries: list[dict], n_layers: int, n_expert: int) -> list[list[float]]:
    """Read `blk.{L}.exp_probs_b_vl.bias` [n_expert] F32 vectors from dense.bin."""
    by_name = {e["name"]: e for e in entries}
    out: list[list[float]] = []
    with (src_pack / "dense.bin").open("rb") as f:
        for l in range(n_layers):
            tname = f"blk.{l}.exp_probs_b_vl.bias"
            if tname not in by_name:
                out.append([0.0] * n_expert)
                continue
            ent = by_name[tname]
            if ent["type"] != 0 or ent["dims"] != [n_expert]:
                raise ValueError(f"Unexpected {tname}: type={ent['type']} dims={ent['dims']}")
            f.seek(ent["offset"])
            raw = f.read(ent["nbytes"])
            out.append(list(struct.unpack(f"<{n_expert}f", raw)))
    return out


def select_surviving_experts(
    stats: dict,
    vl_biases: list[list[float]],
    *,
    keep_experts: int = 320,
    vis_weight: float = 0.25,
    vis_protect_top: int = 32,
    vl_bias_protect_top: int = 16,
    tool_stats: dict | None = None,
    tool_protect_top: int = 16,
) -> dict:
    """Compute per-layer surviving expert sets S_l (strictly ascending original IDs) and composite scores.

    Composite importance:
        I_{l,e} = W_hat_text_{l,e} + vis_weight * W_hat_vis_{l,e}
    Protection floor (unconditionally preserved before composite ranking):
      1. Top `vis_protect_top` experts by empirical vision weight `vis_wsum` (with `vis_count > 0`)
      2. Top `vl_bias_protect_top` experts by `exp_probs_b_vl.bias`
      3. Optional top `tool_protect_top` experts by tool/JSON calibration weight (if `tool_stats` provided)
    """
    n_layers = int(stats["n_layers"])
    n_expert = int(stats["n_expert"])
    if not (1 <= keep_experts <= n_expert):
        raise ValueError(f"keep_experts={keep_experts} out of [1, {n_expert}]")

    layer_plans: list[dict] = []
    total_text_mass_kept = 0.0
    total_vis_mass_kept = 0.0
    vis_layers = 0

    for l in range(n_layers):
        lobj = stats["layers"][l]
        tc = lobj["text_counts"]
        tw = lobj["text_wsum"]
        vc = lobj["vis_counts"]
        vw = lobj["vis_wsum"]
        vlb = vl_biases[l] if l < len(vl_biases) else [0.0] * n_expert

        sum_tw = sum(tw)
        sum_vw = sum(vw)
        w_text_hat = [(tw[e] / sum_tw) if sum_tw > 0.0 else 0.0 for e in range(n_expert)]
        w_vis_hat = [(vw[e] / sum_vw) if sum_vw > 0.0 else 0.0 for e in range(n_expert)]
        comp = [w_text_hat[e] + vis_weight * w_vis_hat[e] for e in range(n_expert)]

        protected: set[int] = set()
        vis_prot: list[int] = []
        if sum_vw > 0.0 and vis_protect_top > 0:
            vis_cands = [e for e in range(n_expert) if vc[e] > 0]
            vis_cands.sort(key=lambda e: (-vw[e], -vc[e], e))
            vis_prot = vis_cands[: min(vis_protect_top, keep_experts)]
            protected.update(vis_prot)

        vlb_prot: list[int] = []
        if vl_bias_protect_top > 0:
            vlb_cands = list(range(n_expert))
            vlb_cands.sort(key=lambda e: (-vlb[e], -comp[e], e))
            for e in vlb_cands:
                if len(vlb_prot) >= vl_bias_protect_top or len(protected) >= keep_experts:
                    break
                vlb_prot.append(e)
                protected.add(e)

        tool_prot: list[int] = []
        if tool_stats is not None and tool_protect_top > 0:
            tobj = tool_stats["layers"][l]
            ttw = tobj["text_wsum"]
            ttc = tobj["text_counts"]
            if sum(ttw) > 0.0:
                tcands = [e for e in range(n_expert) if ttc[e] > 0]
                tcands.sort(key=lambda e: (-ttw[e], -ttc[e], e))
                for e in tcands:
                    if len(tool_prot) >= tool_protect_top or len(protected) >= keep_experts:
                        break
                    tool_prot.append(e)
                    protected.add(e)

        # Fill remaining budget up to keep_experts by descending composite importance
        remaining = [e for e in range(n_expert) if e not in protected]
        remaining.sort(key=lambda e: (-comp[e], -tc[e], -vc[e], e))
        need = keep_experts - len(protected)
        kept = sorted(list(protected) + remaining[: max(0, need)])
        assert len(kept) == keep_experts
        assert kept == sorted(set(kept))

        kept_set = set(kept)
        pruned = [e for e in range(n_expert) if e not in kept_set]

        text_mass_kept = sum(w_text_hat[e] for e in kept) if sum_tw > 0.0 else 1.0
        vis_mass_kept = sum(w_vis_hat[e] for e in kept) if sum_vw > 0.0 else 1.0
        total_text_mass_kept += text_mass_kept
        if sum_vw > 0.0:
            total_vis_mass_kept += vis_mass_kept
            vis_layers += 1

        # Store per-new-id empirical scores & pure text counts for L1/L2 STRP profile generation
        new_scores = [comp[orig_e] for orig_e in kept]
        new_counts = [tc[orig_e] + vc[orig_e] for orig_e in kept]
        new_text_counts = [int(tc[orig_e]) for orig_e in kept]
        new_text_wsum = [float(tw[orig_e]) for orig_e in kept]

        layer_plans.append({
            "layer": l,
            "kept_ids": kept,
            "pruned_ids": pruned,
            "vis_protected_ids": sorted(vis_prot),
            "vl_bias_protected_ids": sorted(vlb_prot),
            "tool_protected_ids": sorted(tool_prot),
            "text_mass_kept": round(text_mass_kept, 6),
            "vis_mass_kept": round(vis_mass_kept, 6),
            "min_kept_score": round(min(new_scores), 8),
            "max_pruned_score": round(max((comp[e] for e in pruned), default=0.0), 8),
            "new_scores": new_scores,
            "new_counts": new_counts,
            "new_text_counts": new_text_counts,
            "new_text_wsum": new_text_wsum,
        })

    return {
        "n_layers": n_layers,
        "orig_n_expert": n_expert,
        "keep_experts": keep_experts,
        "vis_weight": vis_weight,
        "vis_protect_top": vis_protect_top,
        "vl_bias_protect_top": vl_bias_protect_top,
        "tool_protect_top": tool_protect_top if tool_stats is not None else 0,
        "text_tokens": int(stats.get("text_tokens", 0)),
        "vis_tokens": int(stats.get("vis_tokens", 0)),
        "mean_text_mass_kept": round(total_text_mass_kept / n_layers, 6),
        "mean_vis_mass_kept": round((total_vis_mass_kept / vis_layers) if vis_layers > 0 else 1.0, 6),
        "min_layer_text_mass_kept": round(min(lp["text_mass_kept"] for lp in layer_plans), 6),
        "min_layer_vis_mass_kept": round(min(lp["vis_mass_kept"] for lp in layer_plans), 6),
        "layers": layer_plans,
    }


def write_strp_profile_from_plan(
    out_path: Path,
    plan: dict,
    min_per_layer: int = 0,
    rank_by: str = "text_counts",
) -> dict:
    """Write STRP v1 `expert-profile-init.bin` ranking surviving experts for L1/L2 cache residency.

    Phase XT-4 exact 0-1 knapsack optimality (default `rank_by="text_counts"`, `min_per_layer=0`):
      - Pruning survival `S_l` continues to protect Vision/Tool experts via composite importance + 3 protection floors.
      - For L1/L2 cache placement, PCIe H2D bytes saved by pinning expert (l, e) is `P(select l,e) * blob_bytes`
        and VRAM cost is `blob_bytes`, so `blob_bytes` cancels and the exact greedy knapsack optimum is global
        descending order of pure empirical text selection counts `text_counts[l, e]` across all layers (tie-broken
        by `text_wsum[l, e]`), without Vision score contamination or uniform per-layer floors crushing Zipf skew.
      - `min_per_layer > 0` (e.g. <= 2) and legacy `rank_by="composite"` remain available for controlled ablations.
      - `rank_by="balanced_freq"` (Phase XT-5): same global 0-1 knapsack but on token-normalised, domain-weighted
        frequency (`new_balanced_freq`, tie-break `new_balanced_wsum`) so JP/EN or code/chat domains with very
        different token counts are balanced. If `plan["domain_new_counts"]` exists, `domain_hit_preview` reports each
        domain's (and the equal-weight mean) hit rate at L1 caps 2131 / 2620 / 2734.
    """
    if rank_by not in ("text_counts", "composite", "balanced_freq"):
        raise ValueError(f"Unsupported rank_by={rank_by!r}; expected 'text_counts', 'composite' or 'balanced_freq'")
    if rank_by == "balanced_freq" and not all("new_balanced_freq" in lp for lp in plan["layers"]):
        raise ValueError("rank_by='balanced_freq' needs plan layers with new_balanced_freq (use --domain-stats)")
    n_layers = int(plan["n_layers"])
    k = int(plan["keep_experts"])
    floor_k = max(0, min(int(min_per_layer), k))

    def _layer_keys(lp: dict) -> tuple[list[float | int], list[float | int]]:
        if rank_by == "balanced_freq":
            return lp["new_balanced_freq"], lp.get("new_balanced_wsum", [0.0] * k)
        if rank_by == "text_counts":
            prim = lp.get("new_text_counts")
            sec = lp.get("new_text_wsum")
            if prim is None:
                prim = lp["new_counts"]
            if sec is None:
                sec = lp.get("new_scores", [0.0] * k)
            return prim, sec
        return lp["new_scores"], lp["new_counts"]

    layer_sorted: list[list[int]] = []
    for l in range(n_layers):
        prim, sec = _layer_keys(plan["layers"][l])
        exps = list(range(k))
        exps.sort(key=lambda e: (-prim[e], -sec[e], e))
        layer_sorted.append(exps)

    ordered: list[tuple[int, int]] = []
    for j in range(floor_k):
        for l in range(n_layers):
            ordered.append((l, layer_sorted[l][j]))

    rest = []
    for l in range(n_layers):
        prim, sec = _layer_keys(plan["layers"][l])
        for j in range(floor_k, k):
            e = layer_sorted[l][j]
            if rank_by in ("text_counts", "balanced_freq"):
                rest.append((-prim[e], -sec[e], l, e))
            else:
                rest.append((-prim[e], -sec[e], j, l, e))
    rest.sort()
    for tup in rest:
        l, e = tup[-2], tup[-1]
        ordered.append((l, e))

    n = n_layers * k
    assert len(ordered) == n
    pairs = bytearray()
    ranks = [-1] * n
    for r, (l, e) in enumerate(ordered):
        idx = l * k + e
        assert ranks[idx] == -1
        pairs += struct.pack("<2H", l, e)
        ranks[idx] = r

    buf = bytearray()
    buf += b"STRP"
    buf += struct.pack("<5I", 1, n_layers, k, n, n)
    buf += pairs
    buf += struct.pack(f"<{n}i", *ranks)
    atomic_write_bytes(out_path, bytes(buf))

    # Report expected text hit rate at representative L1 slot budgets when text_counts are present
    text_hit_preview: dict[str, float] = {}
    if all("new_text_counts" in plan["layers"][l] for l in range(n_layers)):
        tot_tc = sum(sum(plan["layers"][l]["new_text_counts"]) for l in range(n_layers))
        if tot_tc > 0:
            for cap in (1384, 2131, 2730):
                if cap <= n:
                    h = sum(plan["layers"][l]["new_text_counts"][e] for l, e in ordered[:cap])
                    text_hit_preview[f"l1_{cap}_pct"] = round(100.0 * h / tot_tc, 3)

    domain_hit_preview: dict[str, dict[str, float]] = {}
    dnc = plan.get("domain_new_counts")
    if dnc:
        caps = (2131, 2620, 2734)
        per_dom: list[dict[str, float]] = []
        for dom in dnc:
            cnts = dom["counts"]
            tot = sum(sum(cnts[l]) for l in range(n_layers))
            row: dict[str, float] = {}
            for cap in caps:
                if cap <= n and tot > 0:
                    h = sum(cnts[l][e] for l, e in ordered[:cap])
                    row[f"l1_{cap}_pct"] = round(100.0 * h / tot, 3)
            domain_hit_preview[str(dom["name"])] = row
            per_dom.append(row)
        if per_dom:
            eq: dict[str, float] = {}
            for cap in caps:
                key = f"l1_{cap}_pct"
                vals = [r[key] for r in per_dom if key in r]
                if vals:
                    eq[key] = round(sum(vals) / len(vals), 3)
            domain_hit_preview["equal_mean"] = eq

    out = {
        "file": out_path.name,
        "n_layers": n_layers,
        "n_expert": k,
        "pairs": n,
        "min_per_layer": floor_k,
        "rank_by": rank_by,
        "text_hit_preview": text_hit_preview,
    }
    if domain_hit_preview:
        out["domain_hit_preview"] = domain_hit_preview
    return out


def rebuild_strp_profile_from_manifest(
    manifest_path: Path | None,
    router_stats_paths: list[Path] | None,
    out_profile_path: Path,
    *,
    min_per_layer: int = 0,
    rank_by: str | None = None,
    vis_weight: float = 0.25,
    domain_specs: list[tuple[str, float, list[Path]]] | None = None,
) -> dict:
    """Regenerate STRP v1 `expert-profile-init.bin` from router stats without touching `dense.bin` / `experts.bin`.

    Stats source: `domain_specs` (domain-balanced, default `rank_by="balanced_freq"`) or `router_stats_paths`
    (default `rank_by="text_counts"`).
    Expert-ID mapping (transparent for 384-expert and 320-expert stats):
      - no manifest, or stats n_expert == manifest["keep_experts"]  -> stats are already in final IDs: kept = range(n)
      - stats n_expert == manifest original expert count            -> slice by manifest layers[l]["kept_ids"]
    """
    if domain_specs:
        stats = merge_domain_balanced_router_stats(domain_specs)
    elif router_stats_paths:
        stats = merge_router_stats(router_stats_paths)
    else:
        raise ValueError("Either router_stats_paths or domain_specs is required")
    if rank_by is None:
        rank_by = "balanced_freq" if domain_specs else "text_counts"
    n_layers = int(stats["n_layers"])
    ne = int(stats["n_expert"])

    manifest: dict | None = None
    if manifest_path is not None:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if len(manifest["layers"]) != n_layers:
            raise ValueError(f"Manifest layers ({len(manifest['layers'])}) != stats layers ({n_layers})")
    if manifest is None:
        slice_mode = False
        keep_k = ne
    else:
        keep_k = int(manifest["keep_experts"])
        orig_manifest_n = int(manifest.get("orig_n_expert", manifest.get("n_expert", 0)) or 0)
        if ne == keep_k:
            slice_mode = False
        elif ne == orig_manifest_n or (orig_manifest_n == 0 and ne > keep_k):
            slice_mode = True
        else:
            raise ValueError(
                f"Stats n_expert={ne} matches neither manifest keep_experts={keep_k} nor original n_expert={orig_manifest_n}")

    domains = stats.get("domains")
    layer_plans: list[dict] = []
    for l in range(n_layers):
        if slice_mode:
            kept = [int(x) for x in manifest["layers"][l]["kept_ids"]]  # type: ignore[index]
            if len(kept) != keep_k or kept != sorted(set(kept)):
                raise ValueError(f"Invalid kept_ids at layer {l} in {manifest_path}")
            if kept and (kept[0] < 0 or kept[-1] >= ne):
                raise ValueError(f"kept_ids out of range [0, {ne}) at layer {l}")
        else:
            kept = list(range(ne))
        lobj = stats["layers"][l]
        tc = lobj["text_counts"]
        tw = lobj["text_wsum"]
        vc = lobj["vis_counts"]
        vw = lobj["vis_wsum"]
        sum_tw = sum(tw)
        sum_vw = sum(vw)
        w_text_hat = [(tw[e] / sum_tw) if sum_tw > 0.0 else 0.0 for e in range(ne)]
        w_vis_hat = [(vw[e] / sum_vw) if sum_vw > 0.0 else 0.0 for e in range(ne)]
        comp = [w_text_hat[e] + vis_weight * w_vis_hat[e] for e in range(ne)]
        lp = {
            "layer": l,
            "kept_ids": kept,
            "new_scores": [comp[oe] for oe in kept],
            "new_counts": [int(tc[oe] + vc[oe]) for oe in kept],
            "new_text_counts": [int(tc[oe]) for oe in kept],
            "new_text_wsum": [float(tw[oe]) for oe in kept],
        }
        if "balanced_freq" in lobj:
            lp["new_balanced_freq"] = [float(lobj["balanced_freq"][oe]) for oe in kept]
            lp["new_balanced_wsum"] = [float(lobj["balanced_wsum"][oe]) for oe in kept]
        layer_plans.append(lp)

    plan = {
        "n_layers": n_layers,
        "orig_n_expert": ne,
        "keep_experts": keep_k,
        "text_tokens": int(stats.get("text_tokens", 0)),
        "vis_tokens": int(stats.get("vis_tokens", 0)),
        "layers": layer_plans,
    }
    if domains:
        plan["domain_new_counts"] = [
            {
                "name": dom["name"],
                "weight": dom["weight"],
                "text_tokens": dom["text_tokens"],
                "counts": [
                    [int(dom["layers_text_counts"][l][oe]) for oe in layer_plans[l]["kept_ids"]]
                    for l in range(n_layers)
                ],
            }
            for dom in domains
        ]
    info = write_strp_profile_from_plan(out_profile_path, plan, min_per_layer=min_per_layer, rank_by=rank_by)
    info["out_path"] = str(out_profile_path)
    info["manifest"] = str(manifest_path) if manifest_path is not None else None
    info["stats_mode"] = "slice_by_manifest" if slice_mode else "identity"
    info["text_tokens"] = plan["text_tokens"]
    info["vis_tokens"] = plan["vis_tokens"]
    if domains:
        info["domains"] = [
            {"name": d["name"], "weight": round(d["weight"], 6), "text_tokens": d["text_tokens"]} for d in domains
        ]
    return info


def _slice_dense_pack(
    src_pack: Path,
    out_pack: Path,
    entries: list[dict],
    plan: dict,
    *,
    verbose: bool = True,
) -> dict:
    """Synchronously slice `ffn_gate_inp.weight`, `exp_probs_b.bias`, `exp_probs_b_vl.bias` for L00..L39."""
    orig_n = int(plan["orig_n_expert"])
    keep_k = int(plan["keep_experts"])
    n_layers = int(plan["n_layers"])

    # Map sliceable tensor names -> (layer, kind)
    target_map: dict[str, tuple[int, str]] = {}
    for l in range(n_layers):
        target_map[f"blk.{l}.ffn_gate_inp.weight"] = (l, "gate_inp")
        target_map[f"blk.{l}.exp_probs_b.bias"] = (l, "bias_txt")
        target_map[f"blk.{l}.exp_probs_b_vl.bias"] = (l, "bias_vl")

    dense_tmp = out_pack / "dense.bin.part"
    dense_dst = out_pack / "dense.bin"
    h = hashlib.sha256()
    out_rows: list[str] = []
    sliced_count = 0
    cur_off = 0
    t0 = time.monotonic()

    with (src_pack / "dense.bin").open("rb") as sf, dense_tmp.open("wb", buffering=COPY_CHUNK) as df:
        for ent in entries:
            name = ent["name"]
            ttype = ent["type"]
            src_off = ent["offset"]
            src_nbytes = ent["nbytes"]
            dims = list(ent["dims"])

            if name in target_map:
                l, kind = target_map[name]
                kept = plan["layers"][l]["kept_ids"]
                sf.seek(src_off)
                raw = sf.read(src_nbytes)
                if len(raw) != src_nbytes:
                    raise IOError(f"Short read on {name}")
                if kind == "gate_inp":
                    if len(dims) != 2 or dims[1] != orig_n:
                        raise ValueError(f"Unexpected {name} dims={dims}, expected [ne0, {orig_n}]")
                    rb = row_bytes_for_type(ttype, dims[0])
                    if rb * orig_n != src_nbytes:
                        raise ValueError(f"Byte mismatch on {name}: {rb}*{orig_n} != {src_nbytes}")
                    out_buf = bytearray(rb * keep_k)
                    mv_src = memoryview(raw)
                    mv_dst = memoryview(out_buf)
                    for new_i, orig_e in enumerate(kept):
                        mv_dst[new_i * rb : (new_i + 1) * rb] = mv_src[orig_e * rb : (orig_e + 1) * rb]
                    mv_dst.release()
                    mv_src.release()
                    new_dims = [dims[0], keep_k]
                    new_bytes = bytes(out_buf)
                else:
                    if len(dims) != 1 or dims[0] != orig_n or ttype != 0:
                        raise ValueError(f"Unexpected {name} type={ttype} dims={dims}")
                    vals = struct.unpack(f"<{orig_n}f", raw)
                    new_bytes = struct.pack(f"<{keep_k}f", *(vals[orig_e] for orig_e in kept))
                    new_dims = [keep_k]
                df.write(new_bytes)
                h.update(new_bytes)
                new_nbytes = len(new_bytes)
                sliced_count += 1
            else:
                new_dims = dims
                new_nbytes = src_nbytes
                sf.seek(src_off)
                rem = src_nbytes
                while rem > 0:
                    chunk = sf.read(min(COPY_CHUNK, rem))
                    if not chunk:
                        raise IOError(f"Short read copying {name}")
                    df.write(chunk)
                    h.update(chunk)
                    rem -= len(chunk)

            out_rows.append(
                f"{name} {ttype} {cur_off} {new_nbytes} {len(new_dims)} " + " ".join(str(d) for d in new_dims)
            )
            pad = align_up(new_nbytes) - new_nbytes
            if pad > 0:
                z = b"\x00" * pad
                df.write(z)
                h.update(z)
            cur_off += new_nbytes + pad
        df.flush()

    expected_sliced = n_layers * 3
    if sliced_count != expected_sliced:
        raise RuntimeError(f"Expected {expected_sliced} sliced router tensors, got {sliced_count}")

    os.replace(dense_tmp, dense_dst)
    sha = h.hexdigest()
    idx_text = (
        f"# architec pack index v4 -- pruned by tools/ds4_prune_experts.py (n_expert {orig_n}->{keep_k})\n"
        f"# align {DS4_ALIGN} pool {cur_off} tensors {len(out_rows)} sha256 {sha}\n"
        + "\n".join(out_rows)
        + "\n"
    )
    atomic_write_bytes(out_pack / "index.txt", idx_text.encode("utf-8"))
    if verbose:
        print(
            f"[ds4-prune] dense.bin OK: {len(out_rows)} tensors ({sliced_count} sliced), "
            f"{cur_off / 1024**3:.3f} GiB in {time.monotonic() - t0:.1f}s",
            flush=True,
        )
    return {"bytes": cur_off, "sha256": sha, "tensors": len(out_rows), "sliced_tensors": sliced_count}


def _slice_experts_pack(
    src_pack: Path,
    out_pack: Path,
    ne_meta: dict,
    layers: list[dict],
    plan: dict,
    *,
    mirror_dir: Path | None = None,
    verbose: bool = True,
) -> dict:
    """Stream-slice 4096 B-aligned experts.bin (+ optional 1-pass Tee-Write mirror) for surviving S_l."""
    keep_k = int(plan["keep_experts"])
    n_layers = int(plan["n_layers"])
    align = int(ne_meta["align"])

    out_tmp = out_pack / "experts.bin.part"
    out_dst = out_pack / "experts.bin"
    mir_tmp = (mirror_dir / "experts.bin.part") if mirror_dir else None
    mir_dst = (mirror_dir / "experts.bin") if mirror_dir else None
    if mirror_dir:
        mirror_dir.mkdir(parents=True, exist_ok=True)

    total_expected = sum(l["stride_bytes"] * keep_k for l in layers)
    h = hashlib.sha256()
    cur_off = 0
    out_lines: list[str] = []
    t0 = time.monotonic()

    mf = mir_tmp.open("wb", buffering=COPY_CHUNK) if mir_tmp else None
    try:
        with (src_pack / "experts.bin").open("rb") as sf, out_tmp.open("wb", buffering=COPY_CHUNK) as df:
            for linfo in layers:
                l = linfo["layer"]
                stride = linfo["stride_bytes"]
                src_base = linfo["offset"]
                kept = plan["layers"][l]["kept_ids"]
                new_layer_off = cur_off

                for orig_e in kept:
                    sf.seek(src_base + orig_e * stride)
                    blob = sf.read(stride)
                    if len(blob) != stride:
                        raise IOError(f"Short read experts.bin L{l} e={orig_e}")
                    df.write(blob)
                    if mf is not None:
                        mf.write(blob)
                    h.update(blob)
                    cur_off += stride

                extra = (" " + " ".join(linfo["extra_cols"])) if linfo.get("extra_cols") else ""
                out_lines.append(
                    f"{l} {linfo['gu_type']} {linfo['d_type']} {new_layer_off} "
                    f"{linfo['blob_bytes']} {stride}{extra}"
                )
                if verbose and ((l + 1) % 8 == 0 or l + 1 == n_layers):
                    dt = max(1e-6, time.monotonic() - t0)
                    gb_s = cur_off / (1024.0 ** 3) / dt
                    print(
                        f"[ds4-prune] experts.bin L{l:02d}/{n_layers - 1:02d}: "
                        f"{cur_off / 1024**3:.2f}/{total_expected / 1024**3:.2f} GiB @ {gb_s:.2f} GiB/s",
                        flush=True,
                    )
            df.flush()
        if mf is not None:
            mf.flush()
    finally:
        if mf is not None:
            mf.close()

    if cur_off != total_expected:
        raise RuntimeError(f"experts.bin size mismatch: {cur_off} != {total_expected}")

    os.replace(out_tmp, out_dst)
    if mir_tmp and mir_dst:
        os.replace(mir_tmp, mir_dst)

    nf_text = (
        f"# architec native experts v6: layer gu_type d_type offset blob_bytes stride_bytes "
        f"gate_off up_off down_off (n_expert {keep_k}, total {cur_off}, align {align})\n"
        + "\n".join(out_lines)
        + "\n"
    )
    atomic_write_bytes(out_pack / "native_experts.txt", nf_text.encode("utf-8"))
    return {
        "bytes": cur_off,
        "sha256": h.hexdigest(),
        "mirror_path": str(mir_dst) if mir_dst else None,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def _copy_or_link(src: Path, dst: Path, prefer_hardlink: bool = True) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if prefer_hardlink:
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            pass
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return "copy"


def _same_volume(p1: Path, p2: Path) -> bool:
    return os.path.splitdrive(str(p1.resolve()))[0].lower() == os.path.splitdrive(str(p2.resolve()))[0].lower()


def prune_pack(
    src_pack: Path,
    out_pack: Path,
    router_stats_paths: list[Path],
    *,
    keep_experts: int = 320,
    vis_weight: float = 0.25,
    vis_protect_top: int = 32,
    vl_bias_protect_top: int = 16,
    tool_stats_paths: list[Path] | None = None,
    tool_protect_top: int = 16,
    min_per_layer_profile: int = 0,
    strp_rank_by: str = "text_counts",
    mirror_dir: Path | None = None,
    companion_pack: Path | None = None,
    min_free_out_gib: float = 300.0,
    min_free_mirror_gib: float = 200.0,
    link_companions: bool = True,
    low_impact: bool = False,
    verbose: bool = True,
) -> dict:
    if low_impact:
        set_low_impact_priority()

    if src_pack.resolve() == out_pack.resolve():
        raise ValueError("out_pack must be different from src_pack (non-destructive rule)")

    _, idx_entries = parse_index_txt(src_pack / "index.txt")
    ne_meta, ne_layers = parse_native_experts_txt(src_pack / "native_experts.txt")
    stats = merge_router_stats(router_stats_paths)
    tool_stats = merge_router_stats(tool_stats_paths) if tool_stats_paths else None

    if stats["n_layers"] != ne_meta["n_layers"] or stats["n_expert"] != ne_meta["n_expert"]:
        raise ValueError(
            f"Stats shape ({stats['n_layers']},{stats['n_expert']}) != pack ({ne_meta['n_layers']},{ne_meta['n_expert']})"
        )

    vl_biases = read_vl_biases_from_pack(src_pack, idx_entries, ne_meta["n_layers"], ne_meta["n_expert"])
    plan = select_surviving_experts(
        stats,
        vl_biases,
        keep_experts=keep_experts,
        vis_weight=vis_weight,
        vis_protect_top=vis_protect_top,
        vl_bias_protect_top=vl_bias_protect_top,
        tool_stats=tool_stats,
        tool_protect_top=tool_protect_top,
    )

    # Preflight disk space checks (strict guard)
    est_experts = sum(l["stride_bytes"] * keep_experts for l in ne_layers)
    est_dense = (src_pack / "dense.bin").stat().st_size
    out_pack.parent.mkdir(parents=True, exist_ok=True)
    out_free = shutil.disk_usage(out_pack.parent).free
    if out_free - (est_experts + est_dense) < int(min_free_out_gib * (1 << 30)):
        raise RuntimeError(
            f"Out drive free space guard failed: free={out_free/1024**3:.2f} GiB, "
            f"need={(est_experts+est_dense)/1024**3:.2f} GiB + min_free={min_free_out_gib:.1f} GiB"
        )
    actual_mirror = mirror_dir
    mirror_skipped_reason = None
    if mirror_dir is not None:
        mirror_dir.parent.mkdir(parents=True, exist_ok=True)
        mir_free = shutil.disk_usage(mirror_dir.parent).free
        if mir_free - est_experts < int(min_free_mirror_gib * (1 << 30)):
            mirror_skipped_reason = (
                f"skipped mirror ({mirror_dir}): free={mir_free/1024**3:.2f} GiB - "
                f"experts={est_experts/1024**3:.2f} GiB < min_free={min_free_mirror_gib:.1f} GiB"
            )
            if verbose:
                print(f"[ds4-prune] GUARD: {mirror_skipped_reason}", flush=True)
            actual_mirror = None

    out_pack.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    # 1. Update model_config.json (preserve dspark.expert_count == 128 untouched!)
    cfg = json.loads((src_pack / "model_config.json").read_text(encoding="utf-8"))
    orig_dspark_exp = cfg.get("deepseek41.dspark.expert_count")
    cfg["deepseek41.expert_count"] = keep_experts
    if orig_dspark_exp is not None:
        assert cfg["deepseek41.dspark.expert_count"] == orig_dspark_exp
    atomic_write_bytes(
        out_pack / "model_config.json",
        (json.dumps(cfg, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )

    # 2. Copy lightweight metadata & tokenizer
    for fname in ["engram_token_map.bin", "header_shard1.gguf"]:
        src_f = src_pack / fname
        if not src_f.exists() and companion_pack:
            src_f = companion_pack / fname
        if src_f.exists():
            _copy_or_link(src_f, out_pack / fname, prefer_hardlink=False)

    tok_src = src_pack / "tokenizer"
    if not tok_src.exists() and companion_pack:
        tok_src = companion_pack / "tokenizer"
    if tok_src.exists():
        tok_dst = out_pack / "tokenizer"
        tok_dst.mkdir(parents=True, exist_ok=True)
        for tf in tok_src.iterdir():
            if tf.is_file():
                _copy_or_link(tf, tok_dst / tf.name, prefer_hardlink=False)

    # 3. Companions (DSpark untouched + mmproj) — hardlink when on same volume to save ~8 GiB on C:
    companions_info = {}
    comp_root = companion_pack if companion_pack else src_pack
    for rel in [Path("mmproj-Q8_0.gguf")]:
        sf = (src_pack / rel) if (src_pack / rel).exists() else (comp_root / rel)
        if sf.exists():
            mode = _copy_or_link(sf, out_pack / rel, prefer_hardlink=(link_companions and _same_volume(sf, out_pack)))
            companions_info[str(rel)] = {"src": str(sf), "mode": mode}
    dspark_src_dir = (src_pack / "dspark") if (src_pack / "dspark").exists() else (comp_root / "dspark")
    if dspark_src_dir.exists():
        for df in sorted(dspark_src_dir.glob("*.gguf")):
            mode = _copy_or_link(
                df, out_pack / "dspark" / df.name,
                prefer_hardlink=(link_companions and _same_volume(df, out_pack)),
            )
            companions_info[f"dspark/{df.name}"] = {"src": str(df), "mode": mode}

    # 4. Write new STRP v1 expert-profile-init.bin (default: pure text_counts global 0-1 knapsack, min_per_layer=0)
    prof_info = write_strp_profile_from_plan(
        out_pack / "expert-profile-init.bin",
        plan,
        min_per_layer=min_per_layer_profile,
        rank_by=strp_rank_by,
    )

    # 5. Synchronously slice dense.bin (ffn_gate_inp, exp_probs_b, exp_probs_b_vl)
    dense_info = _slice_dense_pack(src_pack, out_pack, idx_entries, plan, verbose=verbose)

    # 6. Stream-slice experts.bin (+ optional mirror)
    exp_info = _slice_experts_pack(
        src_pack, out_pack, ne_meta, ne_layers, plan, mirror_dir=actual_mirror, verbose=verbose
    )

    # 7. Write pruning_manifest.json (audit trail without bulky temporary arrays)
    manifest = {
        "tool": "tools/ds4_prune_experts.py",
        "src_pack": str(src_pack),
        "out_pack": str(out_pack),
        "orig_n_expert": plan["orig_n_expert"],
        "keep_experts": plan["keep_experts"],
        "dspark_expert_count": orig_dspark_exp,
        "vis_weight": plan["vis_weight"],
        "vis_protect_top": plan["vis_protect_top"],
        "vl_bias_protect_top": plan["vl_bias_protect_top"],
        "tool_protect_top": plan["tool_protect_top"],
        "text_tokens": plan["text_tokens"],
        "vis_tokens": plan["vis_tokens"],
        "mean_text_mass_kept": plan["mean_text_mass_kept"],
        "mean_vis_mass_kept": plan["mean_vis_mass_kept"],
        "min_layer_text_mass_kept": plan["min_layer_text_mass_kept"],
        "min_layer_vis_mass_kept": plan["min_layer_vis_mass_kept"],
        "dense": dense_info,
        "experts": exp_info,
        "mirror_skipped_reason": mirror_skipped_reason,
        "profile": prof_info,
        "companions": companions_info,
        "elapsed_s": round(time.monotonic() - t_all, 2),
        "layers": [
            {k: v for k, v in lp.items() if k not in ("new_scores", "new_counts", "new_text_counts", "new_text_wsum")}
            for lp in plan["layers"]
        ],
    }
    atomic_write_bytes(
        out_pack / "pruning_manifest.json",
        (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    return {k: v for k, v in manifest.items() if k != "layers"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multimodal-safe offline expert pruner for ArcHitecture-X")
    ap.add_argument("--src-pack", default=None, help="Source unpruned 384-expert pack directory")
    ap.add_argument("--out-pack", default=None, help="Destination pruned pack directory")
    ap.add_argument("--rebuild-profile-only", action="store_true",
                    help="Regenerate STRP v1 expert-profile-init.bin from existing pruning_manifest.json without repacking")
    ap.add_argument("--manifest", default=None, help="Path to existing pruning_manifest.json (for --rebuild-profile-only)")
    ap.add_argument("--out-profile", default=None, help="Output STRP v1 .bin path (for --rebuild-profile-only)")
    ap.add_argument("--router-stats", nargs="+", default=None,
                    help="One or more --dump-router-stats JSON files (optional with --domain-stats)")
    ap.add_argument("--domain-stats", action="append", default=None, metavar="NAME:WEIGHT:PATH[,PATH2...]",
                    help="Domain-balanced STRP (with --rebuild-profile-only): repeatable; weights are normalised and "
                         "per-domain counts are divided by that domain's text tokens. Implies --strp-rank-by balanced_freq.")
    ap.add_argument("--tool-stats", nargs="*", default=None, help="Optional tool/JSON-specific router stats JSON files")
    ap.add_argument("--keep-experts", type=int, default=320, help="Surviving routed experts per layer (default: 320)")
    ap.add_argument("--vis-weight", type=float, default=0.25, help="Vision weight coefficient alpha (default: 0.25)")
    ap.add_argument("--vis-protect-top", type=int, default=32, help="Top empirical vision experts protected per layer")
    ap.add_argument("--vl-bias-protect-top", type=int, default=16, help="Top exp_probs_b_vl.bias experts protected per layer")
    ap.add_argument("--tool-protect-top", type=int, default=16, help="Top tool-active experts protected per layer")
    ap.add_argument("--min-per-layer-profile", type=int, default=0,
                    help="STRP v1 round-robin prefix per layer (default: 0 for exact global text_counts knapsack)")
    ap.add_argument("--strp-rank-by", choices=["text_counts", "composite", "balanced_freq"], default=None,
                    help="STRP v1 ranking key (default: text_counts; balanced_freq when --domain-stats is given)")
    ap.add_argument("--mirror-dir", default=None, help="Optional Dual-NVMe mirror directory for experts.bin")
    ap.add_argument("--companion-pack", default=None, help="Optional existing pack dir to inherit dspark/mmproj/tokenizer")
    ap.add_argument("--min-free-out-gib", type=float, default=300.0, help="Min free GiB on output drive (default: 300)")
    ap.add_argument("--min-free-mirror-gib", type=float, default=200.0, help="Min free GiB on mirror drive (default: 200)")
    ap.add_argument("--no-link-companions", action="store_true", help="Copy companions instead of hardlinking on same drive")
    ap.add_argument("--low-impact", action="store_true", help="Set BELOW_NORMAL process priority on Windows")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.rebuild_profile_only:
        if not args.out_profile:
            ap.error("--rebuild-profile-only requires --out-profile")
        if not args.router_stats and not args.domain_stats:
            ap.error("--rebuild-profile-only requires --router-stats and/or --domain-stats")
        try:
            domain_specs = [parse_domain_stats_arg(s) for s in args.domain_stats] if args.domain_stats else None
        except ValueError as e:
            ap.error(str(e))
        info = rebuild_strp_profile_from_manifest(
            Path(args.manifest) if args.manifest else None,
            [Path(p) for p in args.router_stats] if args.router_stats else None,
            Path(args.out_profile),
            min_per_layer=args.min_per_layer_profile,
            rank_by=args.strp_rank_by,
            vis_weight=args.vis_weight,
            domain_specs=domain_specs,
        )
        print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
        return 0

    if not args.src_pack or not args.out_pack:
        ap.error("--src-pack and --out-pack are required unless --rebuild-profile-only is set")
    if not args.router_stats:
        ap.error("--router-stats is required when pruning a pack")
    if args.domain_stats:
        ap.error("--domain-stats is only supported together with --rebuild-profile-only")

    summary = prune_pack(
        Path(args.src_pack),
        Path(args.out_pack),
        [Path(p) for p in args.router_stats],
        keep_experts=args.keep_experts,
        vis_weight=args.vis_weight,
        vis_protect_top=args.vis_protect_top,
        vl_bias_protect_top=args.vl_bias_protect_top,
        tool_stats_paths=[Path(p) for p in args.tool_stats] if args.tool_stats else None,
        tool_protect_top=args.tool_protect_top,
        min_per_layer_profile=args.min_per_layer_profile,
        strp_rank_by=args.strp_rank_by or "text_counts",
        mirror_dir=Path(args.mirror_dir) if args.mirror_dir else None,
        companion_pack=Path(args.companion_pack) if args.companion_pack else None,
        min_free_out_gib=args.min_free_out_gib,
        min_free_mirror_gib=args.min_free_mirror_gib,
        link_companions=not args.no_link_companions,
        low_impact=args.low_impact,
        verbose=not args.quiet,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
