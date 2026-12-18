# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=16
# ci: no-sim
"""Full 40-layer EP16 Decode A/B harness for native vs fused MoE (TP1/2/4, BS8..64, DSpark k=5, 32..128K)."""

from __future__ import annotations

import argparse
import ctypes
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from golden import TensorSpec, run
from golden.runner import (
    _bench_enabled,
    _reload_from_dir,
    _report_bench,
    _resident_loop_sizes,
    _stacked_nz_argument,
    _strip_ssa_suffix,
    _validate_compiled_spec_abi,
    normalize_config,
)
from pypto.ir import DistributedCompiledProgram, DistributedConfig
import pypto.language as pl

# Map PyPTO IR element dtypes to host PyTorch tensor dtypes for TensorSpec construction.
_DTYPE_MAP = {
    pl.FP32: torch.float32,
    pl.BF16: torch.bfloat16,
    pl.FP16: torch.float16,
    pl.INT8: torch.int8,
    pl.UINT8: torch.uint8,
    pl.INT32: torch.int32,
    pl.INT64: torch.int64,
}

# Host preflight headroom margins added on top of the case's exact TensorSpec byte footprint.
_HOST_RAM_HEADROOM_BYTES = 32 << 30
_CHIP_HBM_HEADROOM_MIB = 4096
_SWA_CHUNK_CAPACITY = 1024  # Prefill chunk size passed to official sliding_page_table() for cyclic SWA pages.
_MOE_MAX_LOCAL_ROWS = 64    # Per-rank local token limit (decode_fwd.py::MOE_TOKENS & UMDK FusedDeepMoe maxRows).

# InOut/Out tensors stay non-resident so each dispatch reads back final host outputs cleanly.
_MUTABLE_NAMES = frozenset({
    "x_hc", "pre_mix",
    "window_cache_pool", "window_cache_scale_pool",
    "compressed_cache_pool", "compressed_cache_scale_pool",
    "index_cache_pool", "index_cache_scale_pool",
    "state_cache_pool", "logits", "sampled_ids", "target_hidden",
})

# Metadata tensors whose shapes or values vary with (batch, seq_len); correction_bias is constant across cases.
_PER_CASE_META_NAMES = frozenset({
    "window_slots", "window_indices",
    "c2a_compressed_slots", "c1a_compressed_slots",
    "c2a_index_block_table", "c1a_index_block_table",
    "token_to_req_indices", "position_ids",
    "query_start_loc", "state_block_table",
    "moe_num_tokens", "attention_num_tokens",
    "logit_row_indices", "tap_row_indices",
})
_PER_CASE_NAMES = _MUTABLE_NAMES | _PER_CASE_META_NAMES


def _parse_args():
    """Parse CLI arguments for topology, batch/DSpark/seq-len case, build mode, and A/B snapshot checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a2a3"], default="a2a3")
    parser.add_argument("-d", "--device", default=",".join(str(r) for r in range(C.EP_SIZE)))
    parser.add_argument("--tp", type=int, choices=C.SUPPORTED_TP_SIZES, default=4,
                        help="tensor-parallel size (DP = EP16 // TP; default 4)")
    parser.add_argument("--batch", type=int, default=32, help="global decode batch size across all DP groups")
    parser.add_argument("--dspark", action="store_true",
                        help="enable DSpark k=5 verification (6 rows/req, capture_decode_taps=True)")
    parser.add_argument("--seq-len", type=int, default=32,
                        help="sequence length including current decode tokens (e.g. 32, 8192, 131072)")
    parser.add_argument("--cases", default=None,
                        help="comma-separated batch:seq_len list sharing one resident weight upload (requires --runtime-dir)")
    parser.add_argument("--fused", action="store_true", help="enable FusedMoE inside all 40 Decode layers")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compile-only", action="store_true")
    mode.add_argument("--prepare", action="store_true", help="compile binaries without claiming devices")
    mode.add_argument("--runtime-dir", type=Path, default=None, help="reuse a prepared artifact directory")
    parser.add_argument("--wait", action="store_true", help="wait until all 16 chips are healthy and idle")
    parser.add_argument("--save-out", default=None, help="save logits/sampled_ids/x_hc snapshot for A/B comparison")
    parser.add_argument("--compare-out", default=None, help="compare outputs against a saved native snapshot")
    parser.add_argument("--snapshot-dir", type=Path, default=None,
                        help="directory for per-case native_tp{tp}_bs{bs}_seq{seq}.pt snapshots in --cases mode")
    parser.add_argument("--min-cos", type=float, default=0.999, help="minimum FP64 cosine similarity for --compare-out")
    parser.add_argument("--max-rel-l2", type=float, default=0.05, help="maximum FP64 relative L2 error for --compare-out")
    parser.add_argument("--min-id-match", type=float, default=1.0, help="minimum sampled_ids exact match ratio")
    return parser, parser.parse_args()


def _resolve_case_values(parser, *, tp: int, batch: int, dspark: bool, seq_len: int) -> dict[str, int | bool]:
    """Validate (TP, batch, DSpark, seq_len) against A3 EP16 limits and derive all dynamic extents.

    Returns a dictionary of per-DP row counts, Decode slab capacity (16/32/80), C1A/C2A page counts,
    RoPE table length, and DSpark tap row count. Uses C._DEFAULT_FLASH rather than C.FLASH so this
    validation runs before C.configure() without prematurely binding module-level graph constants.
    """
    dp = C.EP_SIZE // tp
    if batch <= 0:
        parser.error(f"--batch {batch} must be a positive integer")
    if batch >= dp:
        if batch % dp != 0:
            parser.error(f"--batch {batch} must be a multiple of DP={dp} (or < DP for partial active DP groups)")
        active_dp = dp
        reqs_per_dp = batch // dp
    else:
        # Partial active DP groups (e.g. TP=1, DP=16, BS=8 -> first 8 ranks run 1 req/rank, last 8 ranks are idle).
        active_dp = batch
        reqs_per_dp = 1
    if not 1 <= reqs_per_dp <= C.MAX_PACKED_REQUESTS_PER_DP:
        parser.error(f"requests per DP ({reqs_per_dp}) must be in 1..{C.MAX_PACKED_REQUESTS_PER_DP}")
    # Ordinary Decode emits 1 row/request; DSpark k=5 verifies 1 anchor + 5 draft rows = 6 rows/request.
    rows_per_req = C.DECODE_ROWS_PER_REQUEST if dspark else 1
    dp_rows = reqs_per_dp * rows_per_req
    local_rows = (dp_rows + tp - 1) // tp
    if local_rows > _MOE_MAX_LOCAL_ROWS:
        parser.error(f"per-rank owned rows ({local_rows}) exceeds MOE_TOKENS / FusedMoE limit {_MOE_MAX_LOCAL_ROWS}")
    if seq_len < rows_per_req:
        parser.error(f"--seq-len ({seq_len}) must be >= {rows_per_req}")
    if seq_len > C._DEFAULT_FLASH.max_position_embeddings:
        parser.error(
            f"--seq-len ({seq_len}) exceeds max_position_embeddings ({C._DEFAULT_FLASH.max_position_embeddings})"
        )
    # Pick the smallest official Decode slab capacity in (16, 32, 80) that covers dp_rows.
    capacity = next((cap for cap in C.DECODE_CAPACITIES if cap >= dp_rows), None)
    if capacity is None:
        parser.error(f"no Decode capacity in {C.DECODE_CAPACITIES} covers {dp_rows} rows/DP")
    block = C.BLOCK_SIZE  # 128 tokens per physical KV/index page.
    c1a_pages = (seq_len + block - 1) // block
    # Keep at least 2 C1A table columns so short-sequence runs match the official decode_fwd.py layout.
    c1a_width = max(2, c1a_pages)
    # C2A compresses pairs of tokens (stride 2), so it needs half as many logical pages as C1A.
    c2a_pages = max(1, ((seq_len // 2) + block - 1) // block)
    # RoPE tables are sized in multiples of BLOCK_SIZE (128) covering absolute positions [0, seq_len).
    rope_rows = ((seq_len + block - 1) // block) * block
    return {
        "tp": tp,
        "dp": dp,
        "active_dp": active_dp,
        "batch": batch,
        "reqs_per_dp": reqs_per_dp,
        "rows_per_req": rows_per_req,
        "dp_rows": dp_rows,
        "capacity": capacity,
        "seq_len": seq_len,
        "dspark": dspark,
        "c1a_pages": c1a_pages,
        "c1a_width": c1a_width,
        "c2a_pages": c2a_pages,
        "rope_rows": rope_rows,
        "tap_rows": dp_rows if dspark else 1,
    }


def _resolve_case(parser, args) -> dict[str, int | bool]:
    """Resolve the single-case CLI flags (--tp, --batch, --dspark, --seq-len)."""
    return _resolve_case_values(parser, tp=args.tp, batch=args.batch, dspark=args.dspark, seq_len=args.seq_len)


def _runtime_meta_for_case(case: dict[str, int | bool], *, fused: bool) -> dict[str, int | bool]:
    """Compute the static binary ABI tuple matching config.configure() for *case*."""
    tp = int(case["tp"])
    reqs_per_dp = int(case["reqs_per_dp"])
    packed = bool(fused or (tp, reqs_per_dp) in ((2, 4), (4, 8)))
    return {
        "tp": tp,
        "capacity": int(case["capacity"]),
        "packed": packed,
        "dspark": bool(case["dspark"]),
        "fused": bool(fused),
    }


def _parse_cases(parser, args) -> list[dict[str, int | bool]]:
    """Parse --cases 'bs:seq,...' and assert all cases share one static binary ABI."""
    items = [part.strip() for part in args.cases.split(",") if part.strip()]
    if not items:
        parser.error("--cases must list at least one batch:seq_len pair")
    cases: list[dict[str, int | bool]] = []
    seen: set[tuple[int, int]] = set()
    ref_meta: dict[str, int | bool] | None = None
    for item in items:
        if ":" not in item:
            parser.error(f"Invalid --cases entry {item!r}; expected 'batch:seq_len' (e.g. 8:8192)")
        bs_s, seq_s = item.split(":", 1)
        try:
            batch, seq_len = int(bs_s), int(seq_s)
        except ValueError:
            parser.error(f"Invalid --cases integers in {item!r}")
        if (batch, seq_len) in seen:
            parser.error(f"Duplicate --cases entry {batch}:{seq_len}")
        seen.add((batch, seq_len))
        case = _resolve_case_values(parser, tp=args.tp, batch=batch, dspark=args.dspark, seq_len=seq_len)
        meta = _runtime_meta_for_case(case, fused=args.fused)
        if ref_meta is None:
            ref_meta = meta
        elif meta != ref_meta:
            parser.error(f"--cases entry {item!r} resolves to {meta}, incompatible with {ref_meta}")
        cases.append(case)
    return cases


def _dyn_extent(dim, *, case: dict[str, int | bool], win_pages_per_req: int, history_pages: int,
                n_layers: int, kv_sources: int, c2a_sources: int) -> int:
    """Resolve one symbolic PyPTO dimension from l3_decode_fwd's signature into a concrete integer extent."""
    if isinstance(dim, int):
        return dim
    name = getattr(dim, "name", str(dim))
    reqs_per_dp = int(case["reqs_per_dp"])
    # Each cache pool reserves `+ 1` sentinel page per layer/source for inactive (-1) slots.
    mapping = {
        "V41_LOCAL_T_DYN": int(case["capacity"]),
        "V41_T_DYN": int(case["capacity"]),
        "V41_B_DYN": reqs_per_dp,
        "V41_ROPE_ROWS_DYN": int(case["rope_rows"]),
        "V41_FWD_ORI_BLOCKS_DYN": n_layers * (reqs_per_dp * win_pages_per_req + 1),
        "V41_FWD_CMP_BLOCKS_DYN": kv_sources * (history_pages + 1),
        "V41_FWD_INDEX_BLOCKS_DYN": kv_sources * (history_pages + 1),
        "V41_FWD_C2A_TABLE_DYN": int(case["c2a_pages"]),
        "V41_FWD_C1A_TABLE_DYN": int(case["c1a_width"]),
        "V41_Q_START_DYN": reqs_per_dp + 1,
        "V41_FWD_STATE_BLOCKS_DYN": c2a_sources * (reqs_per_dp + 1),
        "DSPARK_TAP_ROWS_DYN": int(case["tap_rows"]),
    }
    if name not in mapping:
        raise KeyError(f"Unmapped dynamic dimension: {name}")
    return mapping[name]


def _build_metadata(*, case: dict[str, int | bool], block_size: int, ep_size: int, n_layers: int,
                    n_experts: int, topk: int, max_logit_rows: int, paged_slots, window_metadata,
                    sliding_page_table) -> tuple[dict[str, torch.Tensor], int]:
    """Build per-rank Decode routing, pagination, RoPE position, logit, tap, and gate-bias tensors.

    All 16 EP ranks receive valid, aligned metadata:
      - Positions are [seq_len - rows_per_req, ..., seq_len - 1] per request so C2A pair publication
        ((pos + 1) % 2 == 0) is exercised on even-length sequences (32, 8192, 131072).
      - SWA page tables use official sliding_page_table() so 128K sequences wrap onto 9 cyclic SWA
        pages/request instead of allocating 1024 full-window pages across all 40 layers.
      - Active logit rows are partitioned across TP peers (16 rows/rank = MAX_LOGIT_ROWS) so TP peers
        never duplicate LM-head work.
    """
    reqs_per_dp = int(case["reqs_per_dp"])
    rows_per_req = int(case["rows_per_req"])
    dp_rows = int(case["dp_rows"])
    capacity = int(case["capacity"])
    seq_len = int(case["seq_len"])
    c1a_pages = int(case["c1a_pages"])
    c1a_width = int(case["c1a_width"])
    c2a_pages = int(case["c2a_pages"])

    req_ids = torch.arange(reqs_per_dp, dtype=torch.int32).repeat_interleave(rows_per_req)
    pos_ids = torch.arange(seq_len - rows_per_req, seq_len, dtype=torch.int32).repeat(reqs_per_dp)

    # Allocate contiguous per-request page ranges in the compressed/index history pool.
    c1a_table = torch.full((reqs_per_dp, c1a_width), -1, dtype=torch.int32)
    c1a_table[:, :c1a_pages] = torch.arange(reqs_per_dp * c1a_pages, dtype=torch.int32).reshape(reqs_per_dp, c1a_pages)
    c2a_table = torch.arange(reqs_per_dp * c2a_pages, dtype=torch.int32).reshape(reqs_per_dp, c2a_pages)
    win_table, win_pages_per_req = sliding_page_table(
        c1a_table, torch.arange(reqs_per_dp, dtype=torch.int32), chunk_capacity=_SWA_CHUNK_CAPACITY,
    )

    win_slots, win_indices, _ = window_metadata(pos_ids, req_ids, win_table)
    # Match decode_fwd.py: both C2A (stride 2) and C1A (stride 1) use full BLOCK_SIZE (128) pages.
    c2a_slots = paged_slots(pos_ids, req_ids, c2a_table, block_size, 2, True)
    c1a_slots = paged_slots(pos_ids, req_ids, c1a_table, block_size, 1, True)

    def pad_cap(t: torch.Tensor) -> torch.Tensor:
        """Pad active [dp_rows, ...] metadata up to slab [capacity, ...] using -1 inactive sentinels."""
        out = torch.full((capacity, *t.shape[1:]), -1, dtype=t.dtype)
        out[:dp_rows] = t
        return out

    tp = int(case["tp"])
    active_ranks = int(case["active_dp"]) * tp

    def rep(t: torch.Tensor, *, idle_fill: int = -1) -> torch.Tensor:
        """Place active single-rank tensor on ranks [0, active_ranks) and fill idle ranks with *idle_fill*."""
        out = torch.full((ep_size, *t.shape), idle_fill, dtype=t.dtype)
        out[:active_ranks] = t.unsqueeze(0)
        return out.contiguous()

    # Distribute active logit rows across TP peers (each active rank covers up to max_logit_rows = 16 distinct rows).
    logit_rows = torch.full((ep_size, max_logit_rows), -1, dtype=torch.int32)
    for rank in range(active_ranks):
        start = (rank % tp) * max_logit_rows
        end = min(dp_rows, start + max_logit_rows)
        if end > start:
            logit_rows[rank, : end - start] = torch.arange(start, end, dtype=torch.int32)
    tap_rows = (
        rep(torch.arange(dp_rows, dtype=torch.int32))
        if case["dspark"]
        else torch.full((ep_size, 1), -1, dtype=torch.int32)
    )

    # Assign 6 distinct, strictly decreasing biases [2.0, 1.9, ..., 1.5] per (rank, layer) across
    # destination ranks (rank * topk + k + layer) % ep_size with rotating local slots. Because gate_weight=0,
    # every rank routes to 6 distinct ranks, and both full EP16 (16 active ranks: 96/16 = 6 sources/rank)
    # and half-active TP1 BS=8 (8 active ranks 0..7: 48/16 = 3 sources/rank) achieve exact 16-rank balance.
    local_experts = n_experts // ep_size
    bias_layers = torch.zeros((ep_size, n_layers, n_experts), dtype=torch.float32)
    for rank in range(ep_size):
        for layer in range(n_layers):
            for k in range(topk):
                dst_rank = (rank * topk + k + layer) % ep_size
                slot = (layer + k) % local_experts
                bias_layers[rank, layer, dst_rank * local_experts + slot] = 2.0 - 0.1 * k
    bias_all = bias_layers.reshape(ep_size, -1).contiguous()

    num_tokens = torch.zeros((ep_size,), dtype=torch.int32)
    num_tokens[:active_ranks] = dp_rows

    return {
        "window_slots": rep(pad_cap(win_slots.to(torch.int64))),
        "window_indices": rep(pad_cap(win_indices.to(torch.int32))),
        "c2a_compressed_slots": rep(pad_cap(c2a_slots.to(torch.int64))),
        "c1a_compressed_slots": rep(pad_cap(c1a_slots.to(torch.int64))),
        "c2a_index_block_table": rep(c2a_table),
        "c1a_index_block_table": rep(c1a_table),
        "token_to_req_indices": rep(pad_cap(req_ids)),
        "position_ids": rep(pad_cap(pos_ids)),
        "query_start_loc": rep(torch.arange(reqs_per_dp + 1, dtype=torch.int32) * rows_per_req, idle_fill=0),
        "state_block_table": rep(torch.arange(reqs_per_dp, dtype=torch.int32).reshape(reqs_per_dp, 1)),
        "moe_num_tokens": num_tokens.clone(),
        "attention_num_tokens": num_tokens.clone(),
        "logit_row_indices": logit_rows,
        "tap_row_indices": tap_rows,
        "correction_bias": bias_all,
    }, win_pages_per_req


def build_specs(*, compile_only: bool, case: dict[str, int | bool], l3_decode_fwd, kv_sources: int,
                c2a_sources: int, max_logit_rows: int, paged_slots, window_metadata,
                sliding_page_table, history_pool_size) -> list[TensorSpec]:
    """Introspect l3_decode_fwd's parameter annotations and build Golden TensorSpecs for all 40 layers."""
    m = C.FLASH
    sig = inspect.signature(l3_decode_fwd._func)
    reqs_per_dp = int(case["reqs_per_dp"])
    history_pages = history_pool_size(int(case["c1a_pages"]), reqs_per_dp)
    if compile_only:
        dummy_table = torch.zeros((reqs_per_dp, int(case["c1a_width"])), dtype=torch.int32)
        _, win_pages_per_req = sliding_page_table(
            dummy_table, torch.arange(reqs_per_dp, dtype=torch.int32), chunk_capacity=_SWA_CHUNK_CAPACITY,
        )
        meta = {}
    else:
        meta, win_pages_per_req = _build_metadata(
            case=case,
            block_size=C.BLOCK_SIZE,
            ep_size=C.EP_SIZE,
            n_layers=m.num_hidden_layers,
            n_experts=m.n_routed_experts,
            topk=m.num_experts_per_tok,
            max_logit_rows=max_logit_rows,
            paged_slots=paged_slots,
            window_metadata=window_metadata,
            sliding_page_table=sliding_page_table,
        )
    specs = []
    for name, param in sig.parameters.items():
        if name == "execute_layers":
            continue
        ann = param.annotation
        inner = getattr(ann, "inner_type", ann)
        shape = [
            _dyn_extent(d, case=case, win_pages_per_req=win_pages_per_req, history_pages=history_pages,
                        n_layers=m.num_hidden_layers, kv_sources=kv_sources, c2a_sources=c2a_sources)
            for d in inner.shape
        ]
        dtype = _DTYPE_MAP[inner.dtype]
        is_nz = getattr(inner, "layout", None) == pl.NZ
        if is_nz:
            # PyPTO's NZ boundary ABI packs [..., K, N] into 5D [prod(batch), N//c0, K//16, 16, c0].
            c0 = 32 if dtype == torch.int8 else 16
            shape = [math.prod(shape[:-2]), shape[-1] // c0, shape[-2] // 16, 16, c0]
        init = None
        if not compile_only:
            if name in meta:
                init = meta[name]
            # Small bounded synthetic values keep 40-layer activations well-scaled and finite (no FP16/BF16 overflow):
            #   x_hc=0.05, pre_mix=0.25 (uniform average over 4 mHC streams), norm=1.0, RoPE=(cos=1, sin=0),
            #   dequant scales & FP/BF16 projections = 1e-3, INT8 weights = 1 (layout-invariant across ND<->NZ).
            elif name == "x_hc":
                init = 0.05
            elif name == "pre_mix":
                init = 0.25
            elif name == "freqs_cos":
                init = 1.0
            elif name == "freqs_sin":
                init = 0.0
            elif name.endswith("_norm_weight"):
                init = 1.0
            elif name.endswith("_scale"):
                init = 1e-3
            elif name in ("routed_w1", "routed_w2", "routed_w3", "shared_w13", "shared_w2",
                          "wq_a", "wq_b", "wkv", "index_wq_b"):
                # Uniform int8=1 is invariant under ND<->NZ layout and keeps 506 GiB weight init fast.
                init = 1
            elif name in ("wo_a", "wo_b", "swa_wo_a", "swa_wo_b",
                          "c2a_compressor_wkv", "c2a_compressor_wgate", "c1a_compressor_wkv",
                          "index_wk", "index_weights_proj", "lm_head_weight"):
                init = 1e-3
            else:
                init = 0
        # Keep all fixed per-rank weights (both ND and 4D-logical NZ) resident on device via stacked upload.
        # golden/runner.py unflattens 5D [EP_SIZE * per_rank, Nb, Kb, 16, c0] NZ weights along EP_SIZE once
        # before prepare() dispatch, avoiding multi-second per-round PCIe H2D copies.
        resident = None if (name in _MUTABLE_NAMES or len(shape) < 2) else "stacked"
        specs.append(TensorSpec(name, shape, dtype, init_value=init, resident=resident))
    return specs


def _specs_bytes(specs: list[TensorSpec]) -> int:
    """Return the total byte footprint of *specs*."""
    return sum(math.prod(s.shape) * torch.empty((), dtype=s.dtype).element_size() for s in specs)


def _create_shared_tensor(spec: TensorSpec) -> torch.Tensor:
    """Allocate a contiguous shared-memory tensor directly in POSIX shm.

    Avoids the extra 620 GiB anonymous-RAM -> /dev/shm copy that create_tensor().share_memory_() triggers.
    """
    if isinstance(spec.init_value, torch.Tensor):
        t = spec.init_value.to(dtype=spec.dtype).cpu().contiguous()
        return t if t.is_shared() else t.share_memory_()
    nbytes = math.prod(spec.shape) * torch.empty((), dtype=spec.dtype).element_size()
    if nbytes > 0 and hasattr(torch.UntypedStorage, "_new_shared"):
        storage = torch.UntypedStorage._new_shared(nbytes)
        t = torch.empty(0, dtype=spec.dtype).set_(storage, 0, tuple(spec.shape))
        if spec.init_value is None or spec.init_value == 0:
            t.zero_()
        elif isinstance(spec.init_value, (int, float)):
            t.fill_(spec.init_value)
        else:
            t.copy_(spec.create_tensor())
        return t
    return spec.create_tensor().cpu().contiguous().share_memory_()


def wait_for_host(specs_or_bytes: list[TensorSpec] | int, *, peak_hbm_bytes: int | None = None) -> None:
    """Check all 16 chips are healthy and idle, with enough host RAM, /dev/shm, and HBM."""
    driver = Path("/usr/local/Ascend/driver/lib64/driver/libascend_hal.so")
    hal = ctypes.CDLL(str(driver) if driver.exists() else "libascend_hal.so")
    for rank in range(C.EP_SIZE):
        physical = ctypes.c_uint32(0xFFFFFFFF)
        if hal.drvDeviceGetPhyIdByIndex(rank, ctypes.byref(physical)) or physical.value != rank:
            raise RuntimeError(f"Expected physical device {rank} at logical index {rank}")
    total_host_bytes = specs_or_bytes if isinstance(specs_or_bytes, int) else _specs_bytes(specs_or_bytes)
    hbm_bytes = total_host_bytes if peak_hbm_bytes is None else peak_hbm_bytes
    min_ram = total_host_bytes + _HOST_RAM_HEADROOM_BYTES
    min_shm = total_host_bytes
    min_hbm_mib = math.ceil(hbm_bytes / C.EP_SIZE / (1 << 20)) + _CHIP_HBM_HEADROOM_MIB
    avail_mem = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024
    if avail_mem < min_ram:
        raise RuntimeError(
            f"40-layer Decode needs >={min_ram / (1 << 30):.1f} GiB free host RAM, got {avail_mem / (1 << 30):.1f} GiB"
        )
    avail_shm = shutil.disk_usage("/dev/shm").free
    if avail_shm < min_shm:
        raise RuntimeError(
            f"40-layer Decode needs >={min_shm / (1 << 30):.1f} GiB free /dev/shm, got {avail_shm / (1 << 30):.1f} GiB"
        )
    previous = None
    while True:
        report = subprocess.check_output(["npu-smi", "info"], text=True, timeout=15)
        cards, _, processes = report.partition("Process id")
        free = set(re.findall(r"No running processes found in NPU (\d+)", processes))
        healthy = re.findall(
            r"\|\s*(\d+)\s+Ascend910\s*\|\s*OK\s*\|[^\n]+\n"
            r"\|\s*([01])\s+(\d+)\s*\|[^|]+\|\s*0\s+[^|]*?(\d+)\s*/\s*(\d+)\s*\|",
            cards,
        )
        if not healthy and "Ascend910" not in cards:
            raise RuntimeError(f"Unable to parse Ascend910 chips from `npu-smi info` output:\n{report}")
        ready = {
            int(dev)
            for card, chip, dev, used, total in healthy
            if card in free and int(dev) == 2 * int(card) + int(chip) and int(total) - int(used) >= min_hbm_mib
        }
        missing = sorted(set(range(C.EP_SIZE)) - ready)
        if not missing:
            print(report, flush=True)
            return
        if missing != previous:
            print(report, flush=True)
            print("Waiting for healthy idle physical IDs:", missing, flush=True)
            previous = missing
        time.sleep(5)


def max_rank_samples(bench):
    """Return per-round max-rank effective_us samples after verifying all 16 EP ranks reported valid timings."""
    if bench is None or bench.fallback_flattened:
        raise ValueError("Missing grouped Decode measurements")
    ranks = bench.per_rank("effective")
    if len(ranks) != C.EP_SIZE or any(
        len(row) != bench.rounds or any(not math.isfinite(t) or t <= 0 for t in row)
        for row in ranks.values()
    ):
        raise ValueError("Missing or invalid EP16 effective_us samples")
    return bench.per_round("effective")


def _compare_snapshot(
    snap: dict[str, object],
    ref_path: str,
    min_cos: float,
    max_rel_l2: float = 0.05,
    min_id_match: float = 1.0,
    *,
    require_taps: bool = False,
) -> None:
    """Compare fused vs native 40-layer outputs (x_hc, logits, optional DSpark target_hidden, sampled_ids).

    Checks FP64 cosine similarity AND relative L2 error (catching uniform scaling errors that cosine alone
    misses), verifies snapshot case metadata when present, requires target_hidden for DSpark runs, and
    enforces sampled_ids exact-match ratio.
    """
    ref = torch.load(ref_path, weights_only=True)
    if "meta" in snap and "meta" in ref and snap["meta"] != ref["meta"]:
        raise RuntimeError(f"Snapshot case mismatch: current {snap['meta']} vs reference {ref['meta']}")
    keys = ["x_hc", "logits"] + (["target_hidden"] if require_taps else [])
    for key in keys:
        if key not in snap or key not in ref:
            raise RuntimeError(f"Missing required snapshot tensor '{key}' for A/B comparison")
        cur_t, base_t = snap[key], ref[key]
        if cur_t.shape != base_t.shape or cur_t.dtype != base_t.dtype:
            raise RuntimeError(
                f"Snapshot '{key}' shape/dtype mismatch: {tuple(cur_t.shape)}/{cur_t.dtype} vs "
                f"{tuple(base_t.shape)}/{base_t.dtype}"
            )
        cur = cur_t.double()
        base = base_t.double()
        if not torch.isfinite(cur).all() or not torch.isfinite(base).all():
            raise RuntimeError(f"Non-finite values in '{key}' during A/B comparison")
        diff = (cur - base).abs()
        max_abs = diff.max().item()
        mean_abs = diff.mean().item()
        diff_norm = torch.linalg.vector_norm(diff).item()
        cur_norm = torch.linalg.vector_norm(cur).item()
        base_norm = torch.linalg.vector_norm(base).item()
        if cur_norm == 0.0 and base_norm == 0.0:
            cos, rel_l2 = 1.0, 0.0
        elif cur_norm == 0.0 or base_norm == 0.0:
            cos, rel_l2 = 0.0, float("inf")
        else:
            cos = torch.dot(cur.reshape(-1), base.reshape(-1)).item() / (cur_norm * base_norm)
            rel_l2 = diff_norm / base_norm
        print(
            f"COMPARE {key}: max_abs={max_abs:.6f} mean_abs={mean_abs:.6f} rel_l2={rel_l2:.6f} cos={cos:.6f}",
            flush=True,
        )
        if not math.isfinite(cos) or cos < min_cos:
            raise RuntimeError(f"Output '{key}' cosine similarity {cos:.6f} < {min_cos:.6f}")
        if not math.isfinite(rel_l2) or rel_l2 > max_rel_l2:
            raise RuntimeError(f"Output '{key}' relative L2 error {rel_l2:.6f} > {max_rel_l2:.6f}")
    if "sampled_ids" not in snap or "sampled_ids" not in ref:
        raise RuntimeError("Missing required snapshot tensor 'sampled_ids' for A/B comparison")
    cur_ids, ref_ids = snap["sampled_ids"], ref["sampled_ids"]
    if cur_ids.shape != ref_ids.shape:
        raise RuntimeError(f"Snapshot 'sampled_ids' shape mismatch: {tuple(cur_ids.shape)} vs {tuple(ref_ids.shape)}")
    id_match = (cur_ids == ref_ids).float().mean().item()
    print(f"COMPARE sampled_ids: exact_ratio={id_match:.4f}", flush=True)
    if id_match < min_id_match:
        raise RuntimeError(f"Output 'sampled_ids' exact match ratio {id_match:.4f} < {min_id_match:.4f}")


def _snapshot_path(snapshot_dir: Path, case: dict[str, int | bool]) -> Path:
    """Return the canonical native A/B snapshot path for *case* inside *snapshot_dir*."""
    return snapshot_dir / f"native_tp{case['tp']}_bs{case['batch']}_seq{case['seq_len']}.pt"


def _finalize_case_outputs(
    *,
    case: dict[str, int | bool],
    fused: bool,
    tensors: dict[str, torch.Tensor],
    bench,
    benchmark: bool,
    max_logit_rows: int,
    save_out: str | None,
    compare_out: str | None,
    min_cos: float,
    max_rel_l2: float,
    min_id_match: float,
) -> None:
    """Validate finiteness, save/compare A/B snapshots, and report per-case 40L latency."""
    for name in ("x_hc", "logits"):
        if not torch.isfinite(tensors[name]).all():
            raise RuntimeError(f"Non-finite values in 40-layer output '{name}'")
    dp_rows = int(case["dp_rows"])
    active_ranks = int(case["active_dp"]) * int(case["tp"])
    group_logits = int(case["tp"]) * max_logit_rows
    if dp_rows > group_logits:
        print(f"NOTE: dp_rows={dp_rows} exceeds group LM-head capacity {group_logits}; "
              f"comparing first {group_logits} logit rows per DP group.", flush=True)
    snap: dict[str, object] = {
        "meta": {
            "tp": int(case["tp"]),
            "batch": int(case["batch"]),
            "active_dp": int(case["active_dp"]),
            "dspark": bool(case["dspark"]),
            "seq_len": int(case["seq_len"]),
            "dp_rows": dp_rows,
        },
        "x_hc": tensors["x_hc"][:active_ranks, :dp_rows].cpu(),
        "logits": tensors["logits"][:active_ranks].cpu(),
        "sampled_ids": tensors["sampled_ids"][:active_ranks, :, 0].cpu(),
    }
    if case["dspark"]:
        if not torch.isfinite(tensors["target_hidden"][:active_ranks]).all():
            raise RuntimeError("Non-finite values in 40-layer output 'target_hidden'")
        snap["target_hidden"] = tensors["target_hidden"][:active_ranks].cpu()
    if save_out:
        out_path = Path(save_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        torch.save(snap, tmp_path)
        tmp_path.replace(out_path)
        print("SAVED SNAPSHOT", save_out, flush=True)
    if benchmark:
        samples = max_rank_samples(bench)
        p50 = statistics.median(samples)
        fastest = min(statistics.median(row) for row in bench.per_rank("effective").values())
        # Estimated TPOT dividing target-model 40L latency by assumed DSpark acceptance length (no drafter here).
        extra = (
            f" | TPOT_est(acc=3.25)={p50 / 3.25:.3f} us | TPOT_est(acc=3.4)={p50 / 3.4:.3f} us"
            if case["dspark"] else ""
        )
        print(
            f"FWD 40L | tp={case['tp']} dp={case['dp']} bs={case['batch']} dspark={int(case['dspark'])} "
            f"seq={case['seq_len']} cap={case['capacity']} fused={int(fused)} | "
            f"max rank P50={p50:.3f} us | fastest rank median={fastest:.3f} us{extra}",
            flush=True,
        )
        print("Per-round max rank effective_us", samples, flush=True)
    if compare_out:
        _compare_snapshot(
            snap, compare_out, min_cos, max_rel_l2, min_id_match,
            require_taps=bool(case["dspark"]),
        )


def _upload_stacked_spec(rt, spec: TensorSpec, host: torch.Tensor, nz_names: set[str], world_size: int):
    """Upload one stacked resident spec (unflattening 4D logical NZ 5D -> 6D) and return (handle, arg)."""
    upload = host
    if (
        spec.name in nz_names
        and spec.direction not in ("out", "inout")
        and upload.ndim == 5
        and upload.shape[0] > world_size
        and upload.shape[0] % world_size == 0
    ):
        upload = upload.view(world_size, upload.shape[0] // world_size, *upload.shape[1:])
    handle = rt.alloc_stacked_tensor(upload)
    arg = _stacked_nz_argument(rt, handle) if spec.name in nz_names else handle
    return handle, arg


def _free_stacked_handles(rt, handles: list[tuple[str, object]]) -> None:
    """Release every stacked resident handle, logging rather than masking earlier errors."""
    for name, handle in handles:
        try:
            rt.free_stacked_tensor(handle)
        except Exception as exc:  # noqa: BLE001 — best-effort cleanup
            print(f"[RUN] warning: failed to free resident tensor {name}: {exc}", flush=True)


def _run_multi_case(
    *,
    args,
    cases: list[dict[str, int | bool]],
    devices: list[int],
    benchmark: bool,
    l3_decode_fwd,
    kv_sources: int,
    c2a_sources: int,
    max_logit_rows: int,
    paged_slots,
    window_metadata,
    sliding_page_table,
    history_pool_size,
) -> None:
    """Reuse one device-resident weight upload across multiple (batch, seq_len) cases sharing a compiled binary.

    Shared read-only weights (including freqs_cos/sin sized to max(rope_rows)) are allocated once directly in
    POSIX shared memory and registered via inherited_host_tensors so H2D upload avoids both the 620 GiB
    anonymous->shm copy and the 620 GiB staging memmove. Each case keeps its own freshly initialized mutable
    state and metadata tensors (also pre-allocated in shared memory before prepare()), and per-case [STRACE]
    slices isolate timing metrics cleanly.
    """
    if args.fused and args.snapshot_dir is not None:
        missing = [str(_snapshot_path(args.snapshot_dir, c)) for c in cases if not _snapshot_path(args.snapshot_dir, c).exists()]
        if missing:
            raise FileNotFoundError(f"Missing native snapshot(s) for --fused comparison: {missing}")

    # Size shared RoPE tables to the largest seq_len in the batch; decode_fwd indexes by position_ids (< seq_len).
    max_rope_rows = max(int(c["rope_rows"]) for c in cases)
    all_specs: list[list[TensorSpec]] = [
        build_specs(
            compile_only=False,
            case={**c, "rope_rows": max_rope_rows},
            l3_decode_fwd=l3_decode_fwd,
            kv_sources=kv_sources,
            c2a_sources=c2a_sources,
            max_logit_rows=max_logit_rows,
            paged_slots=paged_slots,
            window_metadata=window_metadata,
            sliding_page_table=sliding_page_table,
            history_pool_size=history_pool_size,
        )
        for c in cases
    ]
    shared_specs = [s for s in all_specs[0] if s.name not in _PER_CASE_NAMES]
    shared_sig = [(s.name, tuple(s.shape), s.dtype) for s in shared_specs]
    per_case_specs: list[list[TensorSpec]] = []
    for specs in all_specs:
        cur_shared = [(s.name, tuple(s.shape), s.dtype) for s in specs if s.name not in _PER_CASE_NAMES]
        if cur_shared != shared_sig:
            raise RuntimeError("Shared weight specs diverged across --cases entries")
        per_case_specs.append([s for s in specs if s.name in _PER_CASE_NAMES])

    shared_bytes = _specs_bytes(shared_specs)
    case_bytes = [_specs_bytes(cs) for cs in per_case_specs]
    if args.wait:
        wait_for_host(shared_bytes + sum(case_bytes), peak_hbm_bytes=shared_bytes + max(case_bytes))

    dist = DistributedConfig(device_ids=devices, num_sub_workers=0)
    cfg = normalize_config(dict(backend_type=args.platform, execution_mode=False, distributed_config=dist))
    compiled = _reload_from_dir(args.runtime_dir, cfg)
    for specs in all_specs:
        _validate_compiled_spec_abi(compiled, specs)

    metadata_getter = getattr(compiled, "_get_metadata", None)
    metadata = metadata_getter() if callable(metadata_getter) else None
    param_infos = metadata[0] if isinstance(metadata, tuple) and len(metadata) == 3 else ()
    if any(getattr(info, "is_distributed", False) for info in param_infos):
        raise RuntimeError("--cases does not support external Host windows")
    nz_names = {
        _strip_ssa_suffix(info.name) for info in param_infos
        if getattr(info, "layout", None) == "NZ" and len(info.shape or ()) == 5
    }

    t0 = time.monotonic()
    print(
        f"[MULTI] allocating {shared_bytes / (1 << 30):.1f} GiB shared weights + "
        f"{sum(case_bytes) / (1 << 30):.1f} GiB per-case state for {len(cases)} cases...",
        flush=True,
    )
    shared_tensors = {s.name: _create_shared_tensor(s) for s in shared_specs}
    per_case_tensors = [{s.name: _create_shared_tensor(s) for s in cs} for cs in per_case_specs]
    print(f"[MULTI] shared-memory tensors ready in {time.monotonic() - t0:.1f}s", flush=True)

    world_size = len(devices)
    rounds, warmup = _resident_loop_sizes() if benchmark else (1, 0)

    def _execute_all(log_path: Path | None) -> None:
        prepared = compiled.prepare(
            cfg,
            persistent=True,
            reset_persistent_windows=False,
            inherited_host_tensors=list(shared_tensors.values()),
        )
        with prepared as rt:
            shared_handles: list[tuple[str, object]] = []
            shared_args: dict[str, object] = {}
            try:
                t_up = time.monotonic()
                for s in shared_specs:
                    if s.is_resident:
                        handle, arg = _upload_stacked_spec(rt, s, shared_tensors[s.name], nz_names, world_size)
                        shared_handles.append((s.name, handle))
                        shared_args[s.name] = arg
                    else:
                        shared_args[s.name] = shared_tensors[s.name]
                print(
                    f"[MULTI] uploaded {len(shared_handles)} shared resident tensors in {time.monotonic() - t_up:.1f}s",
                    flush=True,
                )
                for case, full_specs, c_specs, c_tensors in zip(
                    cases, all_specs, per_case_specs, per_case_tensors, strict=True,
                ):
                    case_handles: list[tuple[str, object]] = []
                    case_resident_args: dict[str, object] = {}
                    try:
                        # Upload this case's tiny resident metadata (<1.5 MiB) to match single-case ABI exactly.
                        for s in c_specs:
                            if s.is_resident:
                                handle, arg = _upload_stacked_spec(rt, s, c_tensors[s.name], nz_names, world_size)
                                case_handles.append((s.name, handle))
                                case_resident_args[s.name] = arg
                        ordered_args = [
                            shared_args[s.name]
                            if s.name in shared_args
                            else case_resident_args.get(s.name, c_tensors[s.name])
                            for s in full_specs
                        ]
                        stats = None
                        if benchmark:
                            assert log_path is not None
                            sys.stderr.flush()
                            start_offset = log_path.stat().st_size
                            for _ in range(warmup + rounds):
                                rt(*ordered_args, config=cfg)
                            sys.stderr.flush()
                            time.sleep(0.05)
                            try:
                                os.fsync(2)
                            except OSError:
                                pass
                            end_offset = log_path.stat().st_size
                            with open(log_path, "rb") as fh:
                                fh.seek(start_offset)
                                case_log = fh.read(end_offset - start_offset).decode("utf-8", errors="replace")
                            stats = _parse_stats_from_strace(
                                case_log, rounds=rounds, warmup=warmup, distributed=True,
                            )
                            if not stats.host_wall_us:
                                raise RuntimeError(
                                    f"No [STRACE] markers captured for bs={case['batch']} seq={case['seq_len']}"
                                )
                            _report_bench(stats, compiled, l3=True, resident=True)
                        else:
                            rt(*ordered_args, config=cfg)

                        snap_str = str(_snapshot_path(args.snapshot_dir, case)) if args.snapshot_dir is not None else None
                        _finalize_case_outputs(
                            case=case,
                            fused=args.fused,
                            tensors=c_tensors,
                            bench=stats,
                            benchmark=benchmark,
                            max_logit_rows=max_logit_rows,
                            save_out=None if args.fused else snap_str,
                            compare_out=snap_str if args.fused else None,
                            min_cos=args.min_cos,
                            max_rel_l2=args.max_rel_l2,
                            min_id_match=args.min_id_match,
                        )
                    finally:
                        _free_stacked_handles(rt, case_handles)
            finally:
                _free_stacked_handles(rt, shared_handles)

    if not benchmark:
        _execute_all(None)
        return

    from pypto.runtime.bench import _STRACE_LOG_LEVEL, _capture_fd_stderr, _parse_stats_from_strace
    from pypto.runtime.log_config import configure_log, current_level

    prior_level = current_level()
    configure_log(_STRACE_LOG_LEVEL)
    try:
        with tempfile.TemporaryDirectory(prefix="pypto-bench-multi-") as tmp:
            log_path = Path(tmp) / "strace.log"
            try:
                with _capture_fd_stderr(log_path):
                    _execute_all(log_path)
            except Exception:
                captured = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
                if captured:
                    print(captured[-65536:], file=sys.stderr, end="")
                raise
    finally:
        configure_log(prior_level)


def main() -> None:
    """Configure topology, compile or execute all 40 Decode layers, and report A/B accuracy and latency."""
    parser, args = _parse_args()
    devices = [int(x) for x in args.device.split(",") if x]
    if len(devices) != C.EP_SIZE or len(set(devices)) != C.EP_SIZE or min(devices) < 0:
        parser.error(f"EP{C.EP_SIZE} requires {C.EP_SIZE} distinct nonnegative device IDs")
    if args.wait and devices != list(range(C.EP_SIZE)):
        parser.error("--wait requires the full physical device range 0-15")
    if not (math.isfinite(args.min_cos) and 0.0 <= args.min_cos <= 1.0):
        parser.error(f"--min-cos must be in [0, 1], got {args.min_cos}")
    if not (math.isfinite(args.max_rel_l2) and args.max_rel_l2 >= 0.0):
        parser.error(f"--max-rel-l2 must be a finite nonnegative number, got {args.max_rel_l2}")
    if not (math.isfinite(args.min_id_match) and 0.0 <= args.min_id_match <= 1.0):
        parser.error(f"--min-id-match must be in [0, 1], got {args.min_id_match}")
    if args.save_out and args.compare_out and Path(args.save_out).resolve() == Path(args.compare_out).resolve():
        parser.error("--save-out and --compare-out must not refer to the same file")
    if args.cases is not None:
        if args.runtime_dir is None:
            parser.error("--cases requires --runtime-dir")
        if args.save_out or args.compare_out:
            parser.error("--cases uses --snapshot-dir instead of --save-out/--compare-out")
        cases = _parse_cases(parser, args)
        case = cases[0]
    else:
        if args.snapshot_dir is not None:
            parser.error("--snapshot-dir requires --cases")
        case = _resolve_case(parser, args)
        cases = [case]
    C.configure(
        tp=int(case["tp"]),
        request_slots=int(case["reqs_per_dp"]),
        decode_capacity=int(case["capacity"]),
        capture_decode_taps=bool(case["dspark"]),
        fused_moe=args.fused,
    )
    runtime_meta = {
        "tp": int(C.TP_SIZE),
        "capacity": int(C.DECODE_CAPACITY),
        "packed": bool(C.PACKED_ROUTED_WEIGHTS),
        "dspark": bool(C.CAPTURE_DECODE_TAPS),
        "fused": bool(C.FUSED_MOE),
    }
    if args.runtime_dir:
        kcfg = args.runtime_dir / "next_levels/l2_decode_fwd/kernel_config.py"
        if not kcfg.exists():
            parser.error(f"Missing kernel_config.py in {args.runtime_dir}")
        if ("fusedmoe_aic" in kcfg.read_text()) != args.fused:
            parser.error("The selected artifact and --fused must match")
        case_file = args.runtime_dir / "bench_case.json"
        if not case_file.exists():
            parser.error(f"Missing bench_case.json in {args.runtime_dir}; rebuild with --prepare to record static topology")
        saved = json.loads(case_file.read_text())
        if saved != runtime_meta:
            parser.error(f"Prepared artifact config {saved} does not match requested {runtime_meta}")
    from decode_fwd import C2A_SOURCE_COUNT, KV_SOURCE_COUNT, MAX_LOGIT_ROWS, l3_decode_fwd
    from utils import history_pool_size, paged_slots, sliding_page_table, window_metadata

    compile_only = args.compile_only or args.prepare
    benchmark = not compile_only and _bench_enabled()

    if args.cases is not None:
        _run_multi_case(
            args=args,
            cases=cases,
            devices=devices,
            benchmark=benchmark,
            l3_decode_fwd=l3_decode_fwd,
            kv_sources=KV_SOURCE_COUNT,
            c2a_sources=C2A_SOURCE_COUNT,
            max_logit_rows=MAX_LOGIT_ROWS,
            paged_slots=paged_slots,
            window_metadata=window_metadata,
            sliding_page_table=sliding_page_table,
            history_pool_size=history_pool_size,
        )
        return

    specs = build_specs(
        compile_only=compile_only,
        case=case,
        l3_decode_fwd=l3_decode_fwd,
        kv_sources=KV_SOURCE_COUNT,
        c2a_sources=C2A_SOURCE_COUNT,
        max_logit_rows=MAX_LOGIT_ROWS,
        paged_slots=paged_slots,
        window_metadata=window_metadata,
        sliding_page_table=sliding_page_table,
        history_pool_size=history_pool_size,
    )
    if not compile_only and args.wait:
        wait_for_host(specs)
    dist = DistributedConfig(device_ids=devices, num_sub_workers=0)
    # `execute_layers` is a boolean constexpr switch (0=skip, non-zero=run all 40 layers); specialize it explicitly.
    result = run(
        fn=l3_decode_fwd if args.runtime_dir else l3_decode_fwd.specialize(execute_layers=1),
        specs=specs,
        golden_fn=None,
        compile_only=compile_only,
        runtime_dir=str(args.runtime_dir) if args.runtime_dir else None,
        persistent=True,
        reset_persistent_windows=False,
        return_tensors=not compile_only,
        config=dict(backend_type=args.platform, execution_mode=False, distributed_config=dist),
    )
    if not result.passed:
        raise RuntimeError(result.error or "40-layer Decode run failed")

    if args.prepare:
        from pypto.runtime.distributed_runner import _assemble_chip_callables

        _assemble_chip_callables(DistributedCompiledProgram.from_dir(result.work_dir))
        (Path(result.work_dir) / "bench_case.json").write_text(json.dumps(runtime_meta, sort_keys=True))
        print("BINARY READY", result.work_dir, flush=True)
    elif compile_only:
        (Path(result.work_dir) / "bench_case.json").write_text(json.dumps(runtime_meta, sort_keys=True))
        print("GRAPH READY", result.work_dir, flush=True)
    else:
        _finalize_case_outputs(
            case=case,
            fused=args.fused,
            tensors=result.tensors,
            bench=result.bench,
            benchmark=benchmark,
            max_logit_rows=MAX_LOGIT_ROWS,
            save_out=args.save_out,
            compare_out=args.compare_out,
            min_cos=args.min_cos,
            max_rel_l2=args.max_rel_l2,
            min_id_match=args.min_id_match,
        )


if __name__ == "__main__":
    main()
