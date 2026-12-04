# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ctx_prep_fold`` (ctx lever; needs ``prep_vec`` and ``prep_gate_inplace``): a context call's prep and the
trtllm-gen context preprocess's writes in one launch, and the preprocess call standing down.

On a pure context step every attention module whose prep is ``preattn_prep_vec`` with the gate in place runs, instead
of the prep, ``op.ctx_prep_fold``: the prep's per-head values (bit for bit ``preattn_prep_vec``'s) and the writes the
context FMHA reads -- K / V into the paged FP8 cache, Q in E4M3 into the attention workspace's query buffer, the
FMHA's scale words and the cumulative query / key lengths -- exactly where and as the context preprocess
(``thop.trtllm_gen_context_preprocess``: the decoder-info kernel and ``applyBiasRopeUpdateKVCacheV2``) writes them.
The fused BF16 operand is not written. The attention call then runs with that preprocess call replaced, for both
routes that make it (``flashinfer_trtllm_gen.FlashInferTrtllmGenFmha.run_context`` on the sliding-window layers and
``kernels.context_gen_fmha.library.engine_context_preprocess`` on the global layers' FUSE / MI routes), by one that
checks the call against what the fold wrote (``CtxFolded.mismatch``) and returns the real call's outputs built host
side from the same arguments (``CtxFolded.outputs``: workspace views by the C++ context layout,
``thop.build_trtllm_gen_kv_cache_metadata``'s pool view and block tables). A call that does not match runs the prep
into the operand and then the real preprocess, which rewrites the same bytes.

The fold object is the attention module's ``_d8_fold`` (the hook the gen lever ``prep_append_fold`` uses:
``takes`` / ``decline`` / ``prep`` / ``scope`` / ``after``), so ``Dep8Attention`` itself is unchanged.

``MUSESPARK_OPEN_DEP8_CTX_FOLD_SHADOW=1``: every folded call keeps the preprocess: the fold's Q, scale words,
cumulative lengths and the K / V rows it wrote are copied, the prep and the real preprocess run, and the copies are
compared on the device with what the real call wrote (per-rank mismatch counters, one INFO line a minute; a mismatch
raises at the next line).
"""

from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch

from tensorrt_llm.logger import logger

from ...dispatch import TAG

SHADOW_ENV = "MUSESPARK_OPEN_DEP8_CTX_FOLD_SHADOW"
#: Rows from which a context call folds (above every prefill CUDA-graph bucket: eager calls only).
MIN_ROWS = 1025
LOG_EVERY_S = 60.0

#: The context preprocess binding's positional parameters, in order (``FlashInferTrtllmGenFmha.run_context``).
PREPROCESS_ARGS = (
    "qkv_input", "workspace", "sequence_lengths", "context_lengths", "kv_cache_block_offsets",
    "host_kv_cache_pool_pointers", "host_kv_cache_pool_mapping", "kv_scale_orig_quant", "kv_scale_quant_orig",
    "attention_output_orig_quant", "rotary_inv_freq", "rotary_cos_sin", "mrope_rotary_cos_sin", "layer_idx",
    "num_heads", "num_kv_heads", "head_size", "tokens_per_block", "mask_type", "kv_cache_quant_mode",
    "max_attention_window_size", "cyclic_attention_window_size", "num_tokens", "batch_size", "input_seq_length",
    "max_past_kv_length", "rotary_embedding_dim", "rotary_embedding_base", "rotary_embedding_scale_type",
    "rotary_embedding_scale", "rotary_embedding_max_positions", "position_embedding_type", "bmm1_scale", "bmm2_scale",
    "attention_chunk_size", "fp8_context_fmha", "paged_context_fmha", "is_mla_enable", "multi_processor_count",
    "total_num_blocks", "kv_factor", "need_build_kv_cache_metadata", "cross_kv", "cross_attention",
)


def _ptr(t) -> int:
    return t.data_ptr() if isinstance(t, torch.Tensor) else 0


def _view(workspace: torch.Tensor, offset: int, size: int, dtype: torch.dtype) -> torch.Tensor:
    """``WorkspaceAccessor::tensor``: ``size`` bytes at ``offset`` as a 1-D ``dtype`` tensor."""
    return workspace.view(torch.uint8).reshape(-1)[offset: offset + size].view(dtype)


def context_layout(dtype, batch: int, rows: int, heads: int, rotary_dim: int) -> dict:
    from tensorrt_llm.bindings.internal import thop

    return dict(thop.get_trtllm_gen_context_workspace_layout(dtype, batch, rows, heads, 64, rotary_dim, True, True,
                                                             False))


def window_left(cyclic: int, max_past: int, chunk: int) -> int:
    """``computeWindowLeft`` of the C++ preprocess (chunked attention is refused before)."""
    return cyclic - 1 if 0 < cyclic < max_past else -1


@dataclass
class CtxFolded:
    """What one folded prep wrote, and the preprocess call that may skip its launch."""

    operand: torch.Tensor
    raw: torch.Tensor
    prep_args: tuple
    rows: int
    batch: int
    num_heads: int
    num_kv_heads: int
    workspace_ptr: int
    layout: dict
    seq_lens_ptr: int
    ctx_lens_ptr: int
    block_offsets_ptr: int
    pool_pointers: torch.Tensor
    pool_mapping: torch.Tensor
    orig_quant_ptr: int
    quant_orig_ptr: int
    layer_idx: int
    tokens_per_block: int
    total_num_blocks: int
    quant_mode: int
    bmm1_host: float
    consumed: bool = field(default=False)
    fallback: Optional[str] = field(default=None)

    def mismatch(self, args: tuple, kwargs: dict) -> Optional[str]:
        """Why this preprocess call is not the one the fold stood in for, or ``None``."""
        if kwargs or len(args) != len(PREPROCESS_ARGS):
            return f"called with {len(args)} positional and {sorted(kwargs)} keyword arguments"
        a = dict(zip(PREPROCESS_ARGS, args))
        qkv, workspace = a["qkv_input"], a["workspace"]
        checks = (
            (qkv.data_ptr() != self.operand.data_ptr() or tuple(qkv.shape) != tuple(self.operand.shape),
             "not the fold's operand"),
            (workspace.data_ptr() != self.workspace_ptr, "another workspace"),
            (workspace.numel() * workspace.element_size() < self.layout["total_size"], "a workspace below its layout"),
            (context_layout(qkv.dtype, int(a["batch_size"]), int(a["num_tokens"]), int(a["num_heads"]),
                            int(a["rotary_embedding_dim"])) != self.layout, "another workspace layout"),
            (_ptr(a["sequence_lengths"]) != self.seq_lens_ptr, "other sequence lengths"),
            (_ptr(a["context_lengths"]) != self.ctx_lens_ptr, "other context lengths"),
            (_ptr(a["kv_cache_block_offsets"]) != self.block_offsets_ptr, "other block offsets"),
            (a["host_kv_cache_pool_pointers"] is not self.pool_pointers, "other pool pointers"),
            (a["host_kv_cache_pool_mapping"] is not self.pool_mapping, "another pool mapping"),
            (_ptr(a["kv_scale_orig_quant"]) != self.orig_quant_ptr, "another quant scale"),
            (_ptr(a["kv_scale_quant_orig"]) != self.quant_orig_ptr, "another dequant scale"),
            (a["attention_output_orig_quant"] is not None, "a quantized output"),
            (a["mrope_rotary_cos_sin"] is not None, "mrope"),
            (int(a["layer_idx"]) != self.layer_idx, "another layer"),
            ((int(a["num_heads"]), int(a["num_kv_heads"]), int(a["head_size"])) != (self.num_heads, self.num_kv_heads, 64),
             "other heads"),
            (int(a["tokens_per_block"]) != self.tokens_per_block, "other pages"),
            (int(a["kv_cache_quant_mode"]) != self.quant_mode, "another cache mode"),
            (int(a["num_tokens"]) != self.rows or int(a["batch_size"]) != self.batch, "other rows / sequences"),
            (int(a["position_embedding_type"]) != 0, "a rotary append"),
            (float(a["bmm1_scale"]) != self.bmm1_host, "another bmm1 scale"),
            (int(a["attention_chunk_size"]) != 0, "chunked attention"),
            (not bool(a["fp8_context_fmha"]), "a non-FP8 context FMHA"),
            (bool(a["is_mla_enable"]), "MLA"),
            (int(a["total_num_blocks"]) != self.total_num_blocks or int(a["kv_factor"]) != 2, "another pool"),
            (not bool(a["need_build_kv_cache_metadata"]), "no cache metadata asked"),
            (a["cross_kv"] is not None or bool(a["cross_attention"]), "cross attention"),
        )
        for failed, reason in checks:
            if failed:
                return reason
        return None

    def outputs(self, args: tuple) -> tuple:
        """What the real call returns, built host-side from the same arguments."""
        from tensorrt_llm.bindings.internal import thop

        a = dict(zip(PREPROCESS_ARGS, args))
        ws, lay = a["workspace"], self.layout
        kv_pool, block_tables, kv_scale_pool = thop.build_trtllm_gen_kv_cache_metadata(
            a["host_kv_cache_pool_pointers"], a["host_kv_cache_pool_mapping"], a["kv_cache_block_offsets"],
            int(a["layer_idx"]), int(a["num_kv_heads"]), int(a["tokens_per_block"]), int(a["head_size"]),
            int(a["kv_factor"]), int(a["total_num_blocks"]), int(a["kv_cache_quant_mode"]), 0, int(a["batch_size"]),
            a["qkv_input"].dtype)
        q_buf = _view(ws, lay["q_buf_offset"], lay["q_buf_size"], torch.uint8)
        bmm1 = _view(ws, lay["fmha_bmm1_scale_offset"], lay["fmha_bmm1_scale_size"], torch.float32)
        bmm2 = _view(ws, lay["fmha_bmm2_scale_offset"], lay["fmha_bmm2_scale_size"], torch.float32)
        fmha_ws = (torch.empty(0, dtype=torch.uint8, device=ws.device) if lay["trtllm_gen_workspace_size"] == 0
                   else _view(ws, lay["trtllm_gen_workspace_offset"], lay["trtllm_gen_workspace_size"], torch.uint8))
        cu_q = _view(ws, lay["cu_q_seqlens_offset"], lay["cu_seqlens_size"], torch.int32)
        cu_kv = _view(ws, lay["cu_kv_seqlens_offset"], lay["cu_seqlens_size"], torch.int32)
        return (q_buf.view(self.rows, self.num_heads, 64), kv_pool, block_tables, kv_scale_pool, bmm1, bmm2, fmha_ws,
                cu_q, cu_kv, int(a["input_seq_length"]), int(a["max_past_kv_length"]),
                window_left(int(a["cyclic_attention_window_size"]), int(a["max_past_kv_length"]),
                            int(a["attention_chunk_size"])))

    def run_prep(self) -> None:
        """The prep into the operand (a fallback or the shadow arm needs the operand the fold did not write)."""
        from ...ops.attention.preattn_prep_vec import preattn_prep_vec

        operand, _gate = preattn_prep_vec(self.raw, *self.prep_args, gate_inplace=True)
        self.operand.copy_(operand)


class _Shadow:
    """The shadow arm's device counters: [calls compared, differing calls]."""

    def __init__(self, device):
        self.counts = torch.zeros(2, dtype=torch.int64, device=device)

    def compare(self, folded: CtxFolded, real, args: tuple, before: dict) -> None:
        a = dict(zip(PREPROCESS_ARGS, args))
        diff = torch.zeros(1, dtype=torch.int64, device=self.counts.device)
        diff += (real[0].reshape(-1)[: folded.rows * folded.num_heads * 64] != before["q"]).any().to(torch.int64)
        diff += (real[4].view(torch.int32) != before["bmm1"].view(torch.int32)).any().to(torch.int64)
        diff += (real[5].view(torch.int32) != before["bmm2"].view(torch.int32)).any().to(torch.int64)
        n = folded.batch + 1
        diff += (real[7][:n] != before["cu_q"]).any().to(torch.int64)
        diff += (real[8][:n] != before["cu_kv"]).any().to(torch.int64)
        diff += (real[1].view(torch.uint8)[before["blocks"]] != before["kv"]).any().to(torch.int64)
        self.counts[0] += 1
        self.counts[1] += (diff > 0).to(torch.int64)[0]


class _ElidingThop:
    """``thop`` whose context preprocess stands down for one folded prep (or, shadowed, is compared with it)."""

    def __init__(self, real, folded: CtxFolded, shadow: Optional[_Shadow]):
        self._real, self._folded, self._shadow = real, folded, shadow

    def __getattr__(self, name):
        return getattr(self._real, name)

    def trtllm_gen_context_preprocess(self, *args, **kwargs):
        folded = self._folded
        reason = folded.mismatch(args, kwargs) if not folded.consumed else "a second call"
        if reason is None and self._shadow is None:
            folded.consumed = True
            return folded.outputs(args)
        if reason is not None and folded.fallback is None:
            folded.fallback = reason
            logger.warning_once(f"{TAG} dep8 ctx lever ctx_prep_fold: the context preprocess runs after the folded prep "
                                f"({reason})", key=f"musespark_open.ctx_prep_fold.mismatch_{reason}")
        before = None
        if reason is None:  # shadow: what the fold wrote, before the real call rewrites it
            out = folded.outputs(args)
            a = dict(zip(PREPROCESS_ARGS, args))
            seq_lens, ctx_lens = a["sequence_lengths"], a["context_lengths"]
            tables = out[2]
            pages = []
            for b in range(folded.batch):  # the K / V pages this call's rows write (host ints: shadow arm only)
                lo, hi = int(seq_lens[b]) - int(ctx_lens[b]), int(seq_lens[b])
                cols = torch.arange(lo // folded.tokens_per_block, (hi - 1) // folded.tokens_per_block + 1,
                                    device=tables.device)
                pages.append(tables[b, 0, cols])
                pages.append(tables[b, 1, cols])
            blocks = torch.cat(pages).long()
            before = {"q": out[0].reshape(-1)[: folded.rows * folded.num_heads * 64].clone(),
                      "bmm1": out[4].clone(), "bmm2": out[5].clone(), "cu_q": out[7][: folded.batch + 1].clone(),
                      "cu_kv": out[8][: folded.batch + 1].clone(), "blocks": blocks,
                      "kv": out[1].view(torch.uint8)[blocks].clone()}
            folded.consumed = True
        folded.run_prep()
        real = self._real.trtllm_gen_context_preprocess(*args, **kwargs)
        if before is not None:
            self._shadow.compare(folded, real, args, before)
        return real


class _NS:
    """``Dep8Attention._d8_fold_prep``'s ``fold.mr._is_shape_decline`` (every decline here is counted, none logged)."""

    @staticmethod
    def _is_shape_decline(reason: str) -> bool:
        return True


class CtxPrepFold:
    """The model's ctx fold (shared by every module that has it): decisions, the launch, the swap, the counts."""

    def __init__(self, shadow: bool = False, min_rows: int = MIN_ROWS):
        from tensorrt_llm._torch.attention.backends.fmha import flashinfer_trtllm_gen as fig

        from ..context_gen_fmha import library as lib

        self.fig, self.lib = fig, lib
        self.mr = _NS()
        self.min_rows = int(min_rows)
        self.shadow = _Shadow(torch.device("cuda", torch.cuda.current_device())) if shadow else None
        self.counts: Dict[str, int] = {"folded": 0, "consumed": 0, "fallback": 0, "declined": 0, "unconsumed": 0}
        self.reasons: Dict[str, int] = {}
        self._last_log = time.monotonic()
        self._cu: Dict[tuple, torch.Tensor] = {}

    # ------------------------------------------------------------------ decisions
    def takes(self, md) -> bool:
        seqs = int(getattr(md, "num_seqs", 0) or 0)
        return (seqs > 0 and int(getattr(md, "num_contexts", -1)) == seqs and int(getattr(md, "num_tokens", 0)) >= self.min_rows
                and not torch.cuda.is_current_stream_capturing())

    def decline(self, attention, qkv: torch.Tensor, md) -> Optional[str]:
        from tensorrt_llm.quantization.mode import QuantMode

        from ...ops.attention.preattn_prep_vec import preattn_prep_vec

        attn = attention.attn
        mode = QuantMode(int(getattr(attn, "quant_mode", 0)))
        rows, seqs = int(qkv.shape[0]), int(md.num_seqs)
        checks = (
            (attention._d8_prep is not preattn_prep_vec or not attention._d8_prep_gate_inplace, "not prep_vec in place"),
            (int(md.num_tokens) != rows, f"{rows} rows other than the step's tokens"),
            (seqs > 64, f"{seqs} sequences"),
            (getattr(attn, "position_embedding_type", None) != 0, "a rotary append"),
            (not mode.has_fp8_kv_cache() or mode.has_fp4_kv_cache(), "the KV cache is not FP8"),
            (getattr(md, "kv_cache_manager", None) is None or getattr(md, "kv_cache_block_offsets", None) is None,
             "no paged KV cache"),
            (getattr(md, "is_cross", False), "cross attention"),
            (getattr(md, "effective_workspace", None) is None, "no attention workspace"),
            (getattr(attn, "kv_scale_orig_quant", None) is None or getattr(attn, "kv_scale_quant_orig", None) is None,
             "no KV scales"),
        )
        for failed, reason in checks:
            if failed:
                return reason
        tpb = int(md.tokens_per_block)
        if not tpb or tpb & (tpb - 1):
            return f"{tpb}-token pages"
        layout = context_layout(qkv.dtype, seqs, rows, attention.num_heads, int(attn.rope_params.dim))
        ws = md.effective_workspace
        if ws.numel() * ws.element_size() < layout["total_size"]:
            return "a workspace the attention grows first"
        return None

    def declined(self, reason: str) -> None:
        self.counts["declined"] += 1
        self.reasons[reason] = self.reasons.get(reason, 0) + 1

    # ------------------------------------------------------------------ the fold
    def _cu_q(self, md, ctx_lens: torch.Tensor, seqs: int) -> torch.Tensor:
        """The call's query offsets ``[0, cumsum(ctx_lens)]`` on the device, built once per step (keyed by the step's
        lengths tensor and its row count)."""
        key = (ctx_lens.data_ptr(), seqs, int(md.num_tokens), id(md))
        cu = self._cu.get(key)
        if cu is None:
            if len(self._cu) > 4:
                self._cu.clear()
            cu = torch.zeros(seqs + 1, dtype=torch.int32, device=ctx_lens.device)
            torch.cumsum(ctx_lens[:seqs], 0, out=cu[1:])
            self._cu[key] = cu
        return cu

    def prep(self, attention, qkv: torch.Tensor, position_ids: Optional[torch.Tensor], md):
        from tensorrt_llm._torch.attention.backends.fmha.utils import get_bmm1_scale
        from tensorrt_llm.bindings.internal import thop

        from .op import ctx_prep_fold

        attn = attention.attn
        rows, seqs = int(qkv.shape[0]), int(md.num_seqs)
        H, G = attention.num_heads, attention.num_key_value_heads
        layer_idx = attn.get_local_layer_idx(md)
        total_num_blocks = _total_num_blocks(attn, md)
        kv_pool, block_tables, _ = thop.build_trtllm_gen_kv_cache_metadata(
            md.host_kv_cache_pool_pointers, md.host_kv_cache_pool_mapping, md.kv_cache_block_offsets, layer_idx, G,
            md.tokens_per_block, attention.head_dim, 2, total_num_blocks, attn.quant_mode, 0, seqs, qkv.dtype)
        layout = context_layout(qkv.dtype, seqs, rows, H, int(attn.rope_params.dim))
        ws = md.effective_workspace
        q8 = _view(ws, layout["q_buf_offset"], layout["q_buf_size"], torch.uint8)[: rows * H * 64]
        q8 = q8.view(torch.float8_e4m3fn).view(rows, H, 64)
        bmm1 = _view(ws, layout["fmha_bmm1_scale_offset"], layout["fmha_bmm1_scale_size"], torch.float32)
        bmm2 = _view(ws, layout["fmha_bmm2_scale_offset"], layout["fmha_bmm2_scale_size"], torch.float32)
        cu_q_out = _view(ws, layout["cu_q_seqlens_offset"], layout["cu_seqlens_size"], torch.int32)
        cu_kv_out = _view(ws, layout["cu_kv_seqlens_offset"], layout["cu_seqlens_size"], torch.int32)
        seq_lens, ctx_lens = md.kv_lens_cuda_runtime, md.prompt_lens_cuda_runtime
        rope = not attention.skip_rope
        cos_sin = attention.rotary_emb.rotary_cos_sin if rope else None
        pos = position_ids.reshape(-1) if rope else None
        eps, q_scale = attention.q_norm.variance_epsilon, attention.scale_query_by
        bmm1_host = get_bmm1_scale(attn)
        ctx_prep_fold(qkv, cos_sin, pos, H, G, eps, q_scale, q8, kv_pool, block_tables, self._cu_q(md, ctx_lens, seqs),
                      seq_lens, ctx_lens, attn.kv_scale_orig_quant, attn.kv_scale_quant_orig, bmm1, bmm2, cu_q_out,
                      cu_kv_out, bmm1_host, int(md.tokens_per_block))
        operand = torch.empty(rows, (H + 2 * G) * 64, dtype=qkv.dtype, device=qkv.device)
        gate = qkv[:, : 2 * H * 64].view(rows, H, 128)[:, :, 64:]
        folded = CtxFolded(
            operand=operand, raw=qkv, prep_args=(cos_sin, pos, H, G, eps, q_scale, False), rows=rows, batch=seqs,
            num_heads=H, num_kv_heads=G, workspace_ptr=ws.data_ptr(), layout=layout, seq_lens_ptr=seq_lens.data_ptr(),
            ctx_lens_ptr=ctx_lens.data_ptr(), block_offsets_ptr=md.kv_cache_block_offsets.data_ptr(),
            pool_pointers=md.host_kv_cache_pool_pointers, pool_mapping=md.host_kv_cache_pool_mapping,
            orig_quant_ptr=attn.kv_scale_orig_quant.data_ptr(), quant_orig_ptr=attn.kv_scale_quant_orig.data_ptr(),
            layer_idx=layer_idx, tokens_per_block=int(md.tokens_per_block), total_num_blocks=total_num_blocks,
            quant_mode=int(attn.quant_mode), bmm1_host=float(bmm1_host))
        self.counts["folded"] += 1
        return operand, gate, folded

    @contextlib.contextmanager
    def scope(self, folded: CtxFolded):
        fig, lib = self.fig, self.lib
        real_fig, real_lib = fig.thop, lib.thop
        fig.thop = _ElidingThop(real_fig, folded, self.shadow)
        lib.thop = _ElidingThop(real_lib, folded, self.shadow)
        try:
            yield
        finally:
            fig.thop, lib.thop = real_fig, real_lib

    def after(self, layer_idx: int, folded: CtxFolded) -> None:
        if folded.fallback is not None:
            self.counts["fallback"] += 1
        elif folded.consumed:
            self.counts["consumed"] += 1
        else:
            self.counts["unconsumed"] += 1
            raise RuntimeError(f"{TAG} dep8 ctx lever ctx_prep_fold: layer {layer_idx}'s attention made no context "
                               "preprocess call after the folded prep (its operand was not written)")
        now = time.monotonic()
        if now - self._last_log >= LOG_EVERY_S:
            self._last_log = now
            extra = ""
            if self.shadow is not None:
                compared, differing = (int(x) for x in self.shadow.counts.tolist())
                extra = f"; shadow: {compared} calls compared, {differing} differing"
                if differing:
                    raise RuntimeError(f"{TAG} dep8 ctx lever ctx_prep_fold shadow: {differing} of {compared} folded calls "
                                       "differ from the real context preprocess")
            logger.info(f"{TAG} dep8 ctx lever ctx_prep_fold: {self.counts}; declines {self.reasons}{extra}")


def _total_num_blocks(attn, md) -> int:
    """The pool's block count the context call passes (``FlashInferTrtllmGenFmha._get_total_num_blocks``)."""
    return int(_fmha_of(attn)._get_total_num_blocks(md))


def _fmha_of(attn):
    import importlib

    tep = importlib.import_module("tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
                                  "muse_spark_open_816b_a42b_nvfp4__sm_103__tep.attention")
    return tep.trtllm_gen_fmha(attn)


def shadow_enabled() -> bool:
    return os.environ.get(SHADOW_ENV, "0").strip() == "1"


def install(attentions, mapping) -> int:
    """Give every attention module whose prep is ``preattn_prep_vec`` with the gate in place (and no fold or
    ``swa_persist`` already) the model's ``CtxPrepFold`` as ``_d8_fold``; agreed over the TP group. Returns how many.

    Raises:
        ValueError: on every rank alike when no module qualifies.
    """
    from ... import dispatch as _dispatch
    from ...ops.attention.preattn_prep_vec import preattn_prep_vec

    def build():
        mods = [a for a in attentions if getattr(a, "_d8_prep", None) is preattn_prep_vec
                and getattr(a, "_d8_prep_gate_inplace", False) and getattr(a, "_d8_fold", None) is None
                and getattr(a, "_d8_swaf", None) is None]
        if not mods:
            raise ValueError(f"{TAG} dep8 ctx lever ctx_prep_fold: no attention module runs preattn_prep_vec with the gate "
                             "in place (name prep_vec and prep_gate_inplace with it)")
        return mods

    mods = _dispatch.agreed_install(mapping, build)
    fold = CtxPrepFold(shadow=shadow_enabled())
    for a in mods:
        a._d8_fold = fold
    return len(mods)
