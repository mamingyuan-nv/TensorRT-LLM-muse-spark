# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: muse-spark-open-816b-a42b-nvfp4 / sm_107 / dep8.

Muse Spark Open, NVFP4 export: 62 decoder layers, hidden 8192, 128 query and 16
key-value heads of width 64; every fourth layer counted from the last is a
full-attention NoPE layer and every other layer a 2048-token sliding-window RoPE
layer; the MoE routes each token to 8 of 256 experts at half the residual width, with
BF16 experts on the first and last layer. ``dep8`` is the attention data-parallel over
eight ranks -- every rank holds every attention weight and its own requests -- and the
experts expert-parallel over the same eight ranks, 32 per rank, on two nodes of four
GPUs. Speculation: none.

The shell is the built-in ``MuseSparkOpenOmniForConditionalGeneration``: the same
module tree, the same weights and loader, the same engine preferences (KV cache
manager V2, transceiver, model defaults), the same logits processor and the same
breakable prefill CUDA graph support. Construction builds the built-in model, decides
the composition (``dispatch.compose``), then adopts its text model as ``Dep8Core``,
whose forward hands each step to ``PrefillTarget`` or ``DecodeTarget`` on one host read
of the step's context count:

* ``PrefillTarget`` is the general case -- context rows, possibly with generation rows
  beside them -- and runs the built-in text-model forward on the adopted core. Under
  breakable prefill CUDA graphs it is also what each prefill bucket captures, and a
  rank with only decode rows replays it whenever another rank's context step fits a
  bucket, so anything it runs on the host must be a pure function of the bucket.
* ``DecodeTarget`` is the specialization, routed to only when a step has no context
  rows: the built-in forward's decode path written out over the built-in modules (the
  token embedding, the weightless embedding norm and ``m_emb``, the FP32 residual
  stream, the decoder layers each given the next layer's pre-QKV norm, the final
  norm), with no sequence-parallel branch, which needs context rows. It is the
  built-in decode forward, bitwise; a decode op that replaces a built-in call
  replaces it here.

Neither target arms anything per step. Every later switch is decided where it is
used, from the rows of the call, from facts all eight ranks agree on
(``max(attn_metadata.all_rank_num_tokens)``, the layer index, construction facts), or,
inside an attention layer's ``_attn_impl`` (or, outside a breakable prefill graph, its
``forward``), from the live attention metadata, so that a
rank in ``PrefillTarget`` and a rank in ``DecodeTarget`` in one step issue the same
collectives in the same order (``comm``).

The fast paths a model is built with are fixed by its composition (``TARGET_PATHS``,
keyed by the GPU architecture and the speculative mode, each with the GPU topology it
was validated on and its own preconditions; ``dispatch.compose``), decided once when
the shell is constructed: all of them, or none (``dispatch.NO_PATHS``) when the
deployment has no composition, and the target then runs only the built-in modules as
described above. A missing precondition of a composition is an error, whatever the
mode. The composition at (sm107, no speculation) serves these fast paths:

* ``adp_context_admission`` (``runtime``), the executor hook that holds context requests
  on every attention-DP rank until each rank has a full context step;
* ``preattn_prep`` (``attention``), the pre-attention prep of every layer in one launch,
  bitwise the built-in unfused prep;
* ``attention_norm_gate`` (``attention``), the output norm + gate of every layer as two
  target-owned ops, bitwise the built-in model's two bands (1..128 rows, and above 128 rows);
* ``global_decode_splitkv`` (``attention``, ``kernels/global_decode_splitkv``), the 16
  global layers' pure decode steps on a split-KV CuTe-DSL kernel over the KV cache in
  place (not bitwise: another softmax split and the fp8-P scale; accuracy-gated).
* ``swa_persist`` (``attention``, ``kernels/swa_persist``), the 46 sliding-window layers'
  pure decode steps outside breakable prefill graphs as one ``k_swaf`` launch per layer
  (prep, K/V append, window attention, norm-gate; not bitwise the S1 FMHA: f16
  probabilities; accuracy-gated), the S1 path on every other call.
* ``flat_moe`` (``moe``, ``kernels/flat_moe``), the MoE block of the 60 NVFP4 layers as one
  explicit call sequence on the built-in modules, bitwise the built-in layer (the BF16-expert
  layers keep the built-in call).
* ``router_bf16x3`` (``ops/moe``), the flat chain's router on a BF16x3 split-K kernel at
  3..32 rows and the CuTe BF16x3 router above 128 rows (not bitwise the built-in TF32x3
  router; accuracy-gated).
* ``fast_route`` (``ops/moe``), the flat chain's top-8 at 1..128 rows in one launch with the
  BF16 routing scales, bitwise the built-in routing and cast.
* ``preexpert_quant`` (``ops/moe``), the flat chain's pre-expert norm and NVFP4 quant in one
  kernel (not bitwise the built-in BF16 norm + quant under the MoE communication;
  accuracy-gated).
* ``router_pool_overlap`` (``moe``), router + top-8 on a side stream beside pool + quant at
  1..128 local rows (placement only, bitwise).
* ``expert_tactics`` (``kernels/expert_tactics``, load hook), the expert runner's tactic named
  per tuning bucket, the same on every rank (the catalog ``fp4_block_scale_moe_runner`` with
  ``tactic``).
* ``cute_experts`` (``kernels/cute_experts``, ``ops/moe``, load hook), the flat chain's expert runner
  at rounds of 640..8192 tokens per rank on the image's Rubin CuTe DSL grouped GEMMs, with the
  instruction K of the named tactic's cubins per bucket (bitwise the TRTLLM-Gen call), compiled at
  load and agreed over the eight ranks.
* ``finalize_in_workspace`` (``ops/moe``), the flat chain's finalize stored once as BF16 into
  the one-sided combine's workspace, and the BF16-expert layers' finalize the same through the
  built-in scheduler's hook, bitwise the built-in finalize, cast and staging copy.
* ``static_expert_placement`` (``weights``, load hook), the experts of every MoE layer relabelled
  at load so that each EP rank holds the experts of the shipped placement
  (``placement/ep8_pooled_nogen.json``; not bitwise: the combine's per-rank BF16 partial sums
  regroup; accuracy-gated).
* ``dense_gemm_table`` (``kernels/dense_gemm_table``), every layer's four dense projections
  at 1..32 rows on the kernel the table names for (site, rows), the same on every rank,
  each cell bitwise the built-in runner and tactic it names.
* ``fused_softcap`` (``head``), the logits epilogue as one kernel, bitwise the built-in.
* ``vocab_parallel_head`` (``weights``, ``kernels/vocab_parallel_head``), the LM head's
  vocabulary split over the eight ranks (gather, one GEMM over the 8 ranks' rows, push
  exchange through the epilogue table), the full head freed at load; bitwise the built-in
  head at 8..32 rows per rank.
* ``a2a_decode`` (``comm``, ``kernels/a2a_decode``, load hook), every MoE layer's communication
  re-classed so that a round of 1..128 tokens per rank whose rows fit an LL row runs the v2
  protocol (one dispatch and one combine kernel, JIT-built; bitwise the stock combine), chosen per
  round inside the communication object from facts every rank agrees on.
* ``a2a_context_combine`` (``comm``, ``kernels/a2a_context_combine``, load hook), the stock
  protocol's rounds of >= 129 tokens per rank combined by one persistent-grid kernel when the
  payload is in the workspace (JIT-built; bitwise and wire-compatible with the stock combine).
* ``a2a_stack`` (``comm``, ``moe``, ``kernels/a2a_stack``, load hook), a round protocol ahead of the
  v2 one on the 60 NVFP4 layers: rounds of 20..128 tokens per rank (EP8) run the composed stack --
  one-hop dispatch into the experts' input with their routing metadata, TRTLLM-Gen FC1 / FC2 on it
  (prerouted glue, one persistent buffer set), the finalize pushing into the sources' combine-in
  buffers, a polling combine (JIT-built; value-exact: a dispatched word equal to the sentinel
  arrives as 0, the sign of a zero; accuracy-gated).
* ``context_gen_fmha`` (``attention``, ``kernels/context_gen_fmha``), the 16 global layers'
  pure context steps on a long cached prefix on the trtllm-gen generation kernel, where a
  cost model predicts a gain over the context kernel (not bitwise: another tiling of the
  softmax; accuracy-gated);
* ``context_fuse_fmha`` (``kernels/context_fuse_fmha``), on the same calls the owned FUSE
  kernel first, where its cost model predicts a gain over the context route's other choices
  (not bitwise: the queries are rounded after the softmax scale, an RZ f16 exponent step;
  accuracy-gated).
* ``kv_slot_colocate`` (``runtime``, ``kernels/kv_slot_colocate``, executor hook), the KV cache
  manager V2 built with the co-located K/V slot order of the declared engine edits E1/E2 (V = K +
  128 KiB, so a head pair's K and V live on one die); the attention ops address each global
  layer by its K page offset (bitwise: the same values at other addresses).
* ``global_decode_dielocal`` (``attention``, ``kernels/global_decode_dielocal``), the 16 global
  layers' pure decode steps at 16..32 requests on the die-local kernel (one persistent grid that
  reads every KV granule from an SM of the die that owns it and merges the partials in its
  epilogue, one kernel node per layer; its producer prefetches to L2 two blocks ahead on class-A
  boards only, a per-GPU choice that does not change the bits), per rank and pool only with die
  tables learned and validated at the first eager decode step, else the split-KV path (not
  bitwise the split-KV path: exact BF16 queries and f16 P; accuracy-gated).

Every other module is the built-in model's, run through ``PrefillTarget`` and
``DecodeTarget``. Each fast path enters ``DEP8_PATHS`` in its own commit, with its
installer (``layers``, ``weights`` or ``runtime``, by its hook).
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

from tensorrt_llm._torch._experimental.modeling_v2._router_index import (
    resolved_max_batch_size,
    resolved_mode,
    step_contract_enabled,
)
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenModel
from tensorrt_llm._torch.models.modeling_musespark_open_omni import (
    MuseSparkOpenOmniForConditionalGeneration,
)

from . import dispatch as _dispatch
from . import ctx_levers as _ctx_levers
from . import gen_levers as _gen_levers
from . import layers as _layers
from . import levers as _levers
from . import weights as _weights


class Dep8Core(MuseSparkOpenModel):
    """The text model: the built-in ``MuseSparkOpenModel``, whose forward picks a target per step.

    Never constructed directly: ``adopt`` re-classes the built-in text model the shell
    has already built, so the module tree, the parameters and their names stay the
    built-in model's. The class adds methods and plain attributes only.
    """

    _prefill: "PrefillTarget"
    _decode: "DecodeTarget"
    _plan: "_dispatch.Plan"

    @classmethod
    def adopt(
        cls,
        model: MuseSparkOpenModel,
        plan: "_dispatch.Plan" = _dispatch.NO_PATHS,
        compute_capability: Optional[Tuple[int, int]] = None,
    ) -> "Dep8Core":
        """Re-class the built-in text model as this core and build its two targets.

        ``plan`` is the model's composition (``dispatch.compose``); with no fast path the
        core runs the built-in modules only. ``compute_capability`` is the architecture
        the plan was composed for.

        Raises:
            TypeError: if ``model`` is not exactly the built-in ``MuseSparkOpenModel``.
            ValueError: if a fast path of the plan cannot run on this model.
        """
        if type(model) is not MuseSparkOpenModel:
            raise TypeError(
                f"{cls.__name__} adopts the built-in MuseSparkOpenModel, got {type(model).__name__}"
            )
        _layers.adopt_model(model, plan, compute_capability)
        model.__class__ = cls
        model._plan = plan
        model._prefill = PrefillTarget(model)
        model._decode = DecodeTarget(model)
        return model

    def _select_target(self, attn_metadata) -> "PrefillTarget | DecodeTarget":
        """Which target runs this step.

        One host-side integer read and nothing else: a decode-only CUDA graph is a
        per-capture constant environment. A mixed batch -- context and generation rows in
        one step -- goes to prefill, so prefill is the general case and decode the
        specialization that may assume it has no context rows.
        """
        return self._decode if attn_metadata.num_contexts == 0 else self._prefill

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        return self._select_target(attn_metadata).forward(
            attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


class PrefillTarget:
    """The general case: context rows, and possibly generation rows beside them.

    Runs the built-in text-model forward on the adopted core. Under breakable prefill
    CUDA graphs this forward is what each bucket captures; on a replay none of its host
    code runs.
    """

    def __init__(self, core: Dep8Core) -> None:
        self.core = core
        # Off unless TRTLLM_MODELING_V2_VALIDATE asks for it; read once here rather than
        # per forward. Each target owns its own flag: the two `step_args` projections
        # differ, so probing one does not prove the other's fields exist.
        self._contract_pending = step_contract_enabled()

    def _check_step_contract(self, md) -> None:
        """Opt-in first-forward fail-fast, run when TRTLLM_MODELING_V2_VALIDATE asks for it:
        the metadata fields this target consumes must exist (they are private trtllm
        surface). Calling `step_args` is the check -- it reads every field this target
        consumes, so a rename upstream surfaces here rather than mid-forward. Everything
        checked is fixed at engine construction, so once per target instance is sound,
        and it is off in a served engine."""
        if not self._contract_pending:
            return
        try:
            self.step_args(md)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def step_args(self, md: AttentionMetadata) -> dict:
        """The step facts this target reads: the context counts that split a mixed step, and
        the attention-DP token counts of all eight ranks, which every MoE layer's dispatch
        and combine read (the built-in MoE scheduler's)."""
        return dict(
            num_contexts=md.num_contexts,
            num_ctx_tokens=md.num_ctx_tokens,
            all_rank_num_tokens=md.all_rank_num_tokens,
        )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        self._check_step_contract(attn_metadata)
        return MuseSparkOpenModel.forward(
            self.core,
            attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


class DecodeTarget:
    """The specialization: routed to only when there are no context rows.

    The built-in forward's decode path over the built-in modules, written out: the token
    embedding, the weightless embedding norm and ``m_emb``, the FP32 residual stream,
    the decoder layers -- each given the next layer's pre-QKV norm so it can hand over
    that layer's attention input -- and the final norm. Every keyword the step carries
    reaches every layer, as in the built-in forward. The built-in forward's sequence-
    parallel branch needs context rows and is absent; with it absent the two forwards
    run the same calls on the same tensors.
    """

    def __init__(self, core: Dep8Core) -> None:
        self.core = core
        # Off unless TRTLLM_MODELING_V2_VALIDATE asks for it; read once here rather than
        # per forward. Each target owns its own flag: the two `step_args` projections
        # differ, so probing one does not prove the other's fields exist.
        self._contract_pending = step_contract_enabled()

    def _check_step_contract(self, md) -> None:
        """Opt-in first-forward fail-fast, run when TRTLLM_MODELING_V2_VALIDATE asks for it:
        the metadata fields this target consumes must exist (they are private trtllm
        surface). Calling `step_args` is the check -- it reads every field this target
        consumes, so a rename upstream surfaces here rather than mid-forward. Everything
        checked is fixed at engine construction, so once per target instance is sound,
        and it is off in a served engine."""
        if not self._contract_pending:
            return
        try:
            self.step_args(md)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def step_args(self, md: AttentionMetadata) -> dict:
        """The step facts this target reads.

        States the two context counts instead of reading them back: this target runs only
        when ``num_contexts`` is zero, so reading them would ask the metadata to confirm
        what the dispatch already decided. The attention-DP token counts of all eight
        ranks are what every MoE layer's dispatch and combine read.
        """
        return dict(
            num_contexts=0,
            num_ctx_tokens=0,
            all_rank_num_tokens=md.all_rank_num_tokens,
        )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        self._check_step_contract(attn_metadata)
        core = self.core
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = core.embed_tokens(input_ids)
        embeds = core.embed_norm(inputs_embeds.to(core.dtype))
        if core.m_emb != 1.0:
            embeds = embeds * core.m_emb
        # FP32 residual stream, entered once.
        hidden_states = embeds.to(torch.float32)

        layers = core.layers
        precomputed_attn_input = None
        for index, decoder_layer in enumerate(layers):
            next_norm = layers[index + 1].pre_qkv_proj_norm if index + 1 < len(layers) else None
            result = decoder_layer(
                position_ids=position_ids,
                hidden_states=hidden_states,
                attn_metadata=attn_metadata,
                precomputed_attn_input=precomputed_attn_input,
                next_layer_norm=next_norm,
                sp_num_tokens=None,
                **kwargs,
            )
            if next_norm is None:
                hidden_states = result
            else:
                hidden_states, precomputed_attn_input = result
        return core.norm(hidden_states.to(core.dtype))


#: The fast paths served at (sm107, no speculation), each added here in its own commit.
#: adp_context_admission is armed by default for DEP8 (a leadership decision), so a
#: context burst runs as one full context step per rank.
DEP8_PATHS: frozenset = frozenset(
    {
        "adp_context_admission",
        "preattn_prep",
        "attention_norm_gate",
        "global_decode_splitkv",
        "swa_persist",
        "flat_moe",
        "router_bf16x3",
        "fast_route",
        "preexpert_quant",
        "router_pool_overlap",
        "expert_tactics",
        "cute_experts",
        "finalize_in_workspace",
        "static_expert_placement",
        "dense_gemm_table",
        "fused_softcap",
        "vocab_parallel_head",
        "a2a_decode",
        "a2a_context_combine",
        "a2a_stack",
        "context_gen_fmha",
        "kv_slot_colocate",
        "global_decode_dielocal",
        "context_fuse_fmha",
    }
)

#: The fast paths of the DFlash (``max_draft_len`` 7) composition: ``DEP8_PATHS`` without the paths
#: whose contract excludes speculative decoding -- ``kv_slot_colocate`` (draft-token KV relocation
#: assumes the image's slot order), ``global_decode_splitkv`` / ``global_decode_dielocal`` and
#: ``swa_persist`` (one token per request) -- and without ``fused_softcap`` / ``vocab_parallel_head``:
#: the DFlash drafter scores its draft tokens through the target's ``lm_head`` (shared module), so a
#: path that changes the head's arithmetic could change what the drafter proposes. Every path kept
#: decides per call from the live step (rows, context rows) and runs the built-in module otherwise.
DFLASH_EXCLUDED_PATHS: frozenset = frozenset(
    {
        "kv_slot_colocate",
        "global_decode_splitkv",
        "global_decode_dielocal",
        "swa_persist",
        "fused_softcap",
        "vocab_parallel_head",
    }
)
DFLASH_PATHS: frozenset = DEP8_PATHS - DFLASH_EXCLUDED_PATHS

#: The speculative key of the DFlash composition (``dispatch.speculation_of`` of a DFlash config
#: with ``max_draft_len`` 7).
DFLASH7 = "dflash7"

#: The compositions, per (SM, speculative mode) (``dispatch.CompositionKey``): the fast
#: paths served, the GPU topology they were validated on, and the composition's own
#: preconditions; every other deployment runs the built-in modules only.
TARGET_PATHS = {
    (107, _dispatch.NO_SPECULATION): _dispatch.TargetPaths(
        served=DEP8_PATHS,
        topology=_dispatch.TWO_TRAYS_OF_4,
        preconditions=(
            _dispatch.SM107_FUSED_KERNELS,
            _dispatch.FUSED_RESIDUAL,
            _dispatch.UNFUSED_PREATTENTION,
            _dispatch.NVLINK_ONE_SIDED_ON_EVERY_MOE_LAYER,
        ),
    ),
    (107, DFLASH7): _dispatch.TargetPaths(
        served=DFLASH_PATHS,
        topology=_dispatch.TWO_TRAYS_OF_4,
        preconditions=(
            _dispatch.SM107_FUSED_KERNELS,
            _dispatch.FUSED_RESIDUAL,
            _dispatch.UNFUSED_PREATTENTION,
            _dispatch.NVLINK_ONE_SIDED_ON_EVERY_MOE_LAYER,
        ),
    ),
}


def device_compute_capability() -> Optional[Tuple[int, int]]:
    """This rank's compute capability, the fact ``route`` routes on; None without a CUDA device.

    Read once, when the shell is constructed; the composition is keyed by it
    (``TARGET_PATHS``), and a deployment without a device has none.
    """
    if not torch.cuda.is_available():
        return None
    return tuple(torch.cuda.get_device_capability())


class ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep8(MuseSparkOpenOmniForConditionalGeneration):
    """Muse-Spark-Open-816B-A42B-NVFP4 on sm_107 at dep8: the built-in model with the dep8 core."""

    #: The fast paths this model is built with (``dispatch.compose``).
    _plan: "_dispatch.Plan" = _dispatch.NO_PATHS
    #: The executor hooks this model declares (``runtime.make_runtime_hooks``); None declares none.
    _runtime_hooks = None

    @property
    def runtime_hooks(self):
        """The executor hooks this model declares, read by ``runtime_hooks_of``: those of the
        plan's executor fast paths (``runtime.make_runtime_hooks``), None without one."""
        return self._runtime_hooks

    def __init__(self, model_config: ModelConfig, *args, **kwargs):
        """Build the built-in model, decide its composition, and adopt its text model.

        Under ``modeling_v2="require"`` a deployment without a composition fails before
        the built-in constructor runs. The preconditions read the built model, so the
        plan is decided right after it, before anything is installed
        (``dispatch.compose``, agreed over the eight ranks).

        Raises:
            ValueError: under ``require`` without a composition; under any mode with a
                precondition of the composition missing (``dispatch.compose``).
        """
        # The construct-time lossy levers the environment names (``levers``; none by default):
        # applied to the quant config before the built-in constructor reads it.
        _levers.construct_levers(model_config)
        mode = resolved_mode(type(self))
        capability = device_compute_capability()
        _dispatch.require_served(model_config, mode, TARGET_PATHS, capability)
        super().__init__(model_config, *args, **kwargs)
        plan = _dispatch.compose(
            self.llm.model,
            model_config,
            mode,
            TARGET_PATHS,
            capability,
            max_batch_size=resolved_max_batch_size(type(self)),
        )
        self._plan = plan
        if self._runtime_hooks is None and (
            _dispatch.hook_paths(plan.paths, "executor")
            or os.environ.get("MUSESPARK_OPEN_DEP8_PREFIX_TRACE", "") == "1"
        ):
            # Imported only when the plan has an executor fast path (or the opt-in prefix trace is on:
            # kernels/kv_slot_colocate/prefix_trace.py).
            from . import runtime as _runtime

            self._runtime_hooks = _runtime.make_runtime_hooks(self, plan)
        # The built-in constructor returns early when it is re-entered; adopt once.
        if not isinstance(self.llm.model, Dep8Core):
            Dep8Core.adopt(self.llm.model, plan, capability)
            # The head-side construct paths (the logits processor) live on the causal LM.
            _layers.adopt_head(self.llm, plan, capability)
            # The construct-time gen levers the environment names (``gen_levers``; none by default):
            # never part of the plan or the composition.
            _gen_levers.construct_gen_levers(self.llm.model, model_config, plan)
            _gen_levers.construct_mem_levers(self.llm.model, model_config)
            # The construct-time ctx levers the environment names (``ctx_levers``; none by default): never part of
            # the plan or the composition.
            _ctx_levers.construct_ctx_levers(self.llm.model, model_config, plan)

    def load_weights(self, weights, weight_mapper=None):
        """The built-in load, then the plan's load-hook fast paths (``weights``).

        Collective when the plan has a load-hook fast path; every rank reaches it before
        any CUDA graph is captured. Under a plan without one this is the built-in load.
        """
        result = _weights.load(self, weights, weight_mapper, self._plan)
        _weights.install_loaded_features(self, self._plan)
        _gen_levers.load_gen_levers(self)
        return result

    def post_load_weights(self) -> None:
        """The load-hook installs again, for load paths that skip ``load_weights``.

        The loader's post-load walk visits this root module on every load path; the
        installs are idempotent, so after ``load_weights`` this changes nothing.
        """
        _weights.install_loaded_features(self, self._plan)
        _gen_levers.load_gen_levers(self, stage="post")

    def cache_derived_state(self) -> None:
        """``post_load_weights`` for the loader paths whose walk calls only this stage."""
        _weights.install_loaded_features(self, self._plan)
        _gen_levers.load_gen_levers(self, stage="post")
