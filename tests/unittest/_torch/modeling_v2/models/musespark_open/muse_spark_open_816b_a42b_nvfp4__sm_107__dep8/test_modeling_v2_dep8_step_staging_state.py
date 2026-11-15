# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen lever ``step_staging``: whole-state equivalence on the image's own prepare and sampler (GPU).

Two replicas built from the same seeds run the same step sequence through the image's ``DecoderRunner._prepare_tp_inputs``
(the served attention-DP decode prepare, called unchanged on a runner object holding the attributes it reads), with
the real ``TrtllmAttentionMetadata`` (CUDA-graph metadata, ``update_spec_metadata`` as ``_forward_decoder`` calls it),
this tree's ``KVCacheManagerV2`` (two pools: a sliding-window layer and a full layer), this tree's ``DFlashSpecMetadata``
(with a slot worker: the batch-index and slot-map sites, ``_write_ctx_len`` on an evicted slot) and a stub
attention-DP communicator (2 ranks). Replica A runs the built-in statements; replica B opens the port's window
(``AdpStepInputStaging.begin_if_eligible`` ... ``end``) exactly as ``runner.py`` 4643-4689 does, and its replay skips the
static-input copies the window wrote (``CUDAGraphRunner.replay``'s rule, reproduced). After every step:

* eager: every device and host tensor of the runner, the attention metadata, the spec metadata and the slot worker,
  and both static input buffers, word for word equal between the replicas (the block-offset table on every column a
  kernel can read, ``ceil(max kv_len / tokens_per_block) + 1``; the columns beyond are the built-in copy's only);
* replay: a captured CUDA graph that reads all of them (the graph-bound buffers at fixed addresses) is replayed after
  the step on each replica (3+ staged replays) and its outputs are equal.

The sequence: a first step without previous tensors (both native), staged steady steps with CUDA-graph padding rows,
a request joining (host-input rows beside overlap rows), an attention-DP dummy step (``is_dummy``: native) between
staged steps, slots out of order, a request leaving (an evicted drafter slot). The window must have staged the steps it
accepts with no fallback.

Sampler (overlap scheduler on): the image's ``SpecSampler.sample_async`` with and without the store writer on the same
outputs for N steps: the store tensors and every host snapshot the next iteration's Python reads (new tokens, accepted
counts, next drafts) equal after the sampler event.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

GPU = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not GPU, reason="the image's prepare, KV cache manager and staging need a CUDA device")

T = 8  # tokens per verify step (1 + 7 drafts)
W = T - 1
MAXB = 8  # graph batch (requests per rank)
MNT = MAXB * T
TPB = 32
MAX_SEQ = 4096
WINDOW = 512
HEADS, HEAD_DIM = 2, 64
#: CUDA-graph padding request ids (the drafter worker routes ids at or above its floor to the dummy slot).
GRAPH_DUMMY_ID = 800


def _adp_dummy_id():
    from tensorrt_llm._torch.speculative import dflash

    return dflash.ATTENTION_DP_DUMMY_REQUEST_ID


def _imports():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
        step_staging,
    )
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import runner as runner_mod

    return step_staging, runner_mod


# ---------------------------------------------------------------------------------------------------------------------
# the replica
# ---------------------------------------------------------------------------------------------------------------------


def _spec_config():
    from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

    return SimpleNamespace(spec_dec_mode=SpeculativeDecodingMode.DFLASH, max_draft_len=W, max_total_draft_tokens=W,
                           tokens_per_gen_step=T, is_linear_tree=True, sa_config=None,
                           get_runtime_tokens_per_gen_step=lambda d: d + 1)


def _backend():
    from tensorrt_llm._torch.attention.backends.utils import get_attention_backend

    return get_attention_backend("TRTLLM")


def _config(spec):
    from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

    return SimpleNamespace(
        dtype=torch.bfloat16, enable_attention_dp=True, disable_overlap_scheduler=False, is_encode_only=False,
        is_spec_decode=True, spec_config=spec, max_draft_len=W, max_total_draft_tokens=W, max_draft_loop_tokens=W,
        original_max_draft_len=W, original_max_total_draft_tokens=W, spec_dec_max_total_draft_tokens=W,
        num_seq_slots=MAXB + 2, cuda_graph_config=None, cuda_graph_batch_sizes=[MAXB], cuda_graph_padding_enabled=True,
        max_cuda_graph_batch_size=MAXB, prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
        prefill_cuda_graph_num_tokens=[256], enable_in_graph_sampling=False, torch_compile_enabled=False,
        torch_compile_piecewise_cuda_graph=False, torch_compile_prefill_only=False, use_mrope=False,
        is_multimodal=False, mm_encoder_cache_enabled=False, enable_autotuner=False, cuda_graph_specialize_lora=False,
        max_batch_size=MAXB, max_num_tokens=MNT, max_beam_width=1, max_seq_len=MAX_SEQ, attention_backend=_backend(),
    )


class _Dist:
    """The attention-DP communicator of 2 ranks: the other rank reports the same counts (no padding)."""

    def tp_allgather_int64(self, values):
        return np.array([list(values), list(values)], dtype=np.int64)

    def tp_cp_allgather_int64(self, values):
        return np.array([list(values), list(values)], dtype=np.int64)


def _kv_manager():
    import tensorrt_llm as tl
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._utils import torch_dtype_to_binding
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    cache_type = tl.bindings.internal.batch_manager.CacheType
    return KVCacheManagerV2(
        KvCacheConfig(max_tokens=MAXB * MAX_SEQ + 8192, enable_block_reuse=False,
                      max_attention_window=[WINDOW, MAX_SEQ]),
        cache_type.SELF, num_layers=2, num_kv_heads=HEADS, head_dim=HEAD_DIM, tokens_per_block=TPB,
        max_seq_len=MAX_SEQ, max_batch_size=2 * MAXB, mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=torch_dtype_to_binding(torch.float8_e4m3fn),
    )


class _SlotWorker:
    """The DFlash worker state ``DFlashSpecMetadata.prepare`` reads and writes (slot map, context lengths); the
    length write is the image worker's own ``_write_ctx_len`` (unwindowed form)."""

    def __init__(self, slots: int):
        from tensorrt_llm._torch.speculative.dflash import DFlashWorker

        self._ctx_buf_inited = True
        self._req_to_slot, self._req_ctx_pos = {}, {}
        self._free_slots = list(range(slots))
        self._dummy_slot = slots
        self._graph_dummy_id_floor = GRAPH_DUMMY_ID
        self._ctx_base = None
        self._ctx_len_host = [0] * (slots + 1)
        self._ctx_len = torch.full((slots + 1,), 5, dtype=torch.long, device="cuda")
        self._batch_to_slot = torch.full((MAXB,), -3, dtype=torch.long, device="cuda")
        self._write_ctx_len = DFlashWorker._write_ctx_len.__get__(self)

    def _assign_slot(self, rid):
        if not self._free_slots:
            return None
        slot = self._free_slots.pop(0)
        self._req_to_slot[rid] = slot
        return slot


class _Request(SimpleNamespace):
    def get_last_tokens(self, beam=0):
        return self.tokens[-1]

    def get_tokens(self, beam=0):
        return list(self.tokens)


def _gen_state():
    from tensorrt_llm.bindings import LlmRequestState

    return LlmRequestState.GENERATION_IN_PROGRESS


def _sampling_config():
    from tensorrt_llm.bindings import SamplingConfig

    return SamplingConfig(1)


def _request(rid, slot, length, rng, dummy=None):
    toks = [int(x) for x in rng.integers(0, 1 << 20, size=length)]
    return _Request(
        py_request_id=rid, py_seq_slot=slot, py_batch_idx=None, is_dummy=dummy is not None,
        is_attention_dp_dummy=dummy == "adp", is_cuda_graph_dummy=dummy == "graph", tokens=toks,
        py_draft_tokens=[int(x) for x in rng.integers(0, 1 << 20, size=W)], py_draft_tokens_effective_len=None,
        max_beam_num_tokens=length, py_prompt_len=length - 1, py_num_accepted_draft_tokens=0,
        py_num_compressed_tokens=0, py_is_first_draft=False, py_multimodal_data=None, py_beam_width=1,
        py_decoding_iter=1, total_input_len_cp=length, context_current_position=length - 1,
        py_needs_onehot_draft_probs=False, sampling_config=_sampling_config(), py_seed=None, py_verify_len=None,
        is_context_init_state=False, py_lora_task_id=None, py_return_log_probs=False, state=_gen_state(),
    )


class Replica:
    def __init__(self, staged: bool, shadow: bool = False):
        step_staging, runner_mod = _imports()
        from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
        from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata
        from tensorrt_llm.mapping import Mapping

        torch.manual_seed(1234)
        self.mod = runner_mod
        spec = _spec_config()
        cfg = _config(spec)
        r = object.__new__(runner_mod.DecoderRunner)
        r._config = cfg
        r.model = SimpleNamespace(model_config=SimpleNamespace(pretrained_config=SimpleNamespace()))
        r.mapping = Mapping(world_size=2, tp_size=2, rank=0, enable_attention_dp=True)
        r.dist = _Dist()
        r.guided_decoder = None
        r.get_runtime_tokens_per_gen_step = spec.get_runtime_tokens_per_gen_step
        r.iter_states = {}
        r.step_input_stager = None
        r.cache_indirection_attention = None
        r._allocate_decoder_buffers()
        r._steady_gen_cache = None
        r._steady_gen_cache_supported = False
        r._log_cached_kv_tokens_per_req = False
        r._lora = runner_mod.LoraParamBuilder(spec_config=spec, attn_backend=cfg.attention_backend, cuda_graph_manager=None)
        r._prepare_inputs_event = None
        r.cuda_graph_runner = SimpleNamespace(shared_static_tensors={
            "input_ids": torch.full((MNT,), 11, dtype=torch.int32, device="cuda"),
            "position_ids": torch.full((1, MNT), 13, dtype=torch.int32, device="cuda")}, staged_static_inputs=None,
            is_warmup_only=False)
        self.runner = r
        for name in ("input_ids_cuda", "position_ids_cuda", "draft_tokens_cuda", "gather_ids_cuda",
                     "num_accepted_draft_tokens_cuda", "previous_pos_indices_cuda", "previous_batch_indices_cuda"):
            getattr(r, name).fill_(7)
        self.mgr = _kv_manager()
        cls = get_attention_backend("TRTLLM")
        base = cls.Metadata(max_num_requests=MAXB, max_num_tokens=MNT, kv_cache_manager=self.mgr,
                            kv_layout="HND")
        self.md = base.create_cuda_graph_metadata(MAXB, max_draft_tokens=W)
        self.spec = DFlashSpecMetadata(max_draft_len=W, max_total_draft_tokens=W, spec_dec_mode=spec.spec_dec_mode,
                                       max_num_requests=MAXB, layers_to_capture=None, hidden_size=64,
                                       max_num_tokens=MNT, dtype=torch.bfloat16)
        self.spec.batch_indices_cuda.fill_(9)
        self.worker = _SlotWorker(MAXB + 1)
        self.spec._dflash_worker = self.worker
        self.source = step_staging.AdpStepInputStaging(1, shadow=shadow) if staged else None
        self.staged_steps = 0
        self.graph = None
        self.created = set()

    # -- per step ------------------------------------------------------------------------------------------------------

    def ensure_kv(self, requests):
        for q in requests:
            if q.py_request_id not in self.created:
                self.mgr.add_dummy_requests([q.py_request_id], token_nums=[q.max_beam_num_tokens], is_gen=True,
                                            max_num_draft_tokens=W)
                self.created.add(q.py_request_id)
            kv = self.mgr.kv_cache_map[q.py_request_id]
            # the host's KV length of an overlap row: the previous step's T tokens assumed accepted, this step's T,
            # and the one-engine extra tokens (W - 1); the engine's allocation covers it
            need = q.max_beam_num_tokens + 2 * T + W
            if kv.capacity < need:
                assert kv.resize(need), f"resize {q.py_request_id} to {need}"

    def step(self, batch, new_tensors_device, *, is_dummy=False):
        from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.speculative import update_spec_metadata

        r = self.runner
        self.ensure_kv(batch.all_requests())
        update_spec_metadata(self.spec, r._config, batch, self.md, None, runtime_draft_len=W)
        window = None
        if self.source is not None:
            r.cuda_graph_runner.staged_static_inputs = None
            window = self.source.begin_if_eligible(r, batch, self.md, self.spec, new_tensors_device,
                                                   graph_replay=True, is_dummy=is_dummy, enable_spec_decode=True,
                                                   promoted=False)
        inputs, _, _ = self.mod.DecoderRunner._prepare_tp_inputs(
            r, batch, self.mgr, self.md, self.spec, new_tensors_device, None, None, True, frozenset(),
            enable_spec_decode=True, runtime_draft_len=W, is_dummy=is_dummy)
        if window is not None:
            window.end(inputs)
            r.cuda_graph_runner.staged_static_inputs = window.static_inputs()
            assert window.declined == [], window.declined
            self.staged_steps += 1
        self._replay_inputs(inputs)
        torch.cuda.synchronize()
        return inputs

    def _replay_inputs(self, inputs):
        """``CUDAGraphRunner.replay``'s static-input step (image cuda_graph_runner.py 782-797)."""
        static = self.runner.cuda_graph_runner.shared_static_tensors
        input_ids = inputs["input_ids"]
        n = input_ids.shape[0]
        staged = self.runner.cuda_graph_runner.staged_static_inputs
        if staged is not None:
            self.runner.cuda_graph_runner.staged_static_inputs = None
        committed = staged is not None and staged == (input_ids.data_ptr(), inputs["position_ids"].data_ptr(), n)
        if not committed:
            static["input_ids"][:n].copy_(input_ids)
            static["position_ids"][:, :n].copy_(inputs["position_ids"])
        else:
            # the window wrote the static buffers: the replay copies nothing
            pass

    # -- the state a replay reads --------------------------------------------------------------------------------------

    def tensors(self):
        """name -> tensor: every tensor of the runner, the metadata objects, the worker and the static inputs."""
        out = {}
        for prefix, obj in (("runner", self.runner), ("attn", self.md), ("spec", self.spec), ("worker", self.worker)):
            for k, v in sorted(vars(obj).items()):
                if isinstance(v, torch.Tensor) and v.numel() and v.dtype not in (torch.bool,):
                    out[f"{prefix}.{k}"] = v
        for k, v in self.runner.cuda_graph_runner.shared_static_tensors.items():
            out[f"static.{k}"] = v
        return out

    def capture(self):
        """A CUDA graph that reads every device tensor of ``tensors`` (fixed addresses) into outputs."""
        self.pairs = [(k, t, torch.empty_like(t)) for k, t in self.tensors().items() if t.is_cuda]
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            with torch.cuda.graph(self.graph, stream=s):
                for _, t, o in self.pairs:
                    o.copy_(t)
        torch.cuda.synchronize()

    def replay(self):
        self.graph.replay()
        torch.cuda.synchronize()
        return {k: o for k, _, o in self.pairs}


def _readable_cols(md, num_seqs):
    kv = md.kv_lens[:num_seqs]
    return int(math.ceil(int(kv.max()) / TPB)) + 1 if num_seqs else 0


def _bits(t):
    return t.detach().contiguous().view(-1).view(torch.uint8)


#: Tensors whose words are addresses of this replica's own allocations (KV pool pointers): equal only in layout.
_ADDRESS_WORDS = ("pointer", "ptr")


def _comparable(name):
    return not any(w in name.lower() for w in _ADDRESS_WORDS)


def sync_replicas(a: "Replica", b: "Replica"):
    """After the warm-up step (both replicas ran the built-in prepare): give B A's words in every comparable tensor, so
    that buffers no step writes (scratch, lazily allocated) start equal and a later difference is the window's."""
    ta, tb = a.tensors(), b.tensors()
    assert set(ta) == set(tb), set(ta) ^ set(tb)
    differed = []
    for k in ta:
        if not _comparable(k):
            continue
        if not torch.equal(_bits(ta[k]), _bits(tb[k])):
            differed.append(k)
        tb[k].copy_(ta[k])
    torch.cuda.synchronize()
    return differed


def _assert_same(a: "Replica", b: "Replica", step: int, num_seqs: int, tensors=None):
    ta, tb = tensors if tensors is not None else (a.tensors(), b.tensors())
    assert set(ta) == set(tb), set(ta) ^ set(tb)
    cols = _readable_cols(a.md, num_seqs)
    for k in ta:
        if not _comparable(k):
            continue
        x, y = ta[k], tb[k]
        assert x.shape == y.shape and x.dtype == y.dtype, k
        if k == "attn.kv_cache_block_offsets":
            assert torch.equal(x[:, :num_seqs, :, :cols], y[:, :num_seqs, :, :cols]), f"step {step}: {k} readable"
            assert torch.equal(x[:, num_seqs:], y[:, num_seqs:]), f"step {step}: {k} other rows"
            continue
        assert torch.equal(_bits(x), _bits(y)), f"step {step}: {k}"


def _assert_replays_same(a: "Replica", b: "Replica", step: int, num_seqs: int):
    ra, rb = a.replay(), b.replay()
    _assert_same(a, b, step, num_seqs, tensors=(ra, rb))


def _sampled(rng, slots):
    """A sampler step's device outputs, identical for both replicas (overlap scheduler: the next step's inputs)."""
    from tensorrt_llm._torch.speculative.spec_sampler_base import SampleStateTensorsSpec

    g = torch.Generator().manual_seed(int(rng.integers(0, 1 << 30)))
    new_tokens = torch.randint(0, 1 << 20, (T, slots, 1), dtype=torch.int32, generator=g).cuda()
    lens = torch.randint(1, T + 1, (slots,), dtype=torch.int32, generator=g).cuda()
    drafts = torch.randint(0, 1 << 20, (slots, W), dtype=torch.int32, generator=g).cuda()
    return SampleStateTensorsSpec(new_tokens=new_tokens, new_tokens_lens=lens, next_draft_tokens=drafts)


def _advance(reqs, rng):
    for q in reqs:
        if q.is_dummy:
            continue
        acc = int(rng.integers(0, T))
        q.tokens.extend(int(x) for x in rng.integers(0, 1 << 20, size=acc + 1))
        q.max_beam_num_tokens += acc + 1
        q.py_num_accepted_draft_tokens = acc
        q.py_decoding_iter += 1
        q.py_draft_tokens = [int(x) for x in rng.integers(0, 1 << 20, size=W)]


def _batch(gen):
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

    b = ScheduledRequests()
    b.generation_requests = list(gen)
    return b


def _plan():
    """(name, real request ids in order, graph padding rows, is_dummy, staged expected) per step. CUDA-graph padding
    rows carry no input ids (the engine leaves their words stale), so a padded step's window does not cover the
    replay's ``input_ids`` and the replay copies; a full batch (no padding) has the window write the static inputs."""
    return [
        ("first (no previous tensors)", [1, 2, 3, 4, 5], 3, False, False),
        ("steady + padding", [1, 2, 3, 4, 5], 3, False, True),
        ("join (host rows + overlap rows) + padding", [1, 2, 3, 4, 5, 6], 2, False, True),
        ("ADP dummy step", [], MAXB - 1, True, False),
        ("slots out of order, two join: full batch", [6, 3, 1, 5, 2, 4, 7, 8], 0, False, True),
        ("full batch steady", [6, 3, 1, 5, 2, 4, 7, 8], 0, False, True),
        ("leave (evicted drafter slot) + padding", [6, 3, 1, 2, 4, 7, 8], 1, False, True),
        ("join to a full batch", [6, 3, 1, 2, 4, 7, 8, 9], 0, False, True),
    ]


#: Staged steps of ``_plan`` with padding rows: the replay copies the static inputs (the others are mirrored).
PADDED_STAGED = 3


def _run(shadow=False):
    a, b = Replica(staged=False), Replica(staged=True, shadow=shadow)
    rngs = (np.random.default_rng(5), np.random.default_rng(5))
    reqs = ({}, {})
    dummies = ({}, {})
    prev = (None, None)
    staged_expected = 0
    for step, (name, ids, pad, is_dummy, staged) in enumerate(_plan()):
        batches = []
        for i, rep in enumerate((a, b)):
            rng = rngs[i]
            for rid in ids:
                if rid not in reqs[i]:
                    slot = rid  # slots 1..6
                    reqs[i][rid] = _request(rid, slot, int(rng.integers(300, 1500)), rng)
            gone = [rid for rid in reqs[i] if rid not in ids and not is_dummy]
            for rid in gone:
                del reqs[i][rid]  # its KV cache stays allocated; the drafter slot is evicted by the prepare
            gen = [reqs[i][rid] for rid in ids]
            if is_dummy:
                key = ("adp", 0)
                if key not in dummies[i]:
                    dummies[i][key] = _request(_adp_dummy_id(), 0, 40, rng, dummy="adp")
                gen.append(dummies[i][key])
            for k in range(pad):
                key = ("graph", k)
                if key not in dummies[i]:
                    dummies[i][key] = _request(GRAPH_DUMMY_ID + k, 0, 40, rng, dummy="graph")
                gen.append(dummies[i][key])
            batches.append(_batch(gen))
        for i, rep in enumerate((a, b)):
            rep.step(batches[i], prev[i], is_dummy=is_dummy)
        staged_expected += int(staged)
        assert b.staged_steps == staged_expected, f"step {step} {name}: staged {b.staged_steps} != {staged_expected}"
        n = len(batches[0].generation_requests)
        if step == 0:
            # both built-in: equalize the words no step writes, then capture the readers' graph on each replica
            differed = sync_replicas(a, b)
            print(f"warm-up step: tensors whose unwritten words differed before the sync: {differed}")
            a.capture()
            b.capture()
        _assert_same(a, b, step, n)
        _assert_replays_same(a, b, step, n)
        slots = MAXB + 2
        prev = tuple(_sampled(np.random.default_rng(100 + step), slots) for _ in (a, b))
        for i in range(2):
            _advance([reqs[i][rid] for rid in ids], np.random.default_rng(200 + step))
    assert b.staged_steps >= 5
    return a, b


def test_staged_prepare_whole_state_equals_the_built_in_over_a_sequence():
    a, b = _run()
    counts = dict(b.source.counts)
    assert counts.get("prepare staged", 0) == b.staged_steps and not counts.get("prepare partially declined")
    # the full-batch staged steps also wrote the static inputs (the replay skipped its copies); padded ones did not
    assert counts.get("static inputs copied by replay", 0) == PADDED_STAGED, counts


def test_the_whole_state_comparison_sees_a_wrong_staged_word(monkeypatch):
    """Negative control: a staged copy that writes one wrong word (the gather ids' last + 1) fails the comparison."""
    step_staging, _ = _imports()
    real = step_staging._tep._PrepareStager.copy

    def wrong(self, dst, src):
        if dst.data_ptr() == self.runner.gather_ids_cuda.data_ptr() and src.numel():
            src = src.clone()
            src[-1] += 1
        return real(self, dst, src)

    monkeypatch.setattr(step_staging._tep._PrepareStager, "copy", wrong)
    with pytest.raises(AssertionError, match="gather_ids"):
        _run()


def test_shadow_arm_on_the_real_prepare_counts_no_mismatch():
    a, b = _run(shadow=True)
    book = b.source._book
    assert book.windows == b.staged_steps and book.words > 0
    assert book.mismatches() == 0 and book.bound_violations == 0 and book.declined == 0


# ---------------------------------------------------------------------------------------------------------------------
# sampler: host-visible results with and without the store writer
# ---------------------------------------------------------------------------------------------------------------------


def _sampler(writer):
    from tensorrt_llm._torch.pyexecutor._util import create_torch_sampler_args
    from tensorrt_llm._torch.speculative.spec_sampler_base import SpecSampler

    args = create_torch_sampler_args(max_seq_len=MAX_SEQ, speculative_config=_spec_config(), max_beam_width=1,
                                     disable_overlap_scheduler=False, enable_async_worker=False,
                                     enable_speculative_beam_history_d2h=False, max_num_sequences=MAXB + 2)
    s = SpecSampler(args)
    s.store_writer = writer
    for t in (s.store.new_tokens, s.store.next_new_tokens, s.store.new_tokens_lens, s.store.next_draft_tokens):
        t.fill_(3)
    return s


@pytest.mark.parametrize("steps", [6])
def test_sampler_host_results_equal_the_built_in(steps):
    step_staging, _ = _imports()
    native, staged = _sampler(None), _sampler(step_staging.StagedSampleStoreWriter(1))
    rng = np.random.default_rng(3)
    for step in range(steps):
        k = int(rng.integers(1, MAXB + 1))
        slots = [int(x) for x in rng.permutation(MAXB + 2)[:k]]
        reqs = [SimpleNamespace(py_seq_slot=s, py_draft_tokens=[0] * W, py_draft_tokens_effective_len=None,
                                py_verify_len=None) for s in slots]
        batch = SimpleNamespace(context_requests_chunking=[], context_requests_last_chunk=[], generation_requests=reqs)
        g = torch.Generator().manual_seed(step)
        outputs = {
            "new_tokens": torch.randint(0, 1 << 20, (k, T), dtype=torch.int32, generator=g).cuda(),
            "new_tokens_lens": torch.randint(1, T + 1, (k,), dtype=torch.int32, generator=g).cuda(),
            "next_draft_tokens": torch.randint(0, 1 << 20, (k, W), dtype=torch.int32, generator=g).cuda(),
            "next_new_tokens": torch.randint(0, 1 << 20, (k, T), dtype=torch.int32, generator=g).cuda(),
        }
        sa = native.sample_async(batch, dict(outputs), [])
        sb = staged.sample_async(batch, dict(outputs), [])
        for st in (sa, sb):
            if st.sampler_event is not None:
                st.sampler_event.synchronize()
        torch.cuda.synchronize()
        assert staged.store_writer.writes == step + 1
        for name in ("new_tokens", "new_tokens_lens", "next_draft_tokens"):
            assert torch.equal(getattr(sa.host, name), getattr(sb.host, name)), f"step {step} host {name}"
            assert torch.equal(getattr(sa.device, name), getattr(sb.device, name)), f"step {step} device {name}"
        for name in ("new_tokens", "next_new_tokens", "new_tokens_lens", "next_draft_tokens"):
            assert torch.equal(getattr(native.store, name), getattr(staged.store, name)), f"step {step} store {name}"
