# engine/cpp_e1e2: the declared C++ engine edit of stage S6a (E1 + E2)

The co-located K/V slot order the die-local decode attention (`global_decode_dielocal`) reads. Two C++ edits of the
image fc6d7acc84 source, delivered as two rebuilt libraries mounted read-only over the image's; the Python half (the
manager class hook, `RuntimeHooks.kv_cache_manager_class`, in `tensorrt_llm/_torch/pyexecutor/{runtime_hooks,_util}.py`)
is tracked in this tree and listed in `INTENDED_ENGINE_PATHS`. Origin: the engine-edit study
`R/_an/dep8_v2/decode2/engine_e1e2` (README there: validation jobs 956241 / 956311 / 956312, build job 956113).
`R` = `/lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/si_static_1027`, `V` = `R/_an/dep8_v2`,
`WE` = `/lustre/fsw/coreai_comparch_inferencex/minma/sa_muse_trtllm/rebuild_fc6d_e1e2`.

## What the edits do (`PATCH.diff`, `patch -p1` from the repository root; 2 files, 137 changed lines)

* **E1, `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/config.cpp`.** `createStorageConfig` reads
  `TRTLLM_KVCM2_KV_GROUP` once per call (one call per KV cache manager construction). Unset, empty or `0`: the image's
  code path. G >= 2: every coalesced buffer made of per-layer (key, value) pairs whose layer count is a multiple of G is
  ordered K(l0..l{G-1}) V(l0..l{G-1}) K(lG..) ..., so V(l) = K(l) + G pages. One INFO line per coalesced buffer:
  `[overlay dep8:TRTLLM_KVCM2_KV_GROUP] life cycle <n>: <k> buffers of <b> B reordered to K/V groups (G=<G>)` (or `kept
  in pristine order ...`).
* **E2, `cpp/tensorrt_llm/thop/attentionOp.cpp`.** The attention op (and the two paged-KV buffer builders) take a
  layer's K page offset from an optional third column of `host_kv_cache_pool_mapping` when it is present and >= 0; with
  two columns (what the image's Python writes) the image's expression `layer_idx_in_cache_pool x kv_factor x
  bytes_per_block` runs. MLA and NVFP4 KV refuse a third column (`TORCH_CHECK`). An ABI probe op,
  `torch.ops.trtllm.kv_pool_mapping_k_page_offset_abi() -> 1`, lets Python refuse a half-mounted pair.

**Inert unless requested.** Nothing sets the variable or writes a third column except this tree's
`kernels/kv_slot_colocate` manager (the D8 fast path `kv_slot_colocate`), which the executor builds only for a model
whose `RuntimeHooks.kv_cache_manager_class` asks for it. Evidence (engine-edit study, job 956241, hecate0234): image vs
rebuilt libraries with the order not requested, 62 / 62 hash records equal (context FMHA on 4 global + 3 SWA layers,
3 decode steps of trtllm-gen on 7 layers and of the CuTe decode on 4, logical K/V bytes on 7 layers, the production
decode shape B = 32 x 141,632 with trtllm-gen and CuTe, the block-offset table, the disagg page-table build); image
libraries + the manager mixin: 54 / 54 equal (the mixin sees no reordered pool and stays pristine). Order requested:
60 / 60 op and logical-KV records equal to not requested (the block-offset V entries and the disagg page table differ
by construction; disagg is declined).

## Build recipe (incremental, in the original build container)

1. Tree: `WE/TensorRT-LLM` = a copy of the shared cpp_rebuild tree (`scripts/copy_tree.sh`, 15 GB, mtimes kept) with
   the pristine `fmhaKernels.h` restored from the image source (the shared tree carries patch_v3's), then
   `patch -p1 --forward < PATCH.diff`.
2. Container: the image's build container (`BASE` in `scripts/build.sbatch`), with `WE/TensorRT-LLM` mounted at the
   original absolute source path the build directory was configured with (the paths baked into `cpp/build` resolve to
   the copy; nothing is written outside `WE`).
3. `make -j$(nproc) tensorrt_llm th_common` in `cpp/build` (`scripts/build-in-container.sh <targets> <tag>`): two
   translation units recompile (`storage/config.cpp.o`, `attentionOp.cpp.o`), 33.0 s, 0 warnings (job 956113); the
   libraries are copied to `WE/out/<tag>/`.
4. Copy-protect: `V/engine/e1e2_v1/` holds read-only copies of the two files (`SHA256SUMS` below); arms mount those.

Reproducibility: the unpatched copy rebuilt to the image's exact md5 for both libraries (job 956113:
`libtensorrt_llm.so` 0fbbd77a4b7a8b9986b97dc2447bf939, `libth_common.so` 38d949a7b509065ed26a19c1e00d9dac). The S6a
no-change rebuild (the two edited translation units touched, recompiled and relinked, and a plain `make` with nothing
touched, both from the patched tree) must give byte-identical libraries: lab task `s6a_e1e2_nochange`
(`V/jobs/s6a/task_e1e2_nochange.sh`, result `V/out/s6a/e1e2_nochange_<task>.<job>/VERDICT`).

## The libraries (`SHA256SUMS`)

| file | sha256 | md5 (build record) | bytes |
|---|---|---|---|
| `libtensorrt_llm.so` | `f53a47f522f4c094848655a625d382a5335a266656f9965f965ff89538821e2b` | `90ad46aa475cbb308a67368c5f76e567` | 1,678,369,672 |
| `libth_common.so` | `8f99381e577ca60ea44710813d1c5c7abd2884b5da1aa5b6ba9295baa391e8f0` | `12f6df23ae0bfabeee6a44fb4a0e8cfb` | 167,596,688 |

## How an arm mounts them (both, read-only; one without the other is refused at construction)

```
V/engine/e1e2_v1/libtensorrt_llm.so:/usr/local/lib/python3.12/dist-packages/tensorrt_llm/libs/libtensorrt_llm.so:ro
V/engine/e1e2_v1/libth_common.so:/usr/local/lib/python3.12/dist-packages/tensorrt_llm/libs/libth_common.so:ro
```

No other rebuilt `libtensorrt_llm.so` may be mounted with them (the S4 Option B library of dep8_ctx_fmha is a different
rebuild of the same file: S4 + S6a together need one library carrying both patches, rebuilt from one tree).

## What provenance must verify for an S6a arm

1. **The files.** sha256 of the two mounted sources equal the table above, and both mount lines present (`:ro`).
2. **The opt-in.** On all 8 ranks, for the serving manager (the last manager built): the C++ line
   `[overlay dep8:TRTLLM_KVCM2_KV_GROUP] life cycle <n>: 32 buffers of 32768 B reordered to K/V groups (G=4)` and the
   target's line `[musespark_open] dep8 kv_slot_colocate: K/V co-located in pools [<p>] (V = K + 131072 B); kv_offset
   [...]; K page offsets {<p>: [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]}`, the class line
   `... kv_slot_colocate: the executor builds Dep8ColocatedKVCacheManagerV2 ...`, and no `kv_slot_colocate declined` /
   `requested ... but no pool was reordered` / `keeping ... with the image's slot order` line.
3. **The KV layout.** The global pool's `kv_offset` is 4 and its K page offsets are exactly the 16 above (both in the
   line of 2); the arm's env does not set `TRTLLM_KVCM2_KV_GROUP` (the manager sets it per construction),
   `TRTLLM_KV_GUARD_PAGE` or `TRTLLM_KV_FRESH_PAGE_FILL`, and the recipe does not set
   `kv_cache_config.enable_kv_pool_rebalance`.
4. **The die-local path** (`global_decode_dielocal`): the install line, exactly one `die tables valid on this rank`
   line per rank for the serving pool (the pool of the last manager built; SM split, learner and probe agreement, K/V
   same-die fraction, self-test ratio <= 0.95), `global_decode_dielocal in use`, no `declined on this rank` line; nsys
   kernels `k_attnD` and `k_merge11` from the target's library (`musespark_open_dep8_dielocal_*`) on the decode steps of
   16..32 requests. Allowed: at most one INFO line `global_decode_dielocal not engaged on the profiling pool on this
   rank: pool P, X.XX GiB (the KV estimation's manager, is_estimating_kv_cache) ...` per KV estimation manager and rank
   (that manager is identified by its own flag and never learned; its forwards run split-KV). Any other refusal,
   including a serving pool below 16 GiB, is the WARNING `declined on this rank` and fails this item.

## Files

`PATCH.diff` (byte copy of the study's; sha256 `3f9711a7f6468cac8d16aea3be44af7953e1e196f3c82b39eb106889e13b1c84`),
`SHA256SUMS`, `MD5SUMS_pristine_rebuild` (job 956113), `scripts/{copy_tree.sh, build.sbatch, build-in-container.sh}`
(byte copies of the study's build scripts, as run; their absolute paths are the campaign's).
