# kf35p: Kernel Factory prefill MoE on the DWDP context instance

## Credit
The kernel is Patrice Castonguay's Kernel Factory prefill MoE candidate `kf_prefill_moe35` (35bbd992b32d, Kernel
Factory campaign qbd78tb1hn4bb0hpsyq5drt5dg v3), taken from his t48opt ctxloop overlay c2-2f64b1ba5e (TEP4 ctx, 64
local experts). Its design is his:
- routing tile 256;
- persistent warp-specialized grouped NVFP4 GEMMs;
- expert tail tiles of <= 64 / <= 128 rows run in swapped orientation (weights as MMA M);
- gather with swizzled scale blocks.

## What DWDP-DEEP changed (12-05)
- `LOCAL = 256`: the DWDP context instance is TP1 with all 256 experts after DWDP's pull.
- The served `moe_sort` routing (tile 256) is the input; his own sort is 64-expert specific.
- The FC1 epilogue uses the served CUTEDSL arithmetic of DWDP v3:
  - exact gate / up split: `alpha` and `alpha_up`;
  - SwiGLU op order `(rcp(exp2(-log2e * alpha*gate) + 1) * alpha*gate) * alpha_up*up`;
  - quantization `SF = e4m3((amax * 1/6) * global_sf)`, `q = y * fmin(rcp(SF) * global_sf, FLT_MAX)`.
  - Operands: `alpha = [gate alpha | global_sf]`, `scalec = up alpha`.
- Weights are relaid once at load into kf35p's row order (`kf_moe_dwdp.py`):
  - FC1 gated 32-row blocks;
  - FC2 rows n-shuffled in 32-row groups;
  - scales permuted the same way, then swizzled.

## Evidence
- Numerics: bitwise per (token, slot) row with the CUTEDSL chain at tile 256 and 128. 0 final rows and 0 FC1 h rows
  differ at 5K / 8K / 12K / 16K tokens of real routing, global_sf 0.02-64 (MK2 2656828, MK3 2656978).
- Speed: -19..-21% per MoE layer vs the CUTEDSL chain, e.g. 2.42 vs 3.00 ms at 16K tokens (MK1 2656471, MK2, MK3).
- Ledger: gb300-2026-12-05-ctx-moe-kf35-tp1.

## Use
Name `dwdp_kf_moe` in `MUSESPARK_OPEN_DEP8_CTX_LEVERS` on the DWDP context servers.
