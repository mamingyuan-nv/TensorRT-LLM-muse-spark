// C ABI around the dep8 a2a_stack kernels (as_kernels.cuh + hop_kernels.cuh), bound with ctypes by the target's
// a2a_stack fast path. JIT-built for sm_107a by library.py next to this file (torch.utils.cpp_extension.load,
// is_python_module=False). The kernels are the measured study's (byte copies); this file only launches them, checks
// their envelope before launching, and adds the region helpers (sentinel fill, hygiene count, epoch resync).
#include "as_kernels.cuh"

#define EXPORT extern "C" __attribute__((visibility("default")))

using namespace astk;

namespace
{

template <typename... KArgs, typename... Args>
int launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, cudaStream_t stream, int pdl, Args... args)
{
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return (int) cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

// After a stack dispatch whose round never completed (reset_state): the next dispatch's epoch (E_c + 1) is the one
// after the abandoned round's (E_d), so its parity is the next round's, as the host's round counter expects.
__global__ void stack_epoch_resync_kernel(uint8_t* my_hy)
{
    uint32_t volatile* ed = reinterpret_cast<uint32_t volatile*>(my_hy + kHyOffEpochD);
    uint32_t volatile* ec = reinterpret_cast<uint32_t volatile*>(my_hy + kHyOffEpochC);
    *ec = *ed + 1u;
}

} // namespace

EXPORT int dep8_a2a_stack_abi()
{
    return 1;
}

// out[0..13] = sizeof(LXMArgs), sizeof(FinArgs), sizeof(V2CombineArgs), LX bytes for `ep` (both parities), LX bytes of
//              one parity, hop region bytes, CIN offset of parity 0, max tokens per rank, max local experts (META),
//              E_d offset, E_c offset, max ep (the token-grid dispatch's; the rmax * ep grid serves ep <= 8),
//              lx_off(256, 9, 147), lx_hist_off(256, 3, 2) (layout self-check)
EXPORT int dep8_a2a_stack_sizes(int64_t* out, int ep)
{
    out[0] = (int64_t) sizeof(LXMArgs);
    out[1] = (int64_t) sizeof(FinArgs);
    out[2] = (int64_t) sizeof(dep8a2a::V2CombineArgs);
    out[3] = lx_bytes(ep);
    out[4] = lx_par_bytes(ep);
    out[5] = hy_bytes(ep);
    out[6] = hy_cin_off(0, ep);
    out[7] = kLXMaxTok;
    out[8] = kMaxLocal;
    out[9] = kHyOffEpochD;
    out[10] = kHyOffEpochC;
    out[11] = 16;
    out[12] = lx_off(256, 9, 147);
    out[13] = lx_hist_off(256, 3, 2);
    return 0;
}

// The one-hop dispatch with the routing metadata (lxm_dispatch_kernel<META = true>): grid rmax * ep CTAs of 160.
// Returns 0, a cudaError_t, or < 0 outside the envelope (-1 shape, -2 parity / trigger mode, -3 META envelope).
EXPORT int dep8_a2a_stack_dispatch(LXMArgs const* a, int pdl, cudaStream_t s)
{
    if (a->ep < 1 || a->ep > 8 || a->rmax < 1 || a->rmax > kLXMaxTok || a->L < 0 || a->L > a->rmax)
        return -1;
    if (a->par < 0 || a->par > 1 || a->trig_mode < 0 || a->trig_mode > 1)
        return -2;
    if (a->nloc < 1 || a->nloc > kMaxLocal || a->ep_rem != 0 || a->nloc != a->ep_base || a->loc_off != a->me * a->nloc
        || a->tile_log2 < 0 || a->tile_log2 > 8)
        return -3;
    return launch(lxm_dispatch_kernel<true, false>, dim3(a->rmax * a->ep), dim3(160), s, pdl, *a);
}

// G2a v1 (GEN r20g): the same dispatch, writes and envelope, on the token grid (lxm_dispatch_tok_kernel<META = true>):
// grid rmax CTAs of 160, CTA c loops over the ep peers. stack16 (r24d): ep <= 8 launches <8, 32> (the pre-stack16
// kernel), ep 9..16 <16, 16>; the envelope of each is its arrays' (nloc <= 32 / 16). `stamp` 1 launches the STAMP
// instantiation (lab only: a->stamps = rmax x 32 u64 per-CTA phase clocks); the served path passes 0.
// `lean` 1 (r25a, gen lever a2a_dispatch_lean) launches the LEAN instantiation: the same writes and values, the receive
// and histogram polls issued per group of sources instead of one source after another (as_kernels.cuh L1 / L2 / L3).
static int dispatch_tok(LXMArgs const* a, int pdl, cudaStream_t s, int stamp, int lean)
{
    if (a->ep < 1 || a->ep > 16 || a->rmax < 1 || a->rmax > kLXMaxTok || a->L < 0 || a->L > a->rmax)
        return -1;
    if (a->par < 0 || a->par > 1 || a->trig_mode < 0 || a->trig_mode > 1)
        return -2;
    int const max_loc = a->ep <= 8 ? 32 : 16;
    if (a->nloc < 1 || a->nloc > max_loc || a->ep_rem != 0 || a->nloc != a->ep_base || a->loc_off != a->me * a->nloc
        || a->tile_log2 < 0 || a->tile_log2 > 8)
        return -3;
    if (stamp && a->stamps == nullptr)
        return -4;
    dim3 const grid(a->rmax), block(160);
    if (lean)
    {
        if (a->ep <= 8)
            return stamp ? launch(lxm_dispatch_tok_kernel<8, 32, true, true, true>, grid, block, s, pdl, *a)
                         : launch(lxm_dispatch_tok_kernel<8, 32, true, false, true>, grid, block, s, pdl, *a);
        return stamp ? launch(lxm_dispatch_tok_kernel<16, 16, true, true, true>, grid, block, s, pdl, *a)
                     : launch(lxm_dispatch_tok_kernel<16, 16, true, false, true>, grid, block, s, pdl, *a);
    }
    if (a->ep <= 8)
        return stamp ? launch(lxm_dispatch_tok_kernel<8, 32, true, true>, grid, block, s, pdl, *a)
                     : launch(lxm_dispatch_tok_kernel<8, 32, true, false>, grid, block, s, pdl, *a);
    return stamp ? launch(lxm_dispatch_tok_kernel<16, 16, true, true>, grid, block, s, pdl, *a)
                 : launch(lxm_dispatch_tok_kernel<16, 16, true, false>, grid, block, s, pdl, *a);
}

EXPORT int dep8_a2a_stack_dispatch_tok(LXMArgs const* a, int pdl, cudaStream_t s)
{
    return dispatch_tok(a, pdl, s, 0, 0);
}

// Lab only (stack16 op-matrix lab, r25a's phase 3 -> 4 measurement): the served dispatch's STAMP instantiation.
EXPORT int dep8_a2a_stack_dispatch_tok_stamp(LXMArgs const* a, int pdl, cudaStream_t s)
{
    return dispatch_tok(a, pdl, s, 1, 0);
}

// r25a: the lean token-grid dispatch (gen lever a2a_dispatch_lean) and its STAMP instantiation (lab only).
EXPORT int dep8_a2a_stack_dispatch_tok_lean(LXMArgs const* a, int pdl, cudaStream_t s)
{
    return dispatch_tok(a, pdl, s, 0, 1);
}

EXPORT int dep8_a2a_stack_dispatch_tok_lean_stamp(LXMArgs const* a, int pdl, cudaStream_t s)
{
    return dispatch_tok(a, pdl, s, 1, 1);
}

// The finalize (fin2_kernel: the sparse post-expert-norm finalize's arithmetic). push 1: every row with a local expert
// pushed into its source's combine-in buffer, then the row's dispatch chunks reset to the sentinel; push 0: every row
// written to `out` (the bitwise test's local mode). grid ep * rmax CTAs of 128.
EXPORT int dep8_a2a_stack_finalize(FinArgs const* a, int push, int pdl, cudaStream_t s)
{
    if (a->rmax < 1 || a->rmax > kLXMaxTok || a->ep < 1 || a->ep > 16 || a->g2_rows < 0)
        return -1;
    if (a->par < 0 || a->par > 1 || a->trig_mode < 0 || a->trig_mode > 1 || (push != 0 && push != 1))
        return -2;
    if (push == 0 && a->out == nullptr)
        return -3;
    dim3 const grid(a->ep * a->rmax), block(128);
    return push ? launch(fin2_kernel<1>, grid, block, s, pdl, *a) : launch(fin2_kernel<0>, grid, block, s, pdl, *a);
}

// The lean finalize (fin2_lean_kernel, gen lever a2a_finalize_lean): fin2's values, pushes and resets at 4 CTAs per SM
// on a persistent grid of min(ep * rmax, SMs x kFinLeanCtasPerSm) CTAs of 128. Same envelope checks and arguments.
EXPORT int dep8_a2a_stack_finalize_lean(FinArgs const* a, int push, int pdl, cudaStream_t s)
{
    if (a->rmax < 1 || a->rmax > kLXMaxTok || a->ep < 1 || a->ep > 16 || a->g2_rows < 0)
        return -1;
    if (a->par < 0 || a->par > 1 || a->trig_mode < 0 || a->trig_mode > 1 || (push != 0 && push != 1))
        return -2;
    if (push == 0 && a->out == nullptr)
        return -3;
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess
        || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms < 1)
        return -4;
    int const rows = a->ep * a->rmax;
    dim3 const grid(rows < sms * kFinLeanCtasPerSm ? rows : sms * kFinLeanCtasPerSm), block(128);
    return push ? launch(fin2_lean_kernel<1>, grid, block, s, pdl, *a)
                : launch(fin2_lean_kernel<0>, grid, block, s, pdl, *a);
}

// The lean finalize and the combine in one kernel (fin2c_kernel, gen lever a2a_fin_combine): the finalize push's values,
// pushes and resets (as dep8_a2a_stack_finalize_lean with push 1) and the combine's outputs (as dep8_a2a_stack_combine)
// from one persistent grid of min(ep * rmax, SMs x occupancy) CTAs of 128 -- capped at the co-resident capacity, since
// a CTA that polls waits for pushes of every rank (fin2c_kernel's comment). Envelope: both launches', the finalize
// pushing (trig_mode 0), the combine's split 4 (one 128-thread unit per token quarter) and both on the same ranks and
// round (ep, me, rmax, hop region). pf / pf_bytes (gen lever a2a_fin_prefetch; null / 0: none): bytes the kernel asks
// the L2 for after its dependency wait (16-byte aligned, a multiple of 16). Returns 0, a cudaError_t, or < 0 outside the
// envelope.
EXPORT int dep8_a2a_stack_finalize_combine(
    FinArgs const* a, dep8a2a::V2CombineArgs const* c, void const* pf, int64_t pf_bytes, int pdl, cudaStream_t s)
{
    if (a->rmax < 1 || a->rmax > kLXMaxTok || a->ep < 1 || a->ep > 16 || a->g2_rows < 0)
        return -1;
    if (a->par < 0 || a->par > 1 || a->trig_mode != 0)
        return -2;
    if (c->ep != a->ep || c->me != a->me || c->rmax != a->rmax || c->sy0 != a->sy0 || c->sy_stride != a->sy_stride
        || c->L < 0 || c->L > c->rmax || (c->L > 0 && c->out == nullptr))
        return -3;
    if (c->hidden != kH || c->split != 4)
        return -4;
    if (pf_bytes < 0 || pf_bytes % 16 || reinterpret_cast<uintptr_t>(pf) % 16 || (pf == nullptr) != (pf_bytes == 0))
        return -7;
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess
        || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms < 1)
        return -5;
    // the kernel's occupancy per device, queried once (a pure function of the build and the device)
    static int occ_of[64] = {};
    if (dev < 0 || dev >= 64)
        return -5;
    if (occ_of[dev] == 0)
    {
        int occ = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fin2c_kernel, 128, 0) != cudaSuccess || occ < 1)
            return -6;
        occ_of[dev] = occ < kFinLeanCtasPerSm ? occ : kFinLeanCtasPerSm;
    }
    int const rows = a->ep * a->rmax, cap = sms * occ_of[dev];
    return launch(fin2c_kernel, dim3(rows < cap ? rows : cap), dim3(128), s, pdl, *a, *c,
        static_cast<uint8_t const*>(pf), pf_bytes);
}

// The combine (shc_combine_kernel, griddepcontrol.wait at its end): polls this rank's tokens' <= 8 contributions in
// its combine-in buffer and reduces them with the production tree. grid max(L, 1) * split CTAs.
EXPORT int dep8_a2a_stack_combine(dep8a2a::V2CombineArgs const* a, int pdl, cudaStream_t s)
{
    if (a->ep < 1 || a->ep > 16 || a->rmax < 1 || a->rmax > kHyMaxTok || a->L < 0 || a->L > a->rmax)
        return -1;
    if (a->L > 0 && a->out == nullptr)
        return -2;
    int const nvec = a->hidden * 2 / 16;
    if (a->hidden != kH || a->split < 1 || nvec % a->split != 0)
        return -3;
    int const block = nvec / a->split;
    if (block < 32 || block > 512 || block % 32 != 0)
        return -4;
    int const grid = (a->L > 0 ? a->L : 1) * a->split;
    return launch(shc_combine_kernel<false>, dim3(grid), dim3(block), s, pdl, *a, 2);
}

// Region helpers (no PDL): fill with a 32-bit / 64-bit word, count words that differ from it, resync the epochs.
EXPORT int dep8_a2a_stack_fill32(uint8_t* p, int64_t bytes, uint32_t v, cudaStream_t s)
{
    if (bytes % 4)
        return -1;
    k_fill32<<<512, 256, 0, s>>>(reinterpret_cast<uint32_t*>(p), bytes / 4, v);
    return (int) cudaGetLastError();
}

EXPORT int dep8_a2a_stack_fill64(uint8_t* p, int64_t bytes, uint64_t v, cudaStream_t s)
{
    if (bytes % 8)
        return -1;
    k_fill64<<<512, 256, 0, s>>>(reinterpret_cast<uint64_t*>(p), bytes / 8, v);
    return (int) cudaGetLastError();
}

EXPORT int dep8_a2a_stack_count_ne32(uint8_t const* p, int64_t bytes, uint32_t v, unsigned long long* out, cudaStream_t s)
{
    if (bytes % 4)
        return -1;
    k_count_ne32<<<256, 256, 0, s>>>(reinterpret_cast<uint32_t const*>(p), bytes / 4, v, out);
    return (int) cudaGetLastError();
}

EXPORT int dep8_a2a_stack_count_ne64(uint8_t const* p, int64_t bytes, uint64_t v, unsigned long long* out, cudaStream_t s)
{
    if (bytes % 8)
        return -1;
    k_count_ne64<<<256, 256, 0, s>>>(reinterpret_cast<uint64_t const*>(p), bytes / 8, v, out);
    return (int) cudaGetLastError();
}

EXPORT int dep8_a2a_stack_epoch_resync(uint8_t* my_hy, cudaStream_t s)
{
    stack_epoch_resync_kernel<<<1, 1, 0, s>>>(my_hy);
    return (int) cudaGetLastError();
}

// Test helper: hash words (never all-sentinel) for the dirty-state reset test.
EXPORT int dep8_a2a_stack_garbage(uint8_t* p, int64_t bytes, uint32_t seed, cudaStream_t s)
{
    if (bytes % 4)
        return -1;
    k_garbage<<<256, 256, 0, s>>>(reinterpret_cast<uint32_t*>(p), bytes / 4, seed);
    return (int) cudaGetLastError();
}
