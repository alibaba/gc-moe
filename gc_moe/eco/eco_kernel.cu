// Online ECO planner of GC MoE: each rank deterministically computes the identical per-slot
// token quotas and canonical starts from the assembled logical-expert count matrix while Role 1
// pulls single-copy tokens and Role 2 computes Shared + Fixed-Routed GEMMs.
//
// Two deterministic ECO paths:
//   1) `ECO_LEAN` (fast register path for `ECO_R <= 32` and `<= 32` replicated experts with
//      `<= 4` local replica slots/rank): 6-warp parallel 2-block pair-pour waterfill (`HPOUR=4`),
//      warp-0 bitmask 1..4-hop augmenting block repair, `O(1)` tail-to-peak repack (`TAIL_SHED`),
//      and direct register publication of `eco_quota`, `eco_quota_start`, and `routed_pool_blocks`.
//   2) General SMEM ECO path (fallback for larger replica sets or `ECO_R > 32`): wave-colored
//      closed-form waterfill + greedy peak relocate + multi-source BFS augmenting repair.

#include <cstdint>

#include "include/eco_meta.cuh"

using namespace deep_gemm;

#ifndef ECO_SPLIT
#define ECO_SPLIT 1
#endif
#ifndef ECO_ORD
#define ECO_ORD 1
#endif
#ifndef ECO_LEAN
#define ECO_LEAN 1
#endif
#ifndef ECO_POUR
#define ECO_POUR 4
#endif
#ifndef ECO_TAIL_SHED
#define ECO_TAIL_SHED 1
#endif
#ifndef ECO_LEAN_PUB
#define ECO_LEAN_PUB 1
#endif
#ifndef ECO_OWNER_GATE
#define ECO_OWNER_GATE 1
#endif
#ifndef ECO_FUSED_DEVICE
#define ECO_FUSED_DEVICE 0
#endif
#ifndef ECO_LOCAL_REP
#define ECO_LOCAL_REP ECO_FUSED_DEVICE
#endif
#ifndef ECO_LEAN_ONLY
#define ECO_LEAN_ONLY 0
#endif
#define ECO_FAST_LEAN_ONLY (ECO_LEAN_ONLY && ECO_LEAN && (ECO_R <= 32) && ECO_LEAN_PUB && (ECO_TAIL_SHED > 0))

static constexpr uint32_t kP = ECO_P, kR = ECO_R, kE = ECO_E, kS = kP / kR, kThreads = ECO_THREADS;
static constexpr uint32_t kPlanWarps = 16, kPlanThreads = 32 * kPlanWarps;
static constexpr uint32_t kIndexWarps = ECO_LOCAL_REP ? 0u : 2u;
static constexpr uint32_t kFirstIndexWarp = kPlanWarps, kHelpers = kPlanThreads - 32;
static constexpr uint32_t kActiveThreads = kPlanThreads + 32 * kIndexWarps;
static_assert(ECO_LOCAL_REP || kThreads == kPlanThreads + 32 * kIndexWarps, "ECO planner: 16 plan warps + 2 index warps");
static_assert(kP % kR == 0 and kR <= 64 and kP <= 2048 and kP > kE and kE % 8 == 0, "ECO plan geometry");

static constexpr uint32_t kMaxG = kP - kE;
static constexpr uint32_t kMaxPairs = 2048u;
static constexpr int kBM = ECO_BM, kWB = ECO_WB, kWA = ECO_WA;
static constexpr int kMaxU = 2 * kP;
static constexpr int kHydRefine = 8, kHydAug = 64, kHydDepth = 8, kHydCf = 8;
static constexpr bool kHydGraphBfs = (kR <= 32) and (kMaxPairs >= static_cast<uint32_t>(kMaxU) + kR * kR);

__device__ __forceinline__ void plan_sync() { asm volatile("bar.sync 1, 512;" ::: "memory"); }
__device__ __forceinline__ void helper_sync() { asm volatile("bar.sync 2, 480;" ::: "memory"); }
__device__ __forceinline__ void index_sync() { asm volatile("bar.sync 3, 64;" ::: "memory"); }
__device__ __forceinline__ void wf_sync() { asm volatile("bar.sync 4, 192;" ::: "memory"); }
__device__ __forceinline__ void pub_start_sync() { asm volatile("bar.sync 7, 128;" ::: "memory"); }
__device__ __forceinline__ void pub_done_sync() { asm volatile("bar.sync 5, 160;" ::: "memory"); }

__device__ __forceinline__ void st_release_gpu(uint32_t* ptr, const uint32_t& value) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(value) : "memory");
}
__device__ __forceinline__ uint4 ld_volatile_v4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ uint4 ld_cg_v4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
    return v;
}

struct alignas(16) EcoPlanSmem {
    alignas(16) uint64_t peers_buf[64];
    alignas(16) uint32_t counts[kE];
    alignas(16) int phy[kP], clen[kP], cst[kP], cslot[kP], ecnt[kE], eoff[kE];
    alignas(16) uint64_t ogids[2 * kMaxG < kP ? kP : 2 * kMaxG];
    alignas(16) uint32_t plist[kMaxPairs];
    alignas(16) int q[kP], y[kP], pf[kP], rm[kP];
    static constexpr uint32_t kRLane = kR < 32 ? 32 : kR;
    int T0[kRLane], T[kRLane];
    uint32_t Bk[kRLane];
    int dk2[kRLane], de1[kRLane], dr2[kRLane], ds1b[kRLane];
    int s_ns, s_nb, s_warm, s_prev;
    int cnt[kP];
    int din2[kRLane], dip[kR];
    static constexpr int kEmW = (kP / kR + 31) / 32;
    static constexpr int kEmLen = (kR * kEmW < 32) ? 32 : (kR * kEmW);
    uint32_t emask[kEmLen];
    alignas(16) uint64_t ckey[kP];
    int csh[kP];
    int oadd[2 * kMaxG < kP ? kP : 2 * kMaxG];
};
#if ECO_FUSED_DEVICE
static_assert(sizeof(EcoPlanSmem) <= 68 * 1024, "EcoPlanSmem must fit inside Role 1's upper pull buffer");
#endif

__device__ __forceinline__ void eco_plan_body(
    EcoPlanSmem& sm, const int* meta, uint8_t* buffer, const uint64_t* peers, uint32_t rank) {
    auto (&counts)[kE] = sm.counts;
    auto (&phy)[kP] = sm.phy;
    auto (&clen)[kP] = sm.clen;
    auto (&cst)[kP] = sm.cst;
    auto (&cslot)[kP] = sm.cslot;
    auto (&ecnt)[kE] = sm.ecnt;
    auto (&eoff)[kE] = sm.eoff;
    auto (&ogids)[2 * kMaxG < kP ? kP : 2 * kMaxG] = sm.ogids;
    auto (&plist)[kMaxPairs] = sm.plist;
    auto (&q)[kP] = sm.q;
    auto (&y)[kP] = sm.y;
    auto (&pf)[kP] = sm.pf;
    auto (&rm)[kP] = sm.rm;
    auto (&T0)[EcoPlanSmem::kRLane] = sm.T0;
    auto (&T)[EcoPlanSmem::kRLane] = sm.T;
    auto (&dk2)[EcoPlanSmem::kRLane] = sm.dk2;
    auto (&de1)[EcoPlanSmem::kRLane] = sm.de1;
    auto (&dr2)[EcoPlanSmem::kRLane] = sm.dr2;
    auto (&ds1b)[EcoPlanSmem::kRLane] = sm.ds1b;
    int& s_ns = sm.s_ns;
    int& s_nb = sm.s_nb;
    int& s_warm = sm.s_warm;
    int& s_prev = sm.s_prev;
    auto (&cnt)[kP] = sm.cnt;
    auto (&din2)[EcoPlanSmem::kRLane] = sm.din2;
    auto (&dip)[kR] = sm.dip;
    auto (&emask)[EcoPlanSmem::kEmLen] = sm.emask;
    auto (&ckey)[kP] = sm.ckey;
    auto (&csh)[kP] = sm.csh;
    auto (&oadd)[2 * kMaxG < kP ? kP : 2 * kMaxG] = sm.oadd;

    static_assert(kMaxU <= 2 * static_cast<int>(kP) and kMaxPairs >= static_cast<uint32_t>(kMaxU) + 2 * kR,
                  "ECO scratch must fit shared buffers");
    static_assert(EcoPlanSmem::kEmLen >= 30, "hsc scalars must fit emask");
    int* const hload = T;
    int* const ucnt = dk2;
    int* const mord = csh;
    auto* const hplaced = reinterpret_cast<uint16_t*>(cnt);
    int* const upos = reinterpret_cast<int*>(plist);
    uint32_t* const bedge = reinterpret_cast<uint32_t*>(plist + kMaxU);
    int* const useq = de1;
    int* const frk = T0;
    int* const bpar = din2;
    int* const bdep = dip;
    int* const bparu = dr2;
    int* const fseq = ds1b;
    int* const hsc = reinterpret_cast<int*>(emask);
    volatile int& s_nm = hsc[0], & s_nu = hsc[1];
    volatile int& s_fmax = hsc[24], & s_fsum = hsc[25], & s_lb = hsc[26], & s_lbx = hsc[27];
    const auto fast_udiv = [](const uint32_t& n, const uint32_t& d) {
        return __float2uint_rz((__uint2float_rn(n) + 0.5f) * __frcp_rn(__uint2float_rn(d)));
    };
    const auto ueven = [&](const int& sl) {
        const uint32_t ne = static_cast<uint32_t>(counts[phy[sl]]);
        return static_cast<int>(fast_udiv(ne, (ne + kBM - 1u) / kBM));
    };
    int* const epk = oadd;
    uint64_t* const erm = ogids;
    int* const clane = reinterpret_cast<int*>(ckey);

    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t warp = __shfl_sync(~0u, tid >> 5, 0);
    auto* signals = reinterpret_cast<uint32_t*>(buffer);
    const uint32_t epoch = *reinterpret_cast<volatile uint32_t*>(signals + OFF_EPOCH / 4);
    const uint32_t gen = epoch & 1u;

#if !ECO_FUSED_DEVICE
    if (threadIdx.x == 0)
        asm volatile("griddepcontrol.launch_dependents;");
    if (blockIdx.x != 0) {
        if (tid == 0) {
            const volatile uint32_t* ready = reinterpret_cast<const volatile uint32_t*>(
                signals + OFF_ECO_PLAN_READY / 4);
            uint32_t backoff = 32;
            while (*ready != epoch + 1) {
                __nanosleep(backoff);
                backoff = min(backoff * 2u, 512u);
            }
        }
        return;
    }
#endif

#if !ECO_LOCAL_REP
    // Index warps (16..17): centrally observe canonical-owner count-sums for local replica slots
    // while warps 0..15 solve the quotas, so replica pulls never stall on redundant remote polls.
    if (warp >= kFirstIndexWarp) {
        const layout::EcoMeta copy_meta(meta, ECO_E, ECO_P, ECO_R);
        const uint32_t nf = copy_meta.get_num_fixed(rank);
        if constexpr (ECO_OWNER_GATE != 0) {
            const uint32_t iw = warp - kFirstIndexWarp;
            const uint32_t nreps = kS - nf;
            const uint32_t nrep_slots = nreps > 4u ? nreps : 4u;
            for (uint32_t ri = iw; ri < nrep_slots; ri += 2u) {
                if (ri >= nreps) {
                    if (lane == 0)
                        st_release_gpu(signals + OFF_ECO_REPS_READY / 4u + 1u + ri, epoch + 1u);
                    continue;
                }
                const uint32_t slot = nf + ri;
                const uint32_t e = static_cast<uint32_t>(copy_meta.get_phy2log(rank * kS + slot));
                const uint32_t pk_w = static_cast<uint32_t>(__ldg(meta + copy_meta.get_canon_pk16_offset() + (e >> 1)));
                const uint32_t gs = (pk_w >> ((e & 1u) * 16u)) & 0x7fffu;
                const uint32_t crank = gs / kS, cslot0 = gs % kS;
                const volatile uint64_t* csum = reinterpret_cast<const volatile uint64_t*>(
                    peers[crank] + OFF_RECV_COUNT_SUM + (static_cast<uint64_t>(gen) * kS + cslot0) * 8u);
                const uint64_t target = static_cast<uint64_t>(ECO_DISPATCH_SMS * kR) << 32;
                if (lane == 0) {
                    uint64_t obs = *csum;
                    uint32_t backoff = 32u;
                    while ((obs >> 32) != (target >> 32)) {
                        __nanosleep(backoff);
                        backoff = min(backoff * 2u, 512u);
                        obs = *csum;
                    }
                    uint64_t dummy = 0;
                    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(dummy) : "l"(csum) : "memory");
                    (void)dummy;
                }
                __syncwarp();
                if (lane == 0)
                    st_release_gpu(signals + OFF_ECO_REPS_READY / 4u + 1u + ri, epoch + 1u);
            }
        }
        index_sync();
        if (tid == kFirstIndexWarp * 32u) {
            __threadfence();
            st_release_gpu(signals + OFF_ECO_REPS_READY / 4, epoch + 1u);
        }
        return;
    }
#endif

    const layout::EcoMeta online_meta(meta, ECO_E, ECO_P, ECO_R);
    if (warp == 0 and tid == 0) {
        s_ns = 0; s_nb = 0; s_warm = 0; s_prev = 0;
    }

    // Warps 1..15: stage static placement tables and gather + unpack the tagged count matrix
    if (warp >= 1) {
        const uint32_t helper = tid - 32;
        for (uint32_t e = helper; e < kE; e += kHelpers)
            counts[e] = 0;
        helper_sync();
        {
#if ECO_LEAN && ECO_R <= 64
            constexpr uint32_t kLeanW = (kR <= 32u) ? 128u : 224u;
            const uint32_t lh_krep = static_cast<uint32_t>(__ldg(meta + 13));
            const bool lean_pub = (ECO_LEAN_PUB != 0) and (lh_krep != 0u);
            if (helper == 0u) {
                sm.plist[kLeanW] = lh_krep;
                sm.dip[0] = lean_pub ? 1 : 0;
            }
            if (lh_krep != 0u and helper < kLeanW)
                sm.plist[helper] = __ldg(meta + online_meta.get_lean_offset() + helper);
            if (lean_pub and helper < kR)
                sm.din2[helper] = __ldg(meta + online_meta.get_num_fixed_offset() + helper);
#else
            constexpr bool lean_pub = false;
#endif
#if !ECO_FAST_LEAN_ONLY
            if (not lean_pub) {
                const int* us = meta + online_meta.get_header(15);
                const auto* us4 = reinterpret_cast<const int4*>(us);
                constexpr uint32_t kOffSmall = 4, kOffBig = kOffSmall + kMaxG, kOffSlot = kOffBig + kMaxG;
                constexpr uint32_t kOffExp = kOffSlot + kP, kOffCslot = kOffExp + kE;
                constexpr uint32_t kSlotV = kP / 4, kExpV = kE / 4;
                for (uint32_t v = helper; v < kSlotV; v += kHelpers) {
                    const int4 w = __ldg(us4 + kOffSlot / 4 + v);
                    const int ws[4] = {w.x, w.y, w.z, w.w};
                    #pragma unroll
                    for (uint32_t k = 0; k < 4; ++ k) {
                        clen[4 * v + k] = ws[k] & 0xff;
                        cst[4 * v + k] = ws[k] >> 8;
                    }
                    reinterpret_cast<int4*>(cslot)[v] = __ldg(us4 + kOffCslot / 4 + v);
                }
                for (uint32_t v = helper; v < kExpV; v += kHelpers) {
                    const int4 w = __ldg(us4 + kOffExp / 4 + v);
                    const int ws[4] = {w.x, w.y, w.z, w.w};
                    #pragma unroll
                    for (uint32_t k = 0; k < 4; ++ k) {
                        ecnt[4 * v + k] = ws[k] & 0xff;
                        eoff[4 * v + k] = ws[k] >> 8;
                    }
                }
            }
#endif
            if constexpr (kP <= kHelpers) {
                if (helper < kP)
                    phy[helper] = __ldg(meta + online_meta.get_phy2log_offset() + helper);
            } else {
                const auto* p2l4 = reinterpret_cast<const int4*>(meta + online_meta.get_phy2log_offset());
                for (uint32_t v = helper; v < kP / 4; v += kHelpers)
                    reinterpret_cast<int4*>(phy)[v] = __ldg(p2l4 + v);
            }
        }

        // Phase 1: Assemble global logical-expert token counts `counts[E]` across all `kR` ranks.
        // Compact row stride `kVectors = ceil(kE / 12)` uint4s (`512 B` for E=384, `352 B` for E=256).
        const uint32_t tag = (epoch / 2) % 3 + 1, taghi = tag << 30;
        constexpr uint32_t kVectors = (kE + 11u) / 12u;
        auto* table = reinterpret_cast<uint4*>(buffer + OFF_ECO_COUNTS + gen * kR * kVectors * 16u);
        constexpr uint32_t kSplit = kHelpers / kVectors > 0 ? kHelpers / kVectors : 1;
        constexpr uint32_t kMaxSrc = (kR + kSplit - 1) / kSplit;
        for (uint32_t item = helper; item < kVectors * kSplit; item += kHelpers) {
            const uint32_t v = item % kVectors, part = item / kVectors;
            uint32_t srcs[kMaxSrc], nsrc = 0;
            for (uint32_t src = part; src < kR; src += kSplit)
                srcs[nsrc ++] = src;
            uint4 w[kMaxSrc];
            #pragma unroll
            for (uint32_t b = 0; b < kMaxSrc; ++ b)
                w[b] = b < nsrc ? __ldcg(table + srcs[b] * kVectors + v) : make_uint4(taghi, taghi, taghi, taghi);
            const auto stale = [&](const uint4& x) {
                return (((x.x ^ taghi) | (x.y ^ taghi) | (x.z ^ taghi) | (x.w ^ taghi)) & (3u << 30)) != 0;
            };
            uint32_t pending = 0;
            #pragma unroll
            for (uint32_t b = 0; b < kMaxSrc; ++ b)
                pending |= stale(w[b]) ? (1u << b) : 0u;
            while (pending != 0) {
                __nanosleep(32);
                #pragma unroll
                for (uint32_t b = 0; b < kMaxSrc; ++ b)
                    if (pending & (1u << b))
#if ECO_FUSED_DEVICE
                        w[b] = ld_cg_v4(table + srcs[b] * kVectors + v);
#else
                        w[b] = ld_volatile_v4(table + srcs[b] * kVectors + v);
#endif
                pending = 0;
                #pragma unroll
                for (uint32_t b = 0; b < kMaxSrc; ++ b)
                    pending |= stale(w[b]) ? (1u << b) : 0u;
            }
            uint32_t sum[12] = {};
            #pragma unroll
            for (uint32_t b = 0; b < kMaxSrc; ++ b) {
                const uint32_t ws[4] = {w[b].x, w[b].y, w[b].z, w[b].w};
                #pragma unroll
                for (uint32_t k = 0; k < 4; ++ k) {
                    sum[3 * k] += ws[k] & 0x3ffu;
                    sum[3 * k + 1] += (ws[k] >> 10) & 0x3ffu;
                    sum[3 * k + 2] += (ws[k] >> 20) & 0x3ffu;
                }
            }
            #pragma unroll
            for (uint32_t k = 0; k < 12; ++ k)
                if (v * 12 + k < kE)
                    atomicAdd(counts + v * 12 + k, sum[k]);
        }
    }

    plan_sync();

#if ECO_LEAN && ECO_R <= 32
    // Phase 2 (`ECO_LEAN` fast path): <= 32 replicated experts & <= 4 replica tail slots/rank.
#if ECO_FAST_LEAN_ONLY
    constexpr bool use_hlean = true;
    constexpr bool use_lpub = true;
#else
    const bool use_hlean = (__shfl_sync(~0u, sm.plist[128], 0) != 0u);
    const bool use_lpub = use_hlean and (__shfl_sync(~0u, sm.dip[0], 0) != 0);
#endif
    if (__builtin_expect(use_lpub, 1)) {
        // Compute per-rank base fixed loads (Warps 0..15) AND replicated expert counts/blocks (Warp 0)
        // in ONE single parallel phase -> eliminates 1 `plan_sync()` barrier from `P_base`!
        if constexpr (kR <= 16u) {
            if (warp < kR) {
                int hb = 0, ha = 0, ht = 0;
                for (uint32_t hloc = lane; hloc < kS; hloc += 32u) {
                    const uint32_t gs = warp * kS + hloc;
                    const bool is_fx = static_cast<int>(hloc) < sm.din2[warp];
                    const int qs0 = is_fx ? static_cast<int>(sm.counts[sm.phy[gs]]) : 0;
                    hb += (qs0 > 0) ? ((qs0 + kBM - 1) / kBM) : 0;
                    ha += (qs0 > 0) ? 1 : 0;
                    ht += qs0;
                }
                hb = __reduce_add_sync(~0u, hb);
                ha = __reduce_add_sync(~0u, ha);
                ht = __reduce_add_sync(~0u, ht);
                if (lane == 0u) { sm.T0[warp] = hb; sm.T[warp] = ha; sm.dk2[warp] = ht; }
            }
        } else {
            const uint32_t hr = (warp << 1) | (lane >> 4), hloc = lane & 15u;
            int qs0 = 0;
            if (hr < kR and hloc < kS) {
                const uint32_t gs = hr * kS + hloc;
                const bool is_fx = static_cast<int>(hloc) < sm.din2[hr];
                qs0 = is_fx ? static_cast<int>(sm.counts[sm.phy[gs]]) : 0;
            }
            int hb = (qs0 > 0) ? ((qs0 + kBM - 1) / kBM) : 0, ha = (qs0 > 0) ? 1 : 0, ht = qs0;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                hb += __shfl_xor_sync(~0u, hb, off);
                ha += __shfl_xor_sync(~0u, ha, off);
                ht += __shfl_xor_sync(~0u, ht, off);
            }
            if (hr < kR and hloc == 0u) { sm.T0[hr] = hb; sm.T[hr] = ha; sm.dk2[hr] = ht; }
        }
        if (warp == 0u) {
            sm.Bk[lane] = 0u;
            if (lane >= kR) { sm.T0[lane] = 0; sm.T[lane] = 0; sm.dk2[lane] = 0; }
            const uint32_t ne_l = (lane < sm.plist[128]) ? sm.counts[sm.plist[lane]] : 0u;
            const uint32_t nb_l = (ne_l > 0u) ? ((ne_l + kBM - 1u) / kBM) : 0u;
            const int rs0 = __reduce_add_sync(~0u, static_cast<int>(nb_l));
            if (lane == 0u) sm.s_warm = rs0;
            const uint32_t be_l = (nb_l > 0u) ? fast_udiv(ne_l, nb_l) : 0u;
            sm.csh[lane] = static_cast<int>((nb_l << 16) | be_l);
#if ECO_TAIL_SHED > 0
            sm.oadd[lane] = static_cast<int>(ne_l);
#else
            sm.oadd[lane] = static_cast<int>(ne_l - be_l * nb_l);
#endif
        }
#if !ECO_FAST_LEAN_ONLY
    } else if (use_hlean) {
        for (uint32_t s = tid; s < kP; s += kPlanThreads)
            sm.q[s] = (sm.clen[s] == 1) ? static_cast<int>(sm.counts[sm.phy[s]]) : 0;
        plan_sync();
        if constexpr (kR <= 16u) {
            if (warp < kR) {
                int hb = 0, ha = 0, ht = 0;
                for (uint32_t hloc = lane; hloc < kS; hloc += 32u) {
                    const int qs0 = sm.q[warp * kS + hloc];
                    hb += (qs0 > 0) ? ((qs0 + kBM - 1) / kBM) : 0;
                    ha += (qs0 > 0) ? 1 : 0;
                    ht += qs0;
                }
                hb = __reduce_add_sync(~0u, hb);
                ha = __reduce_add_sync(~0u, ha);
                ht = __reduce_add_sync(~0u, ht);
                if (lane == 0u) { sm.T0[warp] = hb; sm.T[warp] = ha; sm.dk2[warp] = ht; }
            }
        } else {
            const uint32_t hr = (warp << 1) | (lane >> 4), hloc = lane & 15u;
            const int qs0 = (hr < kR and hloc < kS) ? sm.q[hr * kS + hloc] : 0;
            int hb = (qs0 > 0) ? ((qs0 + kBM - 1) / kBM) : 0, ha = (qs0 > 0) ? 1 : 0, ht = qs0;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                hb += __shfl_xor_sync(~0u, hb, off);
                ha += __shfl_xor_sync(~0u, ha, off);
                ht += __shfl_xor_sync(~0u, ht, off);
            }
            if (hr < kR and hloc == 0u) { sm.T0[hr] = hb; sm.T[hr] = ha; sm.dk2[hr] = ht; }
        }
#endif
    }
    if (__builtin_expect(use_hlean, 1)) {
        plan_sync();
#if !ECO_FAST_LEAN_ONLY
        if (not use_lpub) {
            if (warp == 0) {
                sm.Bk[lane] = 0u;
                if (lane >= kR) { sm.T0[lane] = 0; sm.T[lane] = 0; sm.dk2[lane] = 0; }
                const int f_b = (lane < kR) ? sm.T0[lane] : 0;
                const int fm0 = __reduce_max_sync(~0u, f_b);
                const int fs0 = __reduce_add_sync(~0u, f_b);
                const uint32_t ne_l = (lane < sm.plist[128]) ? sm.counts[sm.plist[lane]] : 0u;
                const uint32_t nb_l = (ne_l > 0u) ? ((ne_l + kBM - 1u) / kBM) : 0u;
                const int rs0 = __reduce_add_sync(~0u, static_cast<int>(nb_l));
                if (lane == 0u) {
                    sm.s_ns = fm0;
                    sm.s_nb = max(fm0, (fs0 + rs0 + static_cast<int>(kR) - 1) / static_cast<int>(kR));
                }
                const uint32_t be_l = (nb_l > 0u) ? fast_udiv(ne_l, nb_l) : 0u;
                sm.csh[lane] = static_cast<int>((nb_l << 16) | be_l);
#if ECO_TAIL_SHED > 0
                sm.oadd[lane] = static_cast<int>(ne_l);
#else
                sm.oadd[lane] = static_cast<int>(ne_l - be_l * nb_l);
#endif
            }
            plan_sync();
        }
#endif
        // Compute `fm0` and `lb_p4` directly in registers on `warp < 6u` when `use_lpub` (0 extra `plan_sync()`!),
        // run 6-warp parallel mini-batch waterfill using 6-warp `wf_sync()` (`bar.sync 4, 192`), and
        // concurrently acquire local replica `OFF_RECV_COUNT_SUM` on Warp 6 (`ld.acquire.gpu.global.u64`):
        const int k_rep_tot = static_cast<int>(sm.plist[128]);
        if (warp < 6u) {
            int lb_p4_reg = 0;
            if (use_lpub) {
                const int f_b = (lane < kR) ? sm.T0[lane] : 0;
                const int fm0 = __reduce_max_sync(~0u, f_b);
                const int fs0 = __reduce_add_sync(~0u, f_b);
                lb_p4_reg = max(fm0, (fs0 + sm.s_warm + static_cast<int>(kR) - 1) / static_cast<int>(kR));
                if (warp == 0u and lane == 0u) { sm.s_ns = fm0; sm.s_nb = lb_p4_reg; }
            } else {
                lb_p4_reg = sm.s_nb;
            }
            // 6-Warp Parallel Mini-Batch Waterfill (`HPOUR=4` 2-block pair-pour + O(1) `nb==1` fast path):
            // Kept rolled (`unroll 1`) so steps 1..5 hit L1I (~1.9 KB) instead of 6x cold I-cache misses (~11.8 KB).
            #pragma unroll 1
            for (int step = 0; step < 6; ++ step) {
                if (step * 6 >= k_rep_tot) break;
                const int i = step * 6 + static_cast<int>(warp);
                if (i < k_rep_tot) {
                    const int nb_be = sm.csh[i];
                    if (nb_be != 0) {
                        const int nb = nb_be >> 16;
                        const uint32_t tpk = (lane < kR) ? sm.plist[64 + lane] : ~0u;
                        uint32_t rem_d = 0u;
                        #pragma unroll
                        for (int k = 0; k < 4; ++ k) {
                            const uint32_t tk = (tpk >> (8 * k)) & 0xffu;
                            if (tk < 32u and static_cast<int>(tk) > i) ++ rem_d;
                        }
                        const bool has = (lane < kR) and (((sm.plist[32 + i] >> lane) & 1u) != 0u);
                        const int snap_b = (lane < kR) ? sm.T0[lane] : 0;
                        uint32_t wi = 0u;
                        if (nb == 1) {
                            const uint32_t cand = has ? ((static_cast<uint32_t>(snap_b) << 11) | (rem_d << 5) | lane) : ~0u;
                            if ((__reduce_min_sync(~0u, cand) & 31u) == lane) wi = 1u;
                        } else {
#if ECO_POUR == 4
                            const int lb_p4 = lb_p4_reg;
                            int rem_u = nb;
                            #pragma unroll 1
                            while (rem_u > 0) {
                                const int cb = snap_b + static_cast<int>(wi);
                                const uint32_t cand = has ? ((static_cast<uint32_t>(cb) << 11) | (rem_d << 5) | lane) : ~0u;
                                const uint32_t win = __reduce_min_sync(~0u, cand) & 31u;
                                const int cb_w = __shfl_sync(~0u, cb, win);
                                const int wi_w = static_cast<int>(__shfl_sync(~0u, wi, win));
                                const int take = (rem_u >= 2 and wi_w == 0 and cb_w + 2 <= lb_p4) ? 2 : 1;
                                if (lane == win) wi += static_cast<uint32_t>(take);
                                rem_u -= take;
                            }
#else
                            #pragma unroll 1
                            for (int u = 0; u < nb; ++ u) {
                                const uint32_t cand = has
                                    ? ((static_cast<uint32_t>(snap_b + static_cast<int>(wi)) << 11) | (rem_d << 5) | lane) : ~0u;
                                if ((__reduce_min_sync(~0u, cand) & 31u) == lane) ++ wi;
                            }
#endif
                        }
                        if (wi > 0u) {
                            #pragma unroll
                            for (int k = 0; k < 4; ++ k)
                                if (((tpk >> (8 * k)) & 0xffu) == static_cast<uint32_t>(i))
                                    atomicOr(&sm.Bk[lane], wi << (8 * k));
                            atomicAdd(&sm.T0[lane], static_cast<int>(wi));
                            atomicAdd(&sm.dk2[lane], static_cast<int>(wi) * (nb_be & 0xffff));
                        }
                    }
                }
                wf_sync();
            }
        }
#if ECO_TAIL_SHED > 0 && ECO_LOCAL_REP
        else if (use_lpub and warp == 6u) {
            // Warp 6: parallel GPU-scope acquire of local replica slots' `source_idx` + `eco_recv_count`
            // overlapped 100% with 6-warp `P_wf` + Warp-0 `P_hop` + 4-warp `oq1/os1` publication!
            const uint32_t nf_self = static_cast<uint32_t>(sm.din2[rank]);
            const uint32_t target_hi = ECO_DISPATCH_SMS * kR;
            for (uint32_t s = nf_self + lane; s < kS; s += 32u) {
                const uint64_t* lsum = reinterpret_cast<const uint64_t*>(
                    buffer + OFF_RECV_COUNT_SUM + (static_cast<uint64_t>(gen) * kS + s) * 8u);
                uint64_t obs = 0;
                for (;;) {
                    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(obs) : "l"(lsum) : "memory");
                    if (static_cast<uint32_t>(obs >> 32) == target_hi) break;
                    __nanosleep(32);
                }
            }
        }
#endif

        // Cost-Aware Early Stop + Register-Cached 1..4-Hop Direct Augmenting Match in Warp 0:
        if (warp == 0) {
            constexpr uint32_t kRMaskAll = (kR == 32u) ? ~0u : ((1u << kR) - 1u);
            int my_b = (lane < kR) ? sm.T0[lane] : 0;
            uint32_t wpk = (lane < kR) ? sm.Bk[lane] : 0u;
            const uint32_t tpk = (lane < kR) ? sm.plist[64 + lane] : ~0u;
            const uint32_t t0 = tpk & 0xffu, t1 = (tpk >> 8) & 0xffu;
            const uint32_t t2 = (tpk >> 16) & 0xffu, t3 = (tpk >> 24) & 0xffu;
            const int lb0 = max(sm.s_ns, (__reduce_add_sync(~0u, my_b) + static_cast<int>(kR) - 1) / static_cast<int>(kR));
            int top0 = __reduce_max_sync(~0u, my_b);
            bool need_hop = (top0 > lb0);
            if (top0 == lb0 + 1) {
                const int act_c = (lane < kR) ? (sm.T[lane] + (((wpk & 0xffu) != 0u) + (((wpk >> 8) & 0xffu) != 0u) +
                                                               (((wpk >> 16) & 0xffu) != 0u) + ((wpk >> 24) != 0u))) : 0;
                const int est = (lane < kR) ? (kWB * my_b + kWA * act_c + sm.dk2[lane]) : 0;
                if (__reduce_max_sync(~0u, (lane < kR and my_b == top0) ? est : 0) <=
                    __reduce_max_sync(~0u, (lane < kR and my_b < top0) ? est : 0))
                    need_hop = false;
            }
            if (need_hop) {
                // Cache this rank's 4 replica copy bitmasks ONCE in registers (eliminates all SMEM reads inside hop loop):
                const uint32_t cm0 = (t0 < 32u) ? sm.plist[32 + t0] : 0u;
                const uint32_t cm1 = (t1 < 32u) ? sm.plist[32 + t1] : 0u;
                const uint32_t cm2 = (t2 < 32u) ? sm.plist[32 + t2] : 0u;
                const uint32_t cm3 = (t3 < 32u) ? sm.plist[32 + t3] : 0u;
                #pragma unroll 1
                for (int h_it = 0; h_it < (ECO_POUR > 0 ? 5 : 3); ++ h_it) {
                    const int top_b = __reduce_max_sync(~0u, my_b);
                    if (top_b <= lb0) break;
                    const uint32_t low = __ballot_sync(~0u, lane < kR and my_b <= top_b - 2);
                    if (low == 0u) break;
                    const uint32_t peak = __ballot_sync(~0u, lane < kR and my_b == top_b);
                    const uint32_t my_adj = (
                        (((wpk & 0xffu) != 0u) ? cm0 : 0u) |
                        ((((wpk >> 8) & 0xffu) != 0u) ? cm1 : 0u) |
                        ((((wpk >> 16) & 0xffu) != 0u) ? cm2 : 0u) |
                        (((wpk >> 24) != 0u) ? cm3 : 0u)
                    ) & ~(1u << lane);
                    uint32_t used = 0u;
                    int dst_me = -1, src_me = -1;
                    bool moved = false;

                    // 1-hop matching (filtered to peaks with edges into `low`):
                    uint32_t pk_it = __ballot_sync(~0u, ((peak >> lane) & 1u) != 0u and (my_adj & low) != 0u);
                    #pragma unroll 1
                    while (pk_it != 0u and (low & ~used) != 0u) {
                        const uint32_t p = __ffs(pk_it) - 1u;
                        pk_it &= pk_it - 1u;
                        const uint32_t cd = __shfl_sync(~0u, my_adj, p) & low & ~used;
                        if (cd != 0u) {
                            const uint32_t b = __ffs(cd) - 1u;
                            used |= (1u << p) | (1u << b);
                            if (lane == p) dst_me = static_cast<int>(b);
                            if (lane == b) src_me = static_cast<int>(p);
                            moved = true;
                        }
                    }
                    // 2-hop augmenting paths (filtered to peaks reaching `can1`):
                    {
                        const uint32_t can1 = __ballot_sync(~0u, ((used >> lane) & 1u) == 0u and (my_adj & low & ~used) != 0u);
                        pk_it = __ballot_sync(~0u, (((peak & ~used) >> lane) & 1u) != 0u and (my_adj & can1) != 0u);
                        #pragma unroll 1
                        while (pk_it != 0u and (low & ~used) != 0u) {
                            const uint32_t p = __ffs(pk_it) - 1u;
                            pk_it &= pk_it - 1u;
                            uint32_t mc = __shfl_sync(~0u, my_adj, p) & can1 & ~used;
                            #pragma unroll 1
                            while (mc != 0u) {
                                const uint32_t m = __ffs(mc) - 1u;
                                mc &= mc - 1u;
                                const uint32_t bc = __shfl_sync(~0u, my_adj, m) & low & ~used;
                                if (bc != 0u) {
                                    const uint32_t b = __ffs(bc) - 1u;
                                    used |= (1u << p) | (1u << m) | (1u << b);
                                    if (lane == p) dst_me = static_cast<int>(m);
                                    if (lane == m) { src_me = static_cast<int>(p); dst_me = static_cast<int>(b); }
                                    if (lane == b) src_me = static_cast<int>(m);
                                    moved = true;
                                    break;
                                }
                            }
                        }
                        if (not moved) {
                            const uint32_t nl = kRMaskAll & ~(peak | low);
                            const uint32_t can2 = __ballot_sync(~0u, ((nl >> lane) & 1u) != 0u and (my_adj & can1) != 0u);
                            pk_it = __ballot_sync(~0u, ((peak >> lane) & 1u) != 0u and (my_adj & can2) != 0u);
                            if (pk_it != 0u) {
                                const uint32_t p = __ffs(pk_it) - 1u;
                                const uint32_t m1 = __ffs(__shfl_sync(~0u, my_adj, p) & can2) - 1u;
                                const uint32_t m2 = __ffs(__shfl_sync(~0u, my_adj, m1) & can1) - 1u;
                                const uint32_t b = __ffs(__shfl_sync(~0u, my_adj, m2) & low) - 1u;
                                if (lane == p) dst_me = static_cast<int>(m1);
                                if (lane == m1) { src_me = static_cast<int>(p); dst_me = static_cast<int>(m2); }
                                if (lane == m2) { src_me = static_cast<int>(m1); dst_me = static_cast<int>(b); }
                                if (lane == b) src_me = static_cast<int>(m2);
                                moved = true;
                            }
#if ECO_POUR > 0
                            else {
                                const uint32_t can3 = __ballot_sync(~0u, ((nl >> lane) & 1u) != 0u and (my_adj & can2 & ~can1) != 0u);
                                pk_it = __ballot_sync(~0u, ((peak >> lane) & 1u) != 0u and (my_adj & can3) != 0u);
                                if (pk_it != 0u) {
                                    const uint32_t p = __ffs(pk_it) - 1u;
                                    const uint32_t m0 = __ffs(__shfl_sync(~0u, my_adj, p) & can3) - 1u;
                                    const uint32_t m1 = __ffs(__shfl_sync(~0u, my_adj, m0) & can2 & ~can1) - 1u;
                                    const uint32_t m2_m = __shfl_sync(~0u, my_adj, m1) & can1 & ~(1u << m0);
                                    if (m2_m != 0u) {
                                        const uint32_t m2 = __ffs(m2_m) - 1u;
                                        const uint32_t b_m = __shfl_sync(~0u, my_adj, m2) & low;
                                        if (b_m != 0u) {
                                            const uint32_t b = __ffs(b_m) - 1u;
                                            if (lane == p) dst_me = static_cast<int>(m0);
                                            if (lane == m0) { src_me = static_cast<int>(p); dst_me = static_cast<int>(m1); }
                                            if (lane == m1) { src_me = static_cast<int>(m0); dst_me = static_cast<int>(m2); }
                                            if (lane == m2) { src_me = static_cast<int>(m1); dst_me = static_cast<int>(b); }
                                            if (lane == b) src_me = static_cast<int>(m2);
                                            moved = true;
                                        }
                                    }
                                }
                            }
#endif
                        }
                    }
                    if (not moved) break;

                    // Apply ALL vertex-disjoint matched edges in ONE parallel step (2 `__shfl_sync`, 0 SMEM, 0 loops!):
                    const uint32_t open_em0 =
                        ((t0 < 32u and (wpk & 0xffu) > 0u) ? (1u << t0) : 0u) |
                        ((t1 < 32u and ((wpk >> 8) & 0xffu) > 0u) ? (1u << t1) : 0u) |
                        ((t2 < 32u and ((wpk >> 16) & 0xffu) > 0u) ? (1u << t2) : 0u) |
                        ((t3 < 32u and (wpk >> 24) > 0u) ? (1u << t3) : 0u);
                    const uint32_t b_open = __shfl_sync(~0u, open_em0, (dst_me >= 0) ? dst_me : 0);
                    uint32_t my_ti = 0xffffffffu;
                    if (dst_me >= 0) {
                        const uint32_t b = static_cast<uint32_t>(dst_me);
                        const uint32_t ows[4] = {wpk & 0xffu, (wpk >> 8) & 0xffu, (wpk >> 16) & 0xffu, wpk >> 24};
                        const uint32_t ts[4] = {t0, t1, t2, t3};
                        const uint32_t cms[4] = {cm0, cm1, cm2, cm3};
                        uint32_t best_sc = ~0u;
                        #pragma unroll
                        for (int k = 0; k < 4; ++ k) {
                            if (ows[k] > 0u and ts[k] < 32u and ((cms[k] >> b) & 1u)) {
                                const uint32_t sc = ((ows[k] == 1u ? 0u : 1u) << 7) |
                                                    ((((b_open >> ts[k]) & 1u) != 0u ? 0u : 1u) << 6) | ts[k];
                                if (sc < best_sc) best_sc = sc;
                            }
                        }
                        if (best_sc != ~0u) {
                            my_ti = best_sc & 63u;
                            if (t0 == my_ti) wpk -= 1u;
                            else if (t1 == my_ti) wpk -= (1u << 8);
                            else if (t2 == my_ti) wpk -= (1u << 16);
                            else if (t3 == my_ti) wpk -= (1u << 24);
                            -- my_b;
                        }
                    }
                    const uint32_t recv_ti = __shfl_sync(~0u, my_ti, (src_me >= 0) ? src_me : 0);
                    if (src_me >= 0 and recv_ti < 32u) {
                        if (t0 == recv_ti) wpk += 1u;
                        else if (t1 == recv_ti) wpk += (1u << 8);
                        else if (t2 == recv_ti) wpk += (1u << 16);
                        else if (t3 == recv_ti) wpk += (1u << 24);
                        ++ my_b;
                    }
                }
            }
#if ECO_TAIL_SHED > 0
            const int act_t = (lane < kR) ? (sm.T[lane] + (((wpk & 0xffu) != 0u) + (((wpk >> 8) & 0xffu) != 0u) +
                                                           (((wpk >> 16) & 0xffu) != 0u) + ((wpk >> 24) != 0u))) : 0;
            const int my_est = (lane < kR) ? (kWB * my_b + kWA * act_t + sm.dk2[lane]) : 0;
            sm.Bk[lane] = wpk;
            sm.T0[lane] = my_est;
            if (use_lpub and lane == rank)
                sm.s_prev = my_b;
#else
            sm.Bk[lane] = wpk;
#ifdef OFF_ROUTED_POOL_BLOCKS
            if (use_lpub) {
                const uint32_t my_blk_r = static_cast<uint32_t>(__shfl_sync(~0u, my_b, rank));
                if (lane == 0u)
                    signals[OFF_ROUTED_POOL_BLOCKS / 4u] = my_blk_r;
            }
#endif
#endif
        }

#if ECO_TAIL_SHED > 0
        if (use_lpub) {
            // 4-Warp Parallel Self-Rank Publication + Warp-6 Overlapped Acquire Join + Immediate Release:
            //   - Warps 0..3 sync on `pub_start_sync()` (`bar.sync 7, 128`) after Warp-0 `P_hop`, then publish
            //     this rank's `<= 4` local replica slots in 1 single parallel step.
            //   - Warp 6 (which already acquired local `OFF_RECV_COUNT_SUM[nf..kS-1]` in parallel with `P_wf` + `P_hop`)
            //     joins Warps 0..3 at `pub_done_sync()` (`bar.sync 5, 160`) before `tid == 0` fires
            //     `st_release_gpu(OFF_ECO_PLAN_READY)` with ZERO `__threadfence()` and ZERO wait on idle warps!
            const uint32_t kQB1 = ECO_QBANK ? uint32_t(kP) : 0u;
            auto* oq1 = signals + OFF_ECO_QUOTA / 4u + (epoch & 1u) * kQB1;
            auto* os1 = signals + OFF_ECO_QUOTA_START / 4u + (epoch & 1u) * kQB1;
            if (warp < 4u) {
                pub_start_sync();
                const uint32_t tpk_self = sm.plist[64u + rank];
                const uint32_t i = (tpk_self >> (8u * warp)) & 0xffu;
                if (i < 32u) {
                    const int nb_i = sm.csh[i] >> 16;
                    const uint32_t gs = rank * kS + (kS - 4u + warp);
                    if (nb_i == 0) {
                        if (lane == rank) { oq1[gs] = 0u; os1[gs] = 0u; }
                    } else {
                        const uint32_t tpk_l = (lane < kR) ? sm.plist[64u + lane] : ~0u;
                        const uint32_t wpk_l = (lane < kR) ? sm.Bk[lane] : 0u;
                        int wi = 0;
                        #pragma unroll
                        for (int k = 0; k < 4; ++ k) {
                            if (((tpk_l >> (8 * k)) & 0xffu) == i)
                                wi = static_cast<int>((wpk_l >> (8 * k)) & 0xffu);
                        }
                        const uint32_t r_max = __reduce_max_sync(~0u,
                            (wi > 0) ? ((static_cast<uint32_t>(sm.T0[lane]) << 5) | lane) : 0u) & 31u;
                        const int ne_tot = sm.oadd[i];
                        const int rem_t = ne_tot - (nb_i - 1) * kBM;
                        const int qv = (wi > 0) ? ((lane == r_max) ? ((wi - 1) * kBM + rem_t) : (wi * kBM)) : 0;
                        int pfx_q = qv;
                        #pragma unroll
                        for (int d = 1; d < 32; d <<= 1) {
                            const int up = __shfl_up_sync(~0u, pfx_q, d);
                            if (lane >= static_cast<uint32_t>(d)) pfx_q += up;
                        }
                        if (lane == rank) {
                            oq1[gs] = static_cast<uint32_t>(qv);
                            os1[gs] = static_cast<uint32_t>(pfx_q - qv);
                        }
                    }
                }
                pub_done_sync();
                if (tid == 0u) {
#ifdef OFF_ROUTED_POOL_BLOCKS
                    signals[OFF_ROUTED_POOL_BLOCKS / 4u] = static_cast<uint32_t>(sm.s_prev);
#endif
                    st_release_gpu(signals + OFF_ECO_PLAN_READY / 4u, epoch + 1u);
                }
            } else if (warp == 6u) {
                pub_done_sync();
            }
            plan_sync();
            // Off-critical-path rank-0 publication of other ranks' `oq1` (for host metric inspection),
            // strictly AFTER `OFF_ECO_PLAN_READY` is already released and with `lane != rank` (zero race).
            if (rank == 0u) {
                #pragma unroll 1
                for (int step = 0; step < 2; ++ step) {
                    const int i = step * 16 + static_cast<int>(warp);
                    if (i < k_rep_tot) {
                        const int nb_i = sm.csh[i] >> 16;
                        const uint32_t tpk = (lane < kR) ? sm.plist[64 + lane] : ~0u;
                        int k_loc = -1;
                        #pragma unroll
                        for (int k = 0; k < 4; ++ k)
                            if (((tpk >> (8 * k)) & 0xffu) == static_cast<uint32_t>(i)) k_loc = k;
                        if (nb_i == 0) {
                            if (lane < kR and lane != rank and k_loc >= 0) {
                                const uint32_t gs = lane * kS + (kS - 4u + static_cast<uint32_t>(k_loc));
                                oq1[gs] = 0u;
                                os1[gs] = 0u;
                            }
                        } else {
                            const uint32_t wpk = (lane < kR) ? sm.Bk[lane] : 0u;
                            const int wi = (k_loc >= 0) ? static_cast<int>((wpk >> (8 * k_loc)) & 0xffu) : 0;
                            const uint32_t r_max = __reduce_max_sync(~0u,
                                (wi > 0) ? ((static_cast<uint32_t>(sm.T0[lane]) << 5) | lane) : 0u) & 31u;
                            const int ne_tot = sm.oadd[i];
                            const int rem_t = ne_tot - (nb_i - 1) * kBM;
                            const int qv = (wi > 0) ? ((lane == r_max) ? ((wi - 1) * kBM + rem_t) : (wi * kBM)) : 0;
                            int pfx_q = qv;
                            #pragma unroll
                            for (int d = 1; d < 32; d <<= 1) {
                                const int up = __shfl_up_sync(~0u, pfx_q, d);
                                if (lane >= static_cast<uint32_t>(d)) pfx_q += up;
                            }
                            if (lane < kR and lane != rank and k_loc >= 0) {
                                const uint32_t gs = lane * kS + (kS - 4u + static_cast<uint32_t>(k_loc));
                                oq1[gs] = static_cast<uint32_t>(qv);
                                os1[gs] = static_cast<uint32_t>(pfx_q - qv);
                            }
                        }
                    }
                }
                plan_sync();
            }
            return;
        }
#endif
#if ECO_FAST_LEAN_ONLY
    }
#else
        plan_sync();

        // 16-Warp Parallel Quota & Canonical Start Materialization (non-`use_lpub` or `ECO_TAIL_SHED==0`):
        {
            const bool lpub = use_lpub;
            const uint32_t kQB1 = ECO_QBANK ? uint32_t(kP) : 0u;
            auto* oq1 = signals + OFF_ECO_QUOTA / 4u + (epoch & 1u) * kQB1;
            auto* os1 = signals + OFF_ECO_QUOTA_START / 4u + (epoch & 1u) * kQB1;
            #pragma unroll
            for (int step = 0; step < 2; ++ step) {
                const int i = step * 16 + static_cast<int>(warp);
                if (i < static_cast<int>(sm.plist[128])) {
                    const int nb_be = sm.csh[i];
                    if (nb_be != 0) {
                        const uint32_t tpk = (lane < kR) ? sm.plist[64 + lane] : ~0u;
                        const uint32_t wpk = (lane < kR) ? sm.Bk[lane] : 0u;
                        int wi = 0, k_loc = -1;
                        #pragma unroll
                        for (int k = 0; k < 4; ++ k) {
                            if (((tpk >> (8 * k)) & 0xffu) == static_cast<uint32_t>(i)) {
                                wi = static_cast<int>((wpk >> (8 * k)) & 0xffu);
                                k_loc = k;
                            }
                        }
#if ECO_TAIL_SHED > 0
                        const uint32_t r_max = __reduce_max_sync(~0u,
                            (wi > 0) ? ((static_cast<uint32_t>(sm.T0[lane]) << 5) | lane) : 0u) & 31u;
                        const int ne_tot = sm.oadd[i];
                        const int rem_t = ne_tot - ((nb_be >> 16) - 1) * kBM;
                        const int qv = (wi > 0) ? ((lane == r_max) ? ((wi - 1) * kBM + rem_t) : (wi * kBM)) : 0;
                        int pfx_q = qv;
                        #pragma unroll
                        for (int d = 1; d < 32; d <<= 1) {
                            const int up = __shfl_up_sync(~0u, pfx_q, d);
                            if (lane >= static_cast<uint32_t>(d)) pfx_q += up;
                        }
                        if (lane < kR and k_loc >= 0) {
                            const uint32_t gs = lane * kS + (kS - 4u + static_cast<uint32_t>(k_loc));
                            if (lpub) {
                                oq1[gs] = static_cast<uint32_t>(qv);
                                os1[gs] = static_cast<uint32_t>(pfx_q - qv);
                            } else if (wi > 0) {
                                sm.q[gs] = qv;
                            }
                        }
#else
                        int pfx = wi;
                        #pragma unroll
                        for (int d = 1; d < 32; d <<= 1) {
                            const int up = __shfl_up_sync(~0u, pfx, d);
                            if (lane >= static_cast<uint32_t>(d)) pfx += up;
                        }
                        if (lane < kR and k_loc >= 0) {
                            const int pos = pfx - wi, base_e = nb_be & 0xffff, ex_e = sm.oadd[i];
                            const int qv = (wi > 0) ? (wi * base_e + max(0, min(pos + wi, ex_e) - pos)) : 0;
                            const uint32_t gs = lane * kS + (kS - 4u + static_cast<uint32_t>(k_loc));
                            if (lpub) {
                                oq1[gs] = static_cast<uint32_t>(qv);
                                os1[gs] = static_cast<uint32_t>(pos * base_e + min(pos, ex_e));
                            } else if (wi > 0) {
                                sm.q[gs] = qv;
                            }
                        }
#endif
                    }
                }
            }
        }
        plan_sync();
    } else
#endif
#elif ECO_LEAN && ECO_R <= 64
    // Phase 2 (`ECO_LEAN` 2-warp register fast path for 32 < ECO_R <= 64, e.g. EP64):
    // `sm.plist[0..31]=lean_e`, `[32..95]=rmask64(lo,hi)`, `[96..159]=tail_pk[64]`, `[160..223]=rdeg[64]`, `[224]=K_rep`.
    const bool use_hlean = (sm.plist[224] != 0u);
    const bool use_lpub = use_hlean and (sm.dip[0] != 0);
    if (use_lpub) {
        const uint32_t kQB0 = ECO_QBANK ? uint32_t(kP) : 0u;
        auto* oq0 = signals + OFF_ECO_QUOTA / 4u + (epoch & 1u) * kQB0;
        auto* os0 = signals + OFF_ECO_QUOTA_START / 4u + (epoch & 1u) * kQB0;
        const uint32_t hr = (warp << 2) | (lane >> 3), hloc0 = lane & 7u;
        int hb = 0, ha = 0, ht = 0;
        if (hr < kR) {
            for (uint32_t hloc = hloc0; hloc < kS; hloc += 8u) {
                const uint32_t gs = hr * kS + hloc;
                const bool is_fx = static_cast<int>(hloc) < sm.din2[hr];
                const int qs0 = is_fx ? static_cast<int>(sm.counts[sm.phy[gs]]) : 0;
                sm.q[gs] = qs0;
                if (not is_fx) { oq0[gs] = 0u; os0[gs] = 0u; }
                hb += (qs0 > 0) ? ((qs0 + kBM - 1) / kBM) : 0;
                ha += (qs0 > 0) ? 1 : 0;
                ht += qs0;
            }
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            hb += __shfl_xor_sync(~0u, hb, off);
            ha += __shfl_xor_sync(~0u, ha, off);
            ht += __shfl_xor_sync(~0u, ht, off);
        }
        if (hr < kR and hloc0 == 0u) {
            sm.T0[hr] = hb; sm.T[hr] = ha; sm.dk2[hr] = ht; sm.Bk[hr] = 0u;
        }
        plan_sync();
        if (warp == 0) {
            const int b0 = (lane < kR) ? sm.T0[lane] : 0;
            const int b1 = (lane + 32u < kR) ? sm.T0[lane + 32u] : 0;
            if (lane + 32u >= kR) {
                sm.T0[lane + 32u] = 0; sm.T[lane + 32u] = 0; sm.dk2[lane + 32u] = 0; sm.Bk[lane + 32u] = 0u;
            }
            const int fm0 = max(__reduce_max_sync(~0u, b0), __reduce_max_sync(~0u, b1));
            const int fs0 = __reduce_add_sync(~0u, b0 + b1);
            const uint32_t ne_l = (lane < sm.plist[224]) ? sm.counts[sm.plist[lane]] : 0u;
            const uint32_t nb_l = (ne_l > 0u) ? ((ne_l + kBM - 1u) / kBM) : 0u;
            const int rs0 = __reduce_add_sync(~0u, static_cast<int>(nb_l));
            if (lane == 0u) {
                sm.s_ns = fm0;
                sm.s_nb = max(fm0, (fs0 + rs0 + static_cast<int>(kR) - 1) / static_cast<int>(kR));
            }
            const uint32_t be_l = (nb_l > 0u) ? fast_udiv(ne_l, nb_l) : 0u;
            sm.csh[lane] = static_cast<int>((nb_l << 16) | be_l);
            sm.oadd[lane] = static_cast<int>(ne_l - be_l * nb_l);
        }
        plan_sync();

        // 8 x 2-Warp Parallel Pair-Pour Waterfill over 64 ranks (<= 4 steps, dedicated bar.sync 4..11):
        const uint32_t epair = warp >> 1, half = warp & 1u, r64 = (half << 5) | lane;
        const int k_rep_tot = static_cast<int>(sm.plist[224]);
        auto pair_sync = [&](uint32_t pid) {
            __syncwarp();
            asm volatile("bar.sync %0, 64;" :: "r"(4u + pid) : "memory");
        };
        #pragma unroll
        for (int step = 0; step < 4; ++ step) {
            if (step * 8 >= k_rep_tot) break;
            const int i = step * 8 + static_cast<int>(epair);
            if (i < k_rep_tot) {
                const int nb_be = sm.csh[i];
                if (nb_be != 0) {
                    const uint32_t tpk = (r64 < kR) ? sm.plist[96u + r64] : ~0u;
                    uint32_t rem_d = 0u;
                    #pragma unroll
                    for (int k = 0; k < 4; ++ k) {
                        const uint32_t tk = (tpk >> (8 * k)) & 0xffu;
                        if (tk < 32u and static_cast<int>(tk) > i) ++ rem_d;
                    }
                    const uint32_t rmask_h = sm.plist[32u + 2u * i + half];
                    const bool has = (r64 < kR) and (((rmask_h >> lane) & 1u) != 0u);
                    const int snap_b = (r64 < kR) ? sm.T0[r64] : 0;
                    const int lb_p4 = sm.s_nb;
                    uint32_t wi = 0u;
                    int rem_u = nb_be >> 16;
                    #pragma unroll 1
                    while (rem_u > 0) {
                        const int cb = snap_b + static_cast<int>(wi);
                        const uint32_t cand = has ? ((static_cast<uint32_t>(cb) << 12) | (rem_d << 6) | r64) : ~0u;
                        const uint32_t cmin = __reduce_min_sync(~0u, cand);
                        if (lane == 0u) sm.de1[epair * 2u + half] = static_cast<int>(cmin);
                        pair_sync(epair);
                        const uint32_t c0 = static_cast<uint32_t>(sm.de1[epair * 2u]);
                        const uint32_t c1 = static_cast<uint32_t>(sm.de1[epair * 2u + 1u]);
                        const uint32_t gmin = min(c0, c1);
                        const uint32_t win = gmin & 63u;
                        const int cb_w = static_cast<int>(gmin >> 12);
                        if (r64 == win) sm.dr2[epair] = static_cast<int>(wi);
                        pair_sync(epair);
                        const int wi_w = sm.dr2[epair];
                        const int take = (rem_u >= 2 and wi_w == 0 and cb_w + 2 <= lb_p4) ? 2 : 1;
                        if (r64 == win) wi += static_cast<uint32_t>(take);
                        rem_u -= take;
                    }
                    if (wi > 0u) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++ k)
                            if (((tpk >> (8 * k)) & 0xffu) == static_cast<uint32_t>(i))
                                atomicOr(&sm.Bk[r64], wi << (8 * k));
                        atomicAdd(&sm.T0[r64], static_cast<int>(wi));
                        atomicAdd(&sm.dk2[r64], static_cast<int>(wi) * (nb_be & 0xffff));
                    }
                }
            }
            plan_sync();
        }

        // 2-Warp (64-rank) 1-Hop Direct Peak-to-Low Repair + `routed_pool_blocks` + Tail-Shed Cost:
        if (warp < 2u) {
            int my_b = (r64 < kR) ? sm.T0[r64] : 0;
            uint32_t wpk = (r64 < kR) ? sm.Bk[r64] : 0u;
            const uint32_t tpk = (r64 < kR) ? sm.plist[96u + r64] : ~0u;
            const int sum_h = __reduce_add_sync(~0u, my_b);
            if (lane == 0u) sm.de1[warp] = sum_h;
            pair_sync(0u);
            const int lb0 = max(sm.s_ns, (sm.de1[0] + sm.de1[1] + static_cast<int>(kR) - 1) / static_cast<int>(kR));
            #pragma unroll 1
            for (int r_it = 0; r_it < 4; ++ r_it) {
                const int top_h = __reduce_max_sync(~0u, my_b);
                if (lane == 0u) sm.de1[warp] = top_h;
                pair_sync(0u);
                const int top_b = max(sm.de1[0], sm.de1[1]);
                if (top_b <= lb0) break;
                const uint32_t low_h = __ballot_sync(~0u, r64 < kR and my_b <= top_b - 2);
                const uint32_t pk_h = __ballot_sync(~0u, r64 < kR and my_b == top_b);
                if (lane == 0u) {
                    sm.de1[2u + warp] = static_cast<int>(low_h);
                    sm.de1[4u + warp] = static_cast<int>(pk_h);
                }
                pair_sync(0u);
                const uint64_t low64 = (static_cast<uint64_t>(static_cast<uint32_t>(sm.de1[3])) << 32) |
                                       static_cast<uint32_t>(sm.de1[2]);
                const uint64_t pk64 = (static_cast<uint64_t>(static_cast<uint32_t>(sm.de1[5])) << 32) |
                                      static_cast<uint32_t>(sm.de1[4]);
                if (low64 == 0ull) break;
                uint64_t adj64 = 0ull;
                if (r64 < kR) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++ k) {
                        const uint32_t tk = (tpk >> (8 * k)) & 0xffu;
                        if (((wpk >> (8 * k)) & 0xffu) > 0u and tk < 32u) {
                            adj64 |= (static_cast<uint64_t>(sm.plist[32u + 2u * tk + 1u]) << 32) |
                                     sm.plist[32u + 2u * tk];
                        }
                    }
                    adj64 &= ~(1ull << r64);
                }
                sm.ogids[r64] = adj64;
                pair_sync(0u);
                if (warp == 0u and lane == 0u) {
                    uint64_t used = 0ull, pit = pk64;
                    int ne_cnt = 0;
                    while (pit != 0ull and (low64 & ~used) != 0ull and ne_cnt < 24) {
                        const uint32_t p = static_cast<uint32_t>(__ffsll(static_cast<long long>(pit)) - 1);
                        pit &= pit - 1ull;
                        const uint64_t cd = sm.ogids[p] & low64 & ~used;
                        if (cd != 0ull) {
                            const uint32_t b = static_cast<uint32_t>(__ffsll(static_cast<long long>(cd)) - 1);
                            used |= (1ull << p) | (1ull << b);
                            sm.dr2[ne_cnt++] = static_cast<int>((p << 8) | b);
                        }
                    }
                    sm.s_prev = ne_cnt;
                }
                pair_sync(0u);
                const int ne_cnt = sm.s_prev;
                if (ne_cnt == 0) break;
                for (int e_i = 0; e_i < ne_cnt; ++ e_i) {
                    const uint32_t ab = static_cast<uint32_t>(sm.dr2[e_i]);
                    const uint32_t a = ab >> 8, b = ab & 0xffu;
                    if (r64 == a) {
                        uint32_t best_sc = ~0u;
                        #pragma unroll
                        for (int k = 0; k < 4; ++ k) {
                            const uint32_t tk = (tpk >> (8 * k)) & 0xffu;
                            const uint32_t owk = (wpk >> (8 * k)) & 0xffu;
                            if (owk > 0u and tk < 32u) {
                                const uint32_t bm_w = sm.plist[32u + 2u * tk + (b >> 5)];
                                if (((bm_w >> (b & 31u)) & 1u) != 0u) {
                                    const uint32_t sc = ((owk == 1u ? 0u : 1u) << 6) | tk;
                                    if (sc < best_sc) best_sc = sc;
                                }
                            }
                        }
                        sm.de1[6] = static_cast<int>(best_sc);
                        if (best_sc != ~0u) {
                            const uint32_t ti = best_sc & 31u;
                            #pragma unroll
                            for (int k = 0; k < 4; ++ k)
                                if (((tpk >> (8 * k)) & 0xffu) == ti) wpk -= (1u << (8 * k));
                            -- my_b;
                        }
                    }
                    pair_sync(0u);
                    const uint32_t ti_s = static_cast<uint32_t>(sm.de1[6]);
                    if (ti_s != ~0u and r64 == b) {
                        const uint32_t ti = ti_s & 31u;
                        #pragma unroll
                        for (int k = 0; k < 4; ++ k)
                            if (((tpk >> (8 * k)) & 0xffu) == ti) wpk += (1u << (8 * k));
                        ++ my_b;
                    }
                    pair_sync(0u);
                }
            }
            if (r64 < kR) {
                sm.Bk[r64] = wpk;
                const int act_t = sm.T[r64] + (((wpk & 0xffu) != 0u) + (((wpk >> 8) & 0xffu) != 0u) +
                                               (((wpk >> 16) & 0xffu) != 0u) + ((wpk >> 24) != 0u));
                sm.ds1b[r64] = kWB * my_b + kWA * act_t + sm.dk2[r64];
#ifdef OFF_ROUTED_POOL_BLOCKS
                if (r64 == rank)
                    signals[OFF_ROUTED_POOL_BLOCKS / 4u] = static_cast<uint32_t>(my_b);
#endif
            }
        }
        plan_sync();

        // Direct 2-warp register publication of `eco_quota` & `eco_quota_start` with Single-Tail Shed over 64 ranks:
        {
            const uint32_t kQB1 = ECO_QBANK ? uint32_t(kP) : 0u;
            auto* oq1 = signals + OFF_ECO_QUOTA / 4u + (epoch & 1u) * kQB1;
            auto* os1 = signals + OFF_ECO_QUOTA_START / 4u + (epoch & 1u) * kQB1;
            #pragma unroll
            for (int step = 0; step < 4; ++ step) {
                if (step * 8 >= k_rep_tot) break;
                const int i = step * 8 + static_cast<int>(epair);
                if (i < k_rep_tot) {
                    const int nb_be = sm.csh[i];
                    if (nb_be != 0) {
                        const uint32_t tpk = (r64 < kR) ? sm.plist[96u + r64] : ~0u;
                        const uint32_t wpk = (r64 < kR) ? sm.Bk[r64] : 0u;
                        int wi = 0, k_loc = -1;
                        #pragma unroll
                        for (int k = 0; k < 4; ++ k) {
                            if (((tpk >> (8 * k)) & 0xffu) == static_cast<uint32_t>(i)) {
                                wi = static_cast<int>((wpk >> (8 * k)) & 0xffu);
                                k_loc = k;
                            }
                        }
                        const uint32_t my_rk = (wi > 0) ? ((static_cast<uint32_t>(sm.ds1b[r64]) << 6) | r64) : 0u;
                        const uint32_t rmax_h = __reduce_max_sync(~0u, my_rk);
                        if (lane == 0u) sm.de1[epair * 2u + half] = static_cast<int>(rmax_h);
                        pair_sync(epair);
                        const uint32_t r_max = max(static_cast<uint32_t>(sm.de1[epair * 2u]),
                                                   static_cast<uint32_t>(sm.de1[epair * 2u + 1u])) & 63u;
                        const int ne_tot = static_cast<int>(sm.counts[sm.plist[i]]);
                        const int rem_t = ne_tot - ((nb_be >> 16) - 1) * kBM;
                        const int qv = (wi > 0) ? ((r64 == r_max) ? ((wi - 1) * kBM + rem_t) : (wi * kBM)) : 0;
                        int pfx_q = qv;
                        #pragma unroll
                        for (int d = 1; d < 32; d <<= 1) {
                            const int up = __shfl_up_sync(~0u, pfx_q, d);
                            if (lane >= static_cast<uint32_t>(d)) pfx_q += up;
                        }
                        if (half == 0u and lane == 31u) sm.dr2[epair] = pfx_q;
                        pair_sync(epair);
                        const int base_hi = (half == 1u) ? sm.dr2[epair] : 0;
                        if (r64 < kR and k_loc >= 0) {
                            const uint32_t gs = r64 * kS + (kS - 4u + static_cast<uint32_t>(k_loc));
                            oq1[gs] = static_cast<uint32_t>(qv);
                            os1[gs] = static_cast<uint32_t>(base_hi + pfx_q - qv);
                        }
                    }
                }
            }
        }
        plan_sync();
    } else
#endif
#if !ECO_FAST_LEAN_ONLY
    {
        // General SMEM ECO path (supports arbitrary replica counts & EP64):
        for (uint32_t s = tid; s < kP; s += kPlanThreads) {
            const int n = counts[phy[s]];
            rm[s] = n > 0 ? n - ((n + kBM - 1) / kBM - 1) * kBM : 0;
            if (clen[s] <= 1) {
                const bool single = clen[s] == 1;
                q[s] = single ? n : 0;
                y[s] = single and n > 0 ? (n + kBM - 1) / kBM - 1 : 0;
                pf[s] = single and n > 0;
            } else {
                y[s] = 0; pf[s] = 0; q[s] = 0;
            }
        }
        for (uint32_t r = tid; r < kR; r += kPlanThreads) {
            hload[r] = 0; ucnt[r] = 0;
        }
        if (tid == 0) {
            s_nm = 0; s_nu = 0;
            for (int d = 4; d < 19; ++ d) hsc[d] = 0;
        }
        plan_sync();
        for (uint32_t s = tid; s < kP; s += kPlanThreads)
            if (clen[s] <= 1 and pf[s])
                atomicAdd(&hload[s / kS], y[s] + 1);
        if (warp == 0) {
            int nmv0 = 0;
            for (int e0 = 0; e0 < static_cast<int>(kE); e0 += 32) {
                const int e = e0 + static_cast<int>(lane);
                const bool mv = e < static_cast<int>(kE) and ecnt[e] >= 2 and counts[e] > 0;
                const uint32_t bal = __ballot_sync(~0u, mv);
                if (mv)
                    hplaced[nmv0 + __popc(bal & ((1u << lane) - 1))] = static_cast<uint16_t>(e);
                nmv0 += __popc(bal);
            }
            if (lane == 0) { s_nm = nmv0; sm.s_prev = nmv0; }
        }
        plan_sync();
        const int nmv = s_nm;
        if (warp == 1) {
            int fm = 0, fs = 0;
            for (int r = static_cast<int>(lane); r < static_cast<int>(kR); r += 32) {
                fm = max(fm, hload[r]); fs += hload[r];
            }
            for (int off = 16; off > 0; off >>= 1) {
                fm = max(fm, __shfl_xor_sync(~0u, fm, off)); fs += __shfl_xor_sync(~0u, fs, off);
            }
            if (lane == 0) { s_fmax = fm; s_fsum = fs; }
        }
        for (int f = static_cast<int>(tid); f < nmv; f += static_cast<int>(kPlanThreads)) {
            const int g = hplaced[f];
            oadd[f] = (ECO_ORD ? (63 - ecnt[g]) << 23 : 0) | (counts[g] << 10) | (1023 - cslot[eoff[g]]);
        }
        plan_sync();
        for (int i = static_cast<int>(tid); i < nmv; i += static_cast<int>(kPlanThreads)) {
            const int e = hplaced[i], me = oadd[i];
            int rk = 0;
            for (int f = 0; f < nmv; ++ f) rk += oadd[f] > me;
            mord[rk] = e;
        }
        plan_sync();

        for (int i = static_cast<int>(warp); i < nmv; i += static_cast<int>(kPlanWarps)) {
            const int e = mord[i], oo = eoff[e], kk = ecnt[e];
            const uint32_t cnt_e = static_cast<uint32_t>(counts[e]);
            const uint32_t nbe = (cnt_e + kBM - 1u) / kBM;
            const uint32_t bit = lane < static_cast<uint32_t>(kk) ? 1u << ((cslot[oo + lane] / kS) & 31) : 0u;
            const uint64_t rmk = static_cast<uint64_t>(__reduce_or_sync(~0u, bit));
            if (lane == 0) {
                erm[e] = __popcll(rmk) == kk ? rmk : 0ull;
                const uint32_t rem_e = ECO_SPLIT ? (cnt_e - fast_udiv(cnt_e, nbe) * nbe) : 0u;
                epk[i] = static_cast<int>(static_cast<uint32_t>(oo) | (static_cast<uint32_t>(kk) << 14) |
                                          (nbe << 20) | (rem_e << 26));
            }
        }
        plan_sync();

        if (warp == 0) {
            if (nmv <= 64) {
                const int i0 = static_cast<int>(lane), i1 = i0 + 32;
                const bool v0 = i0 < nmv, v1 = i1 < nmv;
                const int e0 = v0 ? mord[i0] : 0, e1 = v1 ? mord[i1] : 0;
                const uint64_t r64_0 = v0 ? erm[e0] : 0ull, r64_1 = v1 ? erm[e1] : 0ull;
                const uint32_t m0 = !v0 ? 0u : (r64_0 ? static_cast<uint32_t>(r64_0) : ~0u);
                const uint32_t m1 = !v1 ? 0u : (r64_1 ? static_cast<uint32_t>(r64_1) : ~0u);
                const int u0 = v0 ? ((epk[i0] >> 20) & 0x3f) : 0;
                const int u1 = v1 ? ((epk[i1] >> 20) & 0x3f) : 0;
                int inc0 = u0, inc1 = u1;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int x0 = __shfl_up_sync(~0u, inc0, off);
                    const int x1 = __shfl_up_sync(~0u, inc1, off);
                    if (i0 >= off) { inc0 += x0; inc1 += x1; }
                }
                const int sum0 = __shfl_sync(~0u, inc0, 31);
                if (v0) upos[256 + i0] = inc0 - u0;
                if (v1) upos[256 + i1] = sum0 + inc1 - u1;
                const int total_units = sum0 + __shfl_sync(~0u, inc1, 31);
                uint32_t cmask = 0;
                int ccnt = 0, round = 0, col0 = 0, col1 = 0;
                bool st0 = false, st1 = false, ovf = false;
                const int n0 = min(nmv, 32);
                for (int i = 0; i < n0; ++ i) {
                    const uint32_t m = __shfl_sync(~0u, m0, i);
                    const bool br = (cmask & m) != 0 or ccnt == static_cast<int>(kPlanWarps);
                    if (br) { ++ round; cmask = 0; ccnt = 0; if (round >= static_cast<int>(kR)) ovf = true; }
                    if (!ovf) { if (i0 == i) { col0 = round; st0 = br; } cmask |= m; ++ ccnt; }
                }
                for (int i = 32; i < nmv; ++ i) {
                    const uint32_t m = __shfl_sync(~0u, m1, i - 32);
                    const bool br = (cmask & m) != 0 or ccnt == static_cast<int>(kPlanWarps);
                    if (br) { ++ round; cmask = 0; ccnt = 0; if (round >= static_cast<int>(kR)) ovf = true; }
                    if (!ovf) { if (i1 == i) { col1 = round; st1 = br; } cmask |= m; ++ ccnt; }
                }
                if (lane == 0) useq[0] = 0;
                if (v0 and st0) useq[col0] = i0;
                if (v1 and st1) useq[col1] = i1;
                if (lane == 0) {
                    hsc[20] = ovf ? 0 : round + 1;
                    hsc[21] = total_units;
                    hsc[22] = round + 1;
                    if (not ovf) s_nu = total_units;
                }
            } else if (lane == 0) {
                uint32_t cmask = 0;
                int ccnt = 0, nw = 0, du = 0;
                bool ovf = false;
                useq[0] = 0;
                for (int i = 0; i < nmv; ++ i) {
                    const uint64_t r64 = erm[mord[i]];
                    const uint32_t m = r64 ? static_cast<uint32_t>(r64) : ~0u;
                    if ((cmask & m) != 0 or ccnt == static_cast<int>(kPlanWarps)) {
                        ++ nw; cmask = 0; ccnt = 0;
                        if (nw >= static_cast<int>(kR)) { ovf = true; break; }
                        useq[nw] = i;
                    }
                    cmask |= m; ++ ccnt;
                    upos[256 + i] = du;
                    du += (epk[i] >> 20) & 0x3f;
                }
                hsc[20] = ovf ? 0 : nw + 1;
                hsc[21] = du;
                hsc[22] = nw + 1;
                if (not ovf) s_nu = du;
            }
        } else {
            for (int x = static_cast<int>(tid) - 32; x >= 0 and x < min(nmv, 2 * static_cast<int>(kP) / 32) * 32;
                 x += static_cast<int>(kPlanThreads) - 32) {
                const int i = x >> 5, l = x & 31, p = epk[i];
                clane[x] = l < ((p >> 14) & 0x3f) ? cslot[(p & 0x3fff) + l] : -1;
            }
        }
        plan_sync();

        if (hsc[20] != 0) {
            int* const hl = hload;
            #pragma unroll 1
            for (int wv = 0; wv < hsc[20]; ++ wv) {
                const int rs = useq[wv];
                const int re = wv + 1 < hsc[20] ? useq[wv + 1] : nmv;
                const int idx = rs + static_cast<int>(warp);
                if (idx < re) {
                    const int p = epk[idx];
                    const int kk0 = (p >> 14) & 0x3f, nb0 = (p >> 20) & 0x3f;
                    const int ex0 = ECO_SPLIT ? static_cast<int>(static_cast<uint32_t>(p) >> 26) : 0;
                    const int cs = idx < 2 * static_cast<int>(kP) / 32 ? clane[idx * 32 + lane]
                                   : (static_cast<int>(lane) < kk0 ? cslot[(p & 0x3fff) + lane] : -1);
                    int dst = upos[256 + idx];
                    const int L = cs >= 0 ? hl[cs / kS] : (1 << 20);
                    const auto uflag = [&](const int& u) { return (ECO_SPLIT ? u < ex0 : u == nb0 - 1) ? 0x8000 : 0; };
                    bool dealt = false;
                    if (nb0 >= kHydCf) {
                        const uint32_t am = kk0 >= 32 ? ~0u : (1u << kk0) - 1u;
                        const int rr = cs >= 0 ? cs / kS : -1;
                        const uint32_t same_rank = __match_any_sync(~0u, rr);
                        const bool dup_rank = cs >= 0 and __popc(same_rank & am) > 1;
                        if (__ballot_sync(~0u, dup_rank) == 0u) {
                            int lo = __reduce_min_sync(~0u, L), hi = lo + nb0 + 1;
                            while (lo + 1 < hi) {
                                const int mid = (lo + hi) >> 1;
                                const int fill = cs >= 0 ? max(0, mid - L) : 0;
                                if (__reduce_add_sync(~0u, fill) <= nb0) lo = mid;
                                else hi = mid;
                            }
                            const int fill0 = cs >= 0 ? max(0, lo - L) : 0;
                            const int base = __reduce_add_sync(~0u, fill0);
                            const uint32_t boundary = __ballot_sync(~0u, cs >= 0 and L <= lo);
                            const int lord = __popc(boundary & ((1u << lane) - 1u));
                            int w = fill0 + ((cs >= 0 and L <= lo and lord < nb0 - base) ? 1 : 0);
                            int inc = w;
                            #pragma unroll
                            for (int off = 1; off < 32; off <<= 1) {
                                const int x = __shfl_up_sync(~0u, inc, off);
                                if (static_cast<int>(lane) >= off) inc += x;
                            }
                            const int pos = inc - w;
                            for (int u = 0; u < w; ++ u)
                                hplaced[dst + pos + u] = static_cast<uint16_t>(cs | uflag(pos + u));
                            if (cs >= 0) hl[cs / kS] = L + w;
                            dealt = true;
                        }
                    }
                    if (not dealt) {
                        int ce = cs >= 0 ? (cs | (L << 10)) : 0x7fffffff;
                        int fw = 0;
                        for (int u = 0; u < nb0; ++ u) {
                            const int w = __reduce_min_sync(~0u, ce);
                            if (ce == w) {
                                ce += 1 << 10;
                                ++ fw;
                                hplaced[dst + u] = (w & 1023) | uflag(u);
                            }
                        }
                        if (cs >= 0 and fw > 0) hl[cs / kS] = L + fw;
                    }
                }
                plan_sync();
            }
        } else if (warp == 0) {
            int* const hl = hload;
            int dst = 0, p = epk[0], cs = clane[lane];
            const bool flat_all = nmv <= 2 * static_cast<int>(kP) / 32;
            for (int i = 0; i < nmv; ++ i) {
                const int kk0 = (p >> 14) & 0x3f, nb0 = (p >> 20) & 0x3f;
                const int ex0 = ECO_SPLIT ? static_cast<int>(static_cast<uint32_t>(p) >> 26) : 0;
                int cs_n = -1, pn = p;
                if (flat_all) {
                    const int i1 = min(i + 1, nmv - 1);
                    pn = epk[i1]; cs_n = clane[i1 * 32 + lane];
                } else if (i + 1 < nmv) {
                    pn = epk[i + 1];
                    cs_n = i + 1 < 2 * static_cast<int>(kP) / 32 ? clane[(i + 1) * 32 + lane]
                           : (static_cast<int>(lane) < ((pn >> 14) & 0x3f) ? cslot[(pn & 0x3fff) + lane] : -1);
                }
                const int L = cs >= 0 ? hl[cs / kS] : (1 << 20);
                const auto uflag = [&](const int& u) { return (ECO_SPLIT ? u < ex0 : u == nb0 - 1) ? 0x8000 : 0; };
                bool dealt = false;
                if (nb0 >= kHydCf) {
                    const uint32_t am = kk0 >= 32 ? ~0u : (1u << kk0) - 1u;
                    const int rr = cs >= 0 ? cs / kS : -1;
                    const uint32_t same_rank = __match_any_sync(~0u, rr);
                    const bool dup_rank = cs >= 0 and __popc(same_rank & am) > 1;
                    if (__ballot_sync(~0u, dup_rank) == 0u) {
                        int lo = __reduce_min_sync(~0u, L), hi = lo + nb0 + 1;
                        while (lo + 1 < hi) {
                            const int mid = (lo + hi) >> 1;
                            const int fill = cs >= 0 ? max(0, mid - L) : 0;
                            if (__reduce_add_sync(~0u, fill) <= nb0) lo = mid;
                            else hi = mid;
                        }
                        const int fill0 = cs >= 0 ? max(0, lo - L) : 0;
                        const int base = __reduce_add_sync(~0u, fill0);
                        const uint32_t boundary = __ballot_sync(~0u, cs >= 0 and L <= lo);
                        const int lord = __popc(boundary & ((1u << lane) - 1u));
                        int w = fill0 + ((cs >= 0 and L <= lo and lord < nb0 - base) ? 1 : 0);
                        int inc = w;
                        #pragma unroll
                        for (int off = 1; off < 32; off <<= 1) {
                            const int x = __shfl_up_sync(~0u, inc, off);
                            if (static_cast<int>(lane) >= off) inc += x;
                        }
                        const int pos = inc - w;
                        for (int u = 0; u < w; ++ u)
                            hplaced[dst + pos + u] = static_cast<uint16_t>(cs | uflag(pos + u));
                        if (cs >= 0) hl[cs / kS] = L + w;
                        dealt = true;
                    }
                }
                if (not dealt) {
                    int ce = cs >= 0 ? (cs | (L << 10)) : 0x7fffffff;
                    const uint32_t am = kk0 >= 32 ? ~0u : (1u << kk0) - 1;
                    for (int u = 0; u < nb0; ++ u) {
                        const int w = __reduce_min_sync(am, ce);
                        if (ce == w) {
                            ce += 1 << 10;
                            hplaced[dst + u] = (w & 1023) | uflag(u);
                        }
                    }
                    if (cs >= 0) hl[cs / kS] = ce >> 10;
                }
                cs = cs_n; p = pn; dst += nb0;
            }
            if (lane == 0) s_nu = dst;
        }
        plan_sync();

        {
            const int nu0 = min(static_cast<int>(s_nu), kMaxU);
            auto* const gct = oadd;
            for (uint32_t s = tid; s < kP; s += kPlanThreads) gct[s] = 0;
            plan_sync();
            for (int i = static_cast<int>(tid); i < nu0; i += static_cast<int>(kPlanThreads)) {
                const int hp = hplaced[i];
                atomicAdd(&gct[hp & 0x7fff], 1 + ((hp & 0x8000) != 0 ? (ECO_SPLIT ? (1 << 16) : (1 << 30)) : 0));
            }
            plan_sync();
            for (uint32_t s = tid; s < kP; s += kPlanThreads) {
                const int gc = gct[s], got = ECO_SPLIT ? gc & 0xffff : gc & 0x3fffffff;
                if (ECO_SPLIT and got > 0) {
                    const int ne = counts[phy[s]], nbs = (ne + kBM - 1) / kBM;
                    q[s] += got * (ne / nbs) + (gc >> 16);
                } else if (got > 0) {
                    const int ne = counts[phy[s]], nbs = (ne + kBM - 1) / kBM;
                    if (gc & (1 << 30)) {
                        y[s] += got - 1; pf[s] = 1;
                        q[s] += (got - 1) * kBM + ne - (nbs - 1) * kBM;
                    } else {
                        y[s] += got; q[s] += got * kBM;
                    }
                }
            }
        }
        plan_sync();

        if (warp == 0) {
            const int nu = min(static_cast<int>(s_nu), kMaxU);
            const int lb = max((s_fsum + static_cast<int>(s_nu) + static_cast<int>(kR) - 1) / static_cast<int>(kR),
                               static_cast<int>(s_fmax));
            bool atlb = false;
            for (int pass = 0; pass < kHydRefine; ++ pass) {
                int top = 0;
                for (int r = static_cast<int>(lane); r < static_cast<int>(kR); r += 32) top = max(top, hload[r]);
                for (int off = 16; off > 0; off >>= 1) top = max(top, __shfl_xor_sync(~0u, top, off));
                if (top <= lb) { atlb = true; break; }
                const auto free_ranks = [&]() {
                    const uint32_t f0 = __ballot_sync(~0u, static_cast<int>(lane) < static_cast<int>(kR) and hload[lane] + 1 < top);
                    const uint32_t f1 = kR > 32 ? __ballot_sync(~0u, static_cast<int>(lane) + 32 < static_cast<int>(kR) and
                                                               hload[min(static_cast<int>(lane) + 32, static_cast<int>(kR) - 1)] + 1 < top) : 0u;
                    return static_cast<uint64_t>(f0) | (static_cast<uint64_t>(f1) << 32);
                };
                uint64_t fr = free_ranks();
                int pos = 0, moved = 0;
                while (pos < nu) {
                    const int i = pos + static_cast<int>(lane);
                    int s = -1, s2 = -1;
                    if (i < nu) {
                        s = hplaced[i] & 0x7fff;
                        if (hload[s / kS] == top) {
                            const int e = phy[s], oo = eoff[e];
                            const uint64_t em = erm[e];
                            if (em != 0) {
                                const uint64_t m = em & fr;
                                if (m != 0) s2 = cslot[oo + __popcll(em & ((m & (~m + 1)) - 1))];
                            } else {
                                const int kk = ecnt[e];
                                for (int j = 0; j < kk; ++ j) {
                                    const int c = cslot[oo + j];
                                    if (hload[c / kS] + 1 < top) { s2 = c; break; }
                                }
                            }
                        }
                    }
                    const uint32_t bal = __ballot_sync(~0u, s2 >= 0);
                    if (bal == 0) { pos += 32; continue; }
                    const int fi = __ffs(bal) - 1, ai = pos + fi;
                    const int as = __shfl_sync(~0u, s, fi), as2 = __shfl_sync(~0u, s2, fi);
                    if (lane == 0) {
                        const bool part = (hplaced[ai] & 0x8000) != 0;
                        if (not ECO_SPLIT) {
                            if (part) { pf[as] = 0; pf[as2] = 1; }
                            else { y[as] -= 1; y[as2] += 1; }
                        }
                        const int amt = ECO_SPLIT ? ueven(as) + part : part ? rm[as] : kBM;
                        q[as] -= amt; q[as2] += amt;
                        hload[as / kS] -= 1; hload[as2 / kS] += 1;
                        hplaced[ai] = (hplaced[ai] & 0x8000) | as2;
                    }
                    __syncwarp();
                    fr = free_ranks();
                    moved = 1;
                    pos = ai + 1;
                }
                if (__ballot_sync(~0u, moved) == 0) break;
            }
            if (not atlb) {
                int top0 = 0;
                for (int r = static_cast<int>(lane); r < static_cast<int>(kR); r += 32) top0 = max(top0, hload[r]);
                for (int off = 16; off > 0; off >>= 1) top0 = max(top0, __shfl_xor_sync(~0u, top0, off));
                atlb = top0 <= lb;
            }
            if (lane == 0) { s_lb = lb; s_lbx = static_cast<int>(atlb); }
            if constexpr (not kHydGraphBfs) {
                for (int r = static_cast<int>(lane); r < static_cast<int>(kR); r += 32) ucnt[r] = 0;
                __syncwarp();
                for (int i0 = 0; i0 < (atlb ? 0 : nu); i0 += 32) {
                    const int i = i0 + static_cast<int>(lane);
                    const bool act = i < nu;
                    const int r = act ? (hplaced[i] & 0x7fff) / kS : -1;
                    const uint32_t am = __ballot_sync(~0u, act);
                    const uint32_t match = act ? __match_any_sync(am, r) : 0;
                    const uint32_t lt = match & ((1u << lane) - 1);
                    int cr = act ? ucnt[r] : 0;
                    __syncwarp();
                    if (act) {
                        upos[i] = cr + __popc(lt);
                        if (__ffs(match) - 1 == static_cast<int>(lane))
                            ucnt[r] = cr + __popc(match);
                    }
                    __syncwarp();
                }
                for (int r = static_cast<int>(lane); r < static_cast<int>(kR); r += 32) useq[r] = ucnt[r];
                __syncwarp();
            }
        }
        plan_sync();

        if constexpr (kHydGraphBfs) {
            if (s_lbx == 0) {
                const int nua = min(static_cast<int>(s_nu), kMaxU);
                const auto emask_of = [&](const int& e) {
                    uint32_t em = static_cast<uint32_t>(erm[e]);
                    if (em == 0) {
                        const int oo = eoff[e], kk = ecnt[e];
                        for (int cj = 0; cj < kk; ++ cj) em |= 1u << (cslot[oo + cj] / kS);
                    }
                    return em;
                };
                for (int r = static_cast<int>(tid); r < static_cast<int>(kR); r += static_cast<int>(kPlanThreads)) {
                    bedge[r] = 0; bedge[kR + r] = 0;
                }
                plan_sync();
                for (int i = static_cast<int>(tid); i < nua; i += static_cast<int>(kPlanThreads)) {
                    const int s = hplaced[i] & 0x7fff, ra = s / kS, e = phy[s];
                    const uint32_t em = emask_of(e);
                    upos[i] = static_cast<int>(em);
                    clane[i] = e;
                    if (i < static_cast<int>(kP))
                        mord[i] = ueven(s) + ((hplaced[i] & 0x8000) != 0 ? 1 : 0);
                    const uint32_t pos = atomicAdd(&bedge[kR + ra], 1u);
                    if (pos < 32) {
                        bedge[64 + ra * 33 + pos] = static_cast<uint32_t>(i) |
                            (static_cast<uint32_t>(s) << 10) | (static_cast<uint32_t>(e) << 20);
                        atomicOr(&bedge[ra], em);
                    }
                }
                plan_sync();
                if (warp == 0) {
                    const uint32_t ovf = __ballot_sync(~0u, lane < kR and bedge[kR + lane] > 32u);
                    if (ovf != 0) {
                        if (lane < kR) bedge[kR + lane] = 0;
                        __syncwarp();
                        for (int i0 = 0; i0 < nua; i0 += 32) {
                            const int i = i0 + static_cast<int>(lane);
                            const bool act = i < nua;
                            const int s0 = act ? (hplaced[i] & 0x7fff) : 0;
                            const int ra = act ? s0 / kS : -1;
                            const uint32_t am = __ballot_sync(~0u, act);
                            const uint32_t match = act ? __match_any_sync(am, ra) : 0u;
                            const uint32_t cnt0 = act ? bedge[kR + ra] : 0u;
                            __syncwarp();
                            if (act) {
                                const uint32_t pos = cnt0 + static_cast<uint32_t>(__popc(match & ((1u << lane) - 1u)));
                                if (pos < 32)
                                    bedge[64 + ra * 33 + pos] = static_cast<uint32_t>(i) |
                                        (static_cast<uint32_t>(s0) << 10) | (static_cast<uint32_t>(clane[i]) << 20);
                                if (static_cast<int>(__ffs(match)) - 1 == static_cast<int>(lane))
                                    bedge[kR + ra] = cnt0 + static_cast<uint32_t>(__popc(match));
                            }
                            __syncwarp();
                        }
                    }
                    if (lane < kR) bedge[kR + lane] = min(bedge[kR + lane], 32u);
                    if (lane == 0) hsc[28] = static_cast<int>(ovf != 0 ? ~0u : 0u);
                }
                plan_sync();

                #pragma unroll 1
                for (int it = 0; it < kHydAug;) {
                    if (warp == 0) {
                        const uint32_t dirty = static_cast<uint32_t>(hsc[28]);
                        if (dirty != 0) {
                            if (lane < kR and ((dirty >> lane) & 1u) != 0) {
                                const int cntr = static_cast<int>(bedge[kR + lane]);
                                uint32_t mm = 0;
                                for (int j = 0; j < cntr; ++ j)
                                    mm |= static_cast<uint32_t>(upos[bedge[64 + lane * 33 + j] & 1023u]);
                                bedge[lane] = mm;
                            }
                            __syncwarp();
                            if (lane == 0) hsc[28] = 0;
                        }
                        int top = lane < kR ? hload[lane] : 0;
                        for (int off = 16; off > 0; off >>= 1) top = max(top, __shfl_xor_sync(~0u, top, off));
                        if (top <= s_lb) {
                            if (lane == 0) hsc[29] = -1;
                        } else {
                            uint32_t peak = __ballot_sync(~0u, lane < kR and hload[lane] == top);
                            uint32_t low = __ballot_sync(~0u, lane < kR and hload[lane] <= top - 2);
                            uint32_t used = 0u;
                            int ne_cnt = 0, ch_cnt = 0;
                            uint32_t hop1 = __ballot_sync(~0u, lane < kR and ((peak >> lane) & 1u) != 0 and (bedge[lane] & low) != 0);
                            while (hop1 != 0 and (low & ~used) != 0 and
                                   ne_cnt < static_cast<int>(kPlanWarps) and ch_cnt < kHydAug - it) {
                                const int a = static_cast<int>(__ffs(hop1)) - 1;
                                hop1 &= ~(1u << a);
                                const uint32_t cand = bedge[a] & low & ~used;
                                if (cand == 0) continue;
                                const int b = static_cast<int>(__ffs(cand)) - 1;
                                if (lane == 0) { frk[ne_cnt] = (a << 8) | b; hload[a] -= 1; hload[b] += 1; }
                                __syncwarp();
                                used |= (1u << a) | (1u << b);
                                peak &= ~(1u << a); low &= ~(1u << b);
                                ++ ne_cnt; ++ ch_cnt;
                            }
                            if ((peak & ~used) != 0 and (low & ~used) != 0 and
                                ch_cnt < kHydAug - it and ne_cnt < static_cast<int>(kPlanWarps)) {
                                uint32_t frontier = peak & ~used, visited = frontier | used;
                                int max_lv = 0;
                                #pragma unroll 1
                                for (int lvl = 0; lvl < kHydDepth; ++ lvl) {
                                    if (frontier == 0) break;
                                    if (lane == 0) fseq[lvl] = static_cast<int>(frontier);
                                    const bool active = lane < kR and ((frontier >> lane) & 1u) != 0;
                                    uint32_t out = active ? bedge[lane] : 0u;
                                    for (int off = 16; off > 0; off >>= 1) out |= __shfl_xor_sync(~0u, out, off);
                                    const uint32_t disc = out & ~visited;
                                    if (disc == 0) break;
                                    const uint32_t t_hit = disc & low & ~used;
                                    if (lane == 0) bdep[lvl] = static_cast<int>(t_hit);
                                    max_lv = lvl + 1;
                                    if (t_hit != 0) break;
                                    visited |= disc; frontier = disc;
                                }
                                __syncwarp();
                                #pragma unroll 1
                                for (int tl = 1; tl <= max_lv and ch_cnt < kHydAug - it and
                                                 ne_cnt + tl <= static_cast<int>(kPlanWarps); ++ tl) {
                                    uint32_t tmask = static_cast<uint32_t>(bdep[tl - 1]) & ~used;
                                    while (tmask != 0 and ch_cnt < kHydAug - it and
                                           ne_cnt + tl <= static_cast<int>(kPlanWarps)) {
                                        const int term = static_cast<int>(__ffs(tmask)) - 1;
                                        tmask &= ~(1u << term);
                                        int b = term, first_a = 0;
                                        bool ok_path = true;
                                        uint32_t pmask = (1u << term);
                                        #pragma unroll 1
                                        for (int lvl = tl; lvl >= 1; -- lvl) {
                                            const uint32_t pfront = static_cast<uint32_t>(fseq[lvl - 1]) & ~used & ~pmask;
                                            const bool pred = lane < kR and ((pfront >> lane) & 1u) != 0 and
                                                              ((bedge[lane] >> b) & 1u) != 0;
                                            const uint32_t pm = __ballot_sync(~0u, pred);
                                            if (pm == 0) { ok_path = false; break; }
                                            const int a = static_cast<int>(__ffs(pm)) - 1;
                                            if (lane == 0) bpar[lvl - 1] = (a << 8) | b;
                                            first_a = a; pmask |= (1u << a); b = a;
                                        }
                                        __syncwarp();
                                        if (ok_path) {
                                            if (lane == 0) {
                                                for (int k = 0; k < tl; ++ k) frk[ne_cnt + k] = bpar[k];
                                                hload[first_a] -= 1; hload[term] += 1;
                                            }
                                            __syncwarp();
                                            used |= pmask; ne_cnt += tl; ++ ch_cnt;
                                        }
                                    }
                                }
                            }
                            if (lane == 0) { hsc[29] = ch_cnt == 0 ? -1 : ne_cnt; hsc[23] = ch_cnt; }
                        }
                    }
                    plan_sync();
                    const int ne_tot = *reinterpret_cast<volatile int*>(&hsc[29]);
                    if (ne_tot <= 0) break;
                    it += min(16, *reinterpret_cast<volatile int*>(&hsc[23]));
                    int w_a = 0, w_b = 0, w_i = -1, w_we = 0, w_s = 0, w_s2 = 0, w_amt = 0;
                    bool w_act = static_cast<int>(warp) < ne_tot;
                    if (w_act) {
                        const int ed = frk[warp];
                        w_a = ed >> 8; w_b = ed & 0xff;
                        const int cnta = min(static_cast<int>(bedge[kR + w_a]), 32);
                        int myunit = -1, mye = 0, mypos = 0, myslot = -1;
                        bool valid = false;
                        if (static_cast<int>(lane) < cnta) {
                            mypos = static_cast<int>(lane);
                            const uint32_t mypk = bedge[64 + w_a * 33 + lane];
                            myunit = static_cast<int>(mypk & 1023u);
                            myslot = static_cast<int>((mypk >> 10) & 1023u);
                            mye = static_cast<int>(mypk >> 20);
                            valid = ((static_cast<uint32_t>(upos[myunit]) >> w_b) & 1u) != 0;
                        }
                        const uint32_t ukey = valid ? (1u << 16) | static_cast<uint32_t>(myunit) : 0x7fffffffu;
                        const uint32_t best = __reduce_min_sync(~0u, ukey);
                        const uint32_t winners = __ballot_sync(~0u, valid and ukey == best);
                        if (winners != 0) {
                            const int wl = static_cast<int>(__ffs(winners)) - 1;
                            w_i = __shfl_sync(~0u, myunit, wl);
                            w_we = __shfl_sync(~0u, mye, wl);
                            const int pos0 = __shfl_sync(~0u, mypos, wl);
                            w_s = __shfl_sync(~0u, myslot, wl);
                            const int oo = eoff[w_we], kk = ecnt[w_we];
                            const bool cm = static_cast<int>(lane) < kk and cslot[oo + lane] / kS == w_b;
                            const int cl = static_cast<int>(__ffs(__ballot_sync(~0u, cm))) - 1;
                            w_s2 = __shfl_sync(~0u, static_cast<int>(lane) == cl ? cslot[oo + lane] : 0, cl);
                            if (lane == 0) {
                                const bool part = (hplaced[w_i] & 0x8000) != 0;
                                if (not ECO_SPLIT) {
                                    if (part) pf[w_s] = 0; else y[w_s] -= 1;
                                }
                                w_amt = ECO_SPLIT ? (w_i < static_cast<int>(kP) ? mord[w_i] : ueven(w_s) + part)
                                                    : part ? rm[w_s] : kBM;
                                q[w_s] -= w_amt;
                                const uint32_t ca = bedge[kR + w_a] - 1;
                                bedge[64 + w_a * 33 + pos0] = bedge[64 + w_a * 33 + ca];
                                bedge[kR + w_a] = ca;
                            }
                        } else {
                            w_act = false;
                        }
                    }
                    plan_sync();
                    if (w_act and lane == 0 and w_i >= 0) {
                        const bool part = (hplaced[w_i] & 0x8000) != 0;
                        if (not ECO_SPLIT) {
                            if (part) pf[w_s2] = 1; else y[w_s2] += 1;
                        }
                        q[w_s2] += w_amt;
                        hplaced[w_i] = (hplaced[w_i] & 0x8000) | w_s2;
                        const uint32_t cbn = bedge[kR + w_b];
                        if (cbn < 32) {
                            bedge[64 + w_b * 33 + cbn] = static_cast<uint32_t>(w_i) |
                                (static_cast<uint32_t>(w_s2) << 10) | (static_cast<uint32_t>(w_we) << 20);
                            bedge[kR + w_b] = cbn + 1;
                            bedge[w_b] |= static_cast<uint32_t>(upos[w_i]);
                        }
                        atomicOr(reinterpret_cast<uint32_t*>(&hsc[28]), 1u << w_a);
                    }
                    plan_sync();
                }
            }
        } else {
            const int nua = min(static_cast<int>(s_nu), kMaxU);
            volatile int& s_fr = hsc[2], & s_stop = hsc[3];
            volatile int& s_top = hsc[10], & s_fb = hsc[11], & s_qn = hsc[12];
            for (int it = 0; it < kHydAug; ++ it) {
                if (warp == 0) {
                    int top = 0;
                    for (int r = static_cast<int>(lane); r < static_cast<int>(kR); r += 32) top = max(top, hload[r]);
                    for (int off = 16; off > 0; off >>= 1) top = max(top, __shfl_xor_sync(~0u, top, off));
                    const int r0 = static_cast<int>(lane), r1 = r0 + 32;
                    const bool src0 = r0 < static_cast<int>(kR) and hload[r0] == top;
                    const bool src1 = r1 < static_cast<int>(kR) and hload[r1] == top;
                    const uint32_t sm0 = __ballot_sync(~0u, src0), sm1 = __ballot_sync(~0u, src1);
                    if (r0 < static_cast<int>(kR)) {
                        const int f0 = src0 ? __popc(sm0 & ((1u << lane) - 1)) : -1;
                        bpar[r0] = src0 ? -1 : -2; bdep[r0] = src0 ? 0 : -1;
                        fseq[r0] = f0; if (f0 >= 0) frk[f0] = r0;
                    }
                    if (r1 < static_cast<int>(kR)) {
                        const int f1 = src1 ? __popc(sm0) + __popc(sm1 & ((1u << lane) - 1)) : -1;
                        bpar[r1] = src1 ? -1 : -2; bdep[r1] = src1 ? 0 : -1;
                        fseq[r1] = f1; if (f1 >= 0) frk[f1] = r1;
                    }
                    if (lane == 0) {
                        s_top = top; s_fr = -1; s_stop = 0;
                        s_fb = 0; s_qn = __popc(sm0) + __popc(sm1);
                        s_lbx = top <= s_lb;
                    }
                    __syncwarp();
                    const int q0 = static_cast<int>(lane), q1 = q0 + 32;
                    if (q0 < static_cast<int>(kR)) bedge[q0] = ~0u;
                    if (q1 < static_cast<int>(kR)) bedge[q1] = ~0u;
                    const uint32_t u0 = __ballot_sync(~0u, q0 < static_cast<int>(kR) and bpar[min(q0, static_cast<int>(kR) - 1)] == -2);
                    const uint32_t u1 = __ballot_sync(~0u, q1 < static_cast<int>(kR) and bpar[min(q1, static_cast<int>(kR) - 1)] == -2);
                    if (lane == 0) { hsc[28] = static_cast<int>(u0); hsc[29] = static_cast<int>(u1); }
                }
                plan_sync();
                if (s_lbx != 0) break;
                for (int lvl = 0; lvl < kHydDepth and s_fr < 0; ++ lvl) {
                    const int fb = s_fb, qn = s_qn;
                    const uint64_t unv = static_cast<uint64_t>(static_cast<uint32_t>(hsc[28])) |
                                         (static_cast<uint64_t>(static_cast<uint32_t>(hsc[29])) << 32);
                    for (int i = static_cast<int>(warp) * 32 + static_cast<int>(lane); i < nua; i += 512) {
                        const int s = hplaced[i] & 0x7fff, ra = s / kS;
                        const int fs = fseq[ra];
                        if (fs < fb or fs >= qn) continue;
                        const int e = phy[s], oo = eoff[e], kk = ecnt[e];
                        const uint32_t pre = (static_cast<uint32_t>(fs) << 26) |
                                             (static_cast<uint32_t>(upos[i]) << 16) | static_cast<uint32_t>(i);
                        const uint64_t em = erm[e];
                        if (em != 0) {
                            for (uint64_t m = em & unv & ~(1ull << ra); m; m &= m - 1) {
                                const int b = __ffsll(static_cast<long long>(m)) - 1;
                                atomicMin(&bedge[b], pre | (static_cast<uint32_t>(__popcll(em & ((1ull << b) - 1))) << 11));
                            }
                        } else {
                            for (int cj = 0; cj < kk; ++ cj) {
                                const int s2 = cslot[oo + cj], b = s2 / kS;
                                if (b != ra and bpar[b] == -2)
                                    atomicMin(&bedge[b], pre | (static_cast<uint32_t>(cj) << 11));
                            }
                        }
                    }
                    plan_sync();
                    if (warp == 0) {
                        const int top = s_top;
                        const int r0 = static_cast<int>(lane), r1 = r0 + 32;
                        const uint32_t e0 = r0 < static_cast<int>(kR) ? bedge[r0] : ~0u;
                        const uint32_t e1 = r1 < static_cast<int>(kR) ? bedge[r1] : ~0u;
                        const auto dec = [&](const uint32_t& k) {
                            const int i = k & 0x7ff, cj = (k >> 11) & 0x1f;
                            return (i << 11) | cslot[eoff[phy[hplaced[i] & 0x7fff]] + cj];
                        };
                        if (e0 != ~0u) { bpar[r0] = frk[e0 >> 26]; bdep[r0] = lvl + 1; bparu[r0] = dec(e0); }
                        if (e1 != ~0u) { bpar[r1] = frk[e1 >> 26]; bdep[r1] = lvl + 1; bparu[r1] = dec(e1); }
                        uint32_t fmin = ~0u;
                        if (e0 != ~0u and hload[r0] <= top - 2) fmin = e0;
                        if (e1 != ~0u and hload[r1] <= top - 2) fmin = min(fmin, e1);
                        for (int off = 16; off > 0; off >>= 1) fmin = min(fmin, __shfl_xor_sync(~0u, fmin, off));
                        if (fmin != ~0u) {
                            const bool ow0 = e0 == fmin, ow1 = e1 == fmin;
                            const uint32_t ow = __ballot_sync(~0u, ow0 or ow1);
                            s_fr = __shfl_sync(~0u, ow0 ? r0 : r1, __ffs(ow) - 1);
                        } else {
                            const bool d0 = e0 != ~0u, d1 = e1 != ~0u;
                            const uint32_t act = __ballot_sync(~0u, d0 or d1);
                            const uint32_t bth = __ballot_sync(~0u, d0 and d1);
                            if (act == 0) {
                                s_stop = 1;
                            } else {
                                const int qn0 = qn;
                                int p0 = 0, p1 = 0;
                                #pragma unroll 8
                                for (int j = 0; j < 32; ++ j) {
                                    const uint32_t ka = __shfl_sync(~0u, e0, j), kb = __shfl_sync(~0u, e1, j);
                                    p0 += static_cast<int>(ka < e0) + static_cast<int>(kb < e0);
                                    p1 += static_cast<int>(ka < e1) + static_cast<int>(kb < e1);
                                }
                                if (d0) { fseq[r0] = qn0 + p0; frk[qn0 + p0] = r0; }
                                if (d1) { fseq[r1] = qn0 + p1; frk[qn0 + p1] = r1; }
                                if (lane == 0) { s_fb = qn0; s_qn = qn0 + __popc(act) + __popc(bth); }
                            }
                        }
                        __syncwarp();
                        const int q0 = static_cast<int>(lane), q1 = q0 + 32;
                        if (q0 < static_cast<int>(kR)) bedge[q0] = ~0u;
                        if (q1 < static_cast<int>(kR)) bedge[q1] = ~0u;
                        const uint32_t u0 = __ballot_sync(~0u, q0 < static_cast<int>(kR) and bpar[min(q0, static_cast<int>(kR) - 1)] == -2);
                        const uint32_t u1 = __ballot_sync(~0u, q1 < static_cast<int>(kR) and bpar[min(q1, static_cast<int>(kR) - 1)] == -2);
                        if (lane == 0) { hsc[28] = static_cast<int>(u0); hsc[29] = static_cast<int>(u1); }
                    }
                    plan_sync();
                    if (s_fr >= 0 or s_stop != 0) break;
                }
                if (s_fr < 0) break;
                if (warp == 0 and lane == 0) {
                    int b = s_fr;
                    while (bpar[b] != -1) {
                        const int pk = bparu[b];
                        const int i = pk >> 11, s2 = pk & 0x7ff;
                        const int s = hplaced[i] & 0x7fff, a2 = s / kS;
                        const bool part = (hplaced[i] & 0x8000) != 0;
                        if (not ECO_SPLIT) {
                            if (part) { pf[s] = 0; pf[s2] = 1; }
                            else { y[s] -= 1; y[s2] += 1; }
                        }
                        const int amt = ECO_SPLIT ? ueven(s) + part : part ? rm[s] : kBM;
                        q[s] -= amt; q[s2] += amt;
                        hload[a2] -= 1; hload[b] += 1;
                        hplaced[i] = (hplaced[i] & 0x8000) | s2;
                        upos[i] = useq[b]; ++ useq[b];
                        b = bpar[b];
                    }
                }
                plan_sync();
            }
        }
        plan_sync();
    }

    // Publish quotas & canonical starts when not already published inline by `use_lpub`:
    const uint32_t kQBank = ECO_QBANK ? uint32_t(kP) : 0u;
    auto* out_quota = signals + OFF_ECO_QUOTA / 4 + (epoch & 1u) * kQBank;
    auto* out_start = signals + OFF_ECO_QUOTA_START / 4 + (epoch & 1u) * kQBank;
#if ECO_LEAN && ECO_R <= 64
    if (not use_lpub)
#endif
    {
        for (uint32_t p = tid; p < kP; p += kPlanThreads) {
            const int o = cst[p], k = ecnt[phy[p]];
            int start = 0;
            #pragma unroll 4
            for (int j = 0; j < k; ++ j) {
                const int c = cslot[o + j], qc = q[c];
                start += c < static_cast<int>(p) ? qc : 0;
            }
            out_quota[p] = static_cast<uint32_t>(q[p]);
            out_start[p] = static_cast<uint32_t>(start);
        }
#ifdef OFF_ROUTED_POOL_BLOCKS
        if (warp == 0) {
            uint32_t lb = 0u;
            for (uint32_t s = lane; s < kS; s += 32u)
                lb += (static_cast<uint32_t>(q[rank * kS + s]) + kBM - 1u) / kBM;
            const uint32_t my_blocks = __reduce_add_sync(~0u, lb);
            if (lane == 0)
                signals[OFF_ROUTED_POOL_BLOCKS / 4u] = my_blocks;
        }
#endif
        plan_sync();
    }
    if (tid == 0) {
#if ECO_LOCAL_REP
        const uint32_t nf_self = online_meta.get_num_fixed(rank);
        const uint32_t target_hi = ECO_DISPATCH_SMS * kR;
        for (uint32_t s = nf_self; s < kS; ++ s) {
            const volatile uint64_t* lsum = reinterpret_cast<const volatile uint64_t*>(
                buffer + OFF_RECV_COUNT_SUM + (static_cast<uint64_t>(gen) * kS + s) * 8u);
            while (static_cast<uint32_t>(*lsum >> 32) != target_hi) {
                __nanosleep(32);
            }
            uint64_t dummy = 0;
            asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(dummy) : "l"(lsum) : "memory");
            (void)dummy;
        }
#endif
        __threadfence();
        st_release_gpu(signals + OFF_ECO_PLAN_READY / 4, epoch + 1);
    }
#endif
}

#if ECO_FUSED_DEVICE
#ifndef ECO_FUSED_SMEM_OFF
#define ECO_FUSED_SMEM_OFF 53248
#endif
extern __shared__ uint4 __dynamic_shmem__0[];

extern "C" __device__ __noinline__ void eco_plan_in_role1(
    const int* meta, uint8_t* buffer, uint32_t rank, uint32_t num_tokens) {
    asm volatile("" :: "l"(meta), "l"(buffer), "r"(rank), "r"(num_tokens));
    if (threadIdx.x >= kActiveThreads)
        return;
    auto& sm = *reinterpret_cast<EcoPlanSmem*>(
        reinterpret_cast<uint8_t*>(__dynamic_shmem__0) + ECO_FUSED_SMEM_OFF);
    eco_plan_body(sm, meta, buffer, sm.peers_buf, rank);
}

extern "C" __global__ void _eco_keep_fused_entry(
    const int* meta, uint8_t* buffer, uint32_t rank, uint32_t num_tokens) {
    eco_plan_in_role1(meta, buffer, rank, num_tokens);
}
#else
extern "C" __global__ void __launch_bounds__(ECO_THREADS, 1)
eco_plan_kernel(const int* meta, uint8_t* buffer, uint16_t* /*state*/, int* /*stats*/,
                const uint64_t* peers, uint32_t rank, uint32_t /*num_tokens*/) {
    __shared__ alignas(16) EcoPlanSmem sm;
    eco_plan_body(sm, meta, buffer, peers, rank);
}
#endif
