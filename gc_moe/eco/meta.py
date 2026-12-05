"""Static metadata builder (`eco_section`) and hardware-bounded rebalance placement (`eco_rebalance_place`)
for the online ECO planner (`eco_kernel.cu`)."""

from __future__ import annotations

import numpy as np
import torch


def build_eplb_metas(phy2log_layers: np.ndarray, num_logical: int,
                     device: torch.device) -> tuple[list[torch.Tensor], np.ndarray]:
    """Pack `phy2log` `[layers, P]` into compact `int32` `eplb_meta` tensors `[heads[E] | uint16_slots[P]]`
    consumed by Role-1 / Role-3 fused `log2phy` lookup."""
    p2l = np.asarray(phy2log_layers, dtype=np.int64)
    if p2l.ndim == 1:
        p2l = p2l[None, :]
    E, P = int(num_logical), int(p2l.shape[1])
    metas: list[torch.Tensor] = []
    for row in p2l:
        heads = np.empty(E, dtype=np.uint32)
        flat_slots = np.empty(P + (P & 1), dtype=np.uint16)
        flat_slots[-1] = 0
        cursor = 0
        for e in range(E):
            cps = np.nonzero(row == e)[0].astype(np.uint16)
            cnt = int(len(cps))
            if cnt <= 0:
                raise ValueError(f"logical expert {e} has 0 physical copies in phy2log")
            heads[e] = np.uint32(cursor | (cnt << 16))
            flat_slots[cursor:cursor + cnt] = cps
            cursor += cnt
        assert cursor == P, (cursor, P)
        words = np.concatenate([heads, flat_slots.view(np.uint32)]).view(np.int32)
        metas.append(torch.from_numpy(words.copy()).to(device=device, dtype=torch.int32).contiguous())
    return metas, p2l


def eco_rebalance_place(weights: np.ndarray, num_ranks: int, num_physical: int,
                        ranks_per_node: int = 4) -> np.ndarray:
    """Deterministic two-phase LPT + Gale-Ryser + intra-node affinity (`ro`) placement from 1D loads `weights[E]`.

    Enforces the closed-form register-fast-path (`ECO_LEAN`) bound:
      `K_max = min(32, 4 * R - (P - E))` when `P - E < 4 * R` else `32`,
    ensuring `<= 32` replicated experts and `<= 4` distinct replica slots per rank whenever `P - E <= 4 * R`,
    groups replica-sharing ranks into intra-node domains of size `ranks_per_node` (preserving exact per-rank loads),
    and emits the canonical `[single-copy fixed slots | replica slots]` layout per rank.
    """
    w = np.asarray(weights, dtype=np.float64).ravel()
    E = int(w.size)
    R = int(num_ranks)
    P = int(num_physical)
    if P < E or P % R != 0:
        raise ValueError(f"invalid placement geometry: E={E}, P={P}, R={R}")
    S = P // R
    extra = P - E
    # Closed-form `ECO_LEAN` invariant: total replica slots `(P - E) + K_rep <= 4 * R` and `K_rep <= 32`.
    k_max = min(32, 4 * R - extra) if extra < 4 * R else 32

    # Step 1: Cardinality-bounded greedy waterfill replication (`max w[e] / copies[e]`).
    copies = np.ones(E, dtype=np.int64)
    n_rep = 0
    for _ in range(extra):
        elig = (copies < min(R, 32)) & ((copies > 1) | (n_rep < k_max))
        if not np.any(elig):
            elig = copies < min(R, 32)
        e = int(np.argmax(np.where(elig, w / copies, -1.0)))
        n_rep += int(copies[e] == 1)
        copies[e] += 1

    # Step 2: Two-phase LPT base packing + Gale-Ryser residual-capacity replica assignment.
    tot_rep = int(copies[copies > 1].sum())
    rep_cap = np.full(R, tot_rep // R, dtype=np.int64)
    rep_cap[:tot_rep % R] += 1
    fix_cap = S - rep_cap

    rank_load = np.zeros(R, dtype=np.float64)
    fix_r: list[list[int]] = [[] for _ in range(R)]
    rep_r: list[list[int]] = [[] for _ in range(R)]
    for e in np.argsort(-w):
        if copies[e] == 1:
            r = min((r for r in range(R) if len(fix_r[r]) < fix_cap[r]),
                    key=lambda r: (rank_load[r], len(fix_r[r])))
            fix_r[r].append(int(e))
            rank_load[r] += w[e]

    for e in sorted(np.nonzero(copies > 1)[0].tolist(), key=lambda e: (-int(copies[e]), -w[e])):
        ke = int(copies[e])
        chosen = sorted(
            (r for r in range(R) if len(rep_r[r]) < rep_cap[r]),
            key=lambda r: (len(rep_r[r]) - int(rep_cap[r]), rank_load[r]),
        )[:ke]
        for r in chosen:
            rep_r[r].append(int(e))
            rank_load[r] += w[e] / ke

    # Step 3 (`ro`): Deterministic intra-node replica affinity grouping (invariance of per-rank expert sets).
    order = list(range(R))
    g = int(ranks_per_node)
    if g > 1 and R > g and R % g == 0 and tot_rep > 0:
        aff = np.zeros((R, R), dtype=np.float64)
        rep_w = np.zeros(R, dtype=np.float64)
        for e in np.nonzero(copies > 1)[0]:
            owners = [r for r in range(R) if int(e) in rep_r[r]]
            we = float(w[e]) / float(copies[e])
            for r in owners:
                rep_w[r] += we
            for i_a in range(len(owners)):
                for i_b in range(i_a + 1, len(owners)):
                    ra, rb = owners[i_a], owners[i_b]
                    aff[ra, rb] += we
                    aff[rb, ra] += we
        rem = set(range(R))
        order = []
        while rem:
            seed = max(rem, key=lambda r: (rep_w[r], -r))
            node = [seed]
            rem.remove(seed)
            while len(node) < g and rem:
                nxt = max(rem, key=lambda r: (sum(aff[r, u] for u in node), rep_w[r], -r))
                node.append(nxt)
                rem.remove(nxt)
            order.extend(node)

    return np.concatenate([np.array(fix_r[r] + rep_r[r], dtype=np.int64) for r in order])


def eco_section(phy, num_ranks: int, num_logical: int) -> np.ndarray:
    """Static ECO planner tables (`int32` words appended to `EcoMeta`), including optional `ECO_LEAN` block
    (128 words for `R <= 32`, 224 words for `32 < R <= 64`)."""
    phy = np.asarray(phy, np.int64)
    P, R, E = len(phy), num_ranks, num_logical
    S = P // R
    ecnt = np.zeros(E, np.int64)
    act = {}
    for e in range(E):
        seen, a = set(), []
        for s in np.nonzero(phy == e)[0]:
            if s // S not in seen:
                seen.add(s // S)
                a.append(int(s))
        act[e] = a
        ecnt[e] = len(a)
    eoff = np.concatenate([[0], np.cumsum(ecnt)])[:-1]
    cslot = np.zeros(P, np.int64)
    clen = np.zeros(P, np.int64)
    cst = np.zeros(P, np.int64)
    for e in range(E):
        for j, s in enumerate(act[e]):
            cslot[eoff[e] + j] = s
        for s in np.nonzero(phy == e)[0]:
            cst[s] = eoff[e]
            clen[s] = ecnt[e] if s in act[e] else 0
    small = [e for e in range(E) if 2 <= ecnt[e] <= 4]
    big = [e for e in range(E) if ecnt[e] > 4]
    plist, first = [], np.zeros(P, np.int64)
    for s in range(P):
        first[s] = len(plist)
        if clen[s] >= 2:
            e = phy[s]
            plist += [(s << 16) | s2 for s2 in act[e] if s2 != s]
    roff = np.array([first[r * S] for r in range(R)] + [len(plist)], np.int64)
    rep_es = sorted([e for e in range(E) if ecnt[e] >= 2], key=lambda e: (int(ecnt[e]), int(act[e][0])))
    is_lean = (R <= 64 and S >= 4 and 0 < len(rep_es) <= 32 and int(np.all(clen > 0)) and
               all((s % S) >= S - 4 for e in rep_es for s in act[e]))
    max_pairs = min((P - E) * min(R, 32), 2048)
    if len(plist) > max_pairs:
        if not is_lean:
            raise AssertionError("unit planner: too many copy pairs for the static table")
        plist = []
        roff = np.zeros(R + 1, np.int64)
    G = P - E
    pad = lambda a, n: np.concatenate([np.asarray(a, np.int64), np.zeros(n - len(a), np.int64)])
    words = np.concatenate([
        [len(small), len(big), len(plist), 0],
        pad(small, G), pad(big, G), (cst << 8) | clen, (eoff << 8) | ecnt, cslot,
        pad(roff, (R + 1 + 3) // 4 * 4), np.asarray(plist, np.int64),
    ])
    if is_lean:
        K_rep = len(rep_es)
        r_slots = 32 if R <= 32 else 64
        lean_e = np.zeros(32, np.int64)
        lean_tail = np.full((r_slots, 4), 0xFF, np.int64)
        lean_rdeg = np.zeros(r_slots, np.int64)
        lean_rmask = np.zeros(32 if R <= 32 else 64, np.int64)
        for i, e in enumerate(rep_es):
            lean_e[i] = e
            rm = 0
            for s in act[e]:
                r, loc = s // S, s % S
                rm |= (1 << r)
                lean_tail[r, loc - (S - 4)] = i
                lean_rdeg[r] += 1
            if R <= 32:
                lean_rmask[i] = rm
            else:
                lean_rmask[2 * i] = rm & 0xFFFFFFFF
                lean_rmask[2 * i + 1] = (rm >> 32) & 0xFFFFFFFF
        lean_tail_pk = (lean_tail[:, 0] | (lean_tail[:, 1] << 8) | (lean_tail[:, 2] << 16) | (lean_tail[:, 3] << 24))
        pad_len = (-len(words)) % 4
        lean_off = len(words) + pad_len
        words[3] = lean_off | (K_rep << 16)
        words = np.concatenate([words, np.zeros(pad_len, np.int64), lean_e, lean_rmask, lean_tail_pk, lean_rdeg])
    return (words & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
