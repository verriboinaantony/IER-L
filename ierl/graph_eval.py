"""Stand-alone run of k-reciprocal encoding and GCR on each description's top-100 candidates (see graph_baselines.py),
with settings chosen on validation (Rank-1 + 0.5 mAP; ICFG-PEDES reuses RSTPReid settings) and their run time.

Run from the repository root:
  python -m ierl.graph_eval --dataset rstp      (also: cuhk, icfg)       Output: <runs>/<dataset>/graph_rerank.txt
"""
from ierl.paths import RDE_RSTP_OURS, ROOT  # noqa: E402
import argparse
import itertools
import os.path as op
import statistics as stats
import sys
import time

import torch
import torch.nn.functional as F

from ierl import common

RUNS = (ROOT + '/runs')
RSTP, CUHK, ICFG = RUNS + '/RSTPReid', RUNS + '/CUHK-PEDES', RUNS + '/ICFG-PEDES'
TOPK = 100
KR_GRID = list(itertools.product((10, 20), (3, 6), (0.3, 0.5, 0.7)))          # k1, k2, lambda (as in our full k-reciprocal)
GCR_GRID = list(itertools.product((5, 10, 20), (0.02, 0.05, 0.1), (1, 2)))   # k, beta, layers
SEEDS = ('reid_sorter', 'reid_sorter_seed1', 'reid_sorter_seed2')

p = argparse.ArgumentParser()
p.add_argument('--dataset', required=True, choices=('rstp', 'cuhk', 'icfg'))
p.add_argument('--root_dir', default=(ROOT + '/data'))
p.add_argument('--chunk', type=int, default=100)
a = p.parse_args()

if a.dataset == 'cuhk':                                # same camera patch as main_experiments_cuhk.py
    _orig = common.load

    def _load_cuhk(model_dir, split, root_dir):
        d = _orig(model_dir, split, root_dir)
        cam = d['cam'].clone()
        unk = cam < 0
        if unk.any():
            cam[unk] = -1 - torch.arange(int(unk.sum()), device=cam.device)
            d['cam'] = cam
        return d

    common.load = _load_cuhk

from ierl.baselines import photo_sims  # noqa: E402
from ierl.icfg_transfer import per_query4  # noqa: E402
from ierl.model import DEV, fmt, metrics, sel  # noqa: E402
from ierl.scoring import load_aptm, scores_of  # noqa: E402

LINES = []


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


def sync():
    if str(DEV).startswith('cuda'):
        torch.cuda.synchronize()


# ------------------------------------------------------------------------------------------------ the two re-rankers
def graphs(sim, valid, S, K=TOPK):
    """per description: top-K present photos and the (K+1)x(K+1) similarity matrix, node 0 = the description."""
    s = sim.masked_fill(~valid, -1e9)
    K = min(K, int(valid.sum(1).min().item()))
    top = s.topk(K, 1).indices                                          # [B,K]
    st = torch.gather(sim, 1, top)
    if st.abs().max() > 1.01:                                           # base model scores not cosines (APTM): rescale to [-1,1]
        st = st / st.abs().amax(1, keepdim=True).clamp(min=1e-6)
    B = sim.shape[0]
    M = torch.empty(B, K + 1, K + 1, device=sim.device)
    M[:, 0, 0] = 1.0
    M[:, 0, 1:] = st
    M[:, 1:, 0] = st
    M[:, 1:, 1:] = S[top.unsqueeze(2), top.unsqueeze(1)]
    return top, M


def kreciprocal(M, k1, k2, lam):
    """reference k-reciprocal re-ranking (Zhong et al. 2017) for a batch of graphs; returns distances node 0 -> others."""
    B, N, _ = M.shape
    d = (2 - 2 * M).clamp(min=0)                                        # squared distance of unit vectors
    d = d / d.amax(2, keepdim=True).clamp(min=1e-12)                    # normalised as in the reference code
    rank = d.argsort(2)
    bi = torch.arange(B, device=M.device)[:, None, None]
    ii = torch.arange(N, device=M.device)[None, :, None, None]

    def recip(k):
        fwd = rank[:, :, :k + 1]
        back = rank[bi, fwd, :k + 1]                                    # [B,N,k+1,k+1]
        ok = (back == ii).any(-1)
        R = torch.zeros(B, N, N, dtype=torch.bool, device=M.device)
        R.scatter_(2, fwd, ok)
        return R

    R = recip(k1)
    H = recip(int(round(k1 / 2.0)))
    Rf, Hf = R.float(), H.float()
    inter = Rf @ Hf.transpose(1, 2)                                     # |R(i) & H(c)|
    cond = R & (inter > (2.0 / 3.0) * Hf.sum(2)[:, None, :])
    E = R | ((cond.float() @ Hf) > 0)                                   # 1/2-expansion
    V = E.float() * torch.exp(-d)
    V = V / V.sum(2, keepdim=True).clamp(min=1e-12)
    if k2 != 1:
        V = V[bi, rank[:, :, :k2]].mean(2)                              # local query expansion
    tm = torch.minimum(V[:, :1, :], V).sum(2)                           # [B,N]
    jac = 1 - tm / (2 - tm)
    return (jac * (1 - lam) + d[:, 0, :] * lam)[:, 1:]                  # distance description -> each photo


def gcr(M, k, beta, layers):
    """graph-convolution re-ranking (Zhang et al. 2022), global graph, in similarity form."""
    X = M
    for _ in range(layers):
        top = X.topk(min(k + 1, X.shape[2]), dim=2)
        W = torch.zeros_like(X).scatter_(2, top.indices, torch.softmax(top.values / beta, dim=2))
        X = W @ X @ W.transpose(1, 2)
        dg = X.diagonal(dim1=1, dim2=2).clamp(min=1e-12).sqrt()
        X = X / dg[:, :, None] / dg[:, None, :]
    return X[:, 0, 1:]                                                  # similarity description -> each photo


def rerank(method, st, sim, valid, S):
    """full score matrix: the re-ranked shortlist on top, all other photos below in the base model's order."""
    top, M = graphs(sim, valid, S)
    sc = -kreciprocal(M, *st) if method == 'k-reciprocal' else gcr(M, *st)
    G = sim.shape[1]
    order = sim.masked_fill(~valid, -1e9).argsort(1, descending=True)
    pos = torch.empty_like(order)
    pos.scatter_(1, order, torch.arange(G, device=sim.device).expand_as(order))
    out = -pos.float() / G                                              # in (-1, 0]: base model order
    out.scatter_(1, top, 10.0 + sc)                                     # shortlist above everything else
    return out


def chunked(method, st, sim, valid, S):
    out = torch.empty_like(sim)
    for b in range(0, sim.shape[0], a.chunk):
        out[b:b + a.chunk] = rerank(method, st, sim[b:b + a.chunk], valid[b:b + a.chunk], S)
    return out


def choose(method, va, Sv):
    vm, _, vp = common.protocols(va)
    v, sim = vp['standard'], scores_of(va)
    best = None
    for st in (KR_GRID if method == 'k-reciprocal' else GCR_GRID):
        r = metrics(chunked(method, st, sim, v, Sv), vm, v)
        if best is None or sel(r) > best[0]:
            best = (sel(r), st, r)
    return best[1], best[2]


# ------------------------------------------------------------------------------------------------ RSTPReid / CUHK-PEDES
CFG = {
    'rstp': (RSTP, [('IRRA=' + ROOT + '/irra_rstp_model'), ('RDE=' + ROOT + '/rde_models/rde_rstp'),
                    ('APTM=' + ROOT + '/aptm_models/ft_rstp')],
             {'IRRA': (60.20, 47.18), 'RDE': (65.05, 50.85), 'APTM': (66.45, 50.64)}),
    'cuhk': (CUHK, [('IRRA=' + ROOT + '/irra_cuhk_model'), ('RDE=' + ROOT + '/rde_models/rde_cuhk')],
             {'IRRA': (73.15, 66.10), 'RDE': (75.86, 67.52)}),
}
METHODS = ('k-reciprocal', 'GCR')


def run_val_dataset():
    folder, matchers, expect = CFG[a.dataset]
    sorters = [op.join(folder, s) for s in SEEDS if op.exists(op.join(folder, s, 'test_sorter_emb.pt'))]
    final = {}
    for spec in matchers:
        mname, path = spec.split('=', 1)
        is_aptm = mname == 'APTM'
        va, te = ((load_aptm(path, 'val'), load_aptm(path, 'test')) if is_aptm
                  else (common.load(path, 'val', a.root_dir), common.load(path, 'test', a.root_dir)))
        say(f'\n######## {mname}  ({path}) ########')
        tm, tkeep, tp = common.protocols(te)
        simt = scores_of(te)
        plain = metrics(simt, tm, tp['standard'])
        ok = abs(plain[0] - expect[mname][0]) < 0.05 and abs(plain[3] - expect[mname][1]) < 0.05
        say(f'  SELF-CHECK plain {plain[0]:.2f}/{plain[3]:.2f} (tables {expect[mname][0]:.2f}/{expect[mname][1]:.2f})  '
            f'->  {"OK" if ok else "MISMATCH, tell Claude"}')
        off = {k: [] for k in METHODS}
        fair = {k: [] for k in METHODS}
        cost = {}
        for si, s in enumerate(sorters):
            ns = argparse.Namespace(photo_sim='sorter', aptm_dir=path if is_aptm else '', emb_dir=s, root_dir=a.root_dir)
            Sv, St = photo_sims(ns, va, te)
            for k in METHODS:
                st, rv = choose(k, va, Sv)
                say(f'  --- seed {op.basename(s)}  {k:12s} chosen on VAL: {st}   VAL {fmt(rv)}')
                sync()
                t0 = time.perf_counter()
                sc = chunked(k, st, simt, tp['standard'], St)
                sync()
                if si == 0:
                    cost[k] = 1000 * (time.perf_counter() - t0) / simt.shape[0]
                r = metrics(sc, tm, tp['standard'])
                off[k].append(r)
                say(f'      TEST official  {k:12s} {fmt(r)}')
                v = tp['source removed']
                scf = chunked(k, st, simt, v, St)
                fair[k].append(metrics(scf[tkeep], tm[tkeep], v[tkeep]))
        final[mname] = (off, fair, cost, plain)
    return final


# ------------------------------------------------------------------------------------------------ ICFG-PEDES
PAIRS = {'IRRA': ((ROOT + '/irra_rstp_model'), (ROOT + '/irra_icfg_model')),
         'RDE': (RDE_RSTP_OURS,
                 (ROOT + '/rde_models/rde_icfg'))}
ICFG_EXPECT = {'IRRA': (63.75, 38.44), 'RDE': (68.05, 40.51)}


@torch.no_grad()
def run_icfg():
    final = {}
    for mname, (rpath, ipath) in PAIRS.items():
        say(f'\n######## {mname} on ICFG-PEDES (settings from RSTPReid VAL) ########')
        f = torch.load(op.join(ipath, 'test_features.pt'), weights_only=False)
        t = F.normalize(f['text_feats'].float(), dim=1).to(DEV)
        g = F.normalize(f['img_feats'].float(), dim=1).to(DEV)
        tpid, gp = f['text_pids'].long().to(DEV), f['img_pids'].long().to(DEV)
        src, cam = f['src'].long().to(DEV), f['cams'].long().to(DEV)
        va = common.load(rpath, 'val', a.root_dir)
        off = {k: [] for k in METHODS}
        fair = {k: [] for k in METHODS}
        cost, plain = {}, None
        for si, sname in enumerate(SEEDS[:2]):
            isorter = op.join(ICFG, sname)
            if not op.exists(op.join(isorter, 'test_sorter_emb.pt')):
                say(f'  {isorter} not found; seed skipped')
                continue
            ns = argparse.Namespace(photo_sim='sorter', aptm_dir='', emb_dir=op.join(RSTP, sname), root_dir=a.root_dir)
            Sv, _ = photo_sims(ns, va, va)
            e = F.normalize(torch.load(op.join(isorter, 'test_sorter_emb.pt'), weights_only=False).float().to(DEV), dim=1)
            S = e @ e.t()
            Q = t.shape[0]
            for k in METHODS:
                st, _ = choose(k, va, Sv)
                say(f'  --- seed {sname}  {k:12s} settings from RSTPReid VAL: {st}')
                H, A, Hf, Af, keep, H0, A0 = [], [], [], [], [], [], []
                tsum = 0.0
                for b in range(0, Q, 200):
                    sim = t[b:b + 200] @ g.t()
                    n = sim.shape[0]
                    sb = src[b:b + 200]
                    match = tpid[b:b + 200].view(-1, 1) == gp.view(1, -1)
                    is_src = torch.zeros_like(match)
                    is_src[torch.arange(n), sb] = True
                    same_cam = cam.view(1, -1) == cam[sb].view(-1, 1)
                    keep.append((match & ~same_cam).any(1))
                    full = torch.ones_like(match)
                    sync()
                    t0 = time.perf_counter()
                    sc = chunked(k, st, sim, full, S)
                    sync()
                    tsum += time.perf_counter() - t0
                    h, ap = per_query4(sc, match, full)
                    H.append(h)
                    A.append(ap)
                    h, ap = per_query4(chunked(k, st, sim, ~is_src, S), match, ~is_src)
                    Hf.append(h)
                    Af.append(ap)
                    if plain is None:
                        h, ap = per_query4(sim, match, full)
                        H0.append(h)
                        A0.append(ap)
                    if (b // 200) % 25 == 0:
                        print(f'    {min(b + 200, Q)}/{Q} descriptions done', flush=True)
                if plain is None:
                    H0, A0 = torch.cat(H0), torch.cat(A0)
                    plain = tuple(100 * x.float().mean().item() for x in (H0[:, 0], H0[:, 1], H0[:, 2], A0))
                    ex = ICFG_EXPECT[mname]
                    ok = abs(plain[0] - ex[0]) < 0.05 and abs(plain[3] - ex[1]) < 0.05
                    say(f'  SELF-CHECK plain {plain[0]:.2f}/{plain[3]:.2f} (tables {ex[0]:.2f}/{ex[1]:.2f})  '
                        f'->  {"OK" if ok else "MISMATCH, tell Claude"}')
                H, A, Hf, Af, keep = torch.cat(H), torch.cat(A), torch.cat(Hf), torch.cat(Af), torch.cat(keep)
                r = tuple(100 * x.float().mean().item() for x in (H[:, 0], H[:, 1], H[:, 2], A))
                rf = tuple(100 * x[keep].float().mean().item() for x in (Hf[:, 0], Hf[:, 1], Hf[:, 2], Af))
                off[k].append(r)
                fair[k].append(rf)
                if si == 0:
                    cost[k] = 1000 * tsum / Q
                say(f'      TEST official  {k:12s} {fmt(r)}')
        final[mname] = (off, fair, cost, plain)
    return final


def main():
    t0 = time.time()
    say(f'graph_rerank on {a.dataset}: k-reciprocal and GCR, each on the top-{TOPK} candidates of every description')
    final = run_icfg() if a.dataset == 'icfg' else run_val_dataset()
    say('\n\n#################### SUMMARY (mean over identity-encoder seeds) ####################')
    for mname, (off, fair, cost, plain) in final.items():
        say(f'\n{mname}  official protocol')
        say(f'  {"plain":14s} R1 {plain[0]:6.2f}  R5 {plain[1]:6.2f}  R10 {plain[2]:6.2f}  mAP {plain[3]:6.2f}')
        for k in METHODS:
            if off[k]:
                r = [stats.mean(x[i] for x in off[k]) for i in range(4)]
                say(f'  {k:14s} R1 {r[0]:6.2f}  R5 {r[1]:6.2f}  R10 {r[2]:6.2f}  mAP {r[3]:6.2f}   '
                    f'({cost[k]:.3f} ms per description)')
        say(f'{mname}  source photo removed (fair test)   R1 / R5 / mAP')
        for k in METHODS:
            if fair[k]:
                r = [stats.mean(x[i] for x in fair[k]) for i in range(4)]
                say(f'  {k:14s} {r[0]:5.1f} / {r[1]:5.1f} / {r[3]:5.1f}')
    say(f'\n(total time {(time.time() - t0) / 60:.1f} min)')
    out = op.join({'rstp': RSTP, 'cuhk': CUHK, 'icfg': ICFG}[a.dataset], 'graph_rerank.txt')
    with open(out, 'w') as fo:
        fo.write('\n'.join(LINES) + '\n')
    print(f'saved to {out}')


if __name__ == '__main__':
    main()
