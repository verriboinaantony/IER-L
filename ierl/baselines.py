"""Training-free re-ranking baselines that share the same image-image similarity (our identity encoder):

  query expansion (QE)   s'(t,g) = s(t,g) + a * sum_j w_j * A(j,g),  j = the description's top-k images
  k-reciprocal encoding  Zhong et al., CVPR 2017 (full gallery graph; leak-free, recomputed per protocol)
  photo_sims()           image-image similarities from the identity encoder (or the base model's own features)
  method_scores(), choose()
                         scores of every method and selection of its settings on the validation split

Every method's settings are chosen on validation; numbers are reported on the test split.
"""
from ierl.paths import ROOT  # noqa: E402
import argparse
import itertools
import math
import os.path as op
import time

import torch
import torch.nn.functional as F

from ierl.scoring import annos_names, load_aptm, per_query, pile_scores, scores_of, sign_test_p
from ierl.common import evaluate, load, protocols

DEV = 'cuda'


# ----------------------------------------------------------------------------------------- photo similarity
def photo_sims(a, va, te):
    if a.photo_sim == 'raw':
        if a.aptm_dir:
            raise SystemExit('--photo_sim raw needs a matcher with photo features (RDE / IRRA), not APTM')
        return va['g'] @ va['g'].t(), te['g'] @ te['g'].t()
    out = []
    for d, split in ((va, 'val'), (te, 'test')):
        e = F.normalize(torch.load(op.join(a.emb_dir, f'{split}_sorter_emb.pt'), weights_only=False).float().to(DEV), dim=1)
        if a.aptm_dir:
            pos = {n: i for i, n in enumerate(annos_names(a.root_dir, split))}
            e = e[torch.tensor([pos[n] for n in d['names']], device=DEV)]
        out.append(e @ e.t())
    return out


# ----------------------------------------------------------------------------------------- QE
@torch.no_grad()
def qe_scores(sim, valid, S, k, alpha, T):
    s = sim.masked_fill(~valid, -1e9)
    v, j = s.topk(k, 1)                                   # description's top-k PRESENT photos
    w = (v / T).softmax(1)
    return sim + alpha * torch.einsum('qk,qkg->qg', w, S[j])


# ----------------------------------------------------------------------------------------- k-reciprocal
def _topk_mask(rank, k):
    m = torch.zeros(rank.shape, dtype=torch.bool, device=rank.device)
    m.scatter_(1, rank[:, :k], True)
    return m


@torch.no_grad()
def kr_gallery(Sp, k1, k2):
    """k-reciprocal encoding of the photos (Zhong et al. 2017), vectorised. Sp: similarity among PRESENT photos."""
    d = (2 - 2 * Sp).clamp(min=0)
    d = d / d.max(1, keepdim=True).values.clamp(min=1e-12)
    rank = d.argsort(1)                                   # rank[:,0] = the photo itself
    A = _topk_mask(rank, k1 + 1)
    R = A & A.t()                                         # k-reciprocal neighbours
    Ah = _topk_mask(rank, int(round(k1 / 2)) + 1)
    Rh = Ah & Ah.t()
    O = R.float() @ Rh.float().t()                        # |R_i  intersect  Rh_j|
    cond = R & (O > (2.0 / 3.0) * Rh.sum(1).float().view(1, -1))
    Rs = R | ((cond.float() @ Rh.float()) > 0)            # expanded set R*
    V = torch.where(Rs, torch.exp(-d), torch.zeros_like(d))
    V = V / V.sum(1, keepdim=True)
    if k2 > 1:
        V = (_topk_mask(rank, k2).float() @ V) / k2       # local query expansion
    return V, Rh


@torch.no_grad()
def kr_query(sq, V, Rh, k1, k2):
    """encoding of descriptions (rows of sq = text scores of the PRESENT photos). A description cannot be ranked
    among photos, so its set is its top-k1 photos, expanded with the same 2/3 rule as the photos."""
    dq = (2 - 2 * sq).clamp(min=0)
    dq = dq / dq.max(1, keepdim=True).values.clamp(min=1e-12)
    rank = dq.argsort(1)
    R = _topk_mask(rank, k1)
    O = R.float() @ Rh.float().t()
    cond = R & (O > (2.0 / 3.0) * Rh.sum(1).float().view(1, -1))
    Rs = R | ((cond.float() @ Rh.float()) > 0)
    Vq = torch.where(Rs, torch.exp(-dq), torch.zeros_like(dq))
    Vq = Vq / Vq.sum(1, keepdim=True)
    if k2 > 1:
        Vq = (Vq + _topk_mask(rank, k2 - 1).float() @ V) / k2
    return Vq, dq


@torch.no_grad()
def kr_scores(sim, valid, S, k1, k2, lams, bs=25):
    """returns {lambda: score matrix}; every group of descriptions with the same present photos is done on the
    physically reduced gallery."""
    out = {l: torch.full_like(sim, -1e9) for l in lams}
    groups, inv = torch.unique(valid.to(torch.uint8), dim=0, return_inverse=True)
    for gi in range(groups.shape[0]):
        idx = groups[gi].bool().nonzero().view(-1)
        qs = (inv == gi).nonzero().view(-1)
        V, Rh = kr_gallery(S[idx][:, idx], k1, k2)
        for b in range(0, len(qs), bs):
            q = qs[b:b + bs]
            Vq, dq = kr_query(sim[q][:, idx], V, Rh, k1, k2)
            m = torch.minimum(Vq[:, None, :], V[None, :, :]).sum(-1)
            jac = 1 - m / (2 - m)
            for l in lams:
                out[l][q[:, None], idx[None, :]] = -((1 - l) * jac + l * dq)
    return out


# ----------------------------------------------------------------------------------------- evaluation helpers
def sel_score(row):
    return row[0][0] + row[1][0] + row[2][0] + 0.5 * (row[0][1] + row[1][1] + row[2][1])


def method_scores(name, d, S, st):
    """score matrices of one method/setting for the three protocols."""
    match, keep, protos = protocols(d)
    sim = scores_of(d)
    out = {}
    if name == 'kr':
        for pn, v in protos.items():
            out[pn] = kr_scores(sim, v, S, st[0], st[1], [st[2]])[st[2]]
        return out
    if name in ('ours', 'both'):
        S2 = S.clone().fill_diagonal_(-2)
        L = S2.topk(4 + 8, 1).indices
    for pn, v in protos.items():
        if name == 'plain':
            out[pn] = sim
        elif name == 'qe':
            out[pn] = qe_scores(sim, v, S, *st)
        elif name == 'both':                              # ours (wmean) + QE, both on the identity encoder
            k, al, T, kq, be, Tq = st
            out[pn] = pile_scores(sim, v, S, L, 'wmean', k, al, T) + (qe_scores(sim, v, S, kq, be, Tq) - sim)
        else:
            out[pn] = pile_scores(sim, v, S, L, *st)
    return out


def rows_of(d, sc):
    match, keep, protos = protocols(d)
    return [evaluate(sc[pn][keep], match[keep], v[keep]) for pn, v in protos.items()]


def choose(name, va, Sv, grid):
    match, keep, protos = protocols(va)
    sim = scores_of(va)
    best, bs = None, -1e9
    if name == 'kr':                                       # lambda is cheap: one encoding per (k1, k2)
        for k1, k2 in sorted({(g[0], g[1]) for g in grid}):
            lams = sorted({g[2] for g in grid if g[0] == k1 and g[1] == k2})
            per = {l: [] for l in lams}
            for pn, v in protos.items():
                res = kr_scores(sim, v, Sv, k1, k2, lams)
                for l in lams:
                    per[l].append(evaluate(res[l][keep], match[keep], v[keep]))
            for l in lams:
                if sel_score(per[l]) > bs:
                    best, bs = (k1, k2, l), sel_score(per[l])
            print(f'    k-reciprocal k1={k1} k2={k2} done on val', flush=True)
        return best
    for st in grid:
        r = rows_of(va, method_scores(name, va, Sv, st))
        if sel_score(r) > bs:
            best, bs = st, sel_score(r)
    return best


def compare(d, base, mine, title, mine_title='OURS', n_boot=2000):
    match, keep, protos = protocols(d)
    g = torch.Generator(device=DEV).manual_seed(0)
    print(f'  {mine_title} vs {title}:')
    for pn, v in protos.items():
        h0, a0 = per_query(base[pn][keep], match[keep], v[keep])
        h1, a1 = per_query(mine[pn][keep], match[keep], v[keep])
        fixed, broken = int(((h1 == 1) & (h0 == 0)).sum()), int(((h1 == 0) & (h0 == 1)).sum())
        p = sign_test_p(fixed, broken)
        diff = a1 - a0
        boots = diff[torch.randint(0, len(diff), (n_boot, len(diff)), generator=g, device=DEV)].mean(1) * 100
        lo, hi = boots.quantile(0.025).item(), boots.quantile(0.975).item()
        v1 = 'n.s.' if p >= 0.05 else ('ours better' if fixed > broken else 'ours WORSE')
        v2 = 'ours better' if lo > 0 else 'ours WORSE' if hi < 0 else 'n.s.'
        print(f'    {pn:22s} R1: {fixed:3d} fixed / {broken:3d} broken, p={p:.3f} ({v1}) | '
              f'mAP diff 95% [{lo:+.2f}, {hi:+.2f}] ({v2})', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_dir', default='')
    p.add_argument('--aptm_dir', default='')
    p.add_argument('--emb_dir', required=True, help='identity-encoder folder (val/test_sorter_emb.pt)')
    p.add_argument('--photo_sim', default='sorter', choices=['sorter', 'raw'],
                   help='photo similarity for QE and k-reciprocal (IER-L always uses the identity encoder)')
    p.add_argument('--root_dir', default=(ROOT + '/data'))
    a = p.parse_args()
    t0 = time.time()

    if a.aptm_dir:
        va, te = load_aptm(a.aptm_dir, 'val'), load_aptm(a.aptm_dir, 'test')
        matcher = 'APTM'
    else:
        va, te = load(a.model_dir, 'val', a.root_dir), load(a.model_dir, 'test', a.root_dir)
        matcher = op.basename(op.normpath(a.model_dir))
    a_sorter = argparse.Namespace(**{**vars(a), 'photo_sim': 'sorter'})
    Sv_s, St_s = photo_sims(a_sorter, va, te)                      # ours: always the identity encoder
    Sv_b, St_b = photo_sims(a, va, te)                             # baselines: identity encoder (default) or raw

    nn1 = Sv_s.clone().fill_diagonal_(-2).max(1).values
    taus = [round(nn1.quantile(q).item(), 3) for q in (0.25, 0.5, 0.75)]
    grids = {
        'ours': [('mean', k, al, 0) for k, al in itertools.product((2, 3, 4), (0.3, 0.5, 0.7))] +
                [('thr', k, al, t) for k, al, t in itertools.product((2, 4), (0.5, 0.7, 1.0), taus)] +
                [('wmean', 4, al, T) for al, T in itertools.product((0.5, 0.7, 1.0), (0.02, 0.05, 0.1))],
        'qe': [(k, al, T) for k, al, T in itertools.product((2, 4, 8), (0.1, 0.3, 0.5, 1.0), (0.02, 0.05, 0.1))],
        'kr': [(k1, k2, l) for k1, k2, l in itertools.product((10, 20), (3, 6), (0.3, 0.5, 0.7))],
        'both': [(4, al, T, kq, be, Tq) for al, T, kq, be, Tq in
                 itertools.product((0.5, 0.7, 1.0), (0.05, 0.1), (2, 4), (0.3, 0.5, 1.0), (0.02, 0.1))],
    }
    print(f'matcher: {matcher};  photo similarity for QE / k-reciprocal: {a.photo_sim};  ours: re-ID sorter')
    print('choosing every method\'s settings on VAL ...', flush=True)
    chosen = {'plain': ('-',)}
    for name in ('qe', 'kr', 'ours', 'both'):
        S = Sv_s if name in ('ours', 'both') else Sv_b
        chosen[name] = choose(name, va, S, grids[name])
        print(f'  {name:5s} -> {chosen[name]}', flush=True)

    print(f'\n=========== TEST ({matcher}; settings chosen on VAL) ===========')
    print(f'  {"method (setting chosen on val)":58s} {"standard, ALL descr.":22s} {"standard":22s} {"source removed":22s} '
          f'{"source CAMERA removed"}')
    labels = {'plain': 'plain matcher', 'qe': 'query expansion (QE)', 'kr': 'k-reciprocal re-ranking',
              'ours': 'OURS (pile judging)', 'both': 'OURS + QE'}
    match, keep, protos = protocols(te)
    scores = {}
    for name in ('plain', 'qe', 'kr', 'ours', 'both'):
        S = St_s if name in ('ours', 'both') else St_b
        sc = method_scores(name, te, S, chosen[name])
        scores[name] = sc
        r_all = evaluate(sc['standard'], match, protos['standard'])
        rows = [r_all] + rows_of(te, sc)
        print(f'  {labels[name] + " " + str(chosen[name]):58s} ' +
              ' '.join(f'R1 {r[0]:5.2f} mAP {r[1]:5.2f}  ' for r in rows), flush=True)

    print('\n=========== IS OURS BETTER THAN EACH BASELINE? (test; sign test for R1, paired bootstrap for mAP) =====')
    for name in ('plain', 'qe', 'kr'):
        compare(te, scores[name], scores['ours'], labels[name])
    for name in ('plain', 'qe', 'kr', 'ours'):
        compare(te, scores[name], scores['both'], labels[name], 'OURS + QE')
    print(f'\n(time {(time.time() - t0) / 60:.1f} min)')


if __name__ == '__main__':
    main()
