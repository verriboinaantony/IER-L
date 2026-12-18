"""Comparison of IER-L with the training-free re-rankers QE, k-reciprocal and BCF (official protocol).

Every re-ranker uses OUR identity encoder for image-image similarity, so only the way the evidence is used differs.
Settings are chosen on validation with one rule for all methods (Rank-1 + 0.5 mAP); ICFG-PEDES reuses the RSTPReid
settings. BCF (Yu et al., ICCV Workshops 2019) is re-implemented:
  R1(t, j) = rank of image j for description t;  R2(j, t) = rank of t among all test descriptions for image j;
  R3(j, p) = re-ID rank of image p for image j (identity encoder, nearest present images)
  S(j) = +inf                                    if R1 = 1 and R2 <= k1
       = 0                                       if R1 > k0 or R2 > k0
       = 2 k0 - R1 - R2 + sum_(p in P_j) (k0 - R2(p, t))  otherwise,  P_j = {p : R2(p, t) <= k0, R3(j, p) <= k2}
  final order: S, then the base-model score; grid k0 {10,16,20,30} x k1 {1,2,3} x k2 {1,2,4}.
The helpers (choose_qe, choose_bcf, bcf_scores, r2_chunk, ...) are used by ierl/evaluate.py and ierl/main_experiments.py.

Run from the repository root: python -m ierl.compare        Output: <runs>/RSTPReid/baselines_all.txt
"""
from ierl.paths import RDE_RSTP_OURS, ROOT  # noqa: E402
import argparse
import itertools
import os.path as op
import statistics as stats
import time

import torch
import torch.nn.functional as F

from ierl.baselines import kr_scores, method_scores, photo_sims, qe_scores
from ierl.diverse_head import sign_k
from ierl.fixed_ier import GRIDS
from ierl.icfg_fixed import scores as fixed_scores
from ierl.icfg_transfer import per_query4
from ierl.model import DEV, IERL, K_NB, SPARE, fmt, learned_scores, lookalikes, metrics, sel, significance
from ierl.scoring import load_aptm, scores_of, sign_test_p
from ierl.common import load, protocols

RUNS = (ROOT + '/runs/RSTPReid')
LINES = []
KR_GRID = [(k1, k2, l) for k1, k2, l in itertools.product((10, 20), (3, 6), (0.3, 0.5, 0.7))]
BCF_GRID = list(itertools.product((10, 16, 20, 30), (1, 2, 3), (1, 2, 4)))
KMAX = 30
METHODS = ('plain', 'QE', 'k-reciprocal', 'BCF', 'fixed IER', 'IER-L')


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


# ------------------------------------------------------------------------------------------------ BCF
def r2_top(sim_full):
    """for every photo, the KMAX descriptions that score it highest (image-to-text ranking)."""
    return sim_full.topk(KMAX, dim=0).indices                          # [KMAX, G]


def r2_chunk(top_idx, b, n):
    G = top_idx.shape[1]
    R2 = torch.full((n, G), KMAX + 1, dtype=torch.long, device=top_idx.device)
    inb = (top_idx >= b) & (top_idx < b + n)
    r, j = inb.nonzero(as_tuple=True)
    R2[top_idx[r, j] - b, j] = r + 1
    return R2


def present_nb(valid, L, k):
    B = valid.shape[0]
    pres = valid[:, L]
    take = pres & (pres.long().cumsum(-1) <= k)
    order = torch.argsort((~take).float(), dim=-1, stable=True)[..., :k]
    return torch.gather(L.expand(B, -1, -1), 2, order), torch.gather(take, 2, order)


@torch.no_grad()
def bcf_scores(sim, valid, L, R2, k0, k1, k2, bs=200):
    """BCF scoring refinement. Final order = BCF score first, then the base model's own order (ties).
    Written with whole numbers (score x (G+1) + reverse rank) so float32 keeps the order exactly."""
    B, G = sim.shape
    out = torch.empty(B, G, device=sim.device)
    for b in range(0, B, bs):
        s_, v_, r2 = sim[b:b + bs], valid[b:b + bs], R2[b:b + bs]
        n = s_.shape[0]
        order = s_.masked_fill(~v_, -1e9).argsort(1, descending=True)
        R1 = torch.empty_like(order)
        R1.scatter_(1, order, torch.arange(1, G + 1, device=sim.device).expand_as(order))
        R1 = R1.masked_fill(~v_, G + 1)
        nb, pm = present_nb(v_, L, k2)                                   # k2 nearest PRESENT photos (re-ID)
        R2nb = torch.gather(r2, 1, nb.reshape(n, -1)).view(n, G, k2)
        ok = pm & (R2nb <= k0)
        Sp = ((k0 - R2nb).clamp(min=0) * ok).sum(-1)
        inside = (R1 <= k0) & (r2 <= k0) & v_
        Sc = torch.where(inside, 2 * k0 - R1 - r2 + Sp, torch.zeros_like(R1))
        o = (Sc * (G + 1) + (G + 1 - R1)).float()
        o[(R1 == 1) & (r2 <= k1)] = 1.6e7                                # BCF's "infinity"
        out[b:b + bs] = o
    return out


def bcf_all_protocols(d, L, st):
    match, keep, protos = protocols(d)
    sim = scores_of(d)
    R2 = r2_chunk(r2_top(sim), 0, sim.shape[0])
    return {pn: bcf_scores(sim, v, L, R2, *st) for pn, v in protos.items()}


def best_on_val(va, grid, score_fn):
    """official protocol on VAL, our selection rule (Rank-1 + 0.5 mAP)."""
    vm, _, vp = protocols(va)
    best = None
    for st in grid:
        r = metrics(score_fn(st, vp['standard']), vm, vp['standard'])
        if best is None or sel(r) > best[0]:
            best = (sel(r), st)
    return best[1]


def choose_bcf(va, L):
    sim = scores_of(va)
    R2 = r2_chunk(r2_top(sim), 0, sim.shape[0])
    return best_on_val(va, BCF_GRID, lambda st, v: bcf_scores(sim, v, L, R2, *st))


def choose_qe(va, Sv):
    sim = scores_of(va)
    return best_on_val(va, GRIDS['qe'], lambda st, v: qe_scores(sim, v, Sv, *st))


def choose_fixed(va, Sv):
    sim = scores_of(va)
    L12 = lookalikes(Sv)[:, :12]
    return best_on_val(va, GRIDS['both'], lambda st, v: fixed_scores('both', st, sim, v, Sv, L12))


def choose_kr(va, Sv):
    vm, _, vp = protocols(va)
    sim, v = scores_of(va), vp['standard']
    best = None
    for k1, k2 in sorted({(g[0], g[1]) for g in KR_GRID}):           # one encoding per (k1, k2); lambda is cheap
        lams = sorted({g[2] for g in KR_GRID if g[0] == k1 and g[1] == k2})
        res = kr_scores(sim, v, Sv, k1, k2, lams)
        for l in lams:
            r = metrics(res[l], vm, v)
            if best is None or sel(r) > best[0]:
                best = (sel(r), (k1, k2, l))
    return best[1]


def kr_test(d, S, st, all_protocols):
    _, _, protos = protocols(d)
    sim = scores_of(d)
    names = list(protos) if all_protocols else ['standard']
    return {pn: kr_scores(sim, protos[pn], S, st[0], st[1], [st[2]])[st[2]] for pn in names}


# ------------------------------------------------------------------------------------------------ RSTPReid
def rstp(a):
    sorters = [s for s in a.sorters if op.exists(op.join(s, 'test_sorter_emb.pt'))
               and op.exists(op.join(s, 'val_sorter_emb.pt'))]
    say(f'RSTPReid; sorter seeds found: {len(sorters)} ({", ".join(op.basename(s) for s in sorters)})')
    summary, first = {}, {}
    for spec in a.matchers:
        mname, path = spec.split('=', 1)
        is_aptm = mname.startswith('APTM')
        va, te = ((load_aptm(path, 'val'), load_aptm(path, 'test')) if is_aptm
                  else (load(path, 'val', a.root_dir), load(path, 'test', a.root_dir)))
        say(f'\n######## {mname} ########')
        per_seed = {k: [] for k in METHODS}
        for si, s in enumerate(sorters):
            sname = op.basename(op.normpath(s))
            ck = torch.load(op.join(a.ierl_dir, f'{mname}_{sname}.pt'), map_location=DEV, weights_only=False)
            model = IERL(ck['hidden']).to(DEV)
            model.load_state_dict(ck['state'])
            model.eval()
            ns = argparse.Namespace(photo_sim='sorter', aptm_dir=path if is_aptm else '', emb_dir=s,
                                    root_dir=a.root_dir)
            Sv, St = photo_sims(ns, va, te)
            Lv, Lt = lookalikes(Sv), lookalikes(St)
            st = {'QE': choose_qe(va, Sv), 'k-reciprocal': choose_kr(va, Sv),
                  'BCF': choose_bcf(va, Lv), 'fixed IER': choose_fixed(va, Sv)}
            if si == 0:
                first[mname] = st
            say(f'  sorter {sname}: settings chosen on VAL: ' + '  '.join(f'{k}={v}' for k, v in st.items()))
            tm, tkeep, tp = protocols(te)
            simt = scores_of(te)
            sc = {'plain': {pn: simt for pn in tp},
                  'QE': method_scores('qe', te, St, st['QE']),
                  'k-reciprocal': kr_test(te, St, st['k-reciprocal'], not a.no_extra_kr),
                  'BCF': bcf_all_protocols(te, Lt, st['BCF']),
                  'fixed IER': method_scores('both', te, St, st['fixed IER']),
                  'IER-L': {pn: learned_scores(model, simt, v, St, Lt) for pn, v in tp.items()}}
            for k in METHODS:
                r = metrics(sc[k]['standard'], tm, tp['standard'])
                per_seed[k].append(r)
                say(f'    TEST official  {k:13s} {fmt(r)}')
            for base in ('plain', 'QE', 'k-reciprocal', 'BCF', 'fixed IER'):
                fx, br, pv, lo, hi = significance(tm, tp['standard'], sc[base]['standard'], sc['IER-L']['standard'])
                f5, b5, p5 = sign_k(tm, tp['standard'], sc[base]['standard'], sc['IER-L']['standard'], 5)
                say(f'    IER-L vs {base:13s}: R1 +{fx}/-{br} p={pv:.3f} | R5 +{f5}/-{b5} p={p5:.3f} | '
                    f'mAP diff 95% [{lo:+.2f}, {hi:+.2f}]')
            for pn in ('source removed', 'source CAMERA removed'):
                v = tp[pn]
                txt = []
                for k in METHODS:
                    if pn not in sc[k]:
                        continue
                    r = metrics(sc[k][pn][tkeep], tm[tkeep], v[tkeep])
                    txt.append(f'{k} {r[0]:.1f}/{r[1]:.1f}/{r[3]:.1f}')
                say(f'    extra analysis, {pn:22s} R1/R5/mAP: ' + '  '.join(txt))
        summary[mname] = per_seed
    say('\n================ RSTPReid TEST, official protocol, mean +- std over sorter seeds ================')
    sd = (lambda x: stats.stdev(x) if len(x) > 1 else 0.0)
    for mname, per_seed in summary.items():
        for k in METHODS:
            cols = []
            for i, nm in enumerate(('R1', 'R5', 'R10', 'mAP')):
                xs = [r[i] for r in per_seed[k]]
                cols.append(f'{nm} {stats.mean(xs):6.2f} +- {sd(xs):4.2f}')
            say(f'  {mname:6s} {k:13s} ' + '   '.join(cols))
    return first


# ------------------------------------------------------------------------------------------------ ICFG-PEDES
@torch.no_grad()
def icfg(a, first):
    rstp_sorter = op.basename(op.normpath(a.sorters[0]))
    for spec in a.icfg:
        mname, ipath = spec.split('=', 1)
        if mname not in first:
            say(f'\n{mname}: no RSTPReid settings (matcher not run on RSTPReid); skipped')
            continue
        st = first[mname]
        ck = torch.load(op.join(a.ierl_dir, f'{mname}_{rstp_sorter}.pt'), map_location=DEV, weights_only=False)
        model = IERL(ck['hidden']).to(DEV)
        model.load_state_dict(ck['state'])
        model.eval()
        f = torch.load(op.join(ipath, 'test_features.pt'), weights_only=False)
        t = F.normalize(f['text_feats'].float(), dim=1).to(DEV)
        g = F.normalize(f['img_feats'].float(), dim=1).to(DEV)
        tp_, gp = f['text_pids'].long().to(DEV), f['img_pids'].long().to(DEV)
        src, cam = f['src'].long().to(DEV), f['cams'].long().to(DEV)
        e = F.normalize(torch.load(op.join(a.icfg_sorter, 'test_sorter_emb.pt'), weights_only=False).float().to(DEV), dim=1)
        G, Q = g.shape[0], t.shape[0]
        S = e @ e.t()
        K = K_NB + SPARE
        L = torch.empty(G, K, dtype=torch.long, device=DEV)
        for r in range(0, G, 2048):
            s_ = S[r:r + 2048].clone()
            s_[torch.arange(s_.shape[0]), torch.arange(r, r + s_.shape[0])] = -2
            L[r:r + 2048] = s_.topk(K, 1).indices
        top_idx = torch.empty(KMAX, G, dtype=torch.long, device=DEV)
        for r in range(0, G, 2048):
            top_idx[:, r:r + 2048] = (t @ g[r:r + 2048].t()).topk(KMAX, dim=0).indices
        say(f'\n######## {mname} on ICFG-PEDES ({Q} x {G}); settings from RSTPReid VAL, first sorter ########')
        say('  ' + '  '.join(f'{k}={v}' for k, v in st.items() if k != 'k-reciprocal') +
            '  (k-reciprocal left out: too large for this gallery)')
        meths = ('plain', 'QE', 'BCF', 'fixed IER', 'IER-L')
        Hh = {(k, p): [] for k in meths for p in ('standard', 'source removed', 'source CAMERA removed')}
        Aa = {key: [] for key in Hh}
        keep_all = []
        for b in range(0, Q, a.chunk):
            sim = t[b:b + a.chunk] @ g.t()
            n = sim.shape[0]
            match = tp_[b:b + a.chunk].view(-1, 1) == gp.view(1, -1)
            is_src = torch.zeros_like(match)
            is_src[torch.arange(n), src[b:b + a.chunk]] = True
            same_cam = cam.view(1, -1) == cam[src[b:b + a.chunk]].view(-1, 1)
            keep_all.append((match & ~same_cam).any(1))
            R2 = r2_chunk(top_idx, b, n)
            protos = {'standard': torch.ones_like(match), 'source removed': ~is_src,
                      'source CAMERA removed': ~(match & same_cam)}
            for pn, v in protos.items():
                sc = {'plain': sim,
                      'QE': qe_scores(sim, v, S, *st['QE']),
                      'BCF': bcf_scores(sim, v, L, R2, *st['BCF']),
                      'fixed IER': fixed_scores('both', st['fixed IER'], sim, v, S, L[:, :12]),
                      'IER-L': learned_scores(model, sim, v, S, L, bs=a.inner)}
                for k in meths:
                    h, ap = per_query4(sc[k], match, v)
                    Hh[(k, pn)].append(h)
                    Aa[(k, pn)].append(ap)
            if (b // a.chunk) % 20 == 0:
                print(f'  {min(b + a.chunk, Q)}/{Q} descriptions done', flush=True)
        keep = torch.cat(keep_all)
        H = {key: torch.cat(v) for key, v in Hh.items()}
        A = {key: torch.cat(v) for key, v in Aa.items()}
        for k in meths:
            h, ap = H[(k, 'standard')], A[(k, 'standard')]
            say(f'    TEST official  {k:10s} ' + fmt((100 * h[:, 0].mean().item(), 100 * h[:, 1].mean().item(),
                                                      100 * h[:, 2].mean().item(), 100 * ap.mean().item())))
        h1, a1 = H[('IER-L', 'standard')], A[('IER-L', 'standard')]
        gen = torch.Generator(device=DEV).manual_seed(0)
        for base in ('plain', 'QE', 'BCF', 'fixed IER'):
            h0, a0 = H[(base, 'standard')], A[(base, 'standard')]
            parts = []
            for i, kk in enumerate((1, 5)):
                fx = int(((h1[:, i] == 1) & (h0[:, i] == 0)).sum())
                br = int(((h1[:, i] == 0) & (h0[:, i] == 1)).sum())
                parts.append(f'R{kk} +{fx}/-{br} p={sign_test_p(fx, br):.3f}')
            diff = a1 - a0
            boots = torch.stack([diff[torch.randint(0, len(diff), (len(diff),), generator=gen, device=DEV)].mean()
                                 for _ in range(1000)]) * 100
            say(f'    IER-L vs {base:10s}: ' + ' | '.join(parts) +
                f' | mAP diff 95% [{boots.quantile(0.025).item():+.2f}, {boots.quantile(0.975).item():+.2f}]')
        for pn in ('source removed', 'source CAMERA removed'):
            txt = [f'{k} {100 * H[(k, pn)][keep][:, 0].mean().item():.1f}/{100 * H[(k, pn)][keep][:, 1].mean().item():.1f}/'
                   f'{100 * A[(k, pn)][keep].mean().item():.1f}' for k in meths]
            say(f'    extra analysis, {pn:22s} R1/R5/mAP: ' + '  '.join(txt))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--matchers', nargs='+', default=[
        ('IRRA=' + ROOT + '/irra_rstp_model'),
        'RDE=' + RDE_RSTP_OURS,
        ('APTM=' + ROOT + '/aptm_models/ft_rstp')], help='NAME=folder ; a name starting with APTM = APTM scores')
    p.add_argument('--sorters', nargs='+',
                   default=[RUNS + '/reid_sorter', RUNS + '/reid_sorter_seed1', RUNS + '/reid_sorter_seed2'])
    p.add_argument('--icfg', nargs='+', default=[('IRRA=' + ROOT + '/irra_icfg_model'),
                                                  ('RDE=' + ROOT + '/rde_models/rde_icfg')])
    p.add_argument('--icfg_sorter', default=(ROOT + '/runs/ICFG-PEDES/reid_sorter'))
    p.add_argument('--root_dir', default=(ROOT + '/data'))
    p.add_argument('--ierl_dir', default=RUNS + '/learned_ier')
    p.add_argument('--chunk', type=int, default=200)
    p.add_argument('--inner', type=int, default=25)
    p.add_argument('--no_extra_kr', type=int, default=1, help='1 = skip k-reciprocal in the extra analysis (slow)')
    p.add_argument('--skip_icfg', type=int, default=0)
    p.add_argument('--out', default=RUNS + '/baselines_all.txt')
    a = p.parse_args()
    t0 = time.time()
    first = rstp(a)
    if not a.skip_icfg:
        icfg(a, first)
    say(f'\n(time {(time.time() - t0) / 60:.1f} min)')
    with open(a.out, 'w') as f:
        f.write('\n'.join(LINES) + '\n')
    print(f'saved to {a.out}')


if __name__ == '__main__':
    main()
