"""Final evaluation: every method of the paper with Rank-1, Rank-2, Rank-5, Rank-10 and mAP, in one run per dataset.

Produces Table 2 (official protocol), Table 3 (source photo removed) and the APTM tables of the supplementary material.
Methods: base model alone, QE, k-reciprocal (top-100), GCR (top-100), BCF, IER-L balanced mode, IER-L mAP mode.
Settings are chosen exactly as in ierl/main_experiments.py and ierl/graph_eval.py (validation only); the trained
modules come from ierl.model. Results are averaged over the identity-encoder seeds. A SELF-CHECK line compares every
method's Rank-1 / mAP with the values reported in the paper.

Run from the repository root:
  python -m ierl.evaluate --dataset rstp        (also: cuhk, icfg)       Output: <runs>/<dataset>/eval_r2.txt
"""
from ierl.paths import RDE_RSTP_OURS, ROOT  # noqa: E402
import argparse
import os.path as op
import statistics as stats
import time

import torch
import torch.nn.functional as F

from ierl import common

RUNS = (ROOT + '/runs')
RSTP, CUHK, ICFG = RUNS + '/RSTPReid', RUNS + '/CUHK-PEDES', RUNS + '/ICFG-PEDES'
SEEDS = ('reid_sorter', 'reid_sorter_seed1', 'reid_sorter_seed2')
NAMES = ('plain', 'QE', 'k-reciprocal', 'GCR', 'BCF', 'IER-L balanced', 'IER-L')

p = argparse.ArgumentParser()
p.add_argument('--dataset', required=True, choices=('rstp', 'cuhk', 'icfg'))
p.add_argument('--root_dir', default=(ROOT + '/data'))
p.add_argument('--steps', type=int, default=400)
p.add_argument('--bs', type=int, default=64)
p.add_argument('--lr', type=float, default=3e-3)
p.add_argument('--tau', type=float, default=0.5)
p.add_argument('--hidden', type=int, default=16)
p.add_argument('--folds', type=int, default=5)
p.add_argument('--chunk', type=int, default=200)
p.add_argument('--inner', type=int, default=25)
a = p.parse_args()

if a.dataset == 'cuhk':                                    # same camera patch as main_experiments_cuhk.py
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

from ierl import graph_baselines  # noqa: E402
from ierl.compare import KMAX, bcf_scores, choose_bcf, choose_qe, r2_chunk, r2_top  # noqa: E402
from ierl.baselines import photo_sims, qe_scores  # noqa: E402
from ierl.main_experiments import balanced_from, choose_balanced, load_model  # noqa: E402
from ierl.model import DEV, K_NB, SPARE, learned_scores, lookalikes, metrics, sel  # noqa: E402
from ierl.scoring import load_aptm, scores_of  # noqa: E402

# Rank-1 / mAP already in our tables (mean over identity-encoder seeds): the self-check compares against these
EXPECT = {
    'rstp': {'IRRA': {'plain': (60.20, 47.18), 'QE': (60.10, 57.90), 'k-reciprocal': (58.13, 55.68), 'GCR': (59.42, 53.50),
                      'BCF': (61.70, 53.64), 'IER-L balanced': (60.13, 58.41), 'IER-L': (59.28, 62.70)},
             'RDE': {'plain': (65.05, 50.85), 'QE': (65.93, 62.09), 'k-reciprocal': (64.17, 60.38), 'GCR': (64.60, 57.31),
                     'BCF': (66.08, 56.14), 'IER-L balanced': (66.00, 57.19), 'IER-L': (65.70, 67.02)},
             'APTM': {'plain': (66.45, 50.64), 'QE': (67.87, 65.21), 'k-reciprocal': (67.58, 57.89), 'GCR': (68.47, 62.99),
                      'BCF': (69.00, 54.26), 'IER-L balanced': (68.50, 63.65), 'IER-L': (68.18, 69.07)}},
    'cuhk': {'IRRA': {'plain': (73.15, 66.10), 'QE': (73.70, 75.46), 'k-reciprocal': (71.66, 71.43), 'GCR': (73.49, 69.52),
                      'BCF': (74.13, 69.58), 'IER-L balanced': (73.52, 71.64), 'IER-L': (73.30, 76.19)},
             'RDE': {'plain': (75.86, 67.52), 'QE': (75.87, 77.01), 'k-reciprocal': (74.40, 72.79), 'GCR': (75.68, 70.97),
                     'BCF': (76.23, 70.62), 'IER-L balanced': (75.87, 74.17), 'IER-L': (75.82, 78.00)}},
    'icfg': {'IRRA': {'plain': (63.75, 38.44), 'QE': (65.22, 54.67), 'k-reciprocal': (62.31, 46.87), 'GCR': (64.11, 48.30),
                      'BCF': (65.41, 41.48), 'IER-L balanced': (65.77, 53.82), 'IER-L': (65.64, 57.41)},
             'RDE': {'plain': (68.05, 40.51), 'QE': (68.55, 57.78), 'k-reciprocal': (66.55, 49.08), 'GCR': (67.03, 50.82),
                     'BCF': (68.40, 41.27), 'IER-L balanced': (69.25, 52.03), 'IER-L': (69.01, 59.82)}},
}
LINES = []


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


def hits_ap(sc, match, valid):
    """per description: hit@1, @2, @5, @10 and AP."""
    s = sc.masked_fill(~valid, -1e9)
    order = s.argsort(1, descending=True)
    m = torch.gather(match & valid, 1, order).float()
    pos = m.sum(1)
    h = m.cumsum(1)
    prec = h / torch.arange(1, m.shape[1] + 1, device=m.device)
    ap = (prec * m).sum(1) / pos.clamp(min=1)
    G = m.shape[1]
    H = torch.stack([h[:, min(k, G) - 1] > 0 for k in (1, 2, 5, 10)], 1).float()
    return H, ap, pos > 0


def metrics5(sc, match, valid):
    H, ap, ok = hits_ap(sc, match, valid)
    return tuple(100 * H[ok, i].mean().item() for i in range(4)) + (100 * ap[ok].mean().item(),)


def fmt5(r):
    return f'R1 {r[0]:6.2f}  R2 {r[1]:6.2f}  R5 {r[2]:6.2f}  R10 {r[3]:6.2f}  mAP {r[4]:6.2f}'


def settings(va, Sv, Lv, mfile):
    """every setting chosen on VAL with the unchanged code of the earlier runs."""
    model, ck = load_model(mfile)
    st = {'QE': choose_qe(va, Sv), 'BCF': choose_bcf(va, Lv)}
    for k in ('k-reciprocal', 'GCR'):
        st[k] = graph_baselines.choose(k, va, Sv, common.protocols, scores_of, metrics, sel)
    st['bal'] = choose_balanced(va, Sv, Lv, ck, a)          # (strength + diverse head, -, tau)
    return model, st


@torch.no_grad()
def score_all(model, st, sim, v, S, L, R2, tau, inner=None):
    kw = {} if inner is None else {'bs': inner}
    ierl = learned_scores(model, sim, v, S, L, **kw)
    return {'plain': sim,
            'QE': qe_scores(sim, v, S, *st['QE']),
            'k-reciprocal': graph_baselines.chunked('k-reciprocal', st['k-reciprocal'], sim, v, S),
            'GCR': graph_baselines.chunked('GCR', st['GCR'], sim, v, S),
            'BCF': bcf_scores(sim, v, L, R2, *st['BCF']),
            'IER-L balanced': balanced_from(ierl, sim, v, S, *st['bal'][0], tau),
            'IER-L': ierl}


# ------------------------------------------------------------------------------------------------ RSTPReid / CUHK-PEDES
CFG = {'rstp': (RSTP, [('IRRA=' + ROOT + '/irra_rstp_model'), ('RDE=' + ROOT + '/rde_models/rde_rstp'),
                       ('APTM=' + ROOT + '/aptm_models/ft_rstp')],
                {'IRRA': ['learned_ier'], 'RDE': ['learned_ier_released', 'learned_ier'], 'APTM': ['learned_ier']}),
       'cuhk': (CUHK, [('IRRA=' + ROOT + '/irra_cuhk_model'), ('RDE=' + ROOT + '/rde_models/rde_cuhk')],
                {'IRRA': ['learned_ier'], 'RDE': ['learned_ier']})}


@torch.no_grad()
def _eval(sc, tm, v, tkeep=None):
    if tkeep is None:
        return metrics5(sc, tm, v)
    return metrics5(sc[tkeep], tm[tkeep], v[tkeep])


def run_val_dataset():
    folder, matchers, sub = CFG[a.dataset]
    sorters = [s for s in SEEDS if op.exists(op.join(folder, s, 'test_sorter_emb.pt'))]
    final = {}
    for spec in matchers:
        mname, path = spec.split('=', 1)
        is_aptm = mname == 'APTM'
        va, te = ((load_aptm(path, 'val'), load_aptm(path, 'test')) if is_aptm
                  else (common.load(path, 'val', a.root_dir), common.load(path, 'test', a.root_dir)))
        say(f'\n######## {mname}  ({path}) ########')
        tm, tkeep, tp = common.protocols(te)
        simt = scores_of(te)
        R2 = r2_chunk(r2_top(simt), 0, simt.shape[0])
        off = {k: [] for k in NAMES}
        fair = {k: [] for k in NAMES}
        for sname in sorters:
            mfile = next(f for f in (op.join(folder, d, f'{mname}_{sname}.pt') for d in sub[mname]) if op.exists(f))
            ns = argparse.Namespace(photo_sim='sorter', aptm_dir=path if is_aptm else '', emb_dir=op.join(folder, sname),
                                    root_dir=a.root_dir)
            Sv, St = photo_sims(ns, va, te)
            Lv, Lt = lookalikes(Sv), lookalikes(St)
            model, st = settings(va, Sv, Lv, mfile)
            tau = st['bal'][2]
            say(f'  --- seed {sname}: module {mfile}')
            for pn in ('standard', 'source removed'):
                v = tp[pn]
                sc = score_all(model, st, simt, v, St, Lt, R2, tau)
                for k in NAMES:
                    if pn == 'standard':
                        r = _eval(sc[k], tm, v)
                        off[k].append(r)
                        say(f'      TEST official  {k:15s} {fmt5(r)}')
                    else:
                        fair[k].append(_eval(sc[k], tm, v, tkeep))
        final[mname] = (off, fair)
    return final


# ------------------------------------------------------------------------------------------------ ICFG-PEDES
PAIRS = {'IRRA': ((ROOT + '/irra_rstp_model'), (ROOT + '/irra_icfg_model')),
         'RDE': (RDE_RSTP_OURS,
                 (ROOT + '/rde_models/rde_icfg'))}


def run_icfg():
    final = {}
    for mname, (rpath, ipath) in PAIRS.items():
        say(f'\n######## {mname} on ICFG-PEDES (settings from RSTPReid VAL) ########')
        f = torch.load(op.join(ipath, 'test_features.pt'), weights_only=False)
        t = F.normalize(f['text_feats'].float(), dim=1).to(DEV)
        g = F.normalize(f['img_feats'].float(), dim=1).to(DEV)
        tpid, gp = f['text_pids'].long().to(DEV), f['img_pids'].long().to(DEV)
        src, cam = f['src'].long().to(DEV), f['cams'].long().to(DEV)
        G, Q = g.shape[0], t.shape[0]
        va = common.load(rpath, 'val', a.root_dir)
        off = {k: [] for k in NAMES}
        fair = {k: [] for k in NAMES}
        for sname in SEEDS[:2]:
            isorter = op.join(ICFG, sname)
            if not op.exists(op.join(isorter, 'test_sorter_emb.pt')):
                say(f'  {isorter} not found; seed skipped')
                continue
            ns = argparse.Namespace(photo_sim='sorter', aptm_dir='', emb_dir=op.join(RSTP, sname), root_dir=a.root_dir)
            Sv, _ = photo_sims(ns, va, va)
            model, st = settings(va, Sv, lookalikes(Sv), op.join(RSTP, 'learned_ier', f'{mname}_{sname}.pt'))
            say(f'  --- seed {sname}: settings from RSTPReid VAL')
            e = F.normalize(torch.load(op.join(isorter, 'test_sorter_emb.pt'), weights_only=False).float().to(DEV), dim=1)
            S = e @ e.t()
            K = K_NB + SPARE
            L = torch.empty(G, K, dtype=torch.long, device=DEV)
            nn4 = torch.empty(G, device=DEV)
            for r in range(0, G, 2048):
                s_ = S[r:r + 2048].clone()
                s_[torch.arange(s_.shape[0]), torch.arange(r, r + s_.shape[0])] = -2
                top = s_.topk(K, 1)
                L[r:r + 2048] = top.indices
                nn4[r:r + 2048] = top.values[:, 3]
            tau = torch.quantile(nn4.float(), 0.25).item()           # as in main_experiments.py / combo_icfg.py
            top_idx = torch.empty(KMAX, G, dtype=torch.long, device=DEV)
            for r in range(0, G, 2048):
                top_idx[:, r:r + 2048] = (t @ g[r:r + 2048].t()).topk(KMAX, dim=0).indices
            Hs = {(k, pn): [] for k in NAMES for pn in ('standard', 'source removed')}
            As = {kk: [] for kk in Hs}
            keep_all = []
            for b in range(0, Q, a.chunk):
                sim = t[b:b + a.chunk] @ g.t()
                n = sim.shape[0]
                sb = src[b:b + a.chunk]
                match = tpid[b:b + a.chunk].view(-1, 1) == gp.view(1, -1)
                is_src = torch.zeros_like(match)
                is_src[torch.arange(n), sb] = True
                same_cam = cam.view(1, -1) == cam[sb].view(-1, 1)
                keep_all.append((match & ~same_cam).any(1))
                R2 = r2_chunk(top_idx, b, n)
                for pn, v in (('standard', torch.ones_like(match)), ('source removed', ~is_src)):
                    sc = score_all(model, st, sim, v, S, L, R2, tau, inner=a.inner)
                    for k in NAMES:
                        H, ap, _ = hits_ap(sc[k], match, v)
                        Hs[(k, pn)].append(H)
                        As[(k, pn)].append(ap)
                if (b // a.chunk) % 20 == 0:
                    print(f'    {min(b + a.chunk, Q)}/{Q} descriptions done', flush=True)
            keep = torch.cat(keep_all)
            for k in NAMES:
                H, A = torch.cat(Hs[(k, 'standard')]), torch.cat(As[(k, 'standard')])
                r = tuple(100 * H[:, i].mean().item() for i in range(4)) + (100 * A.mean().item(),)
                off[k].append(r)
                say(f'      TEST official  {k:15s} {fmt5(r)}')
                H, A = torch.cat(Hs[(k, 'source removed')]), torch.cat(As[(k, 'source removed')])
                fair[k].append(tuple(100 * H[keep, i].mean().item() for i in range(4)) + (100 * A[keep].mean().item(),))
        final[mname] = (off, fair)
    return final


def main():
    t0 = time.time()
    say(f'eval_r2 on {a.dataset}: R1 / R2 / R5 / R10 / mAP for every method (settings chosen exactly as before)')
    final = run_icfg() if a.dataset == 'icfg' else run_val_dataset()
    say('\n\n#################### SUMMARY (mean over identity-encoder seeds) ####################')
    allok = True
    for mname, (off, fair) in final.items():
        say(f'\n{mname}  official protocol')
        for k in NAMES:
            r = [stats.mean(x[i] for x in off[k]) for i in range(5)]
            say(f'  {k:15s} {fmt5(r)}')
        say(f'{mname}  source photo removed (fair test)   R1 / R2 / R5 / mAP')
        for k in NAMES:
            r = [stats.mean(x[i] for x in fair[k]) for i in range(5)]
            say(f'  {k:15s} {r[0]:5.1f} / {r[1]:5.1f} / {r[2]:5.1f} / {r[4]:5.1f}')
        bad = []
        for k in NAMES:
            r1, mp = stats.mean(x[0] for x in off[k]), stats.mean(x[4] for x in off[k])
            e = EXPECT[a.dataset][mname][k]
            tol = 0.05 if k == 'plain' else 0.3
            if abs(r1 - e[0]) > tol or abs(mp - e[1]) > tol:
                bad.append(f'{k} {r1:.2f}/{mp:.2f} vs tables {e[0]:.2f}/{e[1]:.2f}')
        allok &= not bad
        say(f'  SELF-CHECK {mname}: R1/mAP of all {len(NAMES)} methods vs our tables -> '
            + ('OK' if not bad else 'MISMATCH, tell Claude: ' + '; '.join(bad)))
    say(f'\n(total time {(time.time() - t0) / 60:.1f} min){"" if allok else "   *** some MISMATCH above ***"}')
    out = op.join({'rstp': RSTP, 'cuhk': CUHK, 'icfg': ICFG}[a.dataset], 'eval_r2.txt')
    with open(out, 'w') as fo:
        fo.write('\n'.join(LINES) + '\n')
    print(f'saved to {out}')


if __name__ == '__main__':
    main()
