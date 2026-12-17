"""Identity-diverse head, used only by the BALANCED mode of IER-L.

When the best candidate leads the best candidate of another identity by less than theta (standardised score), places
1-H show the best image of each new identity, in score order; place 1 never changes, so Rank-1 is that of the ranking
underneath. Two images count as one identity when their identity-encoder similarity exceeds tau. Settings are chosen
on validation with 5-fold cross-validated IER-L scores (cv_scores), never on test.

Run from the repository root: python -m ierl.diverse_head   (stand-alone report on RSTPReid; the functions are used by the main experiments)
"""
from ierl.paths import RDE_RSTP_OURS, ROOT  # noqa: E402
import argparse
import itertools
import os.path as op
import statistics as stats
import time

import torch

from ierl.baselines import method_scores, photo_sims
from ierl.fixed_ier import choose_official
from ierl.model import (DEV, IERL, fmt, learned_scores, lookalikes, metrics, person_folds, significance,
                        train, zscore)
from ierl.scoring import load_aptm, scores_of, sign_test_p
from ierl.common import load, protocols

RUNS = (ROOT + '/runs/RSTPReid')
LINES = []
HS = (2, 3, 5, 10)
THETAS = (-1e9, 0.25, 0.5, 1.0, 2.0, 1e9)      # -1e9 = never diversify, 1e9 = always


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


@torch.no_grad()
def diverse(base, valid, S, H, tau, theta, M=60, bs=500):
    """identity-diverse head; place 1 is unchanged."""
    Q, G = base.shape
    out = base.clone()
    if theta <= -1e8 or H <= 1:
        return out
    z = zscore(base, valid)
    for b in range(0, Q, bs):
        e = min(b + bs, Q)
        zb = z[b:e].masked_fill(~valid[b:e], -1e4)
        vals, C = zb.topk(min(M, G), 1)                                  # candidates, best first
        R = S[C.unsqueeze(2), C.unsqueeze(1)] >= tau                     # [B,M,M] same person?
        R |= torch.eye(C.shape[1], dtype=torch.bool, device=C.device)   # a photo is always "itself"
        n = C.shape[0]
        ar = torch.arange(n, device=C.device)
        present = vals > -1e3
        other = vals.masked_fill(R[:, 0, :] | ~present, -1e4)
        margin = vals[:, 0] - other.max(1).values                      # best vs best of another person
        act = margin < theta
        allowed = present.clone()
        picked = torch.zeros_like(allowed)
        top_val = base[b:e].masked_fill(~valid[b:e], -1e9).max(1).values
        for step in range(H):
            cand = vals.masked_fill(~allowed | picked, -1e9)
            best = cand.max(1)
            ok = best.values > -1e8
            j = best.indices
            rows = (act & ok).nonzero().view(-1)
            if len(rows):
                out[b + rows, C[rows, j[rows]]] = top_val[rows] + (H - step)   # above everything, in pick order
            okr = ok.nonzero().view(-1)
            picked[okr, j[okr]] = True
            allowed[okr] &= ~R[okr, j[okr]]
    return out


def hits_at(sc, match, valid, k):
    top = sc.masked_fill(~valid, -1e9).topk(k, 1).indices
    return torch.gather(match & valid, 1, top).any(1)


def sign_k(match, valid, base, mine, k):
    h0, h1 = hits_at(base, match, valid, k), hits_at(mine, match, valid, k)
    fx, br = int((h1 & ~h0).sum()), int((~h1 & h0).sum())
    return fx, br, sign_test_p(fx, br)


def taus_of(S):
    S2 = S.clone()
    S2.fill_diagonal_(-2)
    nn4 = S2.topk(4, 1).values[:, 3].float()
    return [torch.quantile(nn4, q).item() for q in (0.25, 0.5, 0.75)]


def choose_dh(base_v, match, valid, S, plain_r, taus):
    best = None
    for H, tau, th in itertools.product(HS, taus, THETAS):
        r = metrics(diverse(base_v, valid, S, H, tau, th), match, valid)
        feasible = r[0] >= plain_r[0] and r[1] >= plain_r[1] and r[2] >= plain_r[2]
        key = (feasible, r[3] if feasible else r[1] + r[2] + 0.5 * r[3])
        if best is None or key > best[0]:
            best = (key, (H, tau, th), r)
    return best[1], best[2], best[0][0]


def cv_scores(d, S, L, drop, a):
    """IER-L scores on VAL where each description is scored by a module that never saw its person."""
    sim = scores_of(d)
    fo = person_folds(d, a.folds)
    out = torch.empty_like(sim)
    full = torch.ones(sim.shape, dtype=torch.bool, device=sim.device)
    for k in range(a.folds):
        tr_q, ho_q = (fo != k).nonzero().view(-1), (fo == k).nonzero().view(-1)
        m = train(d, S, L, tr_q, drop, a, seed=k)
        out[ho_q] = learned_scores(m, sim[ho_q], full[ho_q], S, L)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--matchers', nargs='+', default=[
        ('IRRA=' + ROOT + '/irra_rstp_model'),
        'RDE=' + RDE_RSTP_OURS,
        ('APTM=' + ROOT + '/aptm_models/ft_rstp')], help='NAME=folder ; a name starting with APTM = APTM scores')
    p.add_argument('--sorters', nargs='+',
                   default=[RUNS + '/reid_sorter', RUNS + '/reid_sorter_seed1', RUNS + '/reid_sorter_seed2'])
    p.add_argument('--root_dir', default=(ROOT + '/data'))
    p.add_argument('--ierl_dir', default=RUNS + '/learned_ier')
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--bs', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--tau', type=float, default=0.5)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--out', default=RUNS + '/diverse_ier.txt')
    a = p.parse_args()
    t0 = time.time()
    sorters = [s for s in a.sorters if op.exists(op.join(s, 'test_sorter_emb.pt'))
               and op.exists(op.join(s, 'val_sorter_emb.pt'))]
    say(f'sorter seeds found: {len(sorters)} ({", ".join(op.basename(s) for s in sorters)})')
    bases = ('plain', 'fixed IER', 'IER-L')
    labels = [x for b in bases for x in (b, b + ' + DH')]
    summary = {}
    for spec in a.matchers:
        mname, path = spec.split('=', 1)
        is_aptm = mname.startswith('APTM')
        va, te = ((load_aptm(path, 'val'), load_aptm(path, 'test')) if is_aptm
                  else (load(path, 'val', a.root_dir), load(path, 'test', a.root_dir)))
        say(f'\n######## {mname} ########')
        per_seed = {k: [] for k in labels}
        for s in sorters:
            sname = op.basename(op.normpath(s))
            mod_path = op.join(a.ierl_dir, f'{mname}_{sname}.pt')
            if not op.exists(mod_path):
                say(f'  sorter {sname}: no saved IER-L module at {mod_path} -- run learned_ier.py first; skipped')
                continue
            ck = torch.load(mod_path, map_location=DEV)
            model = IERL(ck['hidden']).to(DEV)
            model.load_state_dict(ck['state'])
            model.eval()
            ns = argparse.Namespace(photo_sim='sorter', aptm_dir=path if is_aptm else '', emb_dir=s,
                                    root_dir=a.root_dir)
            Sv, St = photo_sims(ns, va, te)
            Lv, Lt = lookalikes(Sv), lookalikes(St)
            st = choose_official('both', va, Sv)
            vm, _, vp = protocols(va)
            fv = vp['standard']
            base_v = {'plain': scores_of(va),
                      'fixed IER': method_scores('both', va, Sv, st)['standard'],
                      'IER-L': cv_scores(va, Sv, Lv, ck['drop'], a)}
            plain_v = metrics(base_v['plain'], vm, fv)
            taus = taus_of(Sv)
            say(f'  sorter {sname}: same-person thresholds (tau) {[round(t, 3) for t in taus]}')
            say(f'    VAL  plain {fmt(plain_v)}')
            chosen = {}
            for b in bases:
                setting, r, feas = choose_dh(base_v[b], vm, fv, Sv, plain_v, taus)
                chosen[b] = setting
                r0 = metrics(base_v[b], vm, fv)
                say(f'    VAL  {b:9s}      {fmt(r0)}')
                say(f'    VAL  {b:9s} + DH {fmt(r)}  (H, tau, theta) = ({setting[0]}, {setting[1]:.3f}, {setting[2]:g})'
                    f'  {"all three ranks >= plain" if feas else "NO setting kept all ranks >= plain"}')

            tm, tkeep, tp = protocols(te)
            simt = scores_of(te)
            sc = {'plain': {pn: simt for pn in tp},
                  'fixed IER': method_scores('both', te, St, st),
                  'IER-L': {pn: learned_scores(model, simt, v, St, Lt) for pn, v in tp.items()}}
            for b in bases:
                H, tau, th = chosen[b]
                sc[b + ' + DH'] = {pn: diverse(sc[b][pn], v, St, H, tau, th) for pn, v in tp.items()}
            for k in labels:
                r = metrics(sc[k]['standard'], tm, tp['standard'])
                per_seed[k].append(r)
                say(f'    TEST official  {k:16s} {fmt(r)}')
            for k in ('fixed IER + DH', 'IER-L', 'IER-L + DH'):
                parts = []
                for kk in (1, 5, 10):
                    fx, br, pv = sign_k(tm, tp['standard'], sc['plain']['standard'], sc[k]['standard'], kk)
                    parts.append(f'R{kk} +{fx}/-{br} p={pv:.3f}')
                _, _, _, lo, hi = significance(tm, tp['standard'], sc['plain']['standard'], sc[k]['standard'])
                say(f'    {k:16s} vs plain: ' + ' | '.join(parts) + f' | mAP 95% [{lo:+.2f}, {hi:+.2f}]')
            for pn in ('source removed', 'source CAMERA removed'):
                v = tp[pn]
                rr = {k: metrics(sc[k][pn][tkeep], tm[tkeep], v[tkeep]) for k in labels}
                say(f'    extra analysis, {pn:22s} R1/R5/mAP: ' +
                    '  '.join(f'{k} {rr[k][0]:.1f}/{rr[k][1]:.1f}/{rr[k][3]:.1f}' for k in labels))
        summary[mname] = per_seed

    say('\n================ TEST, official RSTPReid protocol, mean +- std over sorter seeds ================')
    sd = (lambda x: stats.stdev(x) if len(x) > 1 else 0.0)
    for mname, per_seed in summary.items():
        for k in labels:
            if not per_seed[k]:
                continue
            cols = []
            for i, nm in enumerate(('R1', 'R5', 'R10', 'mAP')):
                xs = [r[i] for r in per_seed[k]]
                cols.append(f'{nm} {stats.mean(xs):6.2f} +- {sd(xs):4.2f}')
            say(f'  {mname:6s} {k:16s} ' + '   '.join(cols))
    say(f'\n(time {(time.time() - t0) / 60:.1f} min)')
    with open(a.out, 'w') as f:
        f.write('\n'.join(LINES) + '\n')
    print(f'saved to {a.out}')


if __name__ == '__main__':
    main()
