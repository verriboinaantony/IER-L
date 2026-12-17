"""A learned gate that predicts whether the first result is correct (logistic regression on validation features).

An exploratory variant that is NOT part of the paper's method. It stays in the repository because
ierl/icfg_transfer.py imports its helper functions (and reports the variant in its own table).

Run from the repository root: python -m ierl.gated_head
"""
from ierl.paths import RDE_RSTP_OURS, ROOT  # noqa: E402
import argparse
import itertools
import os.path as op
import statistics as stats
import time

import torch
import torch.nn.functional as F

from ierl.baselines import photo_sims
from ierl.diverse_head import cv_scores, sign_k, taus_of
from ierl.model import DEV, IERL, fmt, learned_scores, lookalikes, metrics, person_folds, significance, zscore
from ierl.scoring import load_aptm, scores_of
from ierl.common import load, protocols

RUNS = (ROOT + '/runs/RSTPReid')
LINES = []
THS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01)      # 0 = never diversify, 1.01 = always
HS, CAPS = (3, 5, 10), (1, 2)
NAMES = ('IER-L top', 'IER-L gap', 'plain top', 'plain gap', 'agree photo', 'agree person', 'support', 'rank in plain')


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


@torch.no_grad()
def gate_features(base, plain, valid, S, tau, M=60):
    zb = zscore(base, valid).masked_fill(~valid, -1e4)
    zp = zscore(plain, valid).masked_fill(~valid, -1e4)
    vb, ib = zb.topk(min(M, zb.shape[1]), 1)
    same0 = S[ib[:, :1], ib] >= tau
    same0[:, 0] = True
    other = vb.masked_fill(same0 | (vb < -1e3), -1e4).max(1).values
    gap_b = vb[:, 0] - other
    support = same0[:, 1:10].float().sum(1)
    vp, ip = zp.topk(2, 1)
    agree = (ip[:, 0] == ib[:, 0]).float()
    agree_id = S[ip[:, 0], ib[:, 0]]
    rank_p = (zp > zp.gather(1, ib[:, :1])).sum(1).float()
    X = torch.stack([vb[:, 0], gap_b, vp[:, 0], vp[:, 0] - vp[:, 1], agree, agree_id, support, torch.log1p(rank_p)], 1)
    return X, ib[:, 0]


def fit_lr(X, y, l2=1e-3):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    w = torch.zeros(X.shape[1], device=X.device, requires_grad=True)
    b = torch.zeros(1, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(Xn @ w + b, y.float()) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w, b = w.detach(), b.detach()
    return (lambda Z: torch.sigmoid(((Z - mu) / sd) @ w + b)), w


def auc(p, y):
    y = y.bool()
    pos, neg = p[y], p[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    r = torch.cat([pos, neg]).argsort().argsort().float() + 1
    return ((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))).item()


@torch.no_grad()
def head(base, valid, S, H, tau, cap, act, M=60, bs=500):
    """first H places: at most `cap` photos per person, for descriptions where act is True; place 1 unchanged."""
    Q, G = base.shape
    out = base.clone()
    z = zscore(base, valid)
    for b in range(0, Q, bs):
        e = min(b + bs, Q)
        if not act[b:e].any():
            continue
        zb = z[b:e].masked_fill(~valid[b:e], -1e4)
        vals, C = zb.topk(min(M, G), 1)
        R = S[C.unsqueeze(2), C.unsqueeze(1)] >= tau
        R |= torch.eye(C.shape[1], dtype=torch.bool, device=C.device)
        present = vals > -1e3
        count = torch.zeros(vals.shape, device=vals.device)
        picked = torch.zeros_like(present)
        top_val = base[b:e].masked_fill(~valid[b:e], -1e9).max(1).values
        a = act[b:e]
        for step in range(H):
            cand = vals.masked_fill(~present | picked | (count >= cap), -1e9)
            best = cand.max(1)
            ok = best.values > -1e8
            j = best.indices
            rows = (a & ok).nonzero().view(-1)
            if len(rows):
                out[b + rows, C[rows, j[rows]]] = top_val[rows] + (H - step)
            okr = ok.nonzero().view(-1)
            picked[okr, j[okr]] = True
            count[okr] += R[okr, j[okr]].float()
    return out


def pick(rows, plain_r, slack):
    ok = [x for x in rows if x[1][0] >= plain_r[0] and x[1][1] >= plain_r[1] - slack and x[1][2] >= plain_r[2] - slack]
    if ok:
        return max(ok, key=lambda x: x[1][3]), True
    return max(rows, key=lambda x: x[1][1] + x[1][2] + 0.5 * x[1][3]), False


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
    p.add_argument('--out', default=RUNS + '/gated_head.txt')
    a = p.parse_args()
    t0 = time.time()
    sorters = [s for s in a.sorters if op.exists(op.join(s, 'test_sorter_emb.pt'))
               and op.exists(op.join(s, 'val_sorter_emb.pt'))]
    say(f'sorter seeds found: {len(sorters)} ({", ".join(op.basename(s) for s in sorters)})')
    labels = ('plain', 'IER-L', 'IER-L + gate strict', 'IER-L + gate near', 'ORACLE strict', 'ORACLE near')
    summary = {}
    for spec in a.matchers:
        mname, path = spec.split('=', 1)
        is_aptm = mname.startswith('APTM')
        va, te = ((load_aptm(path, 'val'), load_aptm(path, 'test')) if is_aptm
                  else (load(path, 'val', a.root_dir), load(path, 'test', a.root_dir)))
        say(f'\n######## {mname} ########')
        per_seed = {k: [] for k in labels}
        for si, s in enumerate(sorters):
            sname = op.basename(op.normpath(s))
            mod_path = op.join(a.ierl_dir, f'{mname}_{sname}.pt')
            if not op.exists(mod_path):
                say(f'  sorter {sname}: no saved IER-L module at {mod_path}; skipped')
                continue
            ck = torch.load(mod_path, map_location=DEV, weights_only=False)
            model = IERL(ck['hidden']).to(DEV)
            model.load_state_dict(ck['state'])
            model.eval()
            ns = argparse.Namespace(photo_sim='sorter', aptm_dir=path if is_aptm else '', emb_dir=s,
                                    root_dir=a.root_dir)
            Sv, St = photo_sims(ns, va, te)
            Lv, Lt = lookalikes(Sv), lookalikes(St)
            tau = taus_of(Sv)[0]
            vm, _, vp = protocols(va)
            fv = vp['standard']
            plain_v = scores_of(va)
            base_v = cv_scores(va, Sv, Lv, ck['drop'], a)
            pr_v = metrics(plain_v, vm, fv)

            # gate on VAL, cross-validated by person
            Xv, top_v = gate_features(base_v, plain_v, fv, Sv, tau)
            yv = vm[torch.arange(len(top_v), device=DEV), top_v]
            fo = person_folds(va, a.folds)
            pv = torch.empty(len(yv), device=DEV)
            for k in range(a.folds):
                tr, ho = fo != k, fo == k
                g, _ = fit_lr(Xv[tr], yv[tr])
                pv[ho] = g(Xv[ho])
            gate, w = fit_lr(Xv, yv)
            say(f'  sorter {sname}: tau {tau:.3f}; IER-L first photo right on VAL {100 * yv.float().mean():.1f}%')
            say(f'    how well each signal predicts "first photo right" (AUC, 0.5 = chance): '
                f'learned gate {auc(pv, yv):.3f} | IER-L gap alone {auc(Xv[:, 1], yv):.3f} | '
                f'agreement alone {auc(Xv[:, 4] + 1e-3 * Xv[:, 5], yv):.3f}')
            say('    gate weights (standardised): ' + ', '.join(f'{n} {x:+.2f}' for n, x in zip(NAMES, w.tolist())))

            rows_g, rows_o, curve_v = [], [], {}
            act_o_v = ~yv.bool()
            for H, cap, th in itertools.product(HS, CAPS, THS):
                r = metrics(head(base_v, fv, Sv, H, tau, cap, pv < th), vm, fv)
                rows_g.append(((H, cap, th), r))
                if (H, cap) == (5, 1):
                    curve_v[th] = r
            for H, cap in itertools.product(HS, CAPS):
                rows_o.append(((H, cap, 'oracle'), metrics(head(base_v, fv, Sv, H, tau, cap, act_o_v), vm, fv)))
            chosen = {}
            for lab, rows, slack in (('IER-L + gate strict', rows_g, 0.0), ('IER-L + gate near', rows_g, 1.0),
                                     ('ORACLE strict', rows_o, 0.0), ('ORACLE near', rows_o, 1.0)):
                (st, r), feas = pick(rows, pr_v, slack)
                chosen[lab] = st
                say(f'    VAL  {lab:20s} {fmt(r)}  (H, cap, threshold) = {st}  '
                    f'{"constraint met" if feas else "constraint NOT met"}')
            say(f'    VAL  plain                {fmt(pr_v)}')
            say(f'    VAL  IER-L                {fmt(metrics(base_v, vm, fv))}')

            tm, tkeep, tp = protocols(te)
            simt = scores_of(te)
            sc = {'plain': {}, 'IER-L': {}}
            for k in labels[2:]:
                sc[k] = {}
            curve_t = {}
            for pn, v in tp.items():
                bt = learned_scores(model, simt, v, St, Lt)
                sc['plain'][pn], sc['IER-L'][pn] = simt, bt
                Xt, top_t = gate_features(bt, simt, v, St, tau)
                pt = gate(Xt)
                act_o = ~tm[torch.arange(len(top_t), device=DEV), top_t]
                for lab in labels[2:]:
                    H, cap, th = chosen[lab]
                    act = act_o if th == 'oracle' else pt < th
                    sc[lab][pn] = head(bt, v, St, H, tau, cap, act)
                if pn == 'standard':
                    for th in THS:
                        curve_t[th] = metrics(head(bt, v, St, 5, tau, 1, pt < th), tm, v)
            for k in labels:
                r = metrics(sc[k]['standard'], tm, tp['standard'])
                per_seed[k].append(r)
                say(f'    TEST official  {k:20s} {fmt(r)}')
            for k in ('IER-L + gate strict', 'IER-L + gate near'):
                parts = []
                for kk in (1, 5, 10):
                    fx, br, pvv = sign_k(tm, tp['standard'], sc['plain']['standard'], sc[k]['standard'], kk)
                    parts.append(f'R{kk} +{fx}/-{br} p={pvv:.3f}')
                _, _, _, lo, hi = significance(tm, tp['standard'], sc['plain']['standard'], sc[k]['standard'])
                say(f'    {k:20s} vs plain: ' + ' | '.join(parts) + f' | mAP 95% [{lo:+.2f}, {hi:+.2f}]')
            for pn in ('source removed', 'source CAMERA removed'):
                v = tp[pn]
                rr = {k: metrics(sc[k][pn][tkeep], tm[tkeep], v[tkeep]) for k in labels[:4]}
                say(f'    extra analysis, {pn:22s} R1/R5/R10/mAP: ' + '  '.join(
                    f'{k} {rr[k][0]:.1f}/{rr[k][1]:.1f}/{rr[k][2]:.1f}/{rr[k][3]:.1f}' for k in labels[:4]))
            if si == 0:
                say('    CURVE (H=5, cap=1; threshold: VAL R1/R5/R10/mAP | TEST R1/R5/R10/mAP)')
                for th in THS:
                    rv, rt = curve_v[th], curve_t[th]
                    say(f'      {th:4.2f}: {rv[0]:.2f}/{rv[1]:.2f}/{rv[2]:.2f}/{rv[3]:.2f} | '
                        f'{rt[0]:.2f}/{rt[1]:.2f}/{rt[2]:.2f}/{rt[3]:.2f}')
        summary[mname] = per_seed

    say('\n================ TEST, official RSTPReid protocol, mean +- std over sorter seeds ================')
    say('  (ORACLE rows use the answer key to decide when to diversify: an upper bound, NOT a method)')
    sd = (lambda x: stats.stdev(x) if len(x) > 1 else 0.0)
    for mname, per_seed in summary.items():
        for k in labels:
            if not per_seed[k]:
                continue
            cols = []
            for i, nm in enumerate(('R1', 'R5', 'R10', 'mAP')):
                xs = [r[i] for r in per_seed[k]]
                cols.append(f'{nm} {stats.mean(xs):6.2f} +- {sd(xs):4.2f}')
            say(f'  {mname:6s} {k:20s} ' + '   '.join(cols))
    say(f'\n(time {(time.time() - t0) / 60:.1f} min)')
    with open(a.out, 'w') as f:
        f.write('\n'.join(LINES) + '\n')
    print(f'saved to {a.out}')


if __name__ == '__main__':
    main()
